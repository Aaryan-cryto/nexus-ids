"""Train + evaluate flow-level models and their ablations.

    python scripts/train_flow_models.py --group main        # baselines, MLP, CNN, ResNet1D, Inception1D, focal
    python scripts/train_flow_models.py --group mlp_arch    # architecture justification for the deep MLP
    python scripts/train_flow_models.py --group ablations   # class balance, split, log, optimizer, CNN order, features
    python scripts/train_flow_models.py --group secondary   # UNSW-NB15 and TON_IoT
Completed runs are skipped (see artifacts/<dataset>/runs/).
"""

from __future__ import annotations

import argparse
import logging

from nexus_ids.training.flow_runs import FlowRun, execute
from nexus_ids.utils import load_json, path, setup_logging

log = logging.getLogger("train_flow")


def main_runs() -> list[FlowRun]:
    return [
        FlowRun("logreg", "logreg", description="Logistic regression baseline (class-balanced)"),
        FlowRun("random_forest", "random_forest", description="Random forest baseline, 150 trees"),
        FlowRun("mlp", "mlp", description="Deep MLP 256-128-64, BN, dropout 0.2, sqrt-inverse class weights"),
        FlowRun("cnn1d", "cnn1d", description="1D CNN over the CICFlowMeter-ordered feature axis"),
        FlowRun("resnet1d", "resnet1d", description="ResNet-style 1D CNN (3 residual blocks)"),
        FlowRun("inception1d", "inception1d", description="GoogLeNet-style 1D CNN (2 inception modules)"),
        FlowRun("mlp_focal", "mlp", train_kwargs={"loss": "focal"}, description="Deep MLP with RetinaNet focal loss"),
    ]


def mlp_arch_runs() -> list[FlowRun]:
    arch = {"mlp_d1_w128": [128], "mlp_d2_w128": [128, 64], "mlp_d4_w512": [512, 256, 128, 64],
            "mlp_d6_w256": [256, 256, 128, 128, 64, 64]}
    runs = [FlowRun(n, "mlp", model_kwargs={"hidden": h}, description=f"MLP architecture search: hidden={h}") for n, h in arch.items()]
    runs += [FlowRun("mlp_no_bn", "mlp", model_kwargs={"batch_norm": False}, description="MLP without batch norm"),
             FlowRun("mlp_no_dropout", "mlp", model_kwargs={"dropout": 0.0}, description="MLP without dropout"),
             FlowRun("mlp_tanh", "mlp", model_kwargs={"activation": "tanh"}, description="MLP with tanh"),
             FlowRun("mlp_sigmoid", "mlp", model_kwargs={"activation": "sigmoid"}, description="MLP with sigmoid")]
    return runs


def ablation_runs() -> list[FlowRun]:
    runs = [
        FlowRun("mlp_no_class_weight", "mlp", train_kwargs={"class_weight": "none"}, description="class balancing ablation: none"),
        FlowRun("mlp_inverse_class_weight", "mlp", train_kwargs={"class_weight": "inv"}, description="class balancing ablation: 1/n"),
        FlowRun("mlp_random_split", "mlp", data_tag="random", description="leakage ablation: stratified RANDOM split"),
        FlowRun("random_forest_random_split", "random_forest", data_tag="random", description="leakage ablation: RF on random split"),
        FlowRun("mlp_no_log_transform", "mlp", data_tag="nolog", description="preprocessing ablation: no signed-log"),
        FlowRun("mlp_sgd", "mlp", train_kwargs={"optimizer": "sgd", "lr": 0.05}, description="optimizer at scale: SGD"),
        FlowRun("mlp_momentum", "mlp", train_kwargs={"optimizer": "momentum", "lr": 0.02}, description="optimizer at scale: momentum"),
        FlowRun("mlp_nesterov", "mlp", train_kwargs={"optimizer": "nesterov", "lr": 0.02}, description="optimizer at scale: Nesterov"),
        FlowRun("cnn1d_permuted_features", "cnn1d", permute_features_seed=0, description="CNN with randomly permuted column order"),
        FlowRun("cnn1d_k3", "cnn1d", model_kwargs={"kernel_sizes": [3, 3]}, description="CNN kernel-size ablation 3/3"),
        FlowRun("cnn1d_k9", "cnn1d", model_kwargs={"kernel_sizes": [9, 5]}, description="CNN kernel-size ablation 9/5"),
    ]
    imp = path("artifacts/cicids2017/runs/random_forest/feature_importance_gini.json")
    if imp.exists():
        top = [f for f, _ in load_json(imp)[:20]]
        runs.append(FlowRun("mlp_top20_features", "mlp", feature_subset=top, description="feature selection: top-20 RF features"))
    return runs


def secondary_runs() -> list[FlowRun]:
    out = []
    for ds in ("unsw_nb15", "ton_iot"):
        out += [FlowRun("logreg", "logreg", dataset=ds), FlowRun("random_forest", "random_forest", dataset=ds),
                FlowRun("mlp", "mlp", dataset=ds), FlowRun("cnn1d", "cnn1d", dataset=ds)]
    return out


def seed_runs() -> list[FlowRun]:
    """Repeat the main models with 3 further seeds: rare classes (1-15 test flows) make single-seed macro-F1 noisy."""
    out = []
    for seed in (1, 2, 3):
        for name in ("mlp", "cnn1d", "resnet1d", "random_forest"):
            out.append(FlowRun(f"{name}_seed{seed}", name, train_kwargs={"seed": seed}, description=f"{name}, seed {seed}"))
    return out


GROUPS = {"main": main_runs, "seeds": seed_runs, "mlp_arch": mlp_arch_runs, "ablations": ablation_runs, "secondary": secondary_runs}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", choices=list(GROUPS) + ["all"], default="main")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    setup_logging()
    groups = list(GROUPS) if a.group == "all" else [a.group]
    for g in groups:
        for r in GROUPS[g]():
            if a.only and r.name not in a.only:
                continue
            try:
                execute(r, force=a.force)
            except Exception:  # keep the batch going; the failure is logged and the run left incomplete
                log.exception("run %s failed", r.name)
