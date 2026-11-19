// Builds docs/presentation/NEXUS-IDS_final_presentation.pptx from deck_data.json + report figures.
// Every number on a slide is read from deck_data.json (produced by scripts/deck_summary.py from saved results).
//   cd docs/presentation && node build_deck.js
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const D = JSON.parse(fs.readFileSync(path.join(__dirname, "deck_data.json"), "utf8"));
const FIG = path.join(__dirname, "..", "..", "reports", "figures");
const f3 = (x) => Number(x).toFixed(3);
const pct = (x, d = 1) => (100 * Number(x)).toFixed(d) + "%";

const THEME = {
  name: "NEXUS SOC",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "0B1020", lt1: "FFFFFF", dk2: "16213E", lt2: "EEF2F7",
    accent1: "00B4D8", accent2: "F4A261", accent3: "E63946", accent4: "2A9D8F", accent5: "8D99AE", accent6: "FFD166",
    hlink: "00B4D8", folHlink: "8D99AE",
  },
};
const H = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5 in
pres.title = "NEXUS-IDS final presentation";
pres.author = "NEXUS-IDS project";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
// Plain hex colours (no theme post-processing step needed, so the deck builds with pptxgenjs alone)
const C = { background1: "FFFFFF", text1: "1F2937", text2: H.dk2, accent1: H.accent1 };

// ---------------------------------------------------------------- layouts
pres.defineSlideMaster({
  title: "DARK_TITLE",
  background: { color: H.dk1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.3, w: 11.7, h: 1.4, fontSize: 44, bold: true, color: C.background1, valign: "middle", align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 3.8, w: 11.7, h: 1.6, fontSize: 18, color: C.accent1, valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: H.lt1 },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85, fontSize: 32, bold: true, color: C.text2, valign: "middle", align: "left" }, text: "" } },
  ],
  slideNumber: { x: 12.4, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: H.accent5 },
});
pres.defineSlideMaster({
  title: "SECTION",
  background: { color: H.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.8, w: 11.7, h: 1.2, fontSize: 40, bold: true, color: C.background1, align: "left" }, text: "" } },
  ],
});

let n = 0;
function content(title, section) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  return s;
}
function stat(s, x, y, w, big, label, color) {
  n += 1;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h: 1.45, fill: { color: H.lt2 }, line: { color: H.lt2 }, rectRadius: 0.08, objectName: `stat-bg-${n}` });
  s.addText(big, { x: x + 0.15, y: y + 0.1, w: w - 0.3, h: 0.8, fontSize: 32, bold: true, color: color || C.accent1, isTextBox: true, margin: 0, objectName: `stat-big-${n}` });
  s.addText(label, { x: x + 0.15, y: y + 0.88, w: w - 0.3, h: 0.5, fontSize: 12, color: C.text2, isTextBox: true, margin: 0, objectName: `stat-lbl-${n}` });
}
function bullets(s, items, x, y, w, h, size = 15) {
  s.addText(items.map((t, i) => ({ text: t, options: { bullet: true, breakLine: i < items.length - 1 } })),
    { x, y, w, h, fontSize: size, color: C.text1, paraSpaceAfter: 6, valign: "top", isTextBox: true });
}
function pngSize(p) { // width/height from the PNG IHDR chunk
  const b = fs.readFileSync(p);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
function img(s, file, x, y, w, h, alt) { // fit inside the box, keep aspect ratio, centre
  const p = path.join(FIG, file);
  if (!fs.existsSync(p)) return;
  const d = pngSize(p), r = d.w / d.h;
  let iw = w, ih = w / r;
  if (ih > h) { ih = h; iw = h * r; }
  s.addImage({ path: p, x: x + (w - iw) / 2, y: y + (h - ih) / 2, w: iw, h: ih, altText: alt });
}
const chartBase = (title) => ({
  showTitle: true, title, titleFontSize: 14, titleColor: H.dk2, titleFontFace: "+mn-lt",
  catAxisLabelColor: "444444", valAxisLabelColor: "444444", catAxisLabelFontSize: 11, valAxisLabelFontSize: 10,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  valGridLine: { color: "E5E7EB", size: 0.5 }, catGridLine: { style: "none" },
  showValue: true, dataLabelFontSize: 10, dataLabelFontFace: "+mn-lt", dataLabelColor: "333333", dataLabelFormatCode: "0.000",
});

// ---------------------------------------------------------------- 1 title
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "DARK_TITLE", sectionTitle: "Introduction" });
s.addText("NEXUS-IDS", { placeholder: "title" });
s.addText("Deep-learning network intrusion detection and attack-sequence analyzer\nPBL Project 15 · Deep Learning · final presentation", { placeholder: "body" });
s.addNotes("NEXUS-IDS classifies network flows, flags anomalies, links alerts into incidents and explains them. Everything shown runs offline on an M4 Pro laptop.");

// ---------------------------------------------------------------- 2 problem
s = content("Why flow-based intrusion detection is hard", "Introduction");
stat(s, 0.6, 1.5, 2.9, (D.data.raw_flows / 1e6).toFixed(1) + " M", "flows in CIC-IDS2017 (improved), 5 days");
stat(s, 3.7, 1.5, 2.9, Math.round(D.data.imbalance).toLocaleString("en-US") + " : 1", "BENIGN : Heartbleed after deduplication", H.accent3);
stat(s, 6.8, 1.5, 2.9, pct(D.data.dst_ip_probe), "attack/benign accuracy from Dst IP alone (leakage)", H.accent2);
stat(s, 9.9, 1.5, 2.8, Math.round(D.data.dup_rows).toLocaleString("en-US"), "exact duplicate flows (97 % of PortScan)", H.accent4);
bullets(s, [
  "SOC need: name the attack family, flag the unknown, connect isolated alerts into incidents, explain every alert",
  "Pitfalls in the literature: duplicated flows across splits, identifiers that memorise the lab, accuracy hiding minority classes",
  "Our stance: leakage-safe pipeline, macro-F1 + operating points, honest baselines, and deep learning where it adds value",
], 0.6, 3.4, 12.1, 3.2, 17);

// ---------------------------------------------------------------- 3 PBL coverage
s = content("All ten PBL items implemented and evidenced", "Introduction");
const items = [
  ["1", "Use case, requirements R1–R11, acceptance tests"], ["2", "Leakage-safe data, tensors and host sequences"],
  ["3", "Tensor sandbox: broadcasting, SVD, gradient check"], ["4", "McCulloch–Pitts, sigmoid neuron, NumPy MLP + backprop"],
  ["5", "GD vs SGD vs Momentum vs Nesterov, ablations"], ["6", "Hebb, Oja, competitive, perceptron/LMS, RBM, Hopfield"],
  ["7", "Deep MLP + 1D CNN product, 2D/3D convolution views"], ["8", "ResNet/GoogLeNet 1D, focal loss, 1-D segmentation + detection"],
  ["9", "LSTM/GRU/RNN/Transformer, VAE + cWGAN-GP, latent views"], ["10", "Integrated system, metrics, robustness, responsible use"],
];
items.forEach(([k, t], i) => {
  const col = i % 2, row = Math.floor(i / 2);
  const x = 0.6 + col * 6.15, y = 1.45 + row * 1.08;
  s.addShape(pres.shapes.OVAL, { x, y: y + 0.12, w: 0.62, h: 0.62, fill: { color: H.accent1 }, line: { color: H.accent1 }, objectName: `pbl-dot-${k}` });
  s.addText(k, { x, y: y + 0.12, w: 0.62, h: 0.62, align: "center", valign: "middle", fontSize: 16, bold: true, color: C.background1, isTextBox: true, margin: 0, objectName: `pbl-num-${k}` });
  s.addText(t, { x: x + 0.8, y, w: 5.2, h: 0.86, fontSize: 15, color: C.text1, valign: "middle", isTextBox: true, margin: 0, objectName: `pbl-txt-${k}` });
});
s.addNotes("Item 8 transfers vision architectures to 1-D: ResNet and GoogLeNet as residual and inception 1D CNNs, RetinaNet's focal loss, and segmentation/detection as per-flow tagging and episode matching. Region-proposal detectors have no flow equivalent; justification in the report.");

// ---------------------------------------------------------------- 4 pipeline
pres.addSection({ title: "Method" });
s = content("Leakage-safe data pipeline", "Method");
const steps = ["Improved CIC-IDS2017\n2.1 M flows", "Attempted → BENIGN\nprotocol filter, inf → 0", "Deduplicate\n(chronological)", "60-s temporal blocks\n14 / 3 / 3 split", "Train-only fit:\nsigned log, z-score", "Flow tensors 84-D\nHost windows 32×88"];
steps.forEach((t, i) => {
  const x = 0.6 + i * 2.07;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.6, w: 1.85, h: 1.3, fill: { color: i % 2 ? H.lt2 : "E0F7FB" }, line: { color: H.accent1, width: 1 }, rectRadius: 0.08, objectName: `pipe-${i}` });
  s.addText(t, { x: x + 0.05, y: 1.6, w: 1.75, h: 1.3, fontSize: 12, align: "center", valign: "middle", color: C.text1, isTextBox: true, margin: 0, objectName: `pipe-t-${i}` });
  if (i < steps.length - 1) s.addShape(pres.shapes.RIGHT_TRIANGLE, { x: x + 1.88, y: 2.12, w: 0.16, h: 0.26, rotate: 90, fill: { color: H.accent5 }, line: { color: H.accent5 }, objectName: `pipe-arrow-${i}` });
});
bullets(s, [
  "Identifiers (IPs, ports, Flow ID, timestamp) never enter a model: they only build host sequences and incidents",
  "Every family appears in every split; flow models use unique rows, sequence models use the full chronological stream",
  "Model selection on validation only; the test split is touched once per run",
  "Secondary benchmarks, never merged: UNSW-NB15 (official split) and TON_IoT (deduplicated, random split)",
], 0.6, 3.35, 12.1, 3.2, 16);

// ---------------------------------------------------------------- 5 fundamentals
s = content("From-scratch fundamentals on real flows", "Method");
img(s, "fundamentals/optimizers.png", 0.5, 1.35, 7.4, 2.6, "Optimizer comparison loss curves");
img(s, "fundamentals/hebbian_oja.png", 0.5, 4.1, 4.6, 2.7, "Hebbian vs Oja weight norm");
stat(s, 8.3, 1.4, 4.4, D.fund.gradcheck_max.toExponential(1), "max relative error, NumPy backprop vs central differences");
stat(s, 8.3, 3.0, 4.4, f3(D.fund.oja_cos), "|cos| between Oja weight vector and SVD PC1", H.accent4);
stat(s, 8.3, 4.6, 4.4, f3(D.fund.rbm_auroc), "RBM free-energy AUROC (attack vs benign, validation)", H.accent2);
s.addText(`Val macro-F1 after 30 epochs: batch GD ${f3(D.fund.opt["batch GD"])}, SGD ${f3(D.fund.opt["SGD (mb=64)"])}, momentum ${f3(D.fund.opt["Momentum (mb=64)"])}, Nesterov ${f3(D.fund.opt["Nesterov (mb=64)"])}`,
  { x: 5.3, y: 6.25, w: 7.4, h: 0.6, fontSize: 12, color: C.text2, isTextBox: true, margin: 0 });

// ---------------------------------------------------------------- 6 flow models
pres.addSection({ title: "Results" });
s = content("Flow-level classifiers on the held-out test split", "Results");
const fm = ["logreg", "random_forest", "mlp", "cnn1d", "resnet1d", "inception1d", "mlp_focal"];
const fmNames = ["LogReg", "Random Forest", "Deep MLP", "1D CNN", "ResNet1D", "Inception1D", "MLP + focal"];
s.addChart(pres.charts.BAR, [
  { name: "macro-F1 (9 classes)", labels: fmNames, values: fm.map((r) => D.flow[r].macro_f1) },
  { name: "macro-F1 (classes ≥ 50 flows)", labels: fmNames, values: fm.map((r) => D.flow[r].macro_f1_support50) },
], { ...chartBase("Test macro-F1 (single seed 42)"), x: 0.5, y: 1.3, w: 8.0, h: 5.5, barDir: "bar", barGrouping: "clustered",
  chartColors: [H.accent1, H.accent4], showLegend: true, legendPos: "b", legendFontSize: 11, legendFontFace: "+mn-lt", valAxisMinVal: 0.5, valAxisMaxVal: 1.0 });
const sd = D.seeds;
s.addText("Seed variability (mean ± std, macro-F1)", { x: 8.8, y: 1.35, w: 4.1, h: 0.4, fontSize: 13, bold: true, color: C.text2, isTextBox: true, margin: 0 });
s.addTable([["Model", "9 classes", "≥ 50 flows"]].concat(Object.keys(sd).map((m) => [m, `${f3(sd[m].mean)} ± ${f3(sd[m].std)}`, f3(sd[m].mean50)])),
  { x: 8.8, y: 1.85, w: 4.0, colW: [1.35, 1.55, 1.1], fontSize: 12, fontFace: "Calibri", color: "1F2937", border: { type: "solid", color: "D1D5DB", pt: 0.5 }, fill: { color: "FFFFFF" } });
bullets(s, ["A random forest is the strongest flow-only model", "Rare classes (1–15 test flows) make 9-class macro-F1 swing between seeds", `Deployed flow model: ${D.deployed.flow_model} (chosen on validation)`], 8.8, 4.6, 4.1, 2.3, 13);

// ---------------------------------------------------------------- 7 ablations
s = content("Ablations: what actually moves the needle", "Results");
const ab = [
  ["Class weights: √inverse (default) / none / 1/n", `${f3(D.ablations.mlp)} / ${f3(D.ablations.mlp_no_class_weight)} / ${f3(D.ablations.mlp_inverse_class_weight)}`],
  ["Focal loss (RetinaNet)", f3(D.ablations.mlp_focal)],
  ["Random oversampling / cWGAN-GP synthetic (train only)", `${f3(D.ablations.mlp_random_oversampled)} / ${f3(D.ablations.mlp_gan_augmented)}`],
  ["No signed-log transform", f3(D.ablations.mlp_no_log_transform)],
  ["Random split instead of temporal blocks", f3(D.ablations.mlp_random_split)],
  ["SGD / momentum / Nesterov (vs AdamW)", `${f3(D.ablations.mlp_sgd)} / ${f3(D.ablations.mlp_momentum)} / ${f3(D.ablations.mlp_nesterov)}`],
  ["Top-20 RF features only", f3(D.ablations.mlp_top20_features)],
  ["CNN: column order permuted (vs CICFlowMeter order)", `${f3(D.ablations.cnn1d_permuted_features)} (vs ${f3(D.ablations.cnn1d)})`],
  ["No dropout / no batch norm", `${f3(D.ablations.mlp_no_dropout)} / ${f3(D.ablations.mlp_no_bn)}`],
];
s.addTable([[{ text: "Variant (deep MLP unless noted)", options: { bold: true, color: "FFFFFF", fill: { color: H.dk2 } } }, { text: "Test macro-F1", options: { bold: true, color: "FFFFFF", fill: { color: H.dk2 } } }]].concat(ab),
  { x: 0.6, y: 1.35, w: 8.3, colW: [5.6, 2.7], fontSize: 13, fontFace: "Calibri", color: "1F2937", border: { type: "solid", color: "D1D5DB", pt: 0.5 }, rowH: 0.5 });
bullets(s, ["Rebalancing rare classes helps most; the GAN adds nothing beyond oversampling", "Feature order matters to the 1D CNN: neighbouring CICFlowMeter statistics are related", "Interpret single-run differences < ~0.05 with care (seed std)"], 9.2, 1.45, 3.7, 4.8, 14);

// ---------------------------------------------------------------- 8 sequences
s = content("Sequence context: fusion beats either view alone", "Results");
const sl = ["MLP", "1D CNN", "ResNet1D"], keys = ["mlp", "cnn1d", "resnet1d"];
s.addChart(pres.charts.BAR, [
  { name: "flow model alone", labels: sl, values: keys.map((k) => D.seq[`${k}_flow_level_same_flows`].f1) },
  { name: "+ LSTM (mean of probabilities)", labels: sl, values: keys.map((k) => D.seq[`hybrid_${k}_plus_lstm_avg`].f1) },
], { ...chartBase(`Step macro-F1 on all ${D.data.test_flows_all.toLocaleString("en-US")} test flows`), x: 0.5, y: 1.3, w: 6.6, h: 5.4, barDir: "col",
  barGrouping: "clustered", chartColors: [H.accent5, H.accent1], showLegend: true, legendPos: "b", legendFontFace: "+mn-lt", valAxisMinVal: 0.6, valAxisMaxVal: 1.0 });
const seqRows = [["Model", "step F1", "mIoU", "episode F1"]].concat(
  [["LSTM", "lstm"], ["GRU", "gru"], ["deep RNN (tanh)", "deep_rnn_tanh"], ["Transformer (causal)", "transformer"], ["BiLSTM (offline)", "bilstm_offline"], ["LSTM w/o relational", "lstm_no_relational"], ["CNN + LSTM (deployed)", "hybrid_cnn1d_plus_lstm_avg"]]
    .map(([n, k]) => [n, f3(D.seq[k].f1), f3(D.seq[k].miou), f3(D.seq[k].det)]));
s.addTable(seqRows, { x: 7.4, y: 1.4, w: 5.4, colW: [2.3, 1.0, 1.0, 1.1], fontSize: 12, fontFace: "Calibri", color: "1F2937", border: { type: "solid", color: "D1D5DB", pt: 0.5 } });
s.addText("Windows of 32 chronological flows per source host. mIoU = 1-D semantic segmentation; episode F1 = attack-instance detection at temporal IoU ≥ 0.5.",
  { x: 7.4, y: 5.6, w: 5.4, h: 1.0, fontSize: 12, color: C.text2, isTextBox: true, margin: 0 });

// ---------------------------------------------------------------- 9 VAE zero-day
s = content("VAE: unsupervised detection of unseen attack families", "Results");
const fams = Object.keys(D.zero_day);
s.addChart(pres.charts.BAR, [
  { name: "MLP trained without the family", labels: fams, values: fams.map((f) => D.zero_day[f].supervised_detects_as_attack) },
  { name: "benign-only VAE", labels: fams, values: fams.map((f) => D.zero_day[f].vae_detects) },
], { ...chartBase("Share of the held-out family detected (leave-one-family-out)"), x: 0.5, y: 1.3, w: 7.3, h: 5.4, barDir: "col",
  barGrouping: "clustered", chartColors: [H.accent5, H.accent2], showLegend: true, legendPos: "b", legendFontFace: "+mn-lt", dataLabelFormatCode: "0%", valAxisMaxVal: 1 });
stat(s, 8.2, 1.4, 4.5, f3(D.vae.auroc), "VAE test AUROC (no attack labels used)", H.accent2);
stat(s, 8.2, 3.0, 4.5, pct(D.vae.fpr, 2), "test FPR at the 1 % validation-calibrated threshold", H.accent4);
stat(s, 8.2, 4.6, 4.5, f3(D.window_anomaly.vae_window_mean_anomalous_windows), `window AUROC (mean flow score) vs LSTM-AE ${f3(D.window_anomaly.lstm_ae_anomalous_windows)}`, H.accent1);

// ---------------------------------------------------------------- 10 GAN
s = content("cWGAN-GP: an honest negative result", "Results");
const gc = Object.keys(D.gan);
s.addTable([["Class", "C2ST AUROC (0.5 ideal)", "k-NN coverage", "label validity"]].concat(gc.map((c) => [c, f3(D.gan[c].c2st), f3(D.gan[c].coverage), pct(D.gan[c].validity)])),
  { x: 0.6, y: 1.4, w: 6.6, colW: [1.6, 1.9, 1.5, 1.6], fontSize: 13, fontFace: "Calibri", color: "1F2937", border: { type: "solid", color: "D1D5DB", pt: 0.5 } });
img(s, "generative/gan_real_vs_synthetic_pca.png", 0.6, 4.0, 6.6, 2.7, "PCA of real vs synthetic flows");
stat(s, 7.7, 1.4, 5.0, f3(D.augment.mlp), "MLP macro-F1, real data only", H.accent5);
stat(s, 7.7, 3.0, 5.0, f3(D.augment.mlp_random_oversampled), "+ random oversampling (control)", H.accent4);
stat(s, 7.7, 4.6, 5.0, f3(D.augment.mlp_gan_augmented), "+ cWGAN-GP synthetic flows", H.accent2);
s.addText("Synthetic flows are easy to tell from real ones and often not recognisable as their class; the gain comes from rebalancing, not realism.",
  { x: 7.7, y: 6.2, w: 5.0, h: 0.8, fontSize: 12, color: C.text2, isTextBox: true, margin: 0 });

// ---------------------------------------------------------------- 11 correlation
s = content("From flows to incidents: the Thursday infiltration", "Results");
const chain = [["Suspicious flows", "predicted attack, or VAE anomaly (lead)"], ["Events", "same src, dst, class; gaps ≤ 60 s"], ["Incidents", "PIVOT · SAME_SOURCE · SAME_TARGET within 30 min"], ["Assessment", "≥ 2 ATT&CK tactics + source link → multi-stage (inferred)"]];
chain.forEach(([a, b], i) => {
  const y = 1.45 + i * 1.3;
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x: 0.6, y, w: 5.6, h: 1.05, fill: { color: i === 3 ? "FDECEA" : H.lt2 }, line: { color: i === 3 ? H.accent3 : H.accent1, width: 1 }, rectRadius: 0.08, objectName: `chain-${i}` });
  s.addText([{ text: a + "\n", options: { bold: true, fontSize: 16, color: C.text2 } }, { text: b, options: { fontSize: 13, color: C.text1 } }],
    { x: 0.8, y, w: 5.3, h: 1.05, valign: "middle", isTextBox: true, margin: 0, objectName: `chain-t-${i}` });
});
bullets(s, [
  "Held-out Thursday sample: victim 192.168.10.8 calls back to the attacker (Infiltration, T1204.002, low certainty), then scans the internal network (PortScan, T1046, high certainty)",
  "NEXUS-IDS groups both into one multi-stage (inferred) incident; an end-to-end test checks this",
  "Observed: host identity, time order. Inferred: causality. Each incident states its link counts and this caveat",
  "Caveat: external attackers are NAT-ed to 172.16.0.1",
], 6.6, 1.45, 6.2, 5.3, 14);

// ---------------------------------------------------------------- 12 explainability + robustness
s = content("Explainability and robustness", "Results");
img(s, "explainability/global_importance.png", 0.5, 1.3, 6.6, 2.65, "Permutation and SHAP importance");
img(s, "robustness/robustness.png", 0.5, 4.1, 6.6, 1.75, "Robustness curves");
bullets(s, [
  "Per alert: Integrated Gradients vs a median benign flow, plus the features the VAE reconstructs worst",
  "Global: permutation importance and SHAP agree on SYN-flag count, Down/Up ratio and minimum forward segment size",
  `1D CNN macro-F1 ${f3(D.robust.cnn1d.clean)} clean → ${f3(D.robust.cnn1d["noise_sigma_0.3"])} with noise σ = 0.3, → ${f3(D.robust.cnn1d["missing_0.1"])} with 10 % features missing, → ${f3(D.robust.cnn1d["fgsm_eps_0.1"])} under FGSM ε = 0.1`,
  "Evasion in feature space is easy, so this is a warning, not a guarantee",
], 7.4, 1.4, 5.4, 5.3, 14);

// ---------------------------------------------------------------- 13 runtime & product
pres.addSection({ title: "Product" });
s = content("The product: CLI and dashboard on a laptop", "Product");
const e2e = Object.entries(D.e2e).filter(([k]) => k.includes("mps"));
const best = D.bench.filter((r) => r.model === D.deployed.flow_model);
bullets(s, [
  "nexus-ids analyze flows.csv → predictions, events, incidents, summary",
  "Streamlit: overview, detection, traffic, sequences, anomaly, explainability, threat intel, model lab",
  "Every number shown comes from model outputs or saved evaluation files; offline analysis only",
  "58 automated tests: gradients, leakage, sequences, metrics, end to end, acceptance R1–R11",
], 0.6, 1.4, 6.3, 3.4, 15);
const rt = [["Measure (Apple M4 Pro)", "Value"]];
best.forEach((r) => rt.push([`${D.deployed.flow_model} throughput (${r.device})`, Math.round(r.throughput_flows_per_s).toLocaleString("en-US") + " flows/s"]));
best.forEach((r) => rt.push([`${D.deployed.flow_model} single-flow latency p95 (${r.device})`, Number(r.latency_ms_p95).toFixed(2) + " ms"]));
e2e.slice(0, 3).forEach(([k, v]) => rt.push([`end-to-end analyzer: ${k.split("|")[0].replace(/_/g, " ").slice(0, 32)}`, Math.round(v.flows_per_s).toLocaleString("en-US") + " flows/s"]));
s.addTable(rt, { x: 7.2, y: 1.45, w: 5.6, colW: [3.8, 1.8], fontSize: 12, fontFace: "Calibri", color: "1F2937", border: { type: "solid", color: "D1D5DB", pt: 0.5 } });

// ---------------------------------------------------------------- 14 limitations
s = content("Limitations and responsible use", "Product");
bullets(s, [
  "One 2017 lab network with tool-generated attacks: retrain or at least re-calibrate before using elsewhere",
  "Rare classes (Heartbleed 1, Infiltration 7, WebAttack 15 test flows): per-class numbers have high variance",
  "Supervised models miss unseen families; the VAE helps for scans and floods, not for brute force or botnet beaconing",
  "LSTM autoencoder failed (repetitive attack windows reconstruct better than benign ones); the GAN only rebalances",
  "No payload: SQLi vs XSS indistinguishable; ATT&CK mappings are analyst aids with certainty, not proof",
  "Human in the loop: no automatic blocking; incident IPs are sensitive operational data",
], 0.6, 1.4, 12.1, 4.6, 16);

// ---------------------------------------------------------------- 15 close
s = pres.addSlide({ masterName: "DARK_TITLE", sectionTitle: "Product" });
s.addText("Thank you: questions", { placeholder: "title" });
s.addText(`Deployed: ${D.deployed.flow_model} + ${D.deployed.sequence_model_run} fusion · VAE anomaly leads · ATT&CK-mapped incidents\nCode, models, data card, model card, report: github.com/Aaryan-cryto/nexus-ids (private)`, { placeholder: "body" });

(async () => {
  const out = path.join(__dirname, "NEXUS-IDS_final_presentation.pptx");
  await pres.writeFile({ fileName: out });
  try { require("child_process").execSync(`zip -dq "${out}" '*/'`); } catch (e) { /* no folder entries */ }
  console.log("wrote", out);
})();
