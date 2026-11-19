"""Shared utilities: paths, configuration, seeding, device selection, logging and resource probes."""

from __future__ import annotations

import json
import logging
import os
import platform
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
log = logging.getLogger("nexus_ids")


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")


def path(*parts: str | Path) -> Path:
    """Resolve a project-relative path (configs never contain machine-specific absolute paths)."""
    p = Path(*parts)
    return p if p.is_absolute() else ROOT / p


def load_config(name: str = "configs/default.yaml") -> dict[str, Any]:
    with open(path(name)) as fh:
        return yaml.safe_load(fh)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover
        pass


def get_device(prefer: str = "auto"):
    """MPS on Apple Silicon when available, else CUDA, else CPU. ``prefer='cpu'`` forces CPU."""
    import torch

    if prefer == "cpu":
        return torch.device("cpu")
    if prefer in ("auto", "mps") and torch.backends.mps.is_available():
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # CPU fallback for unsupported ops
        return torch.device("mps")
    if prefer in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def save_json(obj: Any, p: str | Path) -> Path:
    p = path(p)
    p.parent.mkdir(parents=True, exist_ok=True)

    def default(o: Any) -> Any:
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return str(o)

    p.write_text(json.dumps(obj, indent=2, default=default))
    return p


def load_json(p: str | Path) -> Any:
    return json.loads(path(p).read_text())


def rss_mb() -> float:
    import psutil

    return psutil.Process().memory_info().rss / 2**20


@contextmanager
def timer() -> Iterator[dict[str, float]]:
    t: dict[str, float] = {}
    start = time.perf_counter()
    try:
        yield t
    finally:
        t["seconds"] = time.perf_counter() - start


def environment_info() -> dict[str, Any]:
    import sklearn
    import torch

    import pandas as pd

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "mps_available": torch.backends.mps.is_available(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
    }


def to_epoch_seconds(ts) -> np.ndarray:
    """Datetime-like (any resolution / tz) or numeric epoch -> float64 epoch seconds.

    pandas >= 3 stores datetimes in microseconds by default, so ``astype('int64') / 1e9`` is wrong;
    subtracting the epoch and dividing by a Timedelta is resolution-independent.
    """
    import pandas as pd

    s = pd.Series(ts)
    if pd.api.types.is_datetime64_any_dtype(s):
        epoch = pd.Timestamp(0, tz=s.dt.tz) if s.dt.tz is not None else pd.Timestamp(0)
        return ((s - epoch) / pd.Timedelta(seconds=1)).to_numpy(dtype=np.float64)
    return s.to_numpy(dtype=np.float64)
