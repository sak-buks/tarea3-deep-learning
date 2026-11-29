"""Configuración, semillas y entorno (sección «Utilidades de código reutilizables»)."""
from __future__ import annotations
import os, platform, random
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int = 42
    seeds_eval: tuple = (0, 1, 2, 3, 4)
    alpha: float = 0.05
    n_boot: int = 10_000
    img_size: int = 512
    val_frac: float = 0.15
    test_frac: float = 0.15
    k_folds: int = 5
    data_dir: Path = Path("data")
    out_dir: Path = Path("outputs")


CFG = ExperimentConfig()


def set_global_seed(seed: int, deterministic: bool = True) -> None:
    """Fija semillas en Python, NumPy, TensorFlow y PyTorch (si están instalados)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    try:
        import tensorflow as tf  # noqa: F401
        tf.keras.utils.set_random_seed(seed)
    except ImportError:
        pass


def environment_report(pkgs=("numpy", "pandas", "scipy", "scikit-learn", "torch", "keras",
                             "transformers", "xgboost", "gensim", "optuna")) -> dict:
    """Versiones de software para el reporte de reproducibilidad."""
    rep = {"python": platform.python_version(), "platform": platform.platform()}
    for p in pkgs:
        try:
            rep[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            rep[p] = None
    return rep
