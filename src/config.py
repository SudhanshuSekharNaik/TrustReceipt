"""Paths and settings. Nothing here depends on Kaggle or Colab."""
import os
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text())
ARTIFACTS = ROOT / "artifacts"
REPORT = ROOT / "report"
# Slow results live here. The notebooks point this outside the repo.
CACHE = Path(os.environ.get("TR_CACHE", ROOT / "cache"))


def set_seed(seed=CFG["seed"]):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    return seed
