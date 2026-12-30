"""Save results so that a killed session never loses or corrupts work."""
import json
import logging
import os
import platform
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def save_json(path, obj):
    """Write to a temporary file, then swap it in. A crash leaves the old file or none, never half."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    os.replace(tmp, path)


def load_json(path):
    return json.loads(Path(path).read_text())


def resume(ids, path_for, compute, every=20, log=print):
    """Compute and save each missing item. Finished items are never recomputed."""
    todo = [i for i in ids if not Path(path_for(i)).exists()]
    log(f"{len(ids) - len(todo)} already done, {len(todo)} to go")
    t0 = time.time()
    for k, i in enumerate(todo, 1):
        save_json(path_for(i), compute(i))
        if k % every == 0 or k == len(todo):
            each = (time.time() - t0) / k
            log(f"  {k}/{len(todo)}, {each:.1f} s each, about {each * (len(todo) - k) / 60:.0f} min left")
    return [load_json(path_for(i)) for i in ids]


def get_logger(cache):
    """Messages go to the screen and to a log file that survives the session."""
    log = logging.getLogger("trustreceipt")
    if not log.handlers:
        Path(cache).mkdir(parents=True, exist_ok=True)
        log.setLevel(logging.INFO)
        for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(Path(cache) / "run.log")):
            h.setFormatter(logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S"))
            log.addHandler(h)
        log.propagate = False
    return log


def environment(packages=("torch", "transformers", "datasets", "huggingface_hub", "numpy", "pillow", "matplotlib")):
    """What this run used, for the README and the frozen manifest."""
    env = {"when": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "python": platform.python_version(), "packages": {}}
    for p in packages:
        try:
            env["packages"][p] = version(p)
        except PackageNotFoundError:
            env["packages"][p] = None
    try:
        import torch
        if torch.cuda.is_available():
            g = torch.cuda.get_device_properties(0)
            env["gpu"] = {"name": g.name, "memory_gb": round(g.total_memory / 1024**3, 1), "cuda": torch.version.cuda}
    except ImportError:
        pass
    return env
