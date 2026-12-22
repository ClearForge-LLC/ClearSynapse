"""Run-time locations for ClearSynapse, read from the environment.

CLEARSYNAPSE_RUN_DIR  run directory (venv, capture store, caches); default ~/clearsynapse-run
CLEARSYNAPSE_MODEL    base model id;            default ibm-granite/granite-3.3-2b-instruct
CLEARSYNAPSE_MODEL_REVISION  pinned HF revision; default the revision measured in SYN-WO-1000
CLEARSYNAPSE_DEVICE   torch device;             default "xpu" if available, else "cpu"

Nothing here writes to /tmp: on Furnace /tmp is RAM-backed tmpfs and the repo's own rule forbids it.
"""
import os
from pathlib import Path

DEFAULT_MODEL = "ibm-granite/granite-3.3-2b-instruct"
DEFAULT_REVISION = "707f574c62054322f6b5b04b6d075f0a8f05e0f0"  # measured 2026-12-21, SYN-WO-1000 spike


def run_dir() -> Path:
    return Path(os.environ.get("CLEARSYNAPSE_RUN_DIR", "~/clearsynapse-run")).expanduser()


def model_id() -> str:
    return os.environ.get("CLEARSYNAPSE_MODEL", DEFAULT_MODEL)


def model_revision() -> str:
    return os.environ.get("CLEARSYNAPSE_MODEL_REVISION", DEFAULT_REVISION)


def device() -> str:
    d = os.environ.get("CLEARSYNAPSE_DEVICE")
    if d:
        return d
    import torch
    return "xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu"
