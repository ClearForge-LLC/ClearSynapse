"""CLEARSYNAPSE_DEVICE=cpu (F-26): common goes in before any test module, so transformers' import-time card probe is
stubbed whichever test files pytest is given (several import transformers first, or never import common)."""
import os
import sys
from pathlib import Path

if os.environ.get("CLEARSYNAPSE_DEVICE") == "cpu":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "rung1_5r_recursion" / "spike"))
    import common  # noqa: F401,E402
