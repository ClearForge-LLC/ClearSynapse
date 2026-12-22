"""CLEARSYNAPSE_DEVICE=cpu (architect ruling on F-26): a CPU-only run opens no handle on the card. Each check runs in a
fresh process whose torch.xpu internals (Level Zero discovery, the device count, the runtime's init) are replaced
first by stand-ins that fail: so the test itself can never reach the card, even when the guard is broken."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SPIKE = Path(__file__).resolve().parents[1] / "experiments" / "rung1_5r_recursion" / "spike"
POISON = r'''
import torch
def reached(name):
    def f(*a, **k):
        raise SystemExit(f"POISON: the card's {name} was reached")
    return f
torch.xpu._device_count_zes = reached("Level Zero discovery")
torch._C._xpu_getDeviceCount = reached("device count")
torch._C._xpu_init = reached("runtime init")
'''
CHILD = r'''
import json, os, sys, tempfile
sys.path.insert(0, sys.argv[1])
''' + POISON + r'''
import common as C
import s0_redesign  # imports transformers.masking_utils, which asks torch.xpu.is_available() at import
C.RESULTS = __import__("pathlib").Path(tempfile.mkdtemp())
C.ledger("t", {"cell": "12x1"}, {"x": 1})
env = json.loads(next(C.RESULTS.glob("t-*.json")).read_text())["env"]
errors = {}
for name, call in [("to_xpu", lambda: torch.zeros(1).to("xpu")), ("synchronize", lambda: torch.xpu.synchronize()),
                   ("properties", lambda: torch.xpu.get_device_properties(0))]:
    try:
        call(); errors[name] = None
    except RuntimeError as x:
        errors[name] = str(x)
dri = sum(os.path.realpath(f"/proc/self/fd/{f}").startswith("/dev/dri") for f in os.listdir("/proc/self/fd"))
print(json.dumps({"cpu_only": C.CPU_ONLY, "is_available": torch.xpu.is_available(), "xpu_device": env.get("xpu_device"),
                  "errors": errors, "dri_handles": dri}))
'''


def child(env_value):
    env = {k: v for k, v in os.environ.items() if k != "CLEARSYNAPSE_DEVICE"} | {"HF_HUB_OFFLINE": "1"}
    if env_value is not None:
        env["CLEARSYNAPSE_DEVICE"] = env_value
    return subprocess.run([sys.executable, "-c", CHILD, str(SPIKE)], capture_output=True, text=True, env=env, timeout=300)


@pytest.mark.skipif(not Path("/proc/self/fd").exists(), reason="needs /proc to count handles")
def test_a_cpu_only_run_opens_no_card_handle_and_any_card_use_raises():
    r = child("cpu")
    assert r.returncode == 0, r.stdout[-500:] + r.stderr[-2000:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["cpu_only"] and out["is_available"] is False and out["dri_handles"] == 0
    assert out["xpu_device"].startswith("not queried")
    assert all(e and "CLEARSYNAPSE_DEVICE=cpu" in e for e in out["errors"].values()), out["errors"]


def test_unset_keeps_todays_behaviour(monkeypatch):
    sys.path.insert(0, str(SPIKE))
    import common as C
    import torch
    if os.environ.get("CLEARSYNAPSE_DEVICE") == "cpu":
        pytest.skip("this test process runs CPU-only itself")
    assert not C.CPU_ONLY and torch.xpu._lazy_init is not C._no_card and torch.xpu.is_available.__module__ == "torch.xpu"


def test_any_test_file_alone_collects_cpu_only():
    """tests/conftest.py imports common first: test files that import transformers before common (or never import it)
    collect on their own under CLEARSYNAPSE_DEVICE=cpu without reaching the card or tripping the import-order guard."""
    root = Path(__file__).resolve().parents[1]
    files = [f"tests/{n}.py" for n in ("test_stabilizer", "test_xpu_attn", "test_pinned_prefill", "test_stage0_compare")]
    code = POISON + "import pytest, sys\nsys.exit(pytest.main(sys.argv[1:]))\n"
    env = os.environ | {"CLEARSYNAPSE_DEVICE": "cpu", "HF_HUB_OFFLINE": "1"}
    r = subprocess.run([sys.executable, "-c", code, "-q", "--co", "-p", "no:cacheprovider", *files], cwd=root,
                       capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 0 and "POISON" not in r.stdout + r.stderr, r.stdout[-1500:] + r.stderr[-1500:]
