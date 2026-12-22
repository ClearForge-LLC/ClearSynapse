"""Spike ledger guards (CPU): every ledger config carries the F-13 prompt provenance (architect ruling on PR 6), and a
crash keeps what the run already wrote (round 2 adversarial H1: a window's take-down and restore events)."""
import json
import signal
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "rung1_5r_recursion" / "spike"))
import common as C  # noqa: E402


@pytest.fixture
def ledger_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RESULTS", tmp_path)
    monkeypatch.setattr(C, "_RUN", {})
    return tmp_path


def entry(d):
    (f,) = d.glob("t-*.json")
    return json.loads(f.read_text())


def test_every_config_carries_the_pinned_date_and_template_hash(ledger_dir):
    C.ledger("t", {"cell": "12x1"}, {"x": 1})
    p = entry(ledger_dir)["config"]["prompt"]
    assert p["pinned_date"] == "2026-12-21"
    if p.get("error"):
        pytest.skip(f"tokenizer unreadable here: {p['error']}")
    from transformers import AutoTokenizer
    from clearsynapse import paths
    tok = AutoTokenizer.from_pretrained(paths.model_id(), revision=paths.model_revision())
    assert p == C.pinned_prefill.provenance(tok)


def test_the_started_entry_carries_the_provenance_and_thread_count(ledger_dir):
    C.start_run("t")
    e = entry(ledger_dir)
    assert e["status"] == "started" and e["config"]["prompt"]["pinned_date"] == "2026-12-21"
    assert isinstance(e["env"]["torch_num_threads"], int)


def test_a_crash_keeps_what_the_run_wrote(ledger_dir):
    def run():
        C.ledger("t", {"cell": "80x3"}, {"events": [{"event": "card-window-entered"}]}, status="in-progress")
        raise TimeoutError("overran")
    old = signal.getsignal(signal.SIGTERM)  # guarded() installs its own handler
    try:
        with pytest.raises(TimeoutError):
            C.guarded("t", run)
    finally:
        signal.signal(signal.SIGTERM, old)
    e = entry(ledger_dir)
    assert e["status"] == "crashed"
    assert e["results"]["events"] == [{"event": "card-window-entered"}]
    assert e["config"]["cell"] == "80x3" and e["config"]["prompt"]["pinned_date"] == "2026-12-21"
    assert e["notes"]["status_before_crash"] == "in-progress"
