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


def test_untracked_ledgers_are_not_dirty_but_code_is(tmp_path, monkeypatch):
    """git_dirty ignores ledger files under experiments/*/results (records, not code) at any depth; the pattern without
    /** matched none of them, so every run after the first was recorded dirty (stage 0 redesign, F-20)."""
    import subprocess
    run = lambda *a: subprocess.run(["git", "-C", str(tmp_path), *a], check=True, capture_output=True)
    run("init", "-q"); run("config", "user.email", "t@t"); run("config", "user.name", "t")
    (tmp_path / "code.py").write_text("x = 1\n"); run("add", "."); run("commit", "-qm", "c")
    monkeypatch.setattr(C, "REPO", tmp_path)
    ledger = tmp_path / "experiments" / "rung1_5r_recursion" / "results" / "spike" / "r-1.json"
    ledger.parent.mkdir(parents=True); ledger.write_text("{}")
    assert C.git_dirty() is False
    (tmp_path / "code.py").write_text("x = 2\n")
    assert C.git_dirty() is True
