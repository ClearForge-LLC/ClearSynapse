"""F-13 date pin (architect ruling on PR 6): the pinned prefill equals Rung 1's build_prefill given the same date, and
does not move with the system date. Uses the pinned Granite tokenizer from the local HF cache (CPU, offline)."""
import datetime
import hashlib
import os
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments" / "rung1_5r_recursion"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pinned_prefill as P  # noqa: E402
from pinned_prefill import build_prefill  # noqa: E402  (test_a_v4's, unchanged)
import transformers.utils.chat_template_utils as ctu  # noqa: E402

QS = ["What is 17 + 25?", "A shelf holds 4 rows of 9 books. 7 are removed. How many remain?", "Compute 3 * (8 - 5)."]


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    from clearsynapse import paths
    try:
        return AutoTokenizer.from_pretrained(paths.model_id(), revision=paths.model_revision())
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"pinned Granite tokenizer not in the local HF cache: {type(e).__name__}")


def system_date(monkeypatch, d):
    """Make transformers' strftime_now (the template's clock) read the date d."""
    class Fixed(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(d.year, d.month, d.day, 12, 0, 0)
    monkeypatch.setattr(ctu, "datetime", Fixed)


def ids(t):
    return (t[0] if t.dim() == 2 else t).tolist()


@pytest.mark.parametrize("mode", ["cot", "direct"])
def test_equal_to_build_prefill_given_the_same_date(tok, monkeypatch, mode):
    system_date(monkeypatch, P.PINNED_DATE)
    for q in QS:
        assert ids(P.build_prefill_pinned(tok, q, mode)) == ids(build_prefill(tok, q, mode))


def test_equal_to_build_prefill_on_the_real_clock_when_given_today(tok):
    today = datetime.date.today()
    for q in QS:
        assert ids(build_prefill(P._Pinned(tok, today), q, "cot")) == ids(build_prefill(tok, q, "cot"))


def test_unchanged_by_the_system_date(tok, monkeypatch):
    outs, unpinned = [], set()
    for d in (P.PINNED_DATE, datetime.date(2027, 3, 5), datetime.date(1999, 1, 1), datetime.date(2030, 12, 31)):
        system_date(monkeypatch, d)
        outs.append(ids(P.build_prefill_pinned(tok, QS[0], "cot")))
        unpinned.add(tuple(ids(build_prefill(tok, QS[0], "cot"))))
    assert all(o == outs[0] for o in outs)
    assert len(unpinned) == 4  # the clock really moved: the unpinned prefill changed with it
    assert "Today's Date: December 21, 2026." in tok.decode(outs[0])


def test_provenance_records_date_and_template_hash(tok):
    p = P.provenance(tok)
    assert p["pinned_date"] == "2026-12-21"
    assert p["chat_template_sha256"] == hashlib.sha256(tok.chat_template.encode()).hexdigest()


def test_the_spike_builds_every_prompt_pinned(tok, monkeypatch):
    sys.path.insert(0, str(REPO / "experiments" / "rung1_5r_recursion" / "spike"))
    import common as C
    import q6_nl_arm
    system_date(monkeypatch, datetime.date(2027, 3, 5))
    assert ids(C.prefill_ids(tok, QS[0], "cot", "cpu")) == ids(P.build_prefill_pinned(tok, QS[0], "cot"))
    assert "Today's Date: December 21, 2026." in tok.decode(ids(q6_nl_arm.receiver_ids(tok, QS[0], "reasoning", "cpu")))


def test_no_spike_script_reaches_the_chat_template_unpinned():
    """Static: every apply_chat_template in the spike goes through pin(tok), and nothing imports the unpinned builder."""
    spike = REPO / "experiments" / "rung1_5r_recursion" / "spike"
    bad = []
    for f in sorted(spike.glob("*.py")):
        src = f.read_text()
        bad += [f"{f.name}: {m.group(0)}" for m in re.finditer(r"[\w.()]*apply_chat_template", src) if ".pin(tok).apply_chat_template" not in m.group(0)]
        bad += [f"{f.name}: imports test_a_v4" for _ in re.finditer(r"(from|import)\s+test_a_v4", src)]
    assert not bad, bad
