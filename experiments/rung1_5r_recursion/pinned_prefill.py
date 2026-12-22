"""F-13 date pin (architect ruling on PR 6, 2026-12-22): every Rung 1.5R prompt carries a fixed date.

Granite's chat template writes "Today's Date: " + strftime_now('%B %d, %Y') into its default system prompt, and
transformers' `strftime_now` reads the system clock, so the same item gave a different prompt, and different numbers,
on each day it ran. A template variable passed to `apply_chat_template` shadows the jinja global of the same name, so
`pin(tok)` hands the template a `strftime_now` that formats PINNED_DATE instead: the template text is unchanged and
only the date is fixed. `build_prefill_pinned` is Rung 1's fenced `test_a_v4.build_prefill`, called unchanged on the
pinned tokenizer: with the same date it is token-for-token equal to `build_prefill` (tests/test_pinned_prefill.py).
"""
import datetime
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rung1_nl_vs_latent"))
from test_a_v4 import build_prefill  # noqa: E402  (fenced: SYN-WO-0100 owns it; called, never edited)

PINNED_DATE = datetime.date(2026, 12, 21)  # the ratification day


class _Pinned:
    """The tokenizer, with `date` given to its chat template in place of the system date."""

    def __init__(self, tok, date):
        self._tok, self._date = tok, date

    def __getattr__(self, name):
        if name.startswith("_"):  # copy/pickle probe attributes before __init__ ran: no recursion through self._tok
            raise AttributeError(name)
        return getattr(self._tok, name)

    def __call__(self, *a, **k):
        return self._tok(*a, **k)

    def apply_chat_template(self, *a, **k):
        return self._tok.apply_chat_template(*a, strftime_now=self._date.strftime, **k)


def pin(tok):
    """The tokenizer with PINNED_DATE given to its chat template. No date argument: every ledger records PINNED_DATE,
    so nothing in the spike may build a prompt for another date."""
    return _Pinned(tok, PINNED_DATE)


def build_prefill_pinned(tok, q, mode):
    return build_prefill(pin(tok), q, mode)


def provenance(tok):
    """What every ledger config records about the prompt: the pinned date and the chat template's SHA-256."""
    t = getattr(tok, "chat_template", None)
    return {"pinned_date": PINNED_DATE.isoformat(),
            "chat_template_sha256": hashlib.sha256(t.encode()).hexdigest() if t else None}
