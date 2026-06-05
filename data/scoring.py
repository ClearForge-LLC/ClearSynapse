"""Shared answer scoring for ClearSynapse (corpus, caching, bridge eval, rig).
Numeric last-number match, comma/$/whitespace tolerant. Kept comparable to
Rung-1's scoring so trained-bridge results sit on the same axis."""
import re

def last_number(text):
    m = re.findall(r"-?\d[\d,]*\.?\d*", text or "")
    return m[-1].rstrip(".").replace(",", "") if m else None

def first_number(text):
    m = re.findall(r"-?\d[\d,]*\.?\d*", text or "")
    return m[0].rstrip(".").replace(",", "") if m else None

def score_answer(pred, gold, mode="last"):
    p = (first_number if mode == "first" else last_number)(pred)
    if p is None:
        return False
    g = str(gold).replace(",", "").strip()
    try:
        return abs(float(p) - float(g)) < 1e-6
    except Exception:
        return str(p) == g
