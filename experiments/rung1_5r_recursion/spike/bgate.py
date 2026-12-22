"""SYN-WO-1000 option B (architect rulings on the B plan at 23eb8a9): the zero-init attention gate on the receiver's
latent positions, measured with untrained identity links, no training, CPU only.

The gate adds log g to the attention score of every later query on each of the receiver's latent positions (its
hand-off block and its thoughts), in every layer (rounds.Role.gate_mask). g = 1 is today's episode exactly (tested);
g = 0 hides the latents from every later query. Today's read point and positions are kept: the receiver's first answer
token still comes from its last thought, and the latents still take positions (see FEEDBACK, B section, on why g = 0 is
therefore not the plain decode). This gate departs from the RecursiveLink design, which has no gate.

Phases (each writes one ledger):
  decode   --receiver full|masked [--gates G,...] [--wrong]   the 32 decode items (f21.decode_set) under the `direct`
           template, at (12, 1), with identity links. --wrong: the sender gets another item's full question (shift by
           one, skipping any pair with the same gold), the wrong-question control for B2.
  control  plain `direct` decode, both receivers, with the receiver's 2m latent positions left as an empty position
           gap (the decode starts 2m positions after the prompt, as in the episode).
  growth   --cell 12x1|40x3 --receiver full|masked [--gates G,...]   F-21's growth measurement on the stage 0 item's
           question under `direct`: growth per step (sender round 1, and receiver round 1) and the total growth over the
           chain (last hop over first hop).
  bstop    --decode ID,... --wrong ID,... --growth ID,... --control ID   evaluates B1-B4 and writes the verdict.
"""
import argparse
import json
import math
import re
import statistics

import torch

import common as C
import f21
from r2_stage0 import ATTN, BLOCK
from rounds import episode
from s0_redesign import CELLS

GATES = (0.0, 1e-3, 1e-2, 1e-1, 1.0)  # fixed in advance (architect decision 2)
POSITIVE = GATES[1:]
HARM_FREE = 22  # B1: the plain 24 of 32 less 2, the bar having been met with no margin
TRANSMIT = 2    # B2: masked-receiver correct answers, and the margin over the wrong-question control
TEMPLATE = "direct"
GATED = "receiver only (architect ruling): the sender's latent hand-off at (40, 3) is not gated"


def prompts(tok, q_sender, q_receiver_item, receiver):
    full = C.prefill_ids(tok, q_sender, TEMPLATE, "cpu")
    rq = q_receiver_item if receiver == "full" else C.mask_q(q_receiver_item)
    return full, C.prefill_ids(tok, rq, TEMPLATE, "cpu")


def false_hit(tok, prompt_ids, gold):
    """A correct answer that could be read off the receiver's own prompt: its gold among the numbers of the WHOLE
    decoded prompt (the pinned date included)."""
    return gold in re.findall(r"\d+", tok.decode(prompt_ids[0]))


def wrong_partner(items):
    """For item i, the next item (cyclically) whose gold differs: the sender's question in the wrong-question control."""
    out = []
    for i, it in enumerate(items):
        j = (i + 1) % len(items)
        while items[j]["gold"] == it["gold"]:
            j = (j + 1) % len(items)
        out.append(j)
    return out


def decode_at(model, L, tok, items, receiver, gate, wrong=False):
    rows, partner = [], wrong_partner(items) if wrong else range(len(items))
    with torch.no_grad():
        for it, j in zip(items, partner):
            full, recv = prompts(tok, items[j]["q"], it["q"], receiver)
            o = episode(model, L, full, recv, *CELLS["12x1"], mode="ckpt", decode_max=f21.DECODE_MAX, eos=tok.eos_token_id,
                        block=BLOCK, gate=gate)
            text = tok.decode(o["decoded_ids"]); ok = C.first_int(text) == it["gold"]
            rows.append({"id": it["id"], "sender_item": items[j]["id"], "gold": it["gold"], "text": text, "correct": ok,
                         "false_hit": bool(ok and false_hit(tok, recv, it["gold"])),
                         "finite": bool(torch.isfinite(o["logits_last"]).all())})
    return rows


def summary(rows):
    return {"correct": sum(r["correct"] for r in rows), "false_hits": sum(r["false_hit"] for r in rows),
            "finite": all(r["finite"] for r in rows), "n": len(rows), "identical_texts": f21.identical_texts(rows),
            "examples": [r["text"] for r in rows[:3]]}


def items32():
    return f21.decode_set(C.synth_items(1, 20), C.synth_items(2, 4))


def phase_decode(a):
    tok, model = f21.load(); L = f21.start_links(model, None); items = items32(); out = {}
    for g in [float(x) for x in a.gates.split(",")]:
        rows = decode_at(model, L, tok, items, a.receiver, g, a.wrong)
        out[f"{g:g}"] = {**summary(rows), "items": rows}
        print(a.receiver, "wrong" if a.wrong else "right", f"g={g:g}", out[f"{g:g}"]["correct"], out[f"{g:g}"]["false_hits"], flush=True)
    C.ledger("bgate-decode", {"receiver": a.receiver, "wrong": a.wrong, "gates": a.gates, "cell": "12x1", "template": TEMPLATE,
                              "links": "identity (untrained)", "gated": GATED, "max_new": f21.DECODE_MAX, "scorer": "common.first_int == gold",
                              "false_hit": "gold among the numbers of the whole decoded receiver prompt", "attn": ATTN,
                              "decode_items": [it["id"] for it in items], "device": "cpu"}, out)


def plain_gap(model, tok, ids, gap, max_new):
    """Greedy decode by the frozen model alone, the decode starting `gap` positions after the prompt (no keys there)."""
    P = ids.shape[1]; emb = model.get_input_embeddings()
    with torch.no_grad():
        o = model(input_ids=ids, position_ids=torch.arange(P)[None], use_cache=True)
        past, nxt, out = o.past_key_values, int(o.logits[0, -1].argmax()), []
        for i in range(max_new):
            if nxt == tok.eos_token_id:
                break
            out.append(nxt)
            o = model(inputs_embeds=emb(torch.tensor([[nxt]])), position_ids=torch.tensor([[P + gap + i]]), past_key_values=past, use_cache=True)
            past, nxt = o.past_key_values, int(o.logits[0, -1].argmax())
    return out


def phase_control(a):
    tok, model = f21.load(); items = items32(); m = CELLS["12x1"][0]; out = {}
    for receiver in ("full", "masked"):
        for gap in (0, 2 * m):
            rows = []
            for it in items:
                _, recv = prompts(tok, it["q"], it["q"], receiver)
                text = tok.decode(plain_gap(model, tok, recv, gap, f21.DECODE_MAX)); ok = C.first_int(text) == it["gold"]
                rows.append({"id": it["id"], "gold": it["gold"], "text": text, "correct": ok,
                             "false_hit": bool(ok and false_hit(tok, recv, it["gold"])), "finite": True})
            out[f"{receiver}_gap{gap}"] = {**summary(rows), "items": rows}
            print(receiver, gap, out[f"{receiver}_gap{gap}"]["correct"], flush=True)
    C.ledger("bgate-control", {"template": TEMPLATE, "gaps": [0, 2 * m], "note": "gap 0 is the plain baseline; gap 2m keeps the "
                               "episode's positions with no latents", "decode_items": [it["id"] for it in items], "device": "cpu"}, out)


def growth_rows(rel, m):
    """Growth per step over round 1's sender thoughts and receiver thoughts (F-21's linear-window geometric mean), and
    the total over the chain: last hop over first hop."""
    def per_step(seq):
        ok = [seq[i + 1] / seq[i] for i in range(len(seq) - 1) if seq[i] > 0 and seq[i + 1] < 1e-2]
        return math.exp(statistics.mean(math.log(x) for x in ok)) if ok else None
    return {"growth_per_step_sender_round1": per_step(rel[:m]), "growth_per_step_receiver_round1": per_step(rel[m + 1:2 * m + 1]),
            "total_growth": rel[-1] / rel[0] if rel[0] > 0 else None, "first_hop_rel": rel[0], "last_hop_rel": rel[-1],
            "finite": all(math.isfinite(x) for x in rel)}


def phase_growth(a):
    tok, model = f21.load(); it = C.synth_items(0, 8)[1]; cell = CELLS[a.cell]; L = f21.start_links(model, None); out = {}
    full, recv = prompts(tok, it["q"], it["q"], a.receiver)
    for g in [float(x) for x in a.gates.split(",")]:
        runs = {}
        for delta in (0.0, a.delta):
            tap = f21.Tap()
            with torch.no_grad(), f21.perturbed_first_inner(L, delta):
                episode(model, L, full, recv, *cell, mode="ckpt", cap=tap, block=BLOCK, gate=g)
            runs[delta] = tap.h
        rel = [float((x - r).norm() / r.norm()) for x, r in zip(runs[a.delta], runs[0.0])]
        out[f"{g:g}"] = {**growth_rows(rel, cell[0]), "rel_per_hop": rel}
        print(a.cell, a.receiver, f"g={g:g}", out[f"{g:g}"]["total_growth"], flush=True)
    C.ledger("bgate-growth", {"cell": a.cell, "receiver": a.receiver, "gates": a.gates, "delta": a.delta, "template": TEMPLATE,
                              "item": "stage 0 item (synth_items(0, 8)[1])", "links": "identity (untrained)", "gated": GATED,
                              "perturbation": "first inner-link output + delta * |out| * u (u fixed, seed 11)", "attn": ATTN, "device": "cpu"}, out)


# ---- B's stop rules (architect rulings; committed before any B run) -------------------------------------------------------
def b_rules(dec, wrong, growth):
    """dec[receiver][g] and wrong[g]: summary() dicts (wrong: masked receiver, wrong question); growth[(cell, receiver)][g]:
    growth_rows() dicts. g keys are floats. Returns (rules, passing g's, verdict). Not evaluable = stop."""
    r = {}
    full = {g: dec.get("full", {}).get(g) for g in POSITIVE}
    harm_free = [g for g in POSITIVE if full[g] is not None and full[g]["correct"] >= HARM_FREE]
    r["B1_harm"] = {"stop": not harm_free or any(v is None for v in full.values()), "harm_free": harm_free,
                    "full_counts": {g: (v or {}).get("correct") for g, v in full.items()}, "bar": HARM_FREE}
    masked = {g: dec.get("masked", {}).get(g) for g in POSITIVE}
    transmits = []
    for g in harm_free:
        mk, wr = masked[g], wrong.get(g)
        if mk and mk["correct"] >= TRANSMIT and mk["false_hits"] == 0 and wr is not None and mk["correct"] - wr["correct"] >= TRANSMIT:
            transmits.append(g)
    missing_wrong = [g for g in harm_free if masked[g] and masked[g]["correct"] > 0 and g not in wrong]
    r["B2_transmission"] = {"stop": not transmits or any(v is None for v in masked.values()) or bool(missing_wrong),
                            "transmits": transmits, "masked_counts": {g: (v or {}).get("correct") for g, v in masked.items()},
                            "masked_false_hits": {g: (v or {}).get("false_hits") for g, v in masked.items()},
                            "wrong_counts": {g: v["correct"] for g, v in wrong.items()}, "wrong_missing": missing_wrong,
                            "reading": "identity links, untrained: a stop shows nothing gets through BEFORE training, "
                                       "not that a trained gate could not"}
    cells = sorted(growth)
    tot = {g: [growth[c].get(g, {}).get("total_growth") for c in cells] for g in POSITIVE}
    contracts = [g for g in POSITIVE if cells and all(t is not None and math.isfinite(t) and t <= 1 for t in tot[g])]
    r["B3_growth"] = {"stop": not contracts or len(cells) < 4, "contracts": contracts,
                      "total_growth": {g: dict(zip(["/".join(c) for c in cells], v)) for g, v in tot.items()}}
    finite = all(v["finite"] for d in dec.values() for v in d.values()) and all(v["finite"] for v in wrong.values()) \
        and all(v.get("finite") for d in growth.values() for v in d.values())
    r["B4_non_finite"] = {"stop": not finite}
    passing = [g for g in POSITIVE if g in harm_free and g in transmits and g in contracts]
    return r, passing, "stop" if any(x["stop"] for x in r.values()) else "continue"


def phase_bstop(a):
    load = lambda rid: json.loads((C.RESULTS / f"{rid}.json").read_text())  # noqa: E731
    runs = {k: [load(x) for x in v.split(",") if x] for k, v in (("decode", a.decode), ("wrong", a.wrong_ids or ""), ("growth", a.growth))}
    allr = [r for v in runs.values() for r in v] + [load(a.control)]
    assert all(not r["git_dirty_at_start"] for r in allr), "a B ledger was written from a dirty tree"
    assert len({r["code_sha256"] for r in allr}) == 1, "B ledgers from different code"
    fl = lambda d: {float(k): v for k, v in d.items()}  # noqa: E731
    dec = {r["config"]["receiver"]: fl(r["results"]) for r in runs["decode"] if not r["config"]["wrong"]}
    wrong = {g: v for r in runs["wrong"] for g, v in fl(r["results"]).items()}
    assert all(r["config"]["wrong"] and r["config"]["receiver"] == "masked" for r in runs["wrong"])
    growth = {(r["config"]["cell"], r["config"]["receiver"]): fl(r["results"]) for r in runs["growth"]}
    rules, passing, verdict = b_rules(dec, wrong, growth)
    print(verdict, {k: v["stop"] for k, v in rules.items()}, "passing", passing, flush=True)
    C.ledger("bgate-bstop", {"decode": a.decode, "wrong": a.wrong_ids, "growth": a.growth, "control": a.control, "gates": list(GATES),
                             "harm_free": HARM_FREE, "transmit": TRANSMIT}, {"rules": rules, "passing": passing, "verdict": verdict,
                             "control": {k: {kk: v[kk] for kk in ("correct", "false_hits", "examples")} for k, v in load(a.control)["results"].items()}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["decode", "control", "growth", "bstop"])
    ap.add_argument("--receiver", choices=["full", "masked"]); ap.add_argument("--gates", default=",".join(f"{g:g}" for g in GATES))
    ap.add_argument("--wrong", action="store_true"); ap.add_argument("--cell", choices=["12x1", "40x3"], default="12x1")
    ap.add_argument("--delta", type=float, default=1e-4)
    ap.add_argument("--decode"); ap.add_argument("--wrong-ids"); ap.add_argument("--growth"); ap.add_argument("--control")
    a = ap.parse_args()
    {"decode": phase_decode, "control": phase_control, "growth": phase_growth, "bstop": phase_bstop}[a.phase](a)


if __name__ == "__main__":
    main()
