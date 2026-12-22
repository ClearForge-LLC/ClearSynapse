"""SYN-WO-1000 B follow-up (architect): is the position-gap result real? The plain model, `direct` template, full question,
32 decode items, decoded through the STOCK transformers `generate` path with explicit position_ids, on `sdpa` attention:
independent of rounds.py, of the B gate's mask code, and of the spike's own decode loops.

The gap scheme matches bgate.control (and the episode): the first answer token comes from the prompt's last position;
every later token sits `gap` positions further on, as if the 2m latents were there but invisible. Done in two stock calls:
generate 1 token from the prompt; then generate the rest from prompt + that token with position_ids
[0 .. P-1, P + gap] (generate continues each new token at last + 1). Greedy, max 8 new tokens in all, eos stops, first_int.

Gaps 0, 1, 4, 12, 24 (24 = 2m at (12, 1)). Gap 0 must reproduce the plain baseline.
"""
import torch

import common as C
import f21

GAPS = (0, 1, 4, 12, 24)


def gen(model, tok, ids, gap, max_new=f21.DECODE_MAX):
    kw = dict(do_sample=False, num_beams=1, pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
    P = ids.shape[1]
    first = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=1, **kw)[:, P:]
    if first.shape[1] == 0 or int(first[0, 0]) == tok.eos_token_id:
        return []
    seq = torch.cat([ids, first], 1)
    pos = torch.cat([torch.arange(P), torch.tensor([P + gap])])[None]
    rest = model.generate(input_ids=seq, attention_mask=torch.ones_like(seq), position_ids=pos, max_new_tokens=max_new - 1, **kw)[:, P + 1:]
    out = first[0].tolist() + rest[0].tolist()
    return out[:out.index(tok.eos_token_id)] if tok.eos_token_id in out else out


def main():
    tok, model = f21.load(); model.set_attn_implementation("sdpa")
    items = f21.decode_set(C.synth_items(1, 20), C.synth_items(2, 4)); out = {}
    for gap in GAPS:
        rows = []
        for it in items:
            text = tok.decode(gen(model, tok, C.prefill_ids(tok, it["q"], "direct", "cpu"), gap))
            rows.append({"id": it["id"], "gold": it["gold"], "text": text, "correct": C.first_int(text) == it["gold"]})
        out[str(gap)] = {"correct": sum(r["correct"] for r in rows), "n": len(rows), "examples": [r["text"] for r in rows[:3]], "items": rows}
        print("gap", gap, out[str(gap)]["correct"], out[str(gap)]["examples"], flush=True)
    C.ledger("gapcheck", {"path": "transformers generate, explicit position_ids, two calls (first token, then rest at P+gap)",
                          "attn": "sdpa", "template": "direct", "receiver": "full question", "gaps": list(GAPS),
                          "max_new": f21.DECODE_MAX, "scorer": "common.first_int == gold", "decode_items": [it["id"] for it in items],
                          "device": "cpu"}, out)


if __name__ == "__main__":
    main()
