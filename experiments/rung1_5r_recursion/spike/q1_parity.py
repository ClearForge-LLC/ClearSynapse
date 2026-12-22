"""SYN-WO-1000 spike Q1: is Granite 3.3 2B in bf16 on the B70 the same model as fp32 on CPU?

One process per arm (so CPU arms never hold the B70 hostage):
  --arm cpu-fp32  reference; saves its greedy outputs and teacher-forced logits to $RUN_DIR/q1/ref.pt
  --arm cpu-bf16  dtype effect alone
  --arm xpu-bf16  dtype + device
Per item (20 fixed synthetic items, seed 0, chat-templated CoT prefill):
  * greedy decode up to MAX_NEW tokens: exact-match rate and first-divergence position vs reference;
  * teacher-forced: one forward over the REFERENCE sequence (prefill + reference continuation);
    max |logit diff| and argmax agreement over the continuation positions. A fixed sequence keeps
    post-divergence drift out of the logit number.
"""
import argparse
import torch
import common as C
from clearsynapse import paths

N, MAX_NEW, SEED = 20, 96, 0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", required=True, choices=["cpu-fp32", "cpu-bf16", "xpu-bf16"]); o = ap.parse_args()
    device, dtype = o.arm.split("-")
    refp = paths.run_dir() / "q1" / "ref.pt"
    ref = None if o.arm == "cpu-fp32" else torch.load(refp)
    ref_sha = None if ref is None else C.sha256_bytes(refp.read_bytes())
    items = C.synth_items(SEED, N)
    tok, model = C.load(device, dtype); emb = model.get_input_embeddings(); eos = tok.eos_token_id
    torch.manual_seed(0)
    out = []
    t0 = C.now(device)
    for i, it in enumerate(items):
        ids = C.prefill_ids(tok, it["q"], "cot", device)
        gen, _ = C.greedy(model, emb(ids), MAX_NEW, eos)
        seq = ref[i]["seq"] if ref else torch.cat([ids[0].cpu(), torch.tensor(gen, dtype=torch.long)])
        P = ids.shape[1]
        with torch.no_grad():
            lg = model(input_ids=seq.unsqueeze(0).to(device)).logits[0, P - 1:-1].float().cpu()
        out.append({"gen": gen, "seq": seq, "tf_logits": lg, "P": P})
        print(f"[{o.arm} {i+1}/{N}] {len(gen)} tokens  {C.now(device)-t0:.0f}s", flush=True)
    secs = C.now(device) - t0
    if ref is None:
        refp.parent.mkdir(parents=True, exist_ok=True); torch.save(out, refp.with_suffix(".tmp")); refp.with_suffix(".tmp").replace(refp)
        res = {"reference": True, "seconds": round(secs, 1), "mean_gen_tokens": sum(len(r["gen"]) for r in out) / N,
               "samples": [{"id": it["id"], "q": it["q"], "gold": it["gold"], "decode": tok.decode(r["gen"])[:200]} for it, r in zip(items[:3], out)]}
    else:
        exact = tokmatch = tokcount = argagree = poscount = 0; firstdiv = []; maxabs = 0.0; meanabs = []
        for r, x in zip(ref, out):
            a, b = r["gen"], x["gen"]
            exact += int(a == b)
            d = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), None)
            if d is None and len(a) != len(b): d = min(len(a), len(b))
            firstdiv.append(d)
            tokmatch += sum(1 for k in range(min(len(a), len(b))) if a[k] == b[k]); tokcount += max(len(a), len(b))
            diff = (r["tf_logits"] - x["tf_logits"]).abs()
            maxabs = max(maxabs, float(diff.max())); meanabs.append(float(diff.mean()))
            argagree += int((r["tf_logits"].argmax(-1) == x["tf_logits"].argmax(-1)).sum()); poscount += r["tf_logits"].shape[0]
        res = {"greedy_exact_items": f"{exact}/{N}", "greedy_positional_token_match": round(tokmatch / tokcount, 4),
               "first_divergence_positions": firstdiv,
               "teacher_forced_max_abs_logit_diff": round(maxabs, 4), "teacher_forced_mean_abs_logit_diff": round(sum(meanabs) / N, 5),
               "teacher_forced_argmax_agreement": round(argagree / poscount, 4), "teacher_forced_positions": poscount,
               "seconds": round(secs, 1), "reference_file_sha256": ref_sha}
    print(res, flush=True)
    C.ledger(f"q1-parity-{o.arm}", {"arm": o.arm, "n": N, "max_new": MAX_NEW, "prefill": "cot (pinned_prefill.build_prefill_pinned)",
                                     "reference": "cpu-fp32", "logit_space": "model output (after logits_scaling)"},
             res, seeds={"items": SEED, "torch": 0})


if __name__ == "__main__":
    C.guarded("q1-parity", main)
