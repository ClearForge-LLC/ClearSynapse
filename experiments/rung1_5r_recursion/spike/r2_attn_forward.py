"""SYN-WO-1000 spike round 2: is eager_decomposed's FORWARD right? The full prompt (inputs_embeds) through the base,
last hidden state, per attention implementation (sdpa, eager, eager_decomposed): CPU fp32 sdpa as reference; on
--device/--dtype with the input not requiring grad and requiring grad (the B70's grad-mode path, F-2). Reports the
max |diff| relative to the reference's max |h|, and whether the prediction (argmax of the last logits) agrees."""
import argparse
import torch
import common as C
import xpu_attn  # noqa: F401


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="xpu"); ap.add_argument("--dtype", default="bf16"); a = ap.parse_args()
    tok, ref_model = C.load("cpu", "fp32")
    items = C.synth_items(0, 8)
    ids = [C.prefill_ids(tok, it["q"], "cot", "cpu") for it in items[:4]]
    with torch.no_grad():
        ref = [ref_model.model(input_ids=i).last_hidden_state[0, -1] for i in ids]
        ref_tok = [int(ref_model.lm_head(h).argmax()) for h in ref]
    del ref_model
    _, model = C.load(a.device, a.dtype); rows = []
    for attn in ("sdpa", "eager", "eager_decomposed"):
        model.set_attn_implementation(attn)
        for rg in (False, True):
            errs, agree = [], 0
            for i, r, t in zip(ids, ref, ref_tok):
                e = model.get_input_embeddings()(i.to(a.device)).detach()
                with torch.set_grad_enabled(rg):
                    h = model.model(inputs_embeds=e.clone().requires_grad_(rg)).last_hidden_state[0, -1]
                    agree += int(model.lm_head(h).argmax()) == t
                errs.append(float((h.detach().float().cpu() - r).abs().max() / r.abs().max()))
            rows.append({"attn": attn, "input_requires_grad": rg, "max_rel_err": max(errs), "argmax_agree": f"{agree}/4"}); print(rows[-1], flush=True)
    C.ledger("r2-attn-forward", {"device": a.device, "dtype": a.dtype, "reference": "cpu fp32 sdpa", "items": "s0-0..s0-3, full prompt"}, {"rows": rows}, seeds={"items": 0})


if __name__ == "__main__":
    C.guarded("r2-attn-forward", main)
