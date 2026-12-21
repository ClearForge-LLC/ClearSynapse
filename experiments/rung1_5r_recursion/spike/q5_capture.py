"""SYN-WO-1000 spike Q5: capture overhead and non-perturbation on the largest cell (m=80, 3 rounds).

Inference episodes (no grad), the same N items under four passes in the order off, on, off, on.
Reports per-pass loop wall-clock (device-synchronised), the off-vs-off spread, the on-vs-off overhead,
bitwise equality of the receiver's final logits and decoded tokens with capture on vs off, and
`verify` on every capture run. Links are seeded and moved off identity so the numbers are not trivial.
"""
import argparse, time
import torch
import common as C
from clearsynapse import paths
from clearsynapse.capture import CaptureWriter, verify
from rounds import Links, episode
from q3_memory import calib_scale

N, M, ROUNDS, MAXANS = 4, 80, 3, 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--links", choices=["perturbed", "identity"], default="perturbed")
    ap.add_argument("--device", default="xpu"); ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--n", type=int, default=N); ap.add_argument("--skip-off-check", action="store_true")
    args = ap.parse_args()
    dev = args.device
    tok, model = C.load(dev, args.dtype); eos = tok.eos_token_id
    items = C.synth_items(0, 8)
    scale, _, _ = calib_scale(tok, model, items, dev)
    torch.manual_seed(0); links = Links(model.config.hidden_size, scale)  # init and noise on CPU: identical on any device
    if args.links == "perturbed":
        g = torch.Generator().manual_seed(1)
        with torch.no_grad():
            for p in links.parameters(): p.add_(0.01 * torch.randn(p.shape, generator=g))
    links = links.to(dev)
    W_cpu = model.lm_head.weight.detach().float().cpu(); ls = model.config.logits_scaling

    def topk_fn(t):
        lg = (t.float().reshape(-1, t.shape[-1])[-1] @ W_cpu.T) / ls
        p, i = torch.softmax(lg, -1).topk(10)
        return [[tok.decode([int(k)]), round(float(v), 4)] for v, k in zip(p, i)]

    # invariant-7 path (ROUND-SPEC §6): m = 0, links at identity -> rig decode equals base greedy, token for token
    off_items, off_match = C.synth_items(0, 0 if args.skip_off_check else 20), 0
    with torch.no_grad():
        idl = Links(model.config.hidden_size, scale).to(dev)
        for it in off_items:
            masked = C.prefill_ids(tok, C.mask_q(it["q"]), "cot", dev)
            o = episode(model, idl, C.prefill_ids(tok, it["q"], "cot", dev), masked, 0, 1, mode="naive", decode_max=32, eos=eos)
            base, _ = C.greedy(model, model.get_input_embeddings()(masked), 32, eos)
            off_match += int(o["decoded_ids"] == base)
    print(f"[off-means-unchanged] {off_match}/20 identical (32 tokens)", flush=True)

    work = items[:args.n]
    passes, outs, verifies = [], {}, []
    for k, on in enumerate([False, True, False, True]):
        cap = None
        if on:
            rid = f"q5-capture-m{M}-r{ROUNDS}-p{k}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
            cap = CaptureWriter(paths.run_dir() / "capture", rid, content_class="synthetic", model_id=paths.model_id(),
                                model_revision=paths.model_revision(), adapter_id="q5-seeded-links", topk_fn=topk_fn)
        per, res, tclose = [], [], 0.0
        try:
            with torch.no_grad():
                for it in work:
                    full = C.prefill_ids(tok, it["q"], "cot", dev); masked = C.prefill_ids(tok, C.mask_q(it["q"]), "cot", dev)
                    t0 = C.now(dev)
                    o = episode(model, links, full, masked, M, ROUNDS, mode="naive", cap=cap, task_id=it["id"], decode_max=MAXANS, eos=eos)
                    per.append(C.now(dev) - t0)
                    res.append((o["logits_last"].cpu(), o["decoded_ids"], o["hops"]))
        finally:  # a crash still seals what was captured; the drain after the loop is timed separately
            if cap:
                t0 = time.perf_counter(); cap.close(); tclose = time.perf_counter() - t0
        if cap:
            vr = verify(paths.run_dir() / "capture", rid)
            verifies.append({"run_id": rid, "ok": vr.ok, "records_verified": vr.records_verified, "sealed": vr.sealed, "seal_sha256": vr.seal_sha256,
                             "problems": vr.problems[:5], "writer": cap.stats(), "close_drain_s": round(tclose, 2)})
            print(f"[verify] {verifies[-1]}", flush=True)
        passes.append({"pass": k, "capture": on, "loop_s_per_item": [round(x, 3) for x in per], "loop_s_total": round(sum(per), 3)})
        outs[k] = res
        print(f"[pass {k}] capture={on} total={sum(per):.2f}s per={[round(x,2) for x in per]}", flush=True)

    def same(a, b):
        return all(torch.equal(x[0], y[0]) and x[1] == y[1] for x, y in zip(outs[a], outs[b]))
    off = [p["loop_s_total"] for p in passes if not p["capture"]]; on = [p["loop_s_total"] for p in passes if p["capture"]]
    res = {"passes": passes, "verify": verifies, "off_means_unchanged_m0_identity": None if args.skip_off_check else f"{off_match}/20 (32 tokens, {dev} {args.dtype})",
           "off_vs_off_spread_pct": round(100 * abs(off[0] - off[1]) / min(off), 2),
           "on_vs_off_overhead_pct": round(100 * (sum(on) / 2 - sum(off) / 2) / (sum(off) / 2), 2),
           "bitwise_equal": {"off0_vs_on1": same(0, 1), "off2_vs_on3": same(2, 3), "off0_vs_off2": same(0, 2)},
           "hops_per_item": outs[0][0][2],
           "decodes": [tok.decode(r[1]) for r in outs[0]], "gold": [it["gold"] for it in work]}
    print({k: v for k, v in res.items() if k != "passes"}, flush=True)
    C.ledger("q5-capture", {"N": args.n, "m": M, "rounds": ROUNDS, "mode": "naive (no grad)", "device": dev, "dtype": args.dtype,
                            "links": "identity" if args.links == "identity" else "identity + 0.01*randn (CPU generator, seed 1); first run used the XPU generator",
                            "order": "off,on,off,on", "topk_shadow": "writer thread, CPU fp32 lm_head copy", "scale": scale},
             res, seeds={"items": 0, "torch": 0})


if __name__ == "__main__":
    C.guarded("q5-capture", main)
