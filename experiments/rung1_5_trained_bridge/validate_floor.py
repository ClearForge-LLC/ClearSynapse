#!/usr/bin/env python3
"""Context-ful B-readout validation. Re-runs Rung-1 cond_B VERBATIM on the honest
probe's held-out val rows. Purpose: confirm whether the lone-vector decode 0.0 is a
CONTEXT gap (not a harness bug) -- i.e. when the question stays in the KV-cache, does
the SAME model produce number-like answers at clearly-nonzero accuracy? Identity =
no bridge (pure cond_B). Faithful by construction (imports cond_B itself)."""
import argparse, sys, os, random, json, time, torch
HERE=os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE,"..","rung1_nl_vs_latent"))
sys.path.insert(0, os.path.join(HERE,"..","..","data"))
from test_a_v4 import cond_B, get_decoder
from scoring import score_answer
from transformers import AutoTokenizer, AutoModelForCausalLM
class A: pass
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--cache",required=True); ap.add_argument("--model",required=True)
    ap.add_argument("--n",type=int,default=10)
    ap.add_argument("--max-latent",type=int,default=0)
    ap.add_argument("--max-ans",type=int,default=24)
    ap.add_argument("--no-cue",action="store_true")
    o=ap.parse_args()
    torch.set_num_threads(8); torch.manual_seed(0)
    blob=torch.load(o.cache); rows=blob["rows"]; meta=blob.get("meta",{})
    random.seed(0); random.shuffle(rows); nval=max(1,int(len(rows)*0.2)); val=rows[:nval][:o.n]
    print(f"[val] n={len(val)} handoff={meta.get('handoff')} cache_max_latent={meta.get('max_latent')}",flush=True)
    tok=AutoTokenizer.from_pretrained(o.model)
    model=AutoModelForCausalLM.from_pretrained(o.model,dtype=torch.float32).eval()
    for p in model.parameters(): p.requires_grad_(False)
    emb=model.get_input_embeddings(); dec=get_decoder(model); eos=tok.eos_token_id
    a=A(); a.handoff=meta.get("handoff","soft"); a.halt=meta.get("halt","fixed"); a.skip_lm_head=False
    a.max_latent=o.max_latent or meta.get("max_latent",32)
    a.soft_topk=50; a.soft_temp=1.0; a.cos_thr=0.95; a.patience=2
    a.b_cue=(not o.no_cue); a.max_ans=o.max_ans
    cor=0; t0=time.perf_counter()
    for r in val:
        B=cond_B(model,dec,emb,tok,emb.weight,r["q"],eos,a)
        ok=int(score_answer(B["answer"],r["gold"])); cor+=ok
        print({"gold":r["gold"],"ans":B["answer"][:70],"ok":ok},flush=True)
    print(json.dumps({"label":"contextful_B_identity","cue":a.b_cue,"handoff":a.handoff,
      "max_latent":a.max_latent,"n":len(val),"acc":round(cor/max(1,len(val)),3),
      "secs":round(time.perf_counter()-t0,1)},indent=2),flush=True)
if __name__=="__main__": main()
