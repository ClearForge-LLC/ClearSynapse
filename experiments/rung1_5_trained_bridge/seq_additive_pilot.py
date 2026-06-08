# Rung 1.5 -- SEQUENCE + ADDITIVE partial-context test (faithful RecursiveLink rig).
# Receiver KEEPS its masked question (numbers->"some") AND gets the full M-thought
# sequence appended (additive conditioning). Bridge applied per-thought. CE through
# frozen base into bridge only. Free-running first-num vs the masked floor.
import os, sys, json, random, time, re
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
R1=os.path.expanduser("~/clearsynapse-run/repo/experiments/rung1_nl_vs_latent"); sys.path.insert(0,R1)
from test_a_v4 import build_prefill, greedy_from_embeds
CORPUS=os.path.expanduser("~/clearsynapse-run/synth_corpus.json")
MODEL="ibm-granite/granite-3.3-2b-instruct"
LIMIT=80; EPOCHS=8; LR=1e-3; M=12; TOPK=50; TEMP=1.0; VALFRAC=0.2; MAXANS=8
torch.set_num_threads(8); torch.manual_seed(0); random.seed(0)
tok=AutoTokenizer.from_pretrained(MODEL); eos=tok.eos_token_id
model=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.float32).eval()
for p in model.parameters(): p.requires_grad_(False)
emb=model.get_input_embeddings(); W=emb.weight; head=model.get_output_embeddings(); Hd=W.shape[1]
print(f"[setup] Hd={Hd} M={M} EPOCHS={EPOCHS}",flush=True)
def soft_next(h):
    lg=head(h)[0,-1]; v,idx=lg.topk(TOPK); w=torch.softmax(v/TEMP,-1)
    return (w.unsqueeze(-1)*W[idx]).sum(0).view(1,1,-1)
def latents(q):
    ids=build_prefill(tok,q,"cot")
    if ids.dim()==1: ids=ids.unsqueeze(0)
    out=model(inputs_embeds=emb(ids),use_cache=True,output_hidden_states=True)
    past=out.past_key_values; h=out.hidden_states[-1][:,-1:,:]; seq=[h]
    for _ in range(M-1):
        out=model(inputs_embeds=soft_next(h),past_key_values=past,use_cache=True,output_hidden_states=True)
        past=out.past_key_values; h=out.hidden_states[-1][:,-1:,:]; seq.append(h)
    return torch.cat(seq,1)[0]
def mask_q(q): return re.sub(r"-?\d+","some",q)
class Bridge(nn.Module):
    def __init__(s,d):
        super().__init__(); s.w1=nn.Linear(d,d); s.act=nn.GELU(); s.w2=nn.Linear(d,d)
    def forward(s,x): return x+s.w2(s.act(s.w1(x)))
def first_int(s):
    m=re.search(r'-?\d+', s.replace(',',''))
    return m.group(0) if m else None
tasks=json.load(open(CORPUS))[:LIMIT]
t0=time.perf_counter(); cache=[]
with torch.no_grad():
    for i,t in enumerate(tasks):
        gid=tok(" "+str(t["a"]),return_tensors="pt",add_special_tokens=False).input_ids[0]
        if gid.numel()==0: continue
        H=latents(t["q"]).float()
        mids=build_prefill(tok, mask_q(t["q"]), "cot")
        if mids.dim()==1: mids=mids.unsqueeze(0)
        me=emb(mids)[0].detach()
        cache.append({"H":H.detach(),"me":me,"gid":gid,"gold":str(t["gold"])})
        if (i+1)%20==0 or i+1==len(tasks): print(f"[cache {i+1}/{len(tasks)}] {(time.perf_counter()-t0)/(i+1):.1f}s/row",flush=True)
random.shuffle(cache); nval=max(1,int(len(cache)*VALFRAC)); val=cache[:nval]; train=cache[nval:]
print(f"[split] train={len(train)} val={len(val)} (P+M+a seq CE)",flush=True)
def floor_decode(r):
    with torch.no_grad():
        ids,_=greedy_from_embeds(model,emb,r["me"].unsqueeze(0),MAXANS,eos)
    s=ids[0] if hasattr(ids,'dim') and ids.dim()>1 else ids
    return tok.decode(s, skip_special_tokens=True)
def seq_decode(bridge,r):
    with torch.no_grad():
        prefix=torch.cat([r["me"], bridge(r["H"])],0).unsqueeze(0)
        ids,_=greedy_from_embeds(model,emb,prefix,MAXANS,eos)
    s=ids[0] if hasattr(ids,'dim') and ids.dim()>1 else ids
    return tok.decode(s, skip_special_tokens=True)
def eval_floor():
    h=0
    for r in val:
        fi=first_int(floor_decode(r)); h+=int(fi is not None and fi==str(int(r["gold"])))
    return h/len(val)
def eval_seq(bridge):
    h=0; samp=[]
    for r in val:
        dec=seq_decode(bridge,r); fi=first_int(dec); h+=int(fi is not None and fi==str(int(r["gold"])))
        if len(samp)<8: samp.append((r["gold"],repr(dec[:28])))
    return h/len(val), samp
mfloor=eval_floor(); print(f"[masked_floor] first-num={mfloor:.3f}",flush=True)
bridge=Bridge(Hd); opt=torch.optim.Adam(bridge.parameters(),lr=LR)
a0,_=eval_seq(bridge); print(f"[seq+additive] pre-train first-num={a0:.3f}",flush=True)
for ep in range(EPOCHS):
    random.shuffle(train); tot=0.0
    for r in train:
        P=r["me"].shape[0]; a=r["gid"].shape[0]; L=P+r["H"].shape[0]
        prefix=torch.cat([r["me"], bridge(r["H"])],0)
        inp=torch.cat([prefix, emb(r["gid"])],0).unsqueeze(0)
        logits=model(inputs_embeds=inp,use_cache=False).logits[0]
        loss=F.cross_entropy(logits[L-1:L-1+a], r["gid"])
        opt.zero_grad(); loss.backward(); opt.step(); tot+=float(loss)
    if (ep+1)%4==0 or ep+1==EPOCHS:
        acc,sm=eval_seq(bridge); print(f"[seq+additive ep {ep+1}] CE={tot/len(train):.4f} first-num={acc:.3f}",flush=True)
acc,sm=eval_seq(bridge)
for g,d in sm: print(f"    gold={g:>6} :: {d}",flush=True)
res={"masked_floor":round(mfloor,3),"seq_additive_pre":round(a0,3),"seq_additive_post":round(acc,3),"transmit_gain":round(acc-mfloor,3),"M":M,"EPOCHS":EPOCHS,"n_val":len(val),"n_train":len(train)}
print(json.dumps(res,indent=2),flush=True)
json.dump(res,open(os.path.expanduser("~/clearsynapse-run/seq_additive.json"),"w"),indent=2); print("[done]",flush=True)
