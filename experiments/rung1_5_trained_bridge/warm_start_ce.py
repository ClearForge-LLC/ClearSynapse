# Rung 1.5 -- warm-start-initialized OUTER-LOOP CE (the discriminating test).
# Two arms, identical harness: random-init bridge (expect cold-start collapse)
# vs warm-init bridge (load warm_start_bridge.pt). CE backprops THROUGH the
# frozen base into the bridge only. Eval = free-running greedy decode, first-num.
import os, sys, json, random, time, re
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
R1=os.path.expanduser("~/clearsynapse-run/repo/experiments/rung1_nl_vs_latent"); sys.path.insert(0,R1)
from test_a_v4 import build_prefill, greedy_from_embeds
CORPUS=os.path.expanduser("~/clearsynapse-run/synth_corpus.json")
WARM=os.path.expanduser("~/clearsynapse-run/warm_start_bridge.pt")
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
        H=latents(t["q"]).float(); k=gid.shape[0]
        cache.append({"Hk":H[-k:].detach(),"gid":gid,"gold":str(t["gold"])})
        if (i+1)%20==0 or i+1==len(tasks): print(f"[cache {i+1}/{len(tasks)}] {(time.perf_counter()-t0)/(i+1):.1f}s/row",flush=True)
random.shuffle(cache); nval=max(1,int(len(cache)*VALFRAC)); val=cache[:nval]; train=cache[nval:]
print(f"[split] train={len(train)} val={len(val)}",flush=True)
def free_decode(bridge,r):
    with torch.no_grad():
        start=bridge(r["Hk"]).unsqueeze(0)
        ids,_=greedy_from_embeds(model,emb,start,MAXANS,eos)
    seq=ids[0] if hasattr(ids,'dim') and ids.dim()>1 else ids
    return tok.decode(seq, skip_special_tokens=True)
def evaluate(bridge):
    hit=0; samp=[]
    for r in val:
        dec=free_decode(bridge,r); fi=first_int(dec)
        ok = fi is not None and fi==str(int(r["gold"])); hit+=int(ok)
        if len(samp)<8: samp.append((r["gold"],repr(dec[:24])))
    return hit/len(val), samp
def train_arm(name, warm):
    bridge=Bridge(Hd)
    if warm: bridge.load_state_dict(torch.load(WARM)); print(f"[{name}] loaded warm_start_bridge.pt",flush=True)
    opt=torch.optim.Adam(bridge.parameters(),lr=LR)
    a0,_=evaluate(bridge); print(f"[{name}] pre-train first-num={a0:.3f}",flush=True)
    for ep in range(EPOCHS):
        random.shuffle(train); tot=0.0
        for r in train:
            k=r["Hk"].shape[0]; a=r["gid"].shape[0]
            thought=bridge(r["Hk"]).unsqueeze(0)
            inp=torch.cat([thought, emb(r["gid"]).unsqueeze(0)],1)
            logits=model(inputs_embeds=inp,use_cache=False).logits[0]
            loss=F.cross_entropy(logits[k-1:k-1+a], r["gid"])
            opt.zero_grad(); loss.backward(); opt.step(); tot+=float(loss)
        if (ep+1)%4==0 or ep+1==EPOCHS:
            acc,sm=evaluate(bridge); print(f"[{name} ep {ep+1}] CE={tot/len(train):.4f} first-num={acc:.3f}",flush=True)
    acc,sm=evaluate(bridge)
    for g,d in sm: print(f"    [{name}] gold={g:>6} :: {d}",flush=True)
    return a0, acc
rp,rq=train_arm("random-init", False)
wp,wq=train_arm("warm-init", True)
res={"random_pre":round(rp,3),"random_post":round(rq,3),"warm_pre":round(wp,3),"warm_post":round(wq,3),"floor":0.0,"M":M,"EPOCHS":EPOCHS,"n_val":len(val),"n_train":len(train)}
print(json.dumps(res,indent=2),flush=True)
json.dump(res,open(os.path.expanduser("~/clearsynapse-run/warm_start_ce.json"),"w"),indent=2); print("[done]",flush=True)
