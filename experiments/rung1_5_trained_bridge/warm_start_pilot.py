# Rung 1.5 -- inner-loop COSINE WARM-START (RecursiveLink L_in), CPU.
# Faithful-in-spirit: align the last-k latent thoughts to the k gold-answer
# token embeddings via L_in = 1 - cos(R_in(H[-k:]), Emb(y)); gradient ONLY
# through the bridge (base model not in the training loop). Score on
# REPRESENTATION ALIGNMENT (held-out cosine + nearest-token decode), NOT accuracy.
import os, sys, json, random, time
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
R1=os.path.expanduser("~/clearsynapse-run/repo/experiments/rung1_nl_vs_latent"); sys.path.insert(0,R1)
from test_a_v4 import build_prefill
CORPUS=os.path.expanduser("~/clearsynapse-run/synth_corpus.json")
MODEL="ibm-granite/granite-3.3-2b-instruct"
LIMIT=80; EPOCHS=200; LR=1e-3; M=12; TOPK=50; TEMP=1.0; VALFRAC=0.2
torch.set_num_threads(8); torch.manual_seed(0); random.seed(0)
tok=AutoTokenizer.from_pretrained(MODEL)
model=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.float32).eval()
for p in model.parameters(): p.requires_grad_(False)
emb=model.get_input_embeddings(); W=emb.weight; head=model.get_output_embeddings()
Hd=W.shape[1]; Wn=F.normalize(W,dim=1)
print(f"[setup] model loaded Hd={Hd} V={W.shape[0]} M={M}",flush=True)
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
class Id:
    def __call__(s,x): return x
tasks=json.load(open(CORPUS))[:LIMIT]
print(f"[setup] tasks={len(tasks)}",flush=True)
t0=time.perf_counter(); cache=[]
with torch.no_grad():
    for i,t in enumerate(tasks):
        gid=tok(" "+str(t["a"]),return_tensors="pt",add_special_tokens=False).input_ids[0]
        if gid.numel()==0: continue
        H=latents(t["q"]).float(); k=gid.shape[0]; Hk=H[-k:]; ey=emb(gid).float()
        cache.append({"Hk":Hk,"ey":ey,"gold":str(t["gold"])})
        if (i+1)%20==0 or i+1==len(tasks): print(f"[cache {i+1}/{len(tasks)}] {(time.perf_counter()-t0)/(i+1):.1f}s/row",flush=True)
random.shuffle(cache); nval=max(1,int(len(cache)*VALFRAC)); val=cache[:nval]; train=cache[nval:]
print(f"[split] train={len(train)} val={len(val)}",flush=True)
def decode_align(R):
    return tok.decode((F.normalize(R,dim=1)@Wn.T).argmax(1))
@torch.no_grad()
def ev(bridge):
    hit=0; coss=[]; samp=[]
    for r in val:
        R=bridge(r["Hk"]); c=F.cosine_similarity(R,r["ey"],dim=1).mean().item(); coss.append(c)
        dec=decode_align(R); ok=str(r["gold"]) in dec; hit+=int(ok)
        if len(samp)<8: samp.append((r["gold"],round(c,3),dec[:24]))
    return hit/len(val), sum(coss)/len(coss), samp
a0,c0,s0=ev(Id()); print(f"[identity raw-h] decode_hit={a0:.3f} mean_cos={c0:.3f}",flush=True)
for g,c,d in s0: print(f"    gold={g:>6} cos={c} :: {d!r}",flush=True)
bridge=Bridge(Hd); opt=torch.optim.Adam(bridge.parameters(),lr=LR)
for ep in range(EPOCHS):
    random.shuffle(train); tot=0.0
    for r in train:
        R=bridge(r["Hk"]); loss=(1-F.cosine_similarity(R,r["ey"],dim=1)).mean()
        opt.zero_grad(); loss.backward(); opt.step(); tot+=float(loss)
    if (ep+1)%40==0 or ep+1==EPOCHS:
        a,c,sm=ev(bridge); print(f"[ep {ep+1}] L_in={tot/len(train):.4f} val_cos={c:.3f} decode_hit={a:.3f}",flush=True)
        if ep+1==EPOCHS:
            for g,cc,d in sm: print(f"    gold={g:>6} cos={cc} :: {d!r}",flush=True)
a,c,_=ev(bridge)
res={"identity_decode_hit":round(a0,3),"identity_cos":round(c0,3),"trained_decode_hit":round(a,3),"trained_cos":round(c,3),"M":M,"n_val":len(val),"n_train":len(train)}
print(json.dumps(res,indent=2),flush=True)
json.dump(res,open(os.path.expanduser("~/clearsynapse-run/warm_start.json"),"w"),indent=2)
torch.save(bridge.state_dict(),os.path.expanduser("~/clearsynapse-run/warm_start_bridge.pt")); print("[done]",flush=True)
