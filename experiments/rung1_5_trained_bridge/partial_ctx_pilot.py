import os, sys, json, random, copy, re, time
import torch, torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
from types import SimpleNamespace
R1=os.path.expanduser("~/clearsynapse-run/repo/experiments/rung1_nl_vs_latent"); sys.path.insert(0,R1)
from test_a_v4 import build_prefill, latent_loop, get_decoder, greedy_from_embeds
CORPUS=os.path.expanduser("~/clearsynapse-run/synth_corpus.json")
MODEL="ibm-granite/granite-3.3-2b-instruct"
LIMIT=80; EPOCHS=4; LR=1e-3; MAXANS=12; VALFRAC=0.2; CUE="\nFinal answer (just the value): "
def mask_q(q): return re.sub(r"-?\d+","some",q)
def nums(t): return re.findall(r"-?\d[\d,]*\.?\d*", t or "")
def hit(d,gold,mode):
    m=nums(d)
    if not m: return False
    p=(m[0] if mode=="first" else m[-1]).rstrip(".").replace(",","")
    g=str(gold).replace(",","").strip()
    try: return abs(float(p)-float(g))<1e-6
    except: return p==g
class Bridge(nn.Module):
    def __init__(s,d,h=None):
        super().__init__(); h=h or d
        s.w1=nn.Linear(d,h); s.act=nn.GELU(); s.w2=nn.Linear(h,d)
        nn.init.zeros_(s.w2.weight); nn.init.zeros_(s.w2.bias)
    def forward(s,x): return x+s.w2(s.act(s.w1(x)))
torch.set_num_threads(8); torch.manual_seed(0); random.seed(0)
args=SimpleNamespace(handoff="soft",halt="fixed",max_latent=12,soft_topk=50,soft_temp=1.0,cos_thr=0.95,patience=2,skip_lm_head=False)
tasks=json.load(open(CORPUS))
if LIMIT: tasks=tasks[:LIMIT]
tok=AutoTokenizer.from_pretrained(MODEL); eos=tok.eos_token_id
model=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.float32).eval()
for p in model.parameters(): p.requires_grad_(False)
emb=model.get_input_embeddings(); W=emb.weight; dec=get_decoder(model); H=W.shape[1]; V=W.shape[0]
cue_emb=emb(tok(CUE,return_tensors="pt").input_ids); Lc=cue_emb.shape[1]
print(f"[setup] tasks={len(tasks)} H={H} Lc={Lc}  mask-ex: {mask_q(tasks[0]['q'])!r}",flush=True)
t0=time.perf_counter(); cache=[]
with torch.no_grad():
    for i,t in enumerate(tasks):
        past_full,steps,last=latent_loop(model,dec,W,emb(build_prefill(tok,t["q"],"cot")),args,eos)
        h_full=last.hidden_states[-1][:,-1:,:].float()
        past_masked=model(inputs_embeds=emb(build_prefill(tok,mask_q(t["q"]),"cot")),use_cache=True).past_key_values
        gid=tok(" "+str(t["a"]),return_tensors="pt").input_ids
        cache.append({"h":h_full,"past_full":past_full,"past_masked":past_masked,"gold_ids":gid,"gold":str(t["gold"])})
        if (i+1)%20==0 or i+1==len(tasks): print(f"[cache {i+1}/{len(tasks)}] {(time.perf_counter()-t0)/(i+1):.1f}s/row",flush=True)
random.shuffle(cache); nval=max(1,int(len(cache)*VALFRAC)); val=cache[:nval]; train=cache[nval:]
print(f"[split] train={len(train)} val={len(val)}",flush=True)
@torch.no_grad()
def ev(which,bridge=None):
    f=l=0; samp=[]
    for r in val:
        if which=="full": past=copy.deepcopy(r["past_full"]); start=cue_emb
        elif which=="masked": past=copy.deepcopy(r["past_masked"]); start=cue_emb
        else: past=copy.deepcopy(r["past_masked"]); start=torch.cat([bridge(r["h"]),cue_emb],1)
        ids,_=greedy_from_embeds(model,emb,start,MAXANS,eos,past=past)
        d=tok.decode(ids); fh=hit(d,r["gold"],"first"); f+=int(fh); l+=int(hit(d,r["gold"],"last"))
        if len(samp)<6: samp.append((r["gold"],int(fh),d[:42]))
    n=len(val); return f/n,l/n,samp
fc_f,fc_l,_=ev("full"); print(f"[full_ceiling   no-bridge] first={fc_f:.3f} last={fc_l:.3f}",flush=True)
mf_f,mf_l,ms=ev("masked"); print(f"[masked_floor   no-bridge] first={mf_f:.3f} last={mf_l:.3f}  (want LOW)",flush=True)
for g,fh,d in ms: print(f"    gold={g:>5} f{fh} :: {d!r}",flush=True)
mi_f,_,_=ev("inject",Bridge(H).eval()); print(f"[masked+identity raw-h ] first={mi_f:.3f}",flush=True)
bridge=Bridge(H); opt=torch.optim.Adam(bridge.parameters(),lr=LR); tb_f=0.0
for ep in range(EPOCHS):
    bridge.train(); random.shuffle(train); tot=0.0
    for r in train:
        soft=bridge(r["h"]); g=r["gold_ids"]; Lg=g.shape[1]
        inp=torch.cat([soft,cue_emb,emb(g[:,:-1])],1) if Lg>1 else torch.cat([soft,cue_emb],1)
        logits=model(inputs_embeds=inp,past_key_values=copy.deepcopy(r["past_masked"]),use_cache=True).logits
        loss=nn.functional.cross_entropy(logits[:,Lc:Lc+Lg,:].reshape(-1,V),g.view(-1))
        opt.zero_grad(); loss.backward(); opt.step(); tot+=float(loss)
    bridge.eval(); tb_f,tb_l,ts=ev("inject",bridge)
    print(f"[ep {ep+1}/{EPOCHS}] loss={tot/max(1,len(train)):.4f} masked+TRAINED first={tb_f:.3f} last={tb_l:.3f} ({time.perf_counter()-t0:.0f}s)",flush=True)
    if ep+1==EPOCHS:
        for g,fh,d in ts: print(f"    gold={g:>5} f{fh} :: {d!r}",flush=True)
res={"full_ceiling":round(fc_f,3),"masked_floor":round(mf_f,3),"masked_identity":round(mi_f,3),
     "masked_trained":round(tb_f,3),"transmit_gain_vs_floor":round(tb_f-mf_f,3),"n_val":len(val),"n_train":len(train)}
print(json.dumps(res,indent=2),flush=True)
json.dump(res,open(os.path.expanduser("~/clearsynapse-run/partial_ctx.json"),"w"),indent=2)
torch.save(bridge.state_dict(),os.path.expanduser("~/clearsynapse-run/partial_ctx_bridge.pt")); print("[done]",flush=True)
