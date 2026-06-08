import os, random, json, re
import torch, torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
CACHE=os.path.expanduser("~/clearsynapse-run/synth_g.pt")
BRIDGE=os.path.expanduser("~/clearsynapse-run/pilot_lonevec.pt")
MODEL="ibm-granite/granite-3.3-2b-instruct"; MAXANS=16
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
@torch.no_grad()
def decode(model,emb,soft,maxans,eos):
    ids=[]; cur=soft; past=None
    for _ in range(maxans):
        out=model(inputs_embeds=cur,past_key_values=past,use_cache=True); past=out.past_key_values
        nxt=int(out.logits[:,-1,:].argmax(-1))
        if eos is not None and nxt==eos: break
        ids.append(nxt); cur=emb(torch.tensor([[nxt]],device=cur.device))
    return ids
torch.set_num_threads(8); torch.manual_seed(0); random.seed(0)
blob=torch.load(CACHE); rows=blob["rows"]; H=rows[0]["h"].numel()
random.shuffle(rows); nval=max(1,int(len(rows)*0.2)); val=rows[:nval]
tok=AutoTokenizer.from_pretrained(MODEL); eos=tok.eos_token_id
model=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.float32).eval()
emb=model.get_input_embeddings()
ident=Bridge(H).eval()
trained=Bridge(H); trained.load_state_dict(torch.load(BRIDGE)); trained.eval()
def run(bridge,label):
    f=l=0; samp=[]
    with torch.no_grad():
        for r in val:
            soft=bridge(r["h"].float().view(1,1,H))
            d=tok.decode(decode(model,emb,soft,MAXANS,eos))
            fh=hit(d,r["gold"],"first"); lh=hit(d,r["gold"],"last"); f+=int(fh); l+=int(lh)
            if len(samp)<8: samp.append((str(r["gold"]),int(fh),int(lh),d[:50]))
    n=len(val); print(f"[{label}] first={f}/{n}={f/n:.3f}  last={l}/{n}={l/n:.3f}",flush=True)
    for g,fh,lh,d in samp: print(f"   gold={g:>5} f{fh} l{lh} :: {d!r}",flush=True)
    return f/n,l/n
print(f"val n={len(val)} H={H}",flush=True)
i_f,i_l=run(ident,"IDENTITY")
t_f,t_l=run(trained,"TRAINED ")
res={"identity_first":round(i_f,3),"trained_first":round(t_f,3),"delta_first":round(t_f-i_f,3),
     "identity_last":round(i_l,3),"trained_last":round(t_l,3)}
print(json.dumps(res,indent=2),flush=True)
json.dump(res,open(os.path.expanduser("~/clearsynapse-run/firstnum_reeval.json"),"w"),indent=2)
