#!/usr/bin/env python3
"""Easy 1-2 step arithmetic word problems (small ints): the headroom regime where
Rung-1 B scored ~0.375-0.75. Writes {meta,rows:[{q,gold,difficulty}]} for validate_floor.py."""
import random, torch, argparse
NAMES=["Sarah","Tom","Mia","Leo","Ava","Sam","Ben","Zoe","Ed","Lily"]
ITEMS=["marbles","apples","coins","cards","stickers","books","pens","cookies","blocks","shells"]
def one(rng):
    n=rng.choice(NAMES); it=rng.choice(ITEMS); t=rng.randint(0,3)
    if t==0:
        a=rng.randint(2,20); b=rng.randint(2,20); return f"{n} has {a} {it}. {n} gets {b} more {it}. How many {it} does {n} have now?", a+b
    if t==1:
        a=rng.randint(10,40); b=rng.randint(1,9); return f"{n} has {a} {it} and gives away {b} {it}. How many {it} are left?", a-b
    if t==2:
        boxes=rng.randint(2,9); per=rng.randint(2,9); return f"There are {boxes} boxes with {per} {it} in each box. How many {it} in total?", boxes*per
    a=rng.randint(5,25); b=rng.randint(2,12); c=rng.randint(1,9); return f"{n} had {a} {it}, bought {b} more, then used {c}. How many {it} does {n} have now?", a+b-c
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--n",type=int,default=120); ap.add_argument("--out",default="synth_tasks.pt"); ap.add_argument("--max-latent",type=int,default=12); o=ap.parse_args()
    rng=random.Random(0); rows=[]
    for i in range(o.n):
        q,a=one(rng); rows.append({"id":f"synth{i}","q":q,"gold":str(a),"difficulty":"easy"})
    torch.save({"meta":{"model":"ibm-granite/granite-3.3-2b-instruct","handoff":"soft","halt":"fixed","max_latent":o.max_latent,"n":len(rows),"synthetic":True},"rows":rows}, o.out)
    print(f"[gen] {len(rows)} tasks -> {o.out}; sample: {rows[0]['q']} = {rows[0]['gold']}")
if __name__=="__main__": main()
