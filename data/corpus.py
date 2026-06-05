#!/usr/bin/env python3
"""Build the ClearSynapse task corpus (MODEL-INDEPENDENT, reusable runway base).
Merges GSM8K (verifiable numeric answers, external comparability) with our own
synthetic easy/hard tasks, unified + difficulty-tagged. The data runway =
cache_states.py run over this corpus for a chosen model. This file is the
expensive-to-curate, reusable part; hidden-state caching is the cheap model-
specific fill done once the model + GPU are locked."""
import json, os, re, sys, urllib.request

RAW = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/{}.jsonl"
HERE = os.path.dirname(os.path.abspath(__file__))
RUNG1 = os.path.join(HERE, "..", "experiments", "rung1_nl_vs_latent")

def fetch_gsm8k(split):
    try:
        data = urllib.request.urlopen(RAW.format(split), timeout=90).read().decode()
    except Exception as e:
        print(f"[warn] could not fetch gsm8k/{split}: {e}"); return []
    out = []
    for line in data.splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        gold = o["answer"].split("####")[-1].strip().replace(",", "")
        nsteps = len(re.findall(r"<<", o["answer"]))
        diff = "easy" if nsteps <= 2 else ("med" if nsteps <= 4 else "hard")
        out.append({"q": o["question"].strip(), "a": gold, "source": f"gsm8k_{split}",
                    "n_steps": nsteps, "difficulty": diff})
    return out

def load_synthetic():
    out = []
    for fn, tag, diff in [("tasks.json", "synthetic_easy", "easy"), ("tasks_hard.json", "synthetic_hard", "hard")]:
        p = os.path.join(RUNG1, fn)
        if os.path.exists(p):
            for t in json.load(open(p)):
                out.append({"q": t["q"], "a": str(t["a"]), "source": tag, "n_steps": None, "difficulty": diff})
    return out

def main():
    corpus = []
    corpus += fetch_gsm8k("train")
    corpus += fetch_gsm8k("test")
    corpus += load_synthetic()
    for i, t in enumerate(corpus):
        t["id"] = f"{t['source']}_{i:05d}"
    out = os.path.join(HERE, "corpus", "clearsynapse_corpus.json")
    json.dump(corpus, open(out, "w"))
    by_src, by_diff = {}, {}
    for t in corpus:
        by_src[t["source"]] = by_src.get(t["source"], 0) + 1
        by_diff[t["difficulty"]] = by_diff.get(t["difficulty"], 0) + 1
    print(f"[corpus] {len(corpus)} tasks -> {out}")
    print("  by source:", by_src)
    print("  by difficulty:", by_diff)
    if corpus:
        print("  sample:", json.dumps({k: corpus[0][k] for k in ("id", "q", "a", "difficulty")})[:200])

if __name__ == "__main__":
    main()
