# ClearSynapse
Latent-space inter-agent communication R&amp;D. Local-first sovereign AI mesh; hidden-state/vector handoffs over NL serialization (RecursiveMAS-style). ClearAxon = the bridge/transport module within.

## Credit & lineage

This work builds on **RecursiveMAS** (the **RecursiveLink** module) -- arXiv:2604.25917, https://recursivemas.github.io. Independent implementation, **not a fork**. Full credit, related work, and the term mapping are in `CREDITS.md`.

## Rung 1.5 -- trained readout (the ClearAxon mechanism proof)

Rung-1 proved there is no good *zero-train* readout. Rung 1.5 asks: does a *trained* readout clear that floor? A small residual-MLP bridge maps the sender's latent `h` into a soft embedding so the frozen model emits the answer (`experiments/rung1_5_trained_bridge/`).

Objective ladder, by what must be **resident** -- the unlock that lets a capable/8B model train cheaply (cache once, then the base evaporates):

| objective | what it optimizes | resident |
|---|---|---|
| `regress` | MSE(bridge(h), gold first-token embedding) | base-free (cache only) |
| `head_ce` | CE(LM_head(bridge(h)), gold first token) -- the sweet spot | base-free (cache + cached head) |
| `full_ce` | teacher-forced CE through the frozen base over the whole answer | base resident -> int8 (QLoRA-style), fits <=4B on 8GB |

Eval: `head` (base-free) or `decode` (base resident). Read `val_acc` against the recorded zero-train no-cue B for the same model/corpus.

**Bespoke by construction:** a trained bridge is tied to one model / version / size. Multi-model comms is the *real* ClearAxon (a learned cross-model map) and is a separate problem from this same-model rung -- see `docs/north-star.md`.
