# CLAUDE.md — orientation for future instances & explorers

You are likely a future Claude (or a human explorer) picking up ClearSynapse with little context. Read this first, then the root `README.md`, then `experiments/*/README.md`. The repo's voice is **honest-science**: negatives are recorded as carefully as positives. Hold that.

## What ClearSynapse is
R&D into latent-space inter-agent communication — hidden-state / vector handoffs instead of natural-language serialization between agents. **ClearAxon** = the trained bridge/transport module. Built on **RecursiveMAS / RecursiveLink** (see `CREDITS.md`) — independent implementation, **not a fork**. Goal: sovereign, local-first, multi-node, audit-first latent comms.

## The rung ladder (our experimental decomposition)
- **Rung 0** — cross-model Procrustes alignment. Not started.
- **Rung 1** (`experiments/rung1_nl_vs_latent/`) — NL vs latent handoff, same model, NO bridge. **Conclusion:** zero-train has no good readout. Soft-token handoff *preserves competence* but does *not* replicate chain-of-thought reasoning; restoring the answer cue does not rescue it. The empirical case FOR a trained bridge. Documented v1→v4 in that dir's README.
- **Rung 1.5** (`experiments/rung1_5_trained_bridge/`) — does a *trained* readout clear the zero-train floor? Mechanism + objective ladder in root README; results in root README "Rung 1.5 — results so far." **State:** lone-vector lane collapses; context-ful lane is healthy but context-dominated; the discriminating **partial-context** test is the current frontier.
- **Rung 2** — trained ClearAxon, two agents, where the real re-encode saving lives.

## Honest-science discipline (hard-won — do not regress)
1. **Report negatives plainly.** The lone-vector collapse and the GSM8K no-headroom result are first-class findings.
2. **Small-n is noise.** Deltas of ~1 row at n=8–24 are NOT signal. Do not trust a script's auto-interpretation heuristic at small n (the v3 run misfired exactly this way; v4 added an N/floor guard).
3. **First-token head accuracy is trivial** for numeric answers (tiny first-token vocab). Use `decode` / `full_ce`, never head-acc alone, to claim a readout works.
4. **Loss ≠ works.** Teacher-forced loss can fall to ~0 while free-running decode collapses. Always eval the free-running readout.
5. **Scoring:** `data/scoring.py` has `mode="first"` / `mode="last"`. The `cond_B` readout answers-first-then-rambles → last-number UNDER-counts it. Use first-number there.
6. **Match task to model band.** A 2B can't do GSM8K via a lossy latent loop (no headroom). Easy synthetic arithmetic is the 2B headroom regime.

## Revived 2026-12-21 — read the steering docs first
ClearSynapse is now the home for Scotty's goal of a small local model that reasons in recursive hidden states. Steering docs: `docs/north-star.md` (nine numbered invariants, ratified 2026-12-21; cite by number), `docs/theory-map.md`, `docs/architecture.md`, `docs/roadmap.md`. Work orders: `docs/work-orders/SYN-WO-*.md`. **New experiments run on Furnace's B70 (`forge`, PyTorch XPU), not on the Precision** — see `docs/architecture.md` §2 and §6. The "Environment" and "Current frontier" sections below describe the June 2026 CPU era and are kept as history; where they disagree with the steering docs, the steering docs win.

## Environment (June 2026: PRECISION777, the Dell workstation)
- Working clone: `~/clearsynapse-run/repo` (git remote `ClearForge-LLC/ClearSynapse`, branch `main`).
- venv: `~/clearsynapse-run/.venv` (torch CPU, transformers 5.x → use `dtype=`, not `torch_dtype=`).
- Runs / artifacts: `~/clearsynapse-run/` (NOT committed; persistent ext4). **Never use `/tmp`** — Ubuntu wipes it on boot.
- **CPU-only until the GPU (A1000 8 GB + 64 GB RAM) is installed.** Keep everything CPU-runnable; design so the same code scales to GPU.
- Default model: `ibm-granite/granite-3.3-2b-instruct` — clean dense residual stream (see Rung-1 README for why not the Mamba-2 hybrids).

## Key files
- `experiments/rung1_5_trained_bridge/`: `cache_states.py` (cache final `h` + LM head; reads corpus `t["q"]`/`t["a"]`), `train_bridge.py` (lone-vector objectives: regress / head_ce / full_ce), `honest_eval.py`, `gen_synth.py` (easy synthetic arithmetic; emits `gold`), `validate_floor.py` (context-ful `cond_B` zero-train floor), `ctx_pilot.py` (context-ful trained-bridge pilot: caches `(h, past)`, trains, evals identity-vs-trained), `eval_firstnum.py` (first-number lone-vector re-eval).
- `experiments/rung1_nl_vs_latent/test_a_v4.py`: the faithful Rung-1 readout primitives — `build_prefill`, `latent_loop`, `cond_B`, `greedy_from_embeds`. **Reuse these** for any faithful readout so positions/RoPE stay correct.
- `docs/`: `thesis.md`, `design.md`, `north-star.md` (multi-model is the *real* ClearAxon), `rig-gameplan.md`, `drift-observer.md`.

## Current frontier
Design + run the **partial-context (lossy-receiver) variant** — the test that forces the bridge to carry information the receiver lacks (the regime neither the lone-vector nor the full-context lane exercises). CPU dry-run first, then GPU. This decides whether a trained ClearAxon bridge adds real value.

## Update 2026-06-08 -- partial-context negative + RecursiveLink gap
The partial-context (masked-receiver) test returned a decisive negative
(masked+trained 0/16, decode collapse, transmit_gain -0.062). The RecursiveLink
deep-dive (arXiv:2604.25917 sections 3-4) reframes all three negatives: we built
a degenerate strawman -- a single vector (not a ~80-step sequence), no cosine
warm-start, no recursion, receiver context replaced rather than augmented. The
inner-link architecture (h + W2*sigma(W1*h)) and the frozen base match the paper
exactly; the deployment did not.

NEXT FRONTIER: inner-loop cosine warm-start --
  L_in = 1 - cos(R_in(H), Emb(answer)), gradient only through the bridge,
  scored on REPRESENTATION ALIGNMENT (cosine + nearest-token decode), NOT accuracy.
This is the foundation we skipped. Then: sequence transmission -> additive
conditioning -> recursion rounds. Full detail in README:
"Rung 1.5 -- partial-context test + RecursiveLink gap analysis."

## Update 2026-06-08 (b) -- warm-start -> CE = still collapse
Warm-start-initialized outer-loop CE: both arms 0/16 (warm-init CE WORSE, 2.06 vs
control 0.89 -- cosine warm-start is a bad init for CE; different targets). The
single-vector bottleneck is the binding constraint, not init. Every single-vector
variant in the arc (plain CE, cosine warm-start, warm-start->CE) = 0. NEXT (running):
sequence + additive partial-context test -- receiver keeps masked question + full
M-thought sequence, CE vs the 0.062 floor -- the two untested paper axes (sequence,
additive). See README "Warm-start-initialized outer-loop CE" + next section.

## 2026-06-08 — Rung 1.5 arc CLOSED (seq_additive capstone)
seq_additive (M=12 thought SEQUENCE transmitted + ADDITIVE conditioning: receiver KEEPS its masked question, bridged thoughts appended, CE through frozen base):
  masked_floor 0.0 | seq_additive_post 0.0 | transmit_gain 0.0  (decode = digit-soup "2000800"). FULL COLLAPSE.
Result file: experiments/rung1_5_trained_bridge/seq_additive.json (completed 2026-06-08 20:04:10 UTC, ~7min before an accidental power-button shutdown; no data lost).

This closes the single-round trained-bridge arc on the granite-3.3-2B / CPU / synthetic rig. EVERY variant -> 0 transmission:
  - lone-vector CE                -> 0
  - partial-context (masked recv) -> 0   (floor 0.062, tg -0.062)
  - cosine warm-start             -> val_cos 0.760 but decode_hit 0 (saturates in dense number-token cluster)
  - warm-start -> CE              -> 0/16 (warm init HURTS CE; cosine target != CE target; CE 2.06 vs 0.89 cold)
  - sequence(M=12) + additive     -> 0   (this entry)

Only paper axis NOT exercised on CPU = RECURSION (RecursiveMAS arXiv:2604.25917; reported gains GROW with rounds +3.4/+6.0/+7.2). The single-vector/single-round bottleneck is binding here.
VERDICT: this rig has told us what it can. Next real test = recursion rounds + longer sequence (m~80) + scale -> needs the GPU (A1000 8GB / 64GB RAM, purchased not installed). Standing CPU-only constraint until then.
