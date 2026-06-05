# ClearSynapse Rig -- Game Plan

*The rig is a measurement apparatus, not an app. The agentic loop is the product; the deliverable it makes is just the oracle that scores whether the comms layer preserved quality. Core rule, inherited from Rung-1: no automatic oracle, no experiment.*

## The one idea

Build an agentic loop with a **swappable comms `Channel`**. Same loop, same agents, same oracle -- only the channel changes:
- `NLChannel` (today, no GPU): agents hand off in natural language. This is the honest v0 -- a real, working baseline, because Rung-1 proved latent cannot carry a workload yet.
- `LatentChannel` (after ClearAxon): agents hand off latent state through the trained bridge.

Then the headline experiment is a single clean swap: same task set, NL vs latent, read the delta in success and cost.

## Components

1. **Channel (interface).** `send(state) -> handle`, `recv(handle) -> conditioning`. NL impl serializes/deserializes text; Latent impl deposits/reads a vector through the bridge. Everything else is channel-agnostic.
2. **Agents (same-model, multi-role).** One small white-box model wearing planner / coder / critic hats -- the clean same-model case where the bridge is minimal (RecursiveMAS inner-link target).
3. **Oracle (mandatory).** Primary: code-with-tests (success = unit tests pass; binary, lots of hops, external comparability vs LiveCodeBench-style work). Alternative: constraint-scheduling in a domain we own (oracle = constraint checker + cost function; better for our validation than for a public number).
4. **Capture/audit substrate** (`docs/north-star.md`): every hop logged (raw vector hashed + provenance + top-k shadow + optional sender gloss), time/space-bounded retention. Works for NL and latent loops alike; gives forensics from day one.
5. **Metrics.** Oracle success rate; tokens generated; wall-clock; hop count; KV/context growth. The result is the **delta** between channels at matched success.

## Phases

- **P0 -- NL baseline rig (no GPU).** Build the loop + Channel interface + oracle on the corpus. Establish baseline success/cost. Pure engineering; can start now.
- **P1 -- ClearAxon (Rung 1.5 -> Rung 2).** `rung1_5_trained_bridge/` proves the trained-readout mechanism on a tiny model/CPU; Rung 2 scales it on GPU. Bridge slots behind `LatentChannel`.
- **P2 -- swap + measure.** Drop `LatentChannel` in behind the same interface; read the delta against the P0 baseline that already works.

## Model

White-box (raw hidden states + embedding injection -> PyTorch/transformers, not Ollama). The 8GB A1000 is the binding wall, resolved by splitting *capability* (cache lane) from *trainability* (training lane):

- **Cache lane (capability):** cache from the **largest model we can RUN** -- fp16 Qwen3-4B or 8B with layers split VRAM/RAM via accelerate offload. Caching is **inference-only**, so offload is fine and there is **zero quantization noise**. The model's capability is baked into the cached vectors; bigger here = a richer latent for the bridge to read.
- **Training lane (trainability):** the bridge trains on the cache. With `regress` / `head_ce` the **base is not resident at all** -> an 8B-derived bridge trains on CPU or a sliver of VRAM, and the harness evaporates once the cache exists. `full_ce` (strongest) needs the base resident -> int8 (QLoRA-style: frozen int8 base + fp16 bridge, ~5-7GB) fits **<=4B** on 8GB; **8B cannot be resident**, so 8B uses the base-free lanes.

A trained bridge is **bespoke to one model/version/size**; the cross-model bridge (the real ClearAxon) is a separate problem (`docs/north-star.md`). Credit: this builds on RecursiveMAS / RecursiveLink -- see `CREDITS.md`.


## Built so far (pre-hardware, this session)

- `data/corpus.py` + `data/corpus/clearsynapse_corpus.json` -- 8808 verifiable tasks (GSM8K train+test + synthetic), difficulty-tagged. The reusable runway base.
- `data/scoring.py` -- shared numeric scorer (last/first-number), comparable to Rung-1.
- `experiments/rung1_5_trained_bridge/cache_states.py` -- model-agnostic latent-state cacher (h + top-k shadow anchor + gold). Reuses Rung-1 v4 primitives.
- `experiments/rung1_5_trained_bridge/train_bridge.py` -- Rung 1.5 trained-readout (residual-MLP bridge; objectives: ce teacher-forced through frozen model / regress to gold-token embedding; eval = inject + decode + last-number, read against zero-train B).

## Next, in order

1. Cache the small-model runway (gpt2 / Granite 2B) and run Rung 1.5 for real -> does a trained bridge clear the zero-train no-cue floor? (mechanism go/no-go, CPU).
2. Rung 0 -- Procrustes feasibility (cross-model bridge go/no-go, CPU).
3. P0 NL-baseline rig on the corpus (engineering, no GPU).
4. (GPU) lock model, fill its runway, train ClearAxon (Rung 2), swap LatentChannel, measure the delta.
