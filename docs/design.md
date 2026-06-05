# ClearSynapse — Design Notes

**Purpose:** R&D sandbox for latent-space inter-agent communication. Goal: a cost-efficient, realistic framework for sovereign *local* AI — keep compute local, offload only when hardware limits or task size truly force it — and replace wasteful natural-language-at-every-hop serialization between agents with latent (hidden-state / vector-to-vector) handoffs.

> Separate from ClearScout-Hermes by design. This is the exploration repo; production patterns graduate elsewhere once proven.

## Naming
- **ClearSynapse** = the system / framework (the junction where agents connect).
- **ClearAxon** = the transport / bridge module within it (the trained connector that carries a latent state from one agent to another — the "RecursiveLink").

## Grounding (verified 2026-06)
- **RecursiveMAS** (arXiv:2604.25917, Apr 2026): casts a multi-agent system as one unified latent-space recursive computation. Agents linked by **RecursiveLink** (a trained 2-layer residual projection), co-optimized via an Inner-Outer Loop; only the final agent emits text. Reported +8.3% accuracy, up to 2.4x speedup, up to 75.6% fewer tokens across 9 benchmarks. Training cost reportedly below LoRA/full SFT.
- **vec2vec** (arXiv:2505.12540, May 2025): *unsupervised, unpaired* translation between embedding spaces (adversarial + cycle-consistency, cosine up to ~0.92). DISTINCT from RecursiveMAS. Published as a **security finding** — a dumped vector DB leaks; embeddings are not opaque. Relevant to our pgvector storage.

## Core mental model (the correction that shapes everything)
Two different models do **not** share a latent space — piping a raw hidden state from model A into model B yields noise. The efficiency win is **train a cheap bridge once, then skip NL on every hop after** — NOT "skip the bridge." A bridge is unnecessary only when both ends are the **same base model** (states already compatible).

RecursiveMAS's *quality* gain bundles recursion + trained links; skipping tokenization buys speed + power, the quality bump is earned through training/looping.

## Hard constraint
Latent handoff needs **white-box hidden-state access + (usually) training**. Fits a LOCAL Granite/Qwen mesh (we own the weights; the A1000 can train the tiny bridges). It is **architecturally impossible** with Claude/Grok over an API (token I/O only). => Latent comms is local-only, which is itself a new pillar under the local-first thesis: sovereignty is what *unlocks* the efficient substrate.

## Open design question (live)
Long-form latent loops drift because NL decoding is also a *re-grounding* step (discretization snaps state back onto the valid-language manifold). Can we re-ground without NL? Candidate mechanisms to test: original-prompt re-injection (goal-anchoring, mostly free via retained-context attention — but does NOT clean working-state drift), soft-token grounding (project through the vocab head, feed back the expected embedding — re-legalizes without emitting text), and trained VQ/denoiser cleanup. Tradeoff: latent grounding keeps drift control but loses the human-readable audit window.

## Test ladder
- **Rung 0** — geometry feasibility: Procrustes/linear map between two local model spaces; does meaning survive? (CPU, gates the cross-model dream.)
- **Rung 1** — same-model latent vs NL handoff, Coconut-style, no bridge. Conditions: (A) decode-to-text-and-back, (B) inject hidden state directly. Metrics: tokens, wall-clock, quality. Isolates the tokenization-skip win with zero translator confound. (CPU-feasible now, small Granite.)
- **Rung 2** — cross-model trained bridge (ClearAxon): tiny RecursiveLink between two different local models. (GPU.)

## Engineering reality
Lives *below* Ollama. White-box hidden-state capture/injection needs raw HF Transformers + PyTorch (`output_hidden_states=True`, manual forward control). Doubles as the PyTorch on-ramp for Ember / Meta-Curator training.

## First candidate model
Granite 3.3 2B — clean pure-transformer (not Mamba hybrid), well-documented residual stream, Apache-2.0, small enough to iterate on CPU. (Small Qwen3 = fallback.) Note: results on a transformer residual will NOT transfer 1:1 to the Granite 4 Mamba-2 state — port deliberately as a second step.

## Caveat held throughout
Latent comms trades the auditable NL seam for a faster black box. Weigh oversight loss explicitly before any production use. Likely sweet spot: rare hard-NL checkpoints (for audit) + soft grounding between (for cheap drift control).
