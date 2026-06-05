# ClearSynapse — Problem Statement / Thesis

## What we are solving: the natural-language tax on multi-agent systems
Every mainstream agentic framework makes agents talk to each other in English. That is a triple tax:
1. **Compute** — every handoff decodes (expensive autoregressive generation) then re-encodes (prefill).
2. **Fidelity/quality** — NL is a lossy bottleneck: rich latent state crushed to a thin token stream, receiver rebuilds richness from scratch.
3. **Latency/power** — the decode is the slow, power-hungry step.

**The bet:** make the communication layer *model-native* (latent). Reclaim all three at once — cheaper, faster, and potentially *higher* quality, because less is lost in translation.

## Relationship to RecursiveMAS
- **RecursiveMAS (the paper)** = the *technique* + a *proof* that latent collaboration beats NL orchestration on BOUNDED reasoning benchmarks (9 of them), via trained RecursiveLinks + an Inner-Outer Loop.
- **ClearSynapse (this project)** = the *design philosophy* + *system* that takes that technique and pushes it toward a fully latent-native PRODUCTION pipeline — prompt to finished artifact, including LONG-FORM — with NL pushed to the human boundary only. Model-needs-first comms; NL becomes an explicit, costed *export* operation, not the air the agents breathe.

## What is UNPROVEN (research risk, stated honestly)
- RMAS proved it on *bounded* tasks. Long-form is where drift bites. ClearSynapse bets that latent-native comms holds over long artifacts — NOT yet validated in the literature. Hence the drift observer, and the need to actually test.
- The efficiency claim must net POSITIVE after: amortized bridge-training cost + drift-observer overhead (must be cheap) + any quality-recovery passes. If the loop drifts and needs heavy re-grounding, the savings evaporate. **The thesis is conditional on drift being cheaply controllable.**

## Design principle: bridges earn their keep for SPECIALIST composition
- *Same-model latent handoff* (no bridge): cleanest efficiency win, perfect compatibility. Use when homogeneous.
- *Cross-model ClearAxon* (trained bridge): the translation cost is justified only when the two models bring DIFFERENT strengths (e.g. a coder + a reasoner). If two models are similar, just use one. Bridges are for composing specialists, not for homogeneous scaling.

## Guardrail
Do NOT reclaim efficiency in the comms layer only to spend it on a heavyweight observer. Observer = cheap probe, never an LLM.

## Success metric
How cheap, fast, and high-quality can a prompt->artifact pipeline get when models communicate in their native medium and NL lives only at the human edge?
