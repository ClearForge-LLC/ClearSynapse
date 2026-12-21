# History: docs/north-star.md

Superseded text moved here on 2026-12-21 when the north star was refreshed (see the Amendments table in `docs/north-star.md`). Kept verbatim so nothing that was ratified is lost. Its design content (target topology, surfacing gate, audit substrate) now lives in `docs/architecture.md` §4 and §5; its security inversion became north-star invariant 5.

---

## The 2026-06-05 text, verbatim

# North-Star Topology & Audit Substrate

*Folded 2026-06-05 from an external reasoner's multi-agent latent-comms synthesis. Kept the load-bearing structure; dropped the metaphor naming (resonance / echo / continuum) -- partly cosmetic, partly a real namespace clash with Echo State Networks. Our own lexicon (ClearSynapse / ClearAxon) is the more honest neural metaphor and stays.*

## Target topology (north star -- NOT yet buildable)

A shared latent field ("mesh"): agents **deposit** latent states + provenance into a store and **retrieve** by similarity, instead of strict point-to-point handoff. A per-hop **surfacing gate** decides keep-latent vs. decode-to-text. Same-model hops = minimal/identity projection; heterogeneous hops = a trained/aligned bridge.

**HARD GATE.** This entire topology rests on one unsolved primitive: a *faithful latent readout*. Rung-1 in this repo proved there is **no good zero-train readout** -- no-cue decode degrades, and a restored cue collapses the receiver into fresh textual CoT rather than reading the latent out. So the mesh is a **destination**, the rung ladder is the **path**, and nothing here ships before Rung 2's trained bridge exists.

## Surfacing gate (verb worth keeping)

A cheap probe decides, per hop, keep-latent vs. surface-to-text. Identical machinery to `drift-observer.md`: worker = plant, probe = cheap trained observer, "surface" = the control action fired on a threshold. Adopt the verb **surface** for the latent->text decode decision.

## Audit substrate (dual-purpose mesh)

The mesh earns a second job: **deterministically capture every agent-to-agent transfer** to a retained store (time- or space-bounded purge). This **decouples capture from interpretation** -- capture everything losslessly (no live gate deciding what is "worth keeping"), and defer the expensive, lossy NL translation to **on-demand audit**.

This does **not escape the readout crux.** "Decode a stored vector into a faithful transcript" is the same unsolved problem, relocated. But it relocates it to a far more forgiving regime:

- **Audit decode is offline** -> latency-free -> can be heavy, multi-pass, cross-checked, or human-in-the-loop, unlike the hot-path live surface.
- **Graceful degradation, buildable today (pre-bridge):** store cheap faithful *anchors* beside each raw vector -- provenance (which agent / round / timestamp / task), a top-k vocab projection (a lossy "shadow" through the vocab head, the same trick as our soft-token grounding), and an optional one-line sender gloss (a debug annotation, NOT the transfer medium). Even with no trained decoder that is real audit, and it sharpens automatically as the bridge improves.
- **Ground truth vs. interpretation:** the raw vector is ground truth -- **hash it at capture** for a tamper-evident log (same pattern as the assembler's version stamp). The transcript is an *interpretation*, never a deterministic record of "what the agent meant." This matters the moment an audit is adversarial.

**Capture and the surfacing gate are complementary, not competing.** Deferred capture serves *forensics* (complete, after-the-fact, on demand). Live surfacing serves *real-time intervention* (selective, in the moment, can halt a bad handoff before it propagates). The capture substrate correctly removes the *audit* burden from the gate -- freeing the gate to decide only "do I need to intervene now."

## Security inversion (do not skip)

"Latent = opaque = safe" is false. A faithfully-decodable store of all agent cognition is the **crown jewels**, not a safe opaque bus -- opaque to a casual reader, transparent to anyone with the base model + a decoder (cf. vec2vec, unsupervised embedding translation). The store's sensitivity *grows* as the bridge improves. So retention limits, purge, encryption at rest, and access control are **load-bearing security**, not housekeeping -- and the bounded retention above is a security control as much as a storage one.

## Credit & lineage

The shared-field / latent-transfer ideas here build on **RecursiveMAS** (the **RecursiveLink** module, arXiv:2604.25917); **ClearAxon** is our purpose-specific descendant of that mechanism. See `CREDITS.md`. The cross-model case -- a *real* model-to-model ClearAxon -- is the harder problem: a trained bridge is **bespoke to one model / version / parameter size**, so multi-model comms requires either a bridge trained per ordered model-pair or a learned shared interlingua (Rung-0 Procrustes / vec2vec-style alignment is the feasibility probe). The same-model bridge (Rung 1.5) is the cheap first proof; the cross-model bridge is the destination.
