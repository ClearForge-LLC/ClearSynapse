# Rung 1.5R: where this round stopped and where to pick up

SYN-WO-1000 (PR 6), December 2026. The round is parked: ClearSynapse is not a priority now. The measured lessons are in
[`docs/theory-map.md`](../../docs/theory-map.md) §2 ("Rung 1.5R spike"). The full record, with every ledger id, is
`FEEDBACK.md` (sections F-21, option A, the plain baseline, option B, the gap check). The design is `ROUND-SPEC.md`.

## Where it stopped

- **Option A** (train the links at (12, 1), AdamW 5×10⁻⁴, three jittered replicates): STOP, on rules 1, 2 and 5. The
  replicates disagree; the one good earlier run was luck.
- **Option B** (an attention gate on the receiver's latent positions, g = 0 … 1, identity links, no training): STOP, on
  B1 (harm), B2 (nothing gets through before training) and B3 (total growth about 10⁴ at every g).
- **The position gap.** Today's readout puts the answer 2m positions after the prompt. That alone takes the plain model
  from 24 to 2 of 32 at m = 12, with no latents at all. Checked through the stock `generate` path (`spike/gapcheck.py`).

## The best next experiment

**Read from a real token after the latents, with positions closed up, so that g = 0 is exactly the plain model.**
- The receiver's answer starts from a real token (a fixed answer cue), not from its last thought.
- The latents take no positions after the prompt: the cue and the answer sit where they would in the plain prompt.
- At g = 0 the receiver is then the plain model exactly (24 of 32 with the full question, 0 with the masked one). The
  gate then measures only what the latents add or take away, free of the read point and of the 2m gap that sank B.
- Rerun B's sweep (both receivers, g = 0, 10⁻³, 10⁻², 10⁻¹, 1, the wrong-question control, growth at both cells) with
  B's stop rules, still untrained.

**Cost on the CPU:** a few hours for the code and tests, including the exact-plain test at g = 0 and the
exact-today test at g = 1 for the old read point kept as an option. About an hour of CPU for the sweep: B's decodes
took about 6 s an episode at (12, 1), and its growth runs about 20 minutes. Same guards: `CLEARSYNAPSE_DEVICE=cpu`,
`ZE_AFFINITY_MASK=99`, nice 19, MemoryMax 32G, swap 0.

**Even if it passes, transmission needs training.** With identity links nothing gets through (B2). The chain also
amplifies a small perturbation by about 10⁴ over its length (B3), so training it is the open problem the F-21 study
describes.

## What still needs Scotty's word

- **The card (B70):** every run in this round was CPU only. Any card window needs his go.
- **Any training:** including training the links behind the new readout.
- **The model choice:** everything here is Granite 3.3 2B. Moving to another model or size is his call.
