# ClearSynapse — Drift Observer / Metronome

**Context.** A long-form latent loop drifts: working-state error accumulates with nothing to re-legalize it. We want to stay latent (for the efficiency), ground only when needed, and keep a thin human-readable audit seam — without paying for all three *inside* the worker.

**Move.** Separate the concerns onto two agents. The **worker** runs fully latent (soft-grounding only, never emits text for its own sake). An **observer** sits *outside* the loop, reads the worker's hidden state, and acts as an adaptive metronome. This dissolves the stay-latent-vs-emit-NL tension by splitting it across two roles.

**It is a feedback control loop:**
- Worker = the plant
- Drift = the error signal
- Observer = the controller
- Grounding event = the control action

**Adaptive, not fixed tempo.** The observer calls a grounding event when drift *rises* and relaxes when the worker is stable. Pay the grounding cost only when the state needs it — strictly better than grounding every N steps on a clock.

**CRITICAL efficiency constraint.** The observer must NOT be a second full LLM — that roughly doubles compute and burns the savings the whole project exists to capture. It must be a **cheap drift probe**: a small trained classifier that reads the hidden state and emits a drift score per step, near-free. It escalates (emits an NL verdict / triggers a hard checkpoint) only on threshold crossing. This is the reflex->escalate / Sentinel pattern applied to the latent loop: cheap watcher ticks constantly, expensive grounding fires only when earned.

**Audit seam (preserved, moved up one level).** The human reads the observer's *sparse verdicts* ("drift nominal / rising / intervened at step 4,200"), not the raw latent stream. Low-bandwidth, human-readable, watching the part that matters.

**Control-theory cautions:**
- *Sampling rate vs drift rate*: the probe must sample faster than drift can grow, or it catches the fire after the house is gone. Sets a floor on how infrequent the observer can be.
- *Over-correction oscillates*: too-aggressive grounding chops the worker's reasoning flow and can CAUSE the degradation it is trying to prevent. Tuning the gain is the real work.

**Hard problem (unsolved): ground truth for "drift."** The probe needs labels. Tractable path: *induce* it — run long ungrounded generations until quality degrades, label by final-answer outcome, then train the probe to predict eventual degradation from intermediate hidden states. Temporal sequence-classification, same toolkit as Ember. "Define drift well enough to label it" is the crux. This probe is arguably the single most interesting artifact in ClearSynapse.
