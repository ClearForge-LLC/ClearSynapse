# ClearSynapse Audit Additions

## Scope

This audit is limited to reading the repository and compiling additions that could
bring ClearSynapse closer to life. It intentionally proposes no code changes.

Primary sources read:
- `README.md`
- `CREDITS.md`
- `docs/thesis.md`
- `docs/design.md`
- `docs/north-star.md`
- `docs/rig-gameplan.md`
- `docs/drift-observer.md`
- `experiments/rung1_nl_vs_latent/README.md`
- repository file/result inventory under `experiments/`

## Executive read

ClearSynapse is not yet a product repo. It is an unusually honest research
instrument around one load-bearing question: can agents communicate useful
state in latent space without repeatedly serializing thought into natural
language?

The strongest part of the work is not that it has a positive result. It mostly
does not. The strongest part is that the negative results are already teaching
the shape of the problem:

1. Raw hidden-state handoff is not a communication channel.
2. Soft-token handoff can preserve competence, but does not reliably transmit
   chain-of-thought reasoning.
3. A trained single-vector bridge collapses where the receiver actually needs
   information.
4. Full-context receiver tests are context-dominated and therefore not enough.
5. The remaining live mechanism is paper-faithful RecursiveLink behavior:
   longer latent sequences, additive conditioning, recursion rounds, and scale.

The project can come to life by becoming two things at once:

- a reproducible evidence machine for latent communication experiments; and
- a small swappable-channel agent rig where `NLChannel` works first, then
  `LatentChannel` is dropped into the same measured loop once ClearAxon earns it.

## What is already strong

### 1. Honest-science discipline

The repo records negative results plainly. This is a real asset. In this domain,
wishful interpretation would be easy: first-token accuracy, teacher-forced loss,
small-n deltas, and context leakage can all create false positives. The repo
already names these traps.

Keep this tone. It is one of the project's biggest differentiators.

### 2. Rung 1 evidence is legible

`experiments/rung1_nl_vs_latent/README.md` tells a coherent v1 to v4 arc:

- token reduction is real;
- raw latent injection fails;
- soft-token handoff preserves easy-task competence;
- fair chat-templated tests show zero-train latent handoff does not recover the
  reasoning gain of natural-language chain-of-thought;
- restoring an answer cue does not rescue the latent readout.

This is a clean empirical case for a trained bridge.

### 3. The thesis is scoped with real constraints

The docs correctly state that:

- latent comms requires white-box model access;
- API-only models cannot participate in this substrate;
- bridges are bespoke to model/version/size;
- cross-model ClearAxon is harder than same-model readout;
- latent stores become more sensitive as decoders improve.

These constraints make the project more credible, not less.

## What is under-built or drifting

### DOC-01: Root README stops before the Rung 1.5 capstone

`README.md` still ends with `seq_additive_pilot.py` as the next running test, while
`CLAUDE.md` records the completed sequence-additive collapse and closes the
single-round CPU arc.

Addition:
- Promote the final Rung 1.5 verdict into the root README.
- Make the current frontier unambiguous: recursion plus longer sequence plus
  scale, or the P0 channel rig.

### DOC-02: Rung definitions need one canonical ladder

Different docs use Rung 2 to mean slightly different things: cross-model trained
bridge, two-agent handoff, or the place where re-encode savings become visible.

Addition:
- Add a single ladder table in the root README:
  - Rung 0: cross-model geometry/procrustes feasibility.
  - Rung 1: same-model NL vs latent, no bridge.
  - Rung 1.5: same-model trained readout/bridge.
  - Rung 2a: same-model multi-agent channel swap.
  - Rung 2b: cross-model ClearAxon bridge.

This would remove ambiguity without erasing the existing intent.

### DOC-03: Rung 1.5 needs its own README

`experiments/rung1_5_trained_bridge/` has many scripts but no local README.

Addition:
- Add a local experiment index explaining:
  - each script;
  - objective tested;
  - expected artifact path;
  - scoring mode;
  - known result;
  - whether it is closed, superseded, or still live.

This is the first documentation addition I would make after this audit.

### EV-01: Rung 1.5 artifacts are thin in git

Rung 1 has many committed JSON result files. Rung 1.5 has the narrative and one
committed `seq_additive.json`, while several decisive runs appear to live outside
the repo in the workstation run directory.

Addition:
- Create `experiments/rung1_5_trained_bridge/results/`.
- Backfill summaries for:
  - context-ful pilot;
  - partial-context masked receiver;
  - warm-start cosine;
  - warm-start to CE;
  - sequence additive.
- Include representative decode traces, not only aggregate scores.

The reason: the repo's conclusions are good, but third-party auditability is
currently stronger for Rung 1 than for Rung 1.5.

### EV-02: Reproducibility is workstation-shaped

Some scripts and docs assume `~/clearsynapse-run/`, local model caches, and
CPU/GPU details. That is fine for the lab machine, but it makes the repo harder
for another operator to reproduce.

Addition:
- Add repo-relative defaults, with environment-variable overrides:
  - `CLEARSYNAPSE_RUN_DIR`
  - `CLEARSYNAPSE_MODEL`
  - `CLEARSYNAPSE_DEVICE`
- Add a root environment file.
- Add one smoke path that runs on a tiny model.
- Keep heavyweight model runs optional.

### EV-03: No minimal test/CI spine

There is no apparent root test command or CI smoke check.

Addition:
- Add a CPU-only smoke test that validates:
  - scoring modes;
  - prompt construction;
  - latent loop shape invariants;
  - output JSON schema;
  - no accidental reliance on `/tmp`.

The purpose is not to prove the thesis. It is to keep the measurement apparatus
from silently changing.

## Claim-evidence matrix

| Claim | Current support | Audit note |
| --- | --- | --- |
| Natural-language handoff has a token tax | Strong | Rung 1 committed results support a decoded-token reduction. |
| Raw hidden-state handoff works zero-train | Refuted | Raw injection reliably fails. |
| Soft-token latent handoff preserves competence | Supported on easy tasks | Useful, but not enough to prove reasoning transfer. |
| Zero-train latent handoff transmits CoT reasoning | Not supported | Rung 1 v4 points away from this. |
| A same-model trained single-vector bridge clears the floor | Not supported at current scale | Rung 1.5 collapse is a real negative. |
| RecursiveLink-style sequence plus recursion may work | Plausible but unproven here | Key remaining mechanism gap. |
| Cross-model ClearAxon is feasible | Unknown | Rung 0 is not started. |
| Long-form latent loops can control drift cheaply | Unknown | Good design notes, no evidence yet. |
| Audit mesh is buildable today | Partially | Capture anchors are plausible before faithful decode exists. |

## Additions that could bring the project to life

### 1. Build the evidence spine

Before adding more theory, make every major claim auditable from the repo.

Additions:
- `experiments/rung1_5_trained_bridge/README.md`
- `experiments/rung1_5_trained_bridge/results/*.json`
- a shared result schema
- per-run metadata:
  - model;
  - dtype;
  - device;
  - corpus;
  - n train/val;
  - scoring mode;
  - objective;
  - free-running decode examples;
  - conclusion guardrails.

What I can bring:
- I can turn the existing scripts and narrative into a clean experiment ledger.
- I can add result-schema validation and smoke tests.
- I can help separate "reported conclusion" from "raw evidence" so the repo stays
  honest under future positive pressure.

### 2. Canonicalize the experimental ladder

The project needs a stable map so every future run knows where it lands.

Additions:
- root ladder table;
- glossary for ClearSynapse, ClearAxon, RecursiveLink, inner link, outer link,
  latent handoff, soft-token grounding, surfacing gate, audit substrate;
- closed/open status for each rung.

What I can bring:
- I can reconcile the docs into one canonical story without diluting the negative
  results.
- I can write this in a way future agents cannot easily misread.

### 3. Make Rung 0 real

The cross-model dream needs a cheap first gate.

Addition:
- Implement a CPU Procrustes/linear-alignment probe between two dense local model
  embedding or hidden-state spaces.
- Score semantic neighborhood preservation, nearest-token behavior, and numeric
  answer transport separately.

Why it matters:
- If Rung 0 fails hard, cross-model ClearAxon needs a more expressive bridge.
- If Rung 0 is promising, it gives a sane initialization and metric suite.

What I can bring:
- I can design the probe so it cannot overclaim.
- I can add visual/evidence summaries that separate geometry alignment from task
  accuracy.

### 4. Build P0: the natural-language channel rig

`docs/rig-gameplan.md` has the right move: build the agent loop before latent
works, with `NLChannel` as the baseline.

Additions:
- `Channel` interface;
- `NLChannel`;
- simple planner/coder/critic or solver/checker loop;
- code-with-tests oracle or constraint oracle;
- cost metrics:
  - generated tokens;
  - prefill tokens;
  - wall-clock;
  - hop count;
  - context growth.

Why it matters:
- The repo needs a working baseline that latent can eventually beat.
- The baseline creates a real target instead of abstract promise.

What I can bring:
- I can implement the rig in small, testable pieces.
- I can make the latent channel a future drop-in instead of a parallel rewrite.

### 5. Run the paper-faithful mechanism test

The single-vector/single-round CPU arc appears exhausted. The remaining live
question is closer to RecursiveLink:

Additions:
- transmit a sequence, not one final vector;
- increase sequence length toward the reported stable regime;
- use additive conditioning instead of replacement;
- add recursion rounds;
- run larger n;
- separate representation alignment, teacher-forced CE, and free-running decode.

Why it matters:
- This is the cleanest way to decide whether current negatives are a fatal
  bottleneck or a consequence of under-building the mechanism.

What I can bring:
- I can design the run matrix and result schema.
- I can write the harness so each axis can be ablated independently.
- I can keep the scoring from collapsing back into first-token or CE-only claims.

### 6. Add the audit substrate before faithful decode exists

The north-star audit mesh does not have to wait for a perfect decoder.

Additions:
- capture record schema:
  - vector hash;
  - model id;
  - layer;
  - token/step index;
  - sender role;
  - receiver role;
  - task id;
  - top-k vocab shadow;
  - optional sender gloss;
  - parent hop id;
  - timestamp;
  - retention class.
- local append-only log;
- tamper-evident hash chain;
- purge policy.

Why it matters:
- It gives the project a concrete "sovereign audit-first" artifact now.
- It decouples capture from interpretation, which matches the repo's own design
  notes.

What I can bring:
- I can implement the capture schema and hash chain.
- I can keep it channel-agnostic so it works for both NL and latent handoffs.

### 7. Make drift observable

Long-form latent work is unproven because drift is unproven.

Additions:
- define induced-drift tasks;
- log intermediate hidden states;
- label eventual degradation;
- train a cheap probe;
- evaluate sampling rate, false negatives, and intervention cost.

What I can bring:
- I can turn `docs/drift-observer.md` into a first measurable MVP.
- I can structure it as control instrumentation, not a second hidden LLM.

### 8. Add a security and retention checklist

The docs correctly say latent stores become crown jewels.

Additions:
- retention defaults;
- encryption-at-rest decision;
- access boundary;
- artifact redaction rules;
- model/checkpoint sensitivity notes;
- "top-k shadow is lossy and potentially sensitive" warning;
- threat model for vector translation.

What I can bring:
- I can write the checklist and wire it into artifact-producing scripts.
- I can help avoid treating latent opacity as security.

## Suggested priority order

1. Documentation sync:
   - root README closure;
   - Rung 1.5 README;
   - canonical rung ladder.
2. Evidence hygiene:
   - backfill Rung 1.5 results;
   - standardize result schema;
   - add decode traces.
3. Reproducibility:
   - environment spec;
   - repo-relative run directory;
   - CPU smoke tests.
4. P0 channel rig:
   - `Channel`;
   - `NLChannel`;
   - oracle;
   - audit capture schema.
5. Mechanism frontier:
   - recursion;
   - longer sequences;
   - additive partial context;
   - larger n/model when hardware allows.
6. Rung 0:
   - cross-model geometry feasibility.
7. Drift observer MVP.

## Open questions worth answering explicitly

1. Should Rung 2 be split into same-model multi-agent and cross-model ClearAxon?
2. Is the immediate product-shaped artifact the P0 channel rig or the next
   paper-faithful recursion experiment?
3. What license should govern the repo?
4. Which Rung 1.5 artifacts exist only on the workstation and should be imported?
5. Should the repo preserve every failed pilot, or collapse superseded pilots into
   one ledger with pointers?
6. What is the minimum public claim the project wants to make today?

## My contribution lane

What I can bring into the build:

- disciplined repo archaeology;
- experiment-led documentation;
- result schemas and guardrails against false positives;
- portable harness design;
- tests that protect scientific invariants;
- clean `Channel` abstractions;
- audit-log and provenance schemas;
- careful separation of theory, evidence, and speculation;
- implementation momentum without overwriting the honest-science voice.

The shortest path to life is not to declare latent communication solved. It is to
make the repo impossible to fool, then give it a working NL baseline rig that
ClearAxon can honestly challenge.
