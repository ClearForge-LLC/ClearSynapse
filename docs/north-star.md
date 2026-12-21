# ClearSynapse — North Star

**Status:** **ratified by Scotty, 2026-12-21** (voice call, 18:00Z). **Author:** Claude (co-architect). **Gate:** Scotty; any change to §4 is re-ratified by him. **Builder:** a Claude Code session on Furnace (`forge`), per the work order. **Supersedes:** the 2026-06-05 "North-Star Topology & Audit Substrate" text, now verbatim in [`history/north-star.md`](history/north-star.md); its design content moved to `architecture.md` §4–§5. **Read next:** `theory-map.md` (why we think this can work, claim by claim), then `architecture.md`, then `roadmap.md`.

> **File-name deviation, kept on purpose:** the house convention is `docs/northstar.md`. This repo already had `docs/north-star.md`, cited from `CLAUDE.md`, the README and past sessions, so it keeps that name. Renaming would break those links.

## 1. The one sentence

**ClearSynapse teaches a small, locally owned model to think in its own hidden states instead of in words, so it reasons with far fewer tokens and far less latency, and it proves every gain against a plain-language baseline on work the improving loop never saw, with every latent step captured for audit.**

## 2. The problem

Small open models are cheap enough to own and run at home, but they reason by writing. Every chain-of-thought step is decoded token by token and then re-read, and in a multi-agent setup every handoff is decoded to English and re-encoded by the next agent. That is a tax in compute, latency and fidelity. On a single consumer GPU it is what makes a light-to-mid model feel weak: the model spends its budget writing, not thinking.

The scar is in this repo. Rung 1 (June 2026) showed that the obvious shortcut does not work: handing a raw or soft-token hidden state to a receiver **with no training** preserves easy-task competence but does not carry reasoning. Rung 1.5 then showed that a **single trained vector, passed once**, collapses every time the receiver actually needs it (every variant scored 0 on the masked-receiver test). What remains untested here is what the published systems that work have in common: a *sequence* of latent thoughts, *added* to the receiver's context rather than replacing it, *iterated* over several rounds. The project now exists to test that, honestly, at a scale one B70 can afford.

### Why existing tooling does not already solve this

Hosted frontier models cannot do it at all: latent reasoning needs white-box access to hidden states and the ability to inject embeddings, which a token API never gives. The published methods (RecursiveMAS, LatentMAS, Coconut, recurrent-depth models) prove pieces of the idea on benchmarks, mostly on hardware and budgets far larger than ours, and none ships an audit trail of the latent steps. The gap is not "can a model think without words" in a lab. It is "can a model *we own* do it, on *our* hardware, measurably better on *our* work, while staying auditable".

## 3. End state

A light-to-mid open-weights model (which one is an open question, `architecture.md` §8), tuned with small trainable adapters and otherwise left intact, runs on Furnace. On a hard task it runs several internal latent passes and emits text only at the end. Behind the Furnace router it answers to a role name, so callers such as Hearth or Sinapi never need to know it reasons differently.

**Walkthrough.** Sinapi's agent asks Furnace's router for a `loop`-role answer on a planning problem. The ClearSynapse model reads the prompt, runs four latent rounds, then writes a short answer. On the sealed benchmark for that task family it matches its own plain chain-of-thought accuracy while generating a fraction of the tokens and answering several times faster. Each of the four rounds left a capture record: the raw hidden state's hash, where it came from, and a cheap top-k vocabulary shadow. Nobody decoded anything while it ran. A week later Scotty asks why it chose plan B. The offline decoder reads the stored vectors and produces an interpretation, labelled as one and checked against the hashes. Meanwhile a tiny drift probe watched the rounds and stayed quiet, because nothing drifted.

## 4. Invariants

Each is falsifiable. Work orders cite these by number and restate only the slice they touch. Nine is one above the usual working range, deliberately: Scotty added reproducibility (9) at ratification because a sealed score that cannot be rerun is indistinguishable from luck.

| # | Invariant | How to falsify |
|---|---|---|
| 1 | **A latent gain counts only as a measured delta against a plain-language baseline**: same base model, same task items, same oracle, scored on free-running output (never teacher-forced loss, never first-token accuracy), with the baseline run under the same harness version as the latent arm. *This invariant is the project.* | Find any claimed gain with no paired NL baseline, or scored on loss or first-token accuracy, or whose baseline came from a different model, item set, oracle or harness version. |
| 2 | **No number from data the improving loop could see is a result.** Every reported gain is scored on a sealed held-out set whose items were not available to the training, tuning or selection steps, scored once per frozen configuration, by a scorer outside that loop. | Find a reported number scored on visible items, a sealed set opened more than once for one configuration, or a configuration chosen by its sealed score. |
| 3 | **Every latent hop is captured, off the hot path.** Each latent hand-off (between recursion rounds, between agents) writes a record with the raw tensor's hash taken at capture, provenance, and cheap anchors. The loop never waits on a decode, and capture never decides what is "worth keeping". The raw vector is ground truth; any decoded text is labelled an interpretation. | Find a latent hop with no record, a record whose hash does not match its stored tensor, a loop step that blocks on decoding, or a decoded transcript presented as a record. |
| 4 | **The capture store is the crown jewels.** It never enters a git tree, it carries a retention class and is purged on schedule, it is readable only by the operator and named agents, and it is encrypted at rest before it ever holds a capture of non-synthetic content. **Purge touches the capture store only: it never deletes or edits a results-ledger entry** (invariant 8), so a purge cannot wipe a run's record. | Find a capture artifact in any git history, a record past its retention, an unnamed reader with access, a non-synthetic capture stored unencrypted, or a purge that removed or changed a ledger entry. |
| 5 | **The observer stays cheap.** The drift and surfacing probe is never a language model; its per-step cost is measured and reported against the worker's. | Find an LLM in the observer path, or an observer whose cost is unmeasured. |
| 6 | **The hot path is sovereign.** The latent loop runs on open weights on hardware Scotty owns. Hosted models may help build and review, never sit inside the loop. | Find a network call to a hosted model inside a latent loop or its capture path. |
| 7 | **Off means unchanged.** With recursion off (one pass, adapters at identity), the tuned model reproduces the base model exactly: **greedy decodes match the base token for token on a fixed set of at least 50 items, on the same device and dtype**, so every adapter is additive and removable. | Run the tuned model with recursion off against the base on the fixed set; any differing token falsifies. |
| 8 | **Negatives are first-class.** Every run, failed or not, lands in the repo's results ledger with its configuration, its numbers and sample free-running decodes. No run is quietly dropped. | Find a run in a run directory, log or capture store with no ledger entry. |
| 9 | **Every result is reproducible.** A result's ledger entry records everything needed to rerun it: git SHA, full configuration, every seed, the base model's revision and the adapter's hash, and the software versions. It also records the run-to-run spread measured for that configuration. A result that cannot be rerun from its entry is not a result, however good it looks. | Take any ledger entry and rerun it from what it records: a missing field, or a rerun whose score falls outside the recorded spread, falsifies. |

## 5. Non-goals

- **A frontier model, or an LLM from scratch.** Recurrent-depth models trained from scratch needed hundreds of billions of tokens; one B70 cannot buy that. Retrofitting recursion into an existing model with small adapters is the path the evidence supports at our budget (`theory-map.md` §3).
- **A live decoder in the loop.** It is the tempting way to make latent reasoning "auditable", and it is wrong: it puts the decode tax back on every pass, which is the tax this project exists to remove. Audit happens off the hot path (invariant 3); real-time intervention belongs to the cheap probe (invariant 5).
- **Treating latent opacity as security.** Hidden states are opaque to a casual reader and transparent to anyone holding the base model and a decoder, and they get more readable as our own bridge improves. Security comes from invariant 4, never from obscurity.
- **Latent work with hosted models.** Architecturally impossible over a token API; not a gap to engineer around.
- **Building Sinapi here.** Sinapi (ClearForge-LLC/sinapi) is the outer loop that improves a harness. ClearSynapse produces a model and its evidence; Sinapi may consume it through Furnace's router like any caller. Mixing the two would let one project's visible feedback leak into the other's held-out set.
- **Cross-model bridges, for now.** A bridge is bespoke to one model, version and size. Same-model latent reasoning must earn its keep first; Rung 0 and the cross-model ClearAxon stay parked until it does (`roadmap.md`).

## 6. What would make this a failure

- It reports gains that exist only on the visible split, because the inner loop learned the visible feedback (the Recurva lesson, `theory-map.md` §6).
- It gets faster and cheaper but quietly worse, because no one held accuracy fixed while measuring tokens.
- Capture and the observer cost more than the decoded tokens they replaced, so the savings go to bookkeeping.
- The capture store leaks, or outlives its purpose, and becomes the most sensitive data on the fleet by accident.
- Every run is a clever new variant and no stopping rule ever closes a branch, so the project keeps finding near-misses instead of answers.

## 7. Amendments

| Date | Change | Reason |
|---|---|---|
| 2026-12-21 | **Ratified by Scotty** (voice call, 18:00Z) with three changes: invariant 4 now keeps the capture purge away from the results ledger; invariant 7 states its tolerance (exact greedy token match on at least 50 fixed items, same device and dtype); invariant 9 (reproducibility) added. | Scotty agreed to the architect's recommendations on the call and said yes to adding the ninth. Without 9 a sealed score cannot be rerun and a good result might be luck; without the 4/8 split a scheduled purge could erase a run's record; without a number, 7 could not be tested. |
| 2026-12-21 | Rewrote the north star around the revived goal (a small local model that reasons in latent passes, proven against an NL baseline on sealed work): one sentence, problem, end state, eight numbered invariants, non-goals, failure modes. Moved the 2026-06-05 text to `history/north-star.md` and its design content to `architecture.md` §4–§5. | Scotty revived ClearSynapse on 2026-12-21 as the home for this work. The old document was a design note: it held no numbered invariants for work orders to cite. Its audit-substrate design and security inversion survive as invariants 3 and 4. |

## 8. Provenance

Written 2026-12-21 by Claude (Opus 5.5, co-architect thread "Revive ClearSynapse as the home for local recursive-latent models") from: Scotty's goal as stated in the main chat on 2026-12-21 (tie ML, workflow, small electronics and custom builds into one path; improve an existing tunable light-to-mid model to think in recursive hidden states for faster, lower-token local inference; Sinapi part of the conversation); his note the same morning that the audit log is encoded separately so internal passes carry no encode/decode latency; the 2026-06-05 north star; `docs/thesis.md`, `docs/design.md`, `docs/drift-observer.md`, `docs/rig-gameplan.md`; the Rung 1 and Rung 1.5 records in `README.md` and `CLAUDE.md`; and `docs/audit-additions.md`. Hardware facts measured the same day are in `architecture.md` §2.
