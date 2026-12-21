# ClearSynapse — Roadmap

**Status:** ratification draft, 2026-12-21. **Author:** Claude (co-architect). **Gate:** Scotty. **Rests on:** `north-star.md` (invariants by number), `architecture.md` (shape and rulings), `theory-map.md` (evidence). **Read next:** the earliest work order whose phase has not passed its gate.

## 1. How this document works

Phases are ordered by dependency, not by date. No dates are assigned, because a build done in whatever hours are available should be measured by gate completion, not by a schedule that will be wrong. Each phase has a goal, its hard dependencies, its work orders and an exit gate that someone who was not in the room can check.

**What to build next** is answered from here and nowhere else: the first work order in the earliest phase whose dependencies are met and whose gate has not passed. No separate task list.

Only phases whose shape is known are scoped to work-order level. Later phases are stated as intent, with the spike that will shape them named.

## 2. Work-order numbering

Ids follow `SYN-WO-PSNN[a]` as defined in the repo-genesis skill (§6 there): prefix `SYN`, phase digit, subsection digit, two-digit order, optional letter for an inserted refinement. Work orders live in `docs/work-orders/`.

**Legacy names are kept.** The experiment names Rung 0, 1, 1.5 and 2 predate this scheme and stay as they are in code, results and history; they are experiment names, not work-order ids. Do not rename or renumber them. The new Phase 1 experiment is called **Rung 1.5R** (R for recursion) so it sorts beside the arc it reopens.

## 3. Critical path

```
P0 steering docs ──► P1 B70 rig + Rung 1.5R ──┬─► P2 channel swap on own tasks (only if P1 says go)
     │                    (SYN-WO-1000)        │
     └─ SYN-WO-0100 evidence spine (parallel)  └─► P3 depth-recursion retrofit (needs the target-model ruling)
                                                          │
                                         P2 or P3 working loop ──► P4 drift observer ──► P5 serve behind the Furnace router
```

- **Where the risk concentrates: Phase 1's scoring.** Everything before it fails loudly. Phase 1 is where a bug or a soft rule produces a confident wrong answer, the exact failure this project exists to prevent (north-star invariants 1 and 2). It gets the pre-registered decision rule, the architect-held sealed split and the closest review.
- **What runs in parallel:** SYN-WO-0100 (evidence spine, CPU work) beside SYN-WO-1000. SYN-WO-1100 (own-task baseline) beside SYN-WO-1000 once Scotty defines the tasks. P3 does not wait for P1's verdict, only for its rig and the target-model ruling.
- **Human-track work, most likely to block while everyone watches code:**
  - B70 time: **ruled** (`architecture.md` §6). A run that does not fit beside the resident model still needs Scotty to okay its window before it runs.
  - His own tasks for the baseline: **ruled** (`architecture.md` §6). SYN-WO-1100 can now be written; its frozen task list is his to see before the first run.
  - Scotty's choice of the target light-to-mid model. Blocks P3.
  - Encryption at rest and a dedicated reader for the capture store. Blocks any non-synthetic capture (P2 onward).
  - Licence and publication. Blocks nothing in the build.

## 4. Phases

### P0 — Steering documents and evidence spine

**Goal:** the repo says plainly what ClearSynapse is for, what must stay true, and what it has already proven, auditable from git alone.

**Depends on:** nothing.

**Work orders:**
- **SYN-WO-0000** — this revival: refreshed north star, theory map, architecture, roadmap, first work order. Docs only. (Delivered as one PR; it needs no separate WO file.)
- **SYN-WO-0100** — evidence spine (from `audit-additions.md` DOC-01..03, EV-01..03): import the Rung 1.5 result files from the Precision into `experiments/rung1_5_trained_bridge/results/` in the §5.4 ledger schema, marking the two warm-start runs as "no result file; numbers from the README narrative"; move the Rung 1.5 narrative from the root README into an experiment README with a per-script index (objective, artifact, scoring mode, status); replace hardcoded `~/clearsynapse-run` and `/tmp` paths with `CLEARSYNAPSE_RUN_DIR` / `CLEARSYNAPSE_MODEL` / `CLEARSYNAPSE_DEVICE` defaults; add a CPU smoke test for scoring modes and the ledger schema. Not yet written; CPU-only, can run on either box.

**Exit gate:**
1. Scotty has ratified `north-star.md` (its Amendments table records the date).
2. `python3 <repo-genesis>/scripts/check_docs.py .` reports no findings for the four steering documents.
3. `experiments/rung1_5_trained_bridge/results/` holds one ledger file for each of the six result files listed in `architecture.md` §2, plus two entries marking the missing warm-start files.
4. `grep -rn "clearsynapse-run\|/tmp" experiments data` finds only documented defaults.
5. The smoke test passes on a CPU-only machine with `python -m pytest -q`.
6. The reduction-pass report for P0 is in the repo.

### P1 — The B70 rig and Rung 1.5R (does recursion bring transmission back?)

**Goal:** on the B70, with capture on from the first run, measure whether paper-faithful latent recursion (sequences, additive receiver, rounds) lets a trained Granite 2B bridge carry information a masked receiver lacks, and whether it compounds with rounds, against a plain-language hand-off on the same items, scored on a sealed split.

**Depends on:** P0's SYN-WO-0000 merged. (SYN-WO-0100 is not a hard dependency; 1000 writes the ledger schema it needs.)

**Work orders:**
- **SYN-WO-1000** — B70 rig, NL baseline and the Rung 1.5R matrix, capture built in. Spike first. File: `docs/work-orders/SYN-WO-1000.md`.
- **SYN-WO-1100** — own-task baseline: score one or two tunable candidate models in plain language (tokens, latency, accuracy) on the ruled task set (`architecture.md` §6: a scored slice of Furnace's model test suite plus code-with-tests tasks from his repos, frozen before the first run, with a sealed held-back chunk), so every later latent claim on his work has a number to beat. Not yet written.

**Pre-registered decision rule (fixed now, before any sealed run):**
- **Transmission is shown** if at least one matrix cell's sealed accuracy beats the masked floor by **≥ +0.10 absolute**, with the lower end of its paired-bootstrap 95% interval above zero, on **n ≥ 400** sealed items.
- **Compounding is shown** if, at the best cell's sequence length, accuracy at round 3 minus accuracy at round 1 has a 95% interval whose lower end is above zero.
- **Efficiency is reported, not gated:** each latent arm's decoded tokens and wall-clock against the NL hand-off at the same items. A latent arm that matches NL accuracy with fewer tokens is a result even if it does not beat the floor by 0.10, and is recorded as such.
- **Stopping rule:** only the nine pre-registered cells (sequence length m ∈ {12, 40, 80} × rounds ∈ {1, 2, 3}) go to the sealed scorer, one frozen configuration each, chosen on the dev split. If no cell shows transmission, the same-model RecursiveLink path at 2B is **closed** and recorded as a negative. New variants are new work orders, never additions mid-run.

**Exit gate:**
1. The ledger holds, for the B70 port, a re-run of the June `seq_additive` (M=12) whose result reproduces the CPU collapse or explains the difference.
2. The ledger holds dev-split entries for the masked floor, the full-context ceiling, the NL hand-off and all nine cells, each with tokens, wall-clock and ten sample decodes.
3. The ledger holds one architect-run sealed entry for each frozen cell and each reference arm, on the same sealed items.
4. The decision rule above has been applied and its verdict written into the README's status line and `theory-map.md` §2 (go, no-go, or efficiency-only).
5. `verify` passes on every run's capture chain, and capture overhead is reported per run.
6. With adapters at identity and one round, the rig's greedy outputs match the base model's on 50 fixed items token for token (north-star invariant 7).
7. Furnace's inference service is running, as before the work order.
8. The subsystem reduction-pass report for P1 is in the repo.

### P2 — Rung 2a: same-model channel swap on his own tasks (intent)

**Goal:** the `rig-gameplan.md` experiment: one multi-role loop, one model, NLChannel against LatentChannel, scored by an automatic oracle (code with tests, or a constraint checker) on Scotty's own task set.

**Depends on:** P1's verdict being "go" or "efficiency-only", and SYN-WO-1100.

**Shaped by:** a spike that builds the NL loop and oracle first and measures it, then decides whether the latent channel can drop in behind the same interface. Not scoped to work orders yet.

**Exit gate (provisional; the spike makes it exact):** the ledger holds sealed, architect-run results for NLChannel and LatentChannel on the same own-task items with the same oracle, with success rate, tokens and wall-clock per channel, and a verdict against a decision rule written before the sealed runs.

### P3 — In-model depth recursion on the target model (intent)

**Goal:** retrofit a looped block with identity-gated re-entry and LoRA adapters into the target light-to-mid model, and test the compounding hypothesis (`theory-map.md` §7) on the own-task baseline's sealed split.

**Depends on:** P1's rig and sealed procedure (not its verdict), and Scotty's target-model ruling.

**Shaped by:** a spike that reproduces the published retrofit on a 0.5B model on the B70 before touching the target model, so we know our harness can find a known effect before we trust it to find an unknown one.

**Exit gate (provisional):** the ledger holds the spike's reproduction of the published effect (or a recorded failure to reproduce), and architect-run sealed results for loop counts 1–3 on the target model against its NL baseline, judged by a decision rule written before the sealed runs; north-star invariant 7 shown with loops off.

### P4 — Drift observer and surfacing gate (intent)

**Goal:** the cheap probe from `drift-observer.md`, trained on induced drift, watching a working latent loop, with its cost measured against the worker (north-star invariant 5).

**Depends on:** a working latent loop from P2 or P3.

**Shaped by:** a spike on how to label drift cheaply.

**Exit gate (provisional):** on held-out runs, the probe's early-warning rate and false-alarm rate are in the ledger, and its per-step cost is reported as a fraction of the worker's (north-star invariant 5).

### P5 — Serving and integration (intent)

**Goal:** a ClearSynapse model served behind a role name on Furnace's router, so Hearth, Sinapi and other callers can use it without changing; capture runs in production with encryption at rest.

**Depends on:** P2 or P3 producing a model that beats its NL baseline on his tasks; the encryption ruling; a furnace777 PR for the router side, with that repo's architect.

**Exit gate (provisional):** a caller reaches the model through a router role name with no code change on the caller's side, every latent hop in that path is captured and passes `verify`, and the capture store is encrypted at rest with its reader list recorded.

**Parked, with reasons:** Rung 0 (cross-model Procrustes) and Rung 2b (cross-model ClearAxon) wait until same-model latent reasoning has earned its keep; a bridge is bespoke to one model, so cross-model work before that would build on an unproven base.

## 5. Standing cadence

- **Every work order:** the builder's adversarial pass, then the diff-sized reduction pass, then `FEEDBACK.md`, one PR left unmerged. The architect reviews, re-runs, and merges after review.
- **Every phase gate:** the subsystem-sized reduction pass, the wider audit of what was planned against what merged, and the upward pass into these documents (Amendments, reconciliation, gate check).
- **External red team:** at phase gates only, and only where the gate changes the capture store's security (Scotty's standing rule on red-team cadence).
- **Sealed runs:** only the architect runs them, once per frozen configuration.

## 6. Reconciliation

| Number as built | What it actually was | What the roadmap had planned |
|---|---|---|
| — | (none yet) | — |

## 7. Amendments

| Date | Change | Reason |
|---|---|---|
| 2026-12-21 | Own-task item in §3 and SYN-WO-1100 updated to the ruled task set. | Scotty's voice-call answer, 2026-12-21; ruling in `architecture.md` §6. |
| 2026-12-21 | B70-time item in §3 marked ruled. | Scotty's voice-call answer, 2026-12-21; ruling recorded in `architecture.md` §6. |
| 2026-12-21 | Created. | Revival of ClearSynapse. The repo had a list of next steps in `rig-gameplan.md` but no phases, dependencies or gates. |

## 8. Provenance

Written 2026-12-21 by Claude (Opus 5.5) in the revival thread. The P1 decision rule follows Scotty's 2026-12-20 lesson from the ClearSeal re-tests (set the stopping rule before the first re-test). P0's evidence-spine scope comes from `audit-additions.md`. Phase order follows `theory-map.md` §9.
