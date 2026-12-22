# SYN-WO-1000 — B70 rig, plain-language baseline and the Rung 1.5R recursion test, with capture built in

**Repo:** ClearForge-LLC/ClearSynapse · **Base:** `main` (currently the merge of the revival docs PR; verify live HEAD before branching).
**Branch:** `feat/syn-wo-1000-rung15r`.
**Author:** Claude (co-architect) · **Builder:** a Claude Code session on Furnace as `forge` (Opus 5.5 main builder per Scotty's 2026-11-01 ruling), tmux session `syn`.
**Phase:** P1 · **Phase exit gate:** `docs/roadmap.md` §4 P1, items 1–8.
**Grounds:** north-star invariants 1, 2, 3, 4, 6, 7, 8, 9 (ratified 2026-12-21); `architecture.md` §2 (ground truth), §3 (shape and boundaries), §5 (capture, sealed evaluation, ledger), §6 (rulings), §7 (runtime); `roadmap.md` P1 and its pre-registered decision rule; `theory-map.md` §2 and §7. Code seams: `experiments/rung1_nl_vs_latent/test_a_v4.py` (`build_prefill`, `latent_loop`, `cond_B`, `greedy_from_embeds`: reuse these so positions and RoPE stay correct), `experiments/rung1_5_trained_bridge/seq_additive_pilot.py` (the June masked-receiver rig this extends), `experiments/rung1_5_trained_bridge/gen_synth.py` (task generator), `data/scoring.py` (first/last-number scoring).

> **What this is:** the first real GPU run of ClearSynapse. It moves the masked-receiver rig from the Precision's CPU to Furnace's B70, adds the three things the June pilots never combined (a long latent sequence, recursion rounds, an additive receiver, with the RecursiveLink warm-start-then-CE order), runs the plain-language hand-off on the same items as the baseline, and captures every latent hop from the first run. It is **not** a new model, not the depth-recursion retrofit (that is P3), and not a search for a clever variant that passes: the nine cells and the decision rule are fixed in the roadmap before anything runs. A clean negative is a full success for this work order.

**Cadence:** **spike first, then STOP** for the architect's ratification. The build half (§1) starts only after the ratification is recorded in this file's §9. One PR, left unmerged.

## 0. Spike: the questions the spike must answer, with running proof

1. **Environment.** Create `~/clearsynapse-run/.venv` with uv, pinning the PyTorch XPU build already proven on this B70 (`torch 2.14.1+xpu`, see `architecture.md` §2) and a matching transformers. Load `ibm-granite/granite-3.3-2b-instruct` at a recorded revision in bf16 on `xpu`. On 20 fixed synthetic items, compare greedy outputs and final-layer logits against the same model in fp32 on CPU. Report the token match rate and max absolute logit difference. Record the exact package versions.
2. **Port honesty.** Run the June `seq_additive` configuration (M=12, masked receiver, CE through the frozen base) on the B70 through new code paths (environment-variable run directory, no `/tmp`). It must reproduce the CPU collapse (transmission ≈ 0), or the difference must be explained. A harness that cannot reproduce a known result cannot be trusted with an unknown one.
3. **Memory.** Re-measure free B70 memory at the time of the spike. Measure peak memory for the largest cell (m=80 latent steps, 3 rounds, CE back-propagated through the frozen base into the adapters, batch size 1), with and without gradient checkpointing. Say plainly whether the full matrix fits beside the resident inference service, and whether the Precision's A1000 would hold any cells better. **If it does not fit, report the measured need and the window you would ask for, and stop; the take-down waits for Scotty's okay of that window** (§7, §9).
4. **What a round is.** From RecursiveMAS (arXiv:2604.25917, §3–4) write a one-page spec of a recursion round for our two roles (sender with the full question, receiver with the numbers masked): what each role generates, what the inner link and outer link carry, what the receiver keeps (its own context, with thoughts added, never replaced), how round r+1 starts from round r, and where text is finally emitted. Include the training order: inner-link cosine warm-start, then end-to-end CE. Cite paper sections. Where the paper is ambiguous, state the choice and why. This spec goes in the PR and becomes a ratified decision.
5. **Capture.** Implement the capture tap, background writer and `verify` per `architecture.md` §5.1–5.2. Measure loop wall-clock with capture on and off for the largest cell. Show that numbers produced with capture on equal those with capture off (capture must not perturb the computation).
6. **Plain-language hand-off arm.** Implement the NL baseline: the sender writes its reasoning as text, the masked receiver reads it with its masked question. Report dev-split accuracy, decoded tokens and wall-clock, beside the masked floor and the full-context ceiling.
7. **Reference arm feasibility only.** Say whether a LatentMAS-style training-free shared working memory (arXiv:2511.20639; receiver keeps its context and reads the sender's latent thoughts through a shared KV store) can be added in under a day on this rig. Do not build it in the spike.

**Then STOP.** Park the spike on the branch with its findings in `FEEDBACK.md`, open the PR, notify the architect (phone notification plus a message), and wait for ratification.

## 1. Scope of the build (after ratification only)

1. A small shared package `clearsynapse/` with `paths.py` (reads `CLEARSYNAPSE_RUN_DIR`, `CLEARSYNAPSE_MODEL`, `CLEARSYNAPSE_DEVICE`, with documented defaults), `capture.py` (tap, writer, `verify`, purge), and `ledger.py` (writes and validates the §5.4 ledger schema).
2. `experiments/rung1_5r_recursion/`: the rig, the arms (masked floor, full-context ceiling, NL hand-off, the nine cells), `run_matrix.py`, and `score_sealed.py`.
3. **Splits.** A committed dev split generated by `gen_synth.py` with a seed written in the repo: at least 1,000 training items and 200 dev-validation items. `score_sealed.py` takes a frozen configuration plus an items file and scores it; it also reports how many sealed items collide with dev items (expected 0). **The builder never generates or scores the sealed split.**
4. **The nine cells:** m ∈ {12, 40, 80} × rounds ∈ {1, 2, 3}, additive masked receiver, warm-start then CE as ratified in the spike. For each cell, choose one configuration using the dev split only, freeze it (record the adapter SHA-256), and write it to the ledger.
5. **Ledger entries** (`experiments/rung1_5r_recursion/results/`) for every run, failed or not, per `architecture.md` §5.4, including tokens, wall-clock, capture overhead and ten sample free-running decodes per arm.
6. **"Off means unchanged" test:** with adapters at identity and one round, greedy outputs equal the base model's on 50 fixed items, token for token.
7. **Tests** (`pytest`, CPU-runnable): the capture chain detects a flipped byte in a shard and a deleted record; the writer refuses a target inside a git work tree; the writer refuses `non-synthetic` content; the ledger validator rejects a missing field; scoring modes return the known values on fixtures.

## 2. Invariants (from `north-star.md`, the slice this work order touches)

- **1.** Every accuracy claim is a paired comparison with the NL hand-off and the floor on the same items, same oracle, free-running output. Teacher-forced loss and first-token accuracy are diagnostics, never results.
- **2.** The builder tunes and chooses on the dev split only. Sealed numbers come only from the architect's runs of `score_sealed.py`, once per frozen configuration.
- **3.** Every latent hop (each inner step, each round hand-off) is captured with its hash taken at capture. The loop never waits on a decode; `sender_gloss` stays null.
- **4.** The capture store stays outside every git tree, carries a retention class, and holds synthetic content only. Purge touches the capture store only, never a ledger entry.
- **6.** No hosted model is called inside the loop or the capture path.
- **7.** Adapters start at identity; one round with adapters at identity reproduces the base: greedy decodes match token for token on at least 50 fixed items, same device and dtype.
- **8.** Every run lands in the ledger, including the ones that fail or crash partway (record what happened).
- **9.** Every ledger entry carries what a rerun needs: git SHA, configuration, every seed, model revision, adapter hash, package versions, and the run-to-run spread measured in §5.

## 3. Acceptance — what must be proven, not asserted

- Spike: answers to §0 questions 1–7 with commands, numbers and logs in `FEEDBACK.md`.
- Build: every roadmap P1 exit-gate item that the builder can satisfy from its own branch (items 1, 2, 5, 6, 8, and item 7 for the builder's own runs). Items 3 and 4 (sealed runs and the verdict) are the architect's.
- `pytest -q` green on CPU; `verify` green on every run's capture chain.
- `git ls-files` shows no tensor, checkpoint, capture file or model weight.

## 4. Scope fence — not in this work order

- Taking Furnace's resident model off the B70 outside a window Scotty has okayed for that run (§9). Inside an okayed window: log the take-down and the restore, and put the model back the moment the run ends. Short benchmark checks under his 2026-11-07 ruling are fine, and the service must be running again afterwards.
- Any change to Furnace itself: system packages, drivers, services, firewall, router, tmux wiring. Those go to the furnace777 repo with its architect.
- A different base model, a larger model, or the depth-recursion retrofit (P3).
- Any configuration beyond the nine cells and three reference arms; the LatentMAS reference arm unless ratified after the spike.
- Refactoring the June pilots or the Rung 1 code (that is SYN-WO-0100). New code may import their primitives.
- Generating, holding or scoring the sealed split.
- Non-synthetic capture, encryption at rest, the drift probe.
- Merging.

## 5. Adversarial pass — try to break it before calling it done

Hand the finished branch to a fresh subagent framed as an attacker. At least:
- Flip one byte in a shard, delete one index line, reorder two lines: `verify` must fail each time, loudly.
- Point the run directory inside a git work tree: the writer must refuse.
- Mark a capture `non-synthetic`: the writer must refuse.
- Kill the process mid-append: the chain must stay verifiable up to the last complete record, and the ledger must record the interrupted run.
- Run one cell twice with the same seed: report the run-to-run spread on the B70 (XPU kernels may not be deterministic), and say whether it is small next to the decision rule's +0.10 threshold.
- Look for any path by which dev-split choices could have seen sealed-like items (the generator's seed handling, caching, file names).
- Confirm capture on and off give identical numbers.

Fix what is reversible and strictly better on the spot; record every finding, fixed or not, with severity.

## 5a. Reduction pass — diff-sized

Run the `reduction-pass` skill on the diff after the adversarial pass, with the suite still green. One line of results in FEEDBACK's gates.

## 6. Upward feedback

Write `FEEDBACK.md` on the branch: what you found, questioned, and deliberately did not build; every adversarial finding with severity; what did not work and why; any deviation and its reasoning. Entry schema: `finding · where (file:line) · type (note | risk | scope-question | bug) · recommendation · decision-needed (yes/no)`. Include a gates line: pytest count, `verify` status, VRAM peak, capture overhead, inference-service status at the end.

## 7. Flag-and-stop conditions — park the branch and ask

- The largest cell does not fit in the free B70 memory and no window has been okayed, or any step would need the resident model off the card outside an okayed window.
- Any change to Furnace's system configuration seems necessary.
- The port does not reproduce the June collapse and the cause is not found.
- A capture artifact, tensor or checkpoint is about to land in git.
- Any temptation to generate or look at sealed items, or to choose a configuration by anything but dev numbers.
- A package from anywhere but PyPI, the official PyTorch index or Hugging Face model files.
- Any call to a hosted model from inside the rig.

## 8. Kickoff prompt

**Goal (send `/goal` alone first to see the goal in force, then this as its own message, and confirm the `Goal set:` echo):**

```
/goal SYN-WO-1000 spike answered with measured proof on the B70 (env, port reproduces June collapse, memory, round spec, capture with verify, NL arm) and parked on the branch for the architect's ratification
```

**Kickoff (one message, after the goal echoes):**

```
Fetch and branch feat/syn-wo-1000-rung15r from current main of ClearForge-LLC/ClearSynapse (expect the merge of the revival docs PR at HEAD; check it). Your work order is docs/work-orders/SYN-WO-1000.md; read it, then north-star.md, architecture.md §2-§7 and roadmap.md P1. Cadence: SPIKE FIRST, THEN STOP. Answer §0 questions 1-7 with measured proof and park the branch for ratification; do not start §1.

Ratified context you should not relitigate: Granite 3.3 2B stays the model (continuity with every prior result); the B70 is shared with Furnace's resident inference service: fit in free memory, and if you can't, stop and ask for a window (Scotty okays it; take-down and restore logged, model back the moment the run ends; the Precision's A1000 is also allowed); you never generate or score the sealed split; capture is on from the first run, outside any git tree, synthetic content only.

Invariants in play: 1, 2, 3, 4, 6, 7, 8, 9 (north star ratified 2026-12-21). Flag-and-stop list is §7. Do not change Furnace's system config.

Close with the adversarial pass on what you built, the reduction pass, then FEEDBACK.md, one PR left unmerged. Notify me by phone and message when it is parked.
```

## 9. Ratification record

| Date | Item | Ruling |
|---|---|---|
| 2026-12-21 | B70 room (Scotty, voice call, 17:58Z) | If the largest cell does not fit in the free B70 memory, a run may take the resident model off the card, but only inside a window Scotty has okayed for that run, with the take-down and restore logged, and the model put back the moment the run ends. Nothing leans on the resident model live yet. The Precision's A1000 (8 GiB, lightly used) may be used instead where it fits better. Recorded in `architecture.md` §6. |
| 2026-12-21 | Own-task baseline (Scotty, voice call, 17:58Z) | Agreed: a scored slice of Furnace's model test suite plus code-with-tests tasks from his repos, frozen before the first run, with a held-back chunk that is never tuned against. This governs SYN-WO-1100, not this work order's synthetic matrix; recorded here so the builder does not reuse Furnace suite items as dev data. Recorded in `architecture.md` §6. |
| 2026-12-21 | North star (Scotty, voice call, 18:00Z) | Ratified with invariant 4's purge kept off the ledger, invariant 7's exact-match tolerance, and new invariant 9 (reproducibility). §2 restates all three. |
| 2026-12-22 | Spike review (architect, PR 4 at `f1809f3`) | **Q1, Q2, Q4, Q5, Q6, Q7 pass; Q3 passes on memory and opens two new problems (F-1, F-3).** Checked independently, not from the report: diff vs merge-base is additions only (no existing file touched); no tensor or checkpoint in git; `pytest -q tests` 38 passed on Furnace in a fresh clone; `verify` green on all 13 capture runs in the store; inference service active with 8.72 GiB free at review. The port's positive control (receiver unmasked, same path, 15/16 and 16/16) is the right proof that the masked zero is the bridge and not the rig. |
| 2026-12-22 | ROUND-SPEC §2, C1, C2, C4, C5, C6, C8 | Ratified as written. |
| 2026-12-22 | ROUND-SPEC C3 (fixed RMS match) | Ratified. The measured ~730× norm gap means the paper-literal form would test a known pathology, not the mechanism. Recorded as a Granite-specific departure from the paper, with its measurement. |
| 2026-12-22 | ROUND-SPEC C7 (warm-start target) | Ratified: each thought against the mean of the answer's embeddings. Warm-start length, including zero, is chosen on dev only. |
| 2026-12-22 | ROUND-SPEC §3 / F-12 (readout) | Ratified: every latent cell uses the Q6 readout and oracle (greedy to 160 tokens, `data/scoring.py` both modes), primary mode named per arm before any sealed run. Invariant 1 requires the same oracle as the floor and NL arms. |
| 2026-12-22 | ROUND-SPEC §6 (invariant 7 test) | Ratified as a reading of invariant 7, not a change to it: "recursion off" is m = 0, checked token for token against base on 50 items, **plus** a unit test that every link at initialisation returns its input exactly on random inputs (answers adversarial finding M: the links themselves are proven inert, not only skipped). |
| 2026-12-22 | F-2 (train/eval numerics) | Ratified all three: (a) dev and sealed evaluation of a frozen adapter runs in the same autograd numerics as its training, and the gap to a no-grad evaluation is measured and reported per cell; (b) at least 3 reruns of each frozen cell on dev, spread in its ledger entry (invariant 9); (c) every frozen adapter's weights kept outside git with the hash in the ledger. |
| 2026-12-22 | F-4 (sealed collisions) | Ratified: a new generator in `experiments/rung1_5r_recursion/` (June's `gen_synth.py` stays untouched, it is fenced) widens template 2 (name included, wider number ranges) before the dev split is committed; the architect's sealed generation drops exact dev duplicates; `score_sealed` reports collisions. §1.3's "expected 0" means after de-duplication. |
| 2026-12-22 | F-9 (training hops) | Ruled: training hops are captured too. Invariant 3 says every latent hop and "capture never decides what is worth keeping", and F-2 shows training hops cannot be reproduced on the B70, so reproducing them from inputs is not an option. Cost is disk (order of tens of GB per epoch, synthetic, 90-day retention, 850+ GiB free) and the capture overhead that F-8 addresses. |
| 2026-12-22 | F-8 (capture overhead 10.8%) | Ratified: batch the top-k per shard in the writer; re-measure in spike round 2. |
| 2026-12-22 | Q7 (LatentMAS reference arm) | Added to §1 scope as an optional reference arm, inference only, with C3's RMS match. It tests the theory-map divergence (training-free working memory) for about half a day. |
| 2026-12-22 | F-1 and F-3 (precision, NaN, compute) | **Not ruled yet; spike round 2 first (§10).** The window Scotty okays should be sized from measurements, not from the spike's estimate. |
| — | Spike round 2 findings | (pending) |

## 10. Spike round 2 (ratified 2026-12-22; still spike cadence: measure, then STOP)

Round 1 showed the full matrix fits beside the resident model in bf16, but bf16 gradients are inflated by 10³–10⁶ against fp32, every later backward in a process goes NaN on the B70 at (40, 3), and one epoch would take about 104 hours. Before Scotty is asked for a window, these must be measured:

1. **Isolate the carried-state NaN** on the B70 in bf16, beside the resident model (no window needed). Find the op or state that turns a finite first backward into NaN on the second; try a fresh optimizer state, `torch.xpu.empty_cache()`, and clearing autograd caches between backwards. Report the cause or the narrowest reproduction.
2. **Measure the fp32 backward** for the largest cell (m=80, r=3): peak memory and step time. This needs the resident model off for minutes, which counts as a short benchmark under Scotty's 2026-11-07 ruling. Log the take-down and the restore, and put the model back the moment the measurement ends.
3. **Consolidate the checkpointed K/V** (one tensor per prefix instead of chunk lists) and re-measure step time for the cells in the Q3 table, bf16 and fp32. Exactness check against naive as in round 1.
4. **Batch the capture top-k per shard** (F-8) and re-measure overhead at m=80, r=3.
5. **From 1–4, write the window request:** hours of B70 time with the resident model off for one epoch of the matrix at a stated items-per-cell, and a smaller staged option. Do not train. Park and notify.

Same invariants, scope fence and flag-and-stop as round 1. The `/goal` ends at "round 2 measured and parked for the architect".
