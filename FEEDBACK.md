# SYN-WO-1000 spike — FEEDBACK

**Builder:** Claude Code (Opus 5.5) on Furnace as `forge`, 2026-12-21. **Branch:** `feat/syn-wo-1000-rung15r` off `89a7055`.
**Cadence:** spike only (§0). §1 has not been started; it waits for ratification (§9).
**Round 2 (§10, 2026-12-22):** see the section "Spike round 2" at the end. It supersedes round 1's F-1 cause and its compute estimate. Branch `feat/syn-wo-1000-round2`, on main `492cbeb`.
**Where the evidence is:**
- every run's ledger entry: `experiments/rung1_5r_recursion/results/spike/`;
- code: `experiments/rung1_5r_recursion/spike/`, `clearsynapse/`, `tests/`;
- the round spec for ratification: `experiments/rung1_5r_recursion/ROUND-SPEC.md`;
- logs: `~/clearsynapse-run/logs/`; capture store: `~/clearsynapse-run/capture/` (outside git, mode 0700).

## Gates

- **pytest:** `python -m pytest -q tests` gives 38 passed, CPU only.
- **Mutation pass (diff-sized, the capture guards this WO adds):** 22 mutants, one per guard, against `tests/`. **22 of 22 killed.** The first run left 8 survivors; each now has a test that only it can fail (`aa36be7`, and the content-class test after it). The content-class refusal is the primary guard: the retention check's `startswith` accepts a content_class of `"synth"`, `"s"` or `""`, so it does not back it up.
- **verify:** `python -m clearsynapse.capture verify` is green on all 13 capture runs in the store, every one sealed (rechecked 2026-12-21T19:41Z).
  - Q2 runs (5, including the CPU fp32 port): 1,024 records each.
  - Q5 passes (8): 1,940 records each, except 485 for the two one-item checks.
  - While the CPU run was still being written, verify reported it unsealed, as it should.
  - Seal hashes are anchored in the ledger from `c28ba4d` on.
- **VRAM:**
  - 7.70 GiB free at the spike (30.30 GiB total; the resident llama-server holds the rest).
  - Model resident: 4.72 GiB.
  - Largest cell (m=80, r=3, CE through the frozen base, batch 1, per-step checkpointing): peak **6.19 GiB** allocated, 6.27 GiB reserved.
- **Capture overhead:** 10.8% of loop wall-clock at m=80, r=3 (identity links, 4 items). Off-vs-off spread was 2.8%, and the design target is under 5%.
- **Inference service:** `furnace-inference.service` was active, running and untouched throughout. At the end of the spike, 2026-12-21T19:40:23Z, it was `active`, with 8.72 GiB of the B70's 30.3 GiB free and no spike process on the card.
- **Adversarial pass:** fresh agent on Opus. 5 high, 13 medium and 7 low findings, listed below with status. It predates the diagnostics Q3c–Q3f and the 11 tests added in the mutation pass; those were reviewed only by me and the advisor.
- **Reduction pass (diff):** −21 net · 2 duplicates removed · 6 dead paths removed · 0 protected kept · 7 findings below. It predates Q3c–Q3f. Finding 7: those four diagnostics repeat one setup block (load, item, prefill, calibrate, identity links). Fold it into `common.py` if they survive into §1.

## Answers to §0

### Q1 — Environment

- **Venv:** `~/clearsynapse-run/.venv`, built with uv 0.13.5 on Python 3.14.4, pinning the set proven in the image venv:
  - torch 2.14.1+xpu, transformers 5.20.2;
  - safetensors 0.8.0, tokenizers 0.23.3, huggingface_hub 2.3.0, numpy 2.5.4.
  - The full freeze is `experiments/rung1_5r_recursion/requirements-xpu.txt`.
  - Sources: PyPI and the official PyTorch XPU index only.
- **Model:** `ibm-granite/granite-3.3-2b-instruct` at revision `707f574c62054322f6b5b04b6d075f0a8f05e0f0`, run offline (`HF_HUB_OFFLINE=1`).
- **Device:** Intel Graphics [0xe223], Level Zero driver 1.14.37020.
- **Parity on 20 fixed items** (gen_synth seed 0, CoT chat template, 96 new tokens), against cpu-fp32. The logit difference is teacher-forced on the reference sequence, so post-divergence drift stays out of it.

| Arm | Greedy exact | Positional token match | Max \|Δlogit\| | Mean \|Δlogit\| | Argmax agreement (1,696 positions) |
|---|---|---|---|---|---|
| cpu-bf16 | 16/20 | 0.976 | 0.599 | 0.031 | 0.9971 |
| **xpu-bf16** | **16/20** | **0.944** | **0.629** | **0.031** | **0.9982** |

The B70 adds nothing measurable beyond bf16 itself. Every divergence on both bf16 arms is a near-tie flip, at positions 0, 41, 43 and 65 on the B70. Each falls where the fp32 reference's top-1/top-2 logit margin is at most 0.096: the bottom 1% of all 1,696 positions, whose median margin is 11.0 (measured from `ref.pt`). xpu-bf16 is the rig's dtype; fp32 (about 10 GiB) does not fit beside the resident service.

### Q2 — Port honesty: the June collapse reproduces, and the reproduction discriminates

The June `seq_additive` (M=12 soft-token sender, masked receiver, bridge(H) appended, CE through the frozen base, 8 epochs, first-int scoring at MAXANS=8) runs through new code paths. The run directory comes from the environment, nothing touches /tmp, and capture is on.

| Run | Floor | Post-training | Transmission | Final CE | Decodes |
|---|---|---|---|---|---|
| June CPU fp32 (`rung1_5_trained_bridge/seq_additive.json`) | 0.0 | 0.0 | 0.0 | not recorded | "2000800" (CLAUDE.md) |
| B70 bf16, masked | 0.000 | 0.000 | 0.000 | 0.957 | `' 1666166'`, `' 2000000'`, `' 6666666'` |
| B70 bf16, masked, rerun | 0.000 | 0.000 | 0.000 | 1.009 | same digit soup |
| **B70 bf16, positive control** (identical path, receiver unmasked) | 0.000 | **1.000** | +1.000 | 0.0002 | `' 49 stickers in total.'` |
| positive control, rerun | 0.000 | 0.938 | +0.938 | 0.0003 | 15/16 |
| CPU fp32, masked, new code (same code path, June's dtype and device) | 0.000 | 0.000 | 0.000 | 1.041 | `' 2888888'`, `' 2000000'`, `' 6666666'` |

**Reading:**
- The port reproduces the collapse, down to the digit soup. June's `seq_additive.json` records no CE. The README's 0.89 belongs to the lone-vector warm-start control, so it is not a comparison point.
- The CPU fp32 run on the same new code collapses the same way. The reproduction depends on neither bf16 nor the B70.
- The positive control shows the harness can learn and decode through exactly this path. So the masked 0 is the bridge failing to carry the numbers, not a broken rig.
- n=16, as in June: small-n, a diagnostic, not a result.

**What the port surfaced about June:**
- **June's masked floor of 0.0 is 0 by construction.** First-int at MAXANS=8 after a CoT prefill reads the model's preamble ("To determine the number of…"). Even the *unmasked* floor scores 0.000 here.
- **The appended thoughts were about 700× too large.** Mean ‖H‖ is 700 for the sender's post-norm hidden states, against 0.84 for an embedding row, and Granite multiplies every `inputs_embeds` by 12. June's `bridge(H)` with default (non-identity) init appended vectors roughly 830× the norm of a real token. **Hypothesis:** this is a Granite-specific cause of the single-round collapse, untested on its own. ROUND-SPEC choice C3 addresses it.
- **June's `soft_next` applied `lm_head` without Granite's `logits_scaling` of 8,** so its "temperature 1" soft tokens ran at an effective temperature of 1/8. Kept bug-for-bug in the port and recorded.

### Q3 — Memory, and two things memory does not settle

**Memory (B70, bf16 base, fp32 links + AdamW, 33.6 M link parameters, batch 1, allocator capped at free − 0.75 GiB so an overrun raises inside our process):**

| Cell (m, rounds) | Per-step checkpointed peak | fwd + bwd (s) | Naive (HF cache, full autograd) peak |
|---|---|---|---|
| 12, 1 | 5.16 GiB | 1.4 + 3.5 | 5.30 GiB |
| 40, 1 | 5.38 | 4.4 + 12.3 | 6.47 |
| 80, 1 | 5.59 | 11.7 + 20.8 | **OOM** at the 6.95 GiB cap |
| 40, 2 / 80, 2 | 5.49 / 5.98 | 10.7 + 22.9 / 20.3 + 58.4 | — |
| 40, 3 | 5.74 | 13.4 + 37.3 | — |
| **80, 3** | **6.19 (6.27 reserved)** | **42.9 + 89.3** | about 20–25 GiB (extrapolated, not run) |

- **In bf16, the full matrix fits beside the resident service with per-step checkpointing; no window is needed for that.** But the trainability results below point at an fp32 backward, and that does **not** fit:
  - fp32 weights alone are about 9.4 GiB (2 × 4.72), more than the 7.70 GiB free.
  - Estimated need for the largest cell in fp32: about 12–13 GiB (9.4 GiB weights + about twice the bf16 overhead of 1.47 GiB). This is an estimate, not a measurement; measuring it needs the window.
  - **The window I would ask for:** the resident inference model off the B70 for each fp32 training run, restored the moment the run ends, logged both ways. The A1000 (8 GiB) cannot hold fp32 at all. The CPU can, at about 7 minutes for one (12, 1) plus one (40, 3) backward.
  - Not run, per the kickoff: the need is reported here for the ruling (F-1).
  - Naive autograd keeps every step's full K/V, so its memory grows quadratically, and it fails already at m=80, r=1.
  - Its need at m=80, r=3 is extrapolated, not measured:
    - saved K/V is 2 KB per position per layer × 40 layers, summed over 480 sequential steps whose contexts grow to 573 positions: about 12.8 GB;
    - per-step activations add about 10 MB × 480;
    - so about 20–25 GiB with the model. Naive training of the largest cell would need most of the 30.3 GiB card, i.e. the resident model off it.
  - The checkpointing here is custom, per latent step (`torch.utils.checkpoint` around each one-token forward). It is not HF's `gradient_checkpointing_enable()`, which turns the KV cache off.
  - Checkpointing (`rounds.py`, `Role`) keeps per-step K/V chunks and recomputes one step at a time in backward.
  - It is exact: fp32 on the CPU with the real model gives identical loss (7.934011936) and a relative gradient difference of 0.0 against naive. A tiny Granite gives the same.
- **The A1000 does not hold any cell better.** It has 8 GiB with 0.78 GiB in use (architecture §2), so about 7.2 GiB is free before a CUDA context. The largest cell needs about 6.2 GiB plus the context, so it fits with less margin than the B70. It could run a second cell in parallel. Not measured.
- Step times were measured while the Q1 CPU arms loaded the CPU, so treat them as upper bounds.

**Not settled by memory: B70 determinism.** Measured in Q3b–Q3f (all ledgered):

| Observation | Measurement |
|---|---|
| Within one autograd mode, the base forward is deterministic | identity links: loss 10.033310890 at (12, 1) in every run (Q3, Q3b, Q3d ×3); Q5 four passes bitwise equal over 485 hops |
| The fp32 link GEMMs are not | `links.inner` / `out_sr` on one fixed input, 20 calls on the XPU: not all bitwise equal (Q3c A). At identity (W2 = 0, W3 = I) their output is exact anyway, which is why identity runs reproduce |
| The loop amplifies rounding | perturbed links, two no-grad runs: first difference at hop 12 of 51, of 6×10⁻⁸; final loss 8.94 against 9.08 (Q3c B) |
| **On the XPU, the frozen base computes differently when its input requires grad** | the same prompt as `inputs_embeds`, `no_grad` vs requiring grad: 91% of the last hidden state's elements differ, up to 14 at a magnitude of 192 (Q3f). Deterministic in each mode. In the rig this shows from hop 0 and turns into loss 7.05 (no-grad) against 9.18 (grad) at identity links (Q3c C). **On the CPU, bf16 and fp32 alike, there is no difference** (Q3f, base and rig), so the rig code is not the cause. The op was not isolated; an XPU SDPA or GEMM path chosen for grad-requiring inputs fits |
| The backward is not deterministic | identity links, identical forward: r_in.w2 gradient norm 4.07×10⁷ to 4.66×10⁷ across three repeats (Q3d) |

**Reading:**
- Run-to-run spread comes from the fp32 link GEMMs and the backward, amplified by a loop that is very sensitive to its inputs.
- The bigger fact: **on the B70, training-mode and evaluation-mode forwards of the same links follow different trajectories** (loss about 2 points apart even at identity). Whatever is trained there is evaluated on a numerically different path.
- This resolves H1. The naive/ckpt "mismatch" Q3 recorded is this family of effects, not a rig bug: fp32 on the CPU gives identical loss and gradients.

**Not settled by memory: trainability.**
- Q3's ramp carried one set of links across optimizer steps, and its loss went NaN from the cell after m=80, r=1. Its memory figures stand; its losses after that point mean nothing.
- **bf16 itself inflates the gradient.** r_in.w2 gradient norm at (12, 1), identity links, one item (Q3d):

  | Device, dtype | Norm |
  |---|---|
  | CPU fp32 | 1.09×10⁴ |
  | B70 bf16 | about 4×10⁷ |
  | CPU bf16 | 7.2×10⁹ |

  At (40, 3), CPU fp32 is finite with norm 8.8×10⁴ (about 8× the (12, 1) value: ordinary growth). The bf16 forward losses differ from fp32 as well (5.29 CPU bf16, 10.03 B70 bf16, 11.23 CPU fp32), so bf16 moves the trajectory, not only the gradient.
- **The B70's NaN depends on process history.** At (40, 3), every r_in.w2 gradient element is NaN (not inf) in each of the 7 backwards that followed an earlier backward in the same process: Q3b at (40, 3) and (80, 3), the first Q3d ×3, and repeats 2–3 of the second Q3d. All 3 that were the first backward in their process were finite: Q3c D, Q3e and repeat 1 of the second Q3d. The last of these had norm 1.7×10²⁶. The forward was bitwise identical throughout. So state carried between backwards in one process turns an already enormous bf16 gradient into NaN. `detect_anomaly` (Q3e) could not name the op, because its run was a first backward and stayed finite. **Cause not isolated.** Training is thousands of backwards in one process, so this matters whatever precision is chosen.
- **What it means for the work order:** the ratified training order (warm-start, then end-to-end CE through every round) is not ruled out by this evidence. The fp32 CPU gradients are sane. But on the B70 it needs (a) a backward in fp32, or at least not bf16, which does not fit beside the resident service (above), and (b) the carried-state NaN isolated first. F-1 asks for the ruling.

**Compute:**
- At the measured checkpointed step times, one training pass over 1,000 items through all nine cells is about 375 s per item, **about 104 hours per epoch**, before dev evaluation.
- Checkpointing roughly triples step time against naive where both fit (m=40, r=1: 16.7 s against 6.1 s), because each step re-concatenates up to 40×2×490 K/V chunks.

### Q4 — What a round is

See `experiments/rung1_5r_recursion/ROUND-SPEC.md`. It is quote-checked by the builder against the arXiv HTML (v2) for Eq. 3–6, the ⊕ concatenation, the loop closure, text emission and the frozen base. In one line: the sender rolls out m latent thoughts through R_in; R_out^{SR} appends them to the receiver's masked context (added, never replaced); the receiver rolls out m thoughts; R_out^{RS} closes the loop into the sender's running context; only the receiver emits text, after round n.

**Choices where the paper is silent (C1–C8), three of them flagged decision-needed:**
- **C3:** a fixed RMS match, s = 0.00137, in front of every link.
- **C7:** how m thoughts align with the |y| answer embeddings in the warm-start.
- **§6:** what "off" means for invariant 7 with an additive receiver. The proposal is m = 0.
  - At m=0 with links at identity, the rig equals base greedy on 20/20 items × 32 tokens on the B70.
  - This proves the plumbing, not that the links are inert. The test never calls a link (adversarial finding M).

### Q5 — Capture

- **Implementation:** `clearsynapse/capture.py`.
  - `tap()` only detaches, clones on the device and enqueues.
  - One writer thread moves each tensor to the host, takes its SHA-256 there and computes the top-k shadow from a CPU copy of the LM head.
  - Shards are complete safetensors files, written atomically (tmp, fsync, rename, directory fsync) *before* their index lines are appended.
  - The index is a hash-chained JSONL with every architecture §5.1 field; `sender_gloss` is always null; `close()` appends a chained seal.
  - `verify` re-walks the chain, re-hashes every tensor, checks shape and dtype, refuses shard paths outside the run's pattern and catches tensors no record points at. Any mismatch is a failure (non-zero exit).
- **Refusals:**
  - `non-synthetic` and any unknown content class;
  - a store inside a git work tree (checked against `.git` at every ancestor, after resolving symlinks);
  - a retention class not of the form `<content_class>-<N>d`.
- **Overhead,** largest cell, 485 hops per item, 4 items, B70:

| Links | Off-vs-off spread | Capture on vs off | Writer busy per pass |
|---|---|---|---|
| perturbed | 5.0% | +10.75% | 13.7 s of 36 s |
| identity | 2.8% | **+10.8%** | 17.4 s of 41 s |

- Capture costs about 11% of loop time, **above the 5% target**: a finding, not a reason to skip capture.
  - The likely cost is the per-record top-k matmul (2048 × 49,159 in fp32 on the CPU) holding the GIL against the Python-driven loop.
  - Batching the top-k per shard is the first fix to try. Not measured.
- **Non-perturbation:** with identity links, capture-on outputs (final logits and decoded tokens) are **bitwise equal** to capture-off, and off equals off. This held in both Q5 runs and after the reduction pass.
  - With perturbed links even off-vs-off differs on the B70 (see Q3), so equality can only be shown in a reproducible regime. A CPU-fp32 repeat was not run; the identity regime already gives off equal to off.

### Q6 — Plain-language hand-off arm

n = 200 spike-dev items (gen_synth seed 0, items 0–199), B70 bf16, greedy, 160 new tokens, `data/scoring.py`. Last-number scoring is primary for these CoT outputs; first-number is beside it.

| Arm | Acc (last) | Acc (first) | Decoded tokens / item | Wall-clock / item |
|---|---|---|---|---|
| Masked floor (receiver alone) | **0.010** | 0.005 | 155.5 | 2.61 s |
| Full-context ceiling | **0.995** | 0.020 | 86.3 | 1.46 s |
| **NL hand-off** (sender's text + masked question) | **0.995** | 0.020 | 185.3 (sender + receiver) | 3.13 s |

Paired bootstrap 95%, last-number:
- NL − floor = +0.985 [0.965, 1.000];
- NL − ceiling = −0.000 [−0.015, +0.015].

**The plain-language hand-off fully restores the masked receiver.** That is the bar every latent cell is paired against: accuracy at about 185 decoded tokens and 3.1 s per item. Transmission is still judged against the masked floor (0.010) and compounding against round 1, as the decision rule says. NL at the ceiling means only that no latent cell can beat NL on accuracy; against NL, a latent cell is compared on tokens and time at matched accuracy (the efficiency clause).

### Q7 — LatentMAS reference arm (feasibility only; not built)

**Yes, under a day (about half a day) on this rig.**
- `rounds.Role` already holds per-layer K/V chunk lists. The LatentMAS hand-off is the receiver's chunk lists seeded with the sender's (its prompt plus m latent steps) before the masked prompt is appended, i.e. LatentMAS §3.2's layer-wise KV prepend.
- The latent steps use a closed-form W_a (LatentMAS Eq. 3), computed once.
- It is inference only, so memory is trivial next to Q3.
- **Granite twist:**
  - Granite's embeddings are tied, so W_a = (WᵀW + λI)⁻¹WᵀW ≈ I. That leaves the same ~730× norm gap as ROUND-SPEC C3, so the arm would need the same fixed RMS match.
  - With tied embeddings the paper's alignment does nothing here.
- The arm needs ratification as a scope addition (§4).

## Findings

Schema: finding · where · type · recommendation · decision-needed.

| # | Finding | Where | Type | Recommendation | Decision |
|---|---|---|---|---|---|
| F-1 | Two problems with bf16 end-to-end CE gradients. (1) bf16 itself inflates them by 10³–10⁶ against fp32 at (12, 1) (CPU bf16 7.2×10⁹, B70 bf16 4×10⁷, CPU fp32 1.09×10⁴). (2) On the B70, every backward after the first in a process is NaN at (40, 3) (7 of 7), while first backwards are finite (3 of 3, up to 1.7×10²⁶). fp32 on the CPU is finite at (40, 3). Op not isolated | Q3b, Q3c D, Q3d (xpu, cpu-fp32, cpu-bf16), Q3e | risk | Rule the training precision before §1. An fp32 backward on the B70 needs about 12–13 GiB (estimate), so the resident model must be off for each training run: that is the window asked for. Isolate the carried-state NaN on the B70 before relying on it for training. Truncated BPTT is not indicated by this evidence | **yes** |
| F-2 | The latent loop amplifies small arithmetic differences into O(1) loss differences. Sources on the B70: the non-deterministic fp32 link GEMMs; the backward; and, deterministically, the frozen base computing differently when its input requires grad (loss 9.18 vs 7.05 at identity). The last is absent on the CPU. Same-seed retraining gave 1.000 against 0.938 at n=16 and different adapter hashes | Q3c, Q3d, Q3f, Q2 reruns | risk | (a) Evaluate frozen adapters on the B70 with the same input-requires-grad state as training, or measure the train/eval gap per cell and report it. (b) Invariant 9: measure the spread per cell at the matrix's n (at least 3 reruns of each frozen cell on dev). (c) Store every frozen adapter's weights outside git with the hash in the ledger, because retraining will not reproduce them | **yes** |
| F-3 | Training cost: about 104 h per epoch across nine cells at 1,000 items (batch 1, checkpointed) | Q3 table | scope-question | Cut items per cell, optimise checkpointing (one consolidated K/V tensor per prefix instead of chunk lists), or use both cards. The architect sets the budget | **yes** |
| F-4 | Sealed items will collide with dev: template 2 ignores the name and has only 640 distinct questions (272,540 in total); about 37–40 of 400 sealed items repeat a dev question. Seed 0's own first 1,200 items hold 52 duplicates. The WO's "expected 0" cannot hold | `rung1_5_trained_bridge/gen_synth.py:13-14`; `SYN-WO-1000.md:29` | risk | The architect's sealed generator drops exact dev duplicates, and `score_sealed` reports collisions as designed. Better: widen template 2 (add the name, wider ranges) before the dev split is committed, since even de-duplicated template-2 items reuse number pairs seen in training | **yes** |
| F-5 | NL hand-off is at the ceiling (0.995). Transmission (vs floor) and compounding (vs round 1) are unaffected; against NL a latent cell can only match accuracy and win on tokens and time | Q6 | note | None beyond the decision rule as written | no |
| F-12 | Readout mismatch: ROUND-SPEC §3 originally read out at MAXANS with first-number scoring, while Q6's floor, ceiling and NL decode 160 tokens and score last-number (first-number gives the ceiling 0.02) | ROUND-SPEC §3; `spike/q6_nl_arm.py` | scope-question | ROUND-SPEC §3 now proposes the same readout and oracle as Q6 for every latent cell: free-running greedy up to 160 tokens, `data/scoring.py` both modes, primary named per arm before any sealed run | **yes** |
| F-6 | June's masked floor of 0.0 came from the readout (first-int at MAXANS=8 after a CoT preamble) | Q2 | note | The Rung 1.5R floor uses the free-running CoT readout (Q6: 0.010), not June's | no |
| F-7 | Granite feeds hidden states in at about 700–730× an embedding row's norm (×12 multiplier on top); a likely cause of June's single-round collapse | Q2, Q3; ROUND-SPEC C3 | note | Ratify C3 or the paper-literal alternative | **yes** (ROUND-SPEC) |
| F-8 | Capture overhead 10.8%, above the 5% target | Q5 | risk | Batch the top-k per shard in the writer; measure again in the build | no |
| F-9 | Training-time hops are not captured: Q2 captures the sender's thoughts at cache time and every bridged hand-off at evaluation; Q3 and Q3b ran with capture off | `spike/q2_port.py`, `q3_memory.py` | scope-question | Invariant 3 says every latent hop. Either capture training hops (about 485 records per step at the largest cell, so storage and overhead grow) or rule that training hops are reproducible from captured inputs plus the per-epoch adapter hash | **yes** |
| F-10 | Spike ledger entries before `c28ba4d` record git SHA 89a7055 with the code uncommitted; no code hash. Q6's entry reads its SHA at the end (the old format) but ran `3c01769`'s code | `results/spike/*.json` | note | Fixed from `c28ba4d`: SHA, dirty flag (ignoring results/), code hash, env and driver read at start. Do not rely on the earliest five entries for a rerun beyond their configs | no |
| F-11 | The capture chain is unkeyed SHA-256: anyone who can write the store can re-hash a forged chain end to end | `clearsynapse/capture.py` | risk | Partly fixed: `verify` returns the seal hash, and Q2/Q5 write it into the git ledger, so a re-hashed chain no longer matches its anchor (test added). A key or signature belongs with the encryption-at-rest decision (architecture §8) | no (already §8) |

## Adversarial pass (fresh Opus agent, CPU only)

Severity: H high, M medium, L low. "Fixed" means fixed on this branch with a test or a rerun as proof.

**High**
- **H1 — naive vs ckpt mismatch on the B70.** Explained by measurement (Q3c, Q3f): non-deterministic fp32 link GEMMs and the XPU's requires-grad forward path, amplified by the loop. fp32 on the CPU is bit-identical. F-2.
- **H2 — no ledger entry is rerunnable** (SHA read at the end, uncommitted code, no code hash or env). **Fixed** from `c28ba4d`; the older entries are noted in F-10.
- **H3 — sealed/dev collisions.** Open: F-4, decision needed.
- **H4 — unkeyed chain.** Every attack the WO named fails loudly (flipped byte, deleted line, reordered lines, edited field, truncation, deleted or replaced shard, data after the seal). The full re-hash, smuggled tensor, `../` shard path and malformed line attacks were **fixed** (tests added), and the seal is anchored in the ledger. The key is open: F-11.
- **H6 — SIGTERM, SIGHUP, SIGKILL and OOM-kill wrote no ledger entry.** **Fixed:** a `started` entry is written before any work; SIGTERM becomes `crashed`; SIGKILL leaves `started`, which says so. Proved with a scratch run of each signal.
- *(H5 is not used in the report.)*

**Medium**
- **Runner logged `exit=0` always.** Fixed.
- **Q3b crashed on a None gradient.** Fixed; reran.
- **Capture lost when `close()` was not reached.** Fixed: `finally` blocks in Q2 and Q5.
- **Unbounded capture queue** (+303 MiB with the writer stalled). Open: note. At Q5's write rates the writer keeps up (drain 0.02 s at close).
- **Records could not name changing weights.** Fixed: per-record `adapter_sha256`; Q2's evaluations pass it.
- **Inner-step records hold h, not R_in(h).** Kept by design: the raw hidden state is the ground truth (invariant 3), and R_in(h) follows from h and the adapter hash.
- **Q3 and Q2 training hops not captured.** Open: F-9.
- **Retention not validated.** Fixed.
- **Purge can delete a run still being written** (0-day retention only). Open: low exposure; the build's purge should skip runs with a live writer.
- **Item ids embed the seed** (`s{seed}-{i}`). Open: the build's dev and sealed ids must not carry the seed.
- **June's items cannot be confirmed equal to gen_synth seed 0** (June read `synth_corpus.json` from the Precision, not in git). Open: identity is by generator; recorded in the Q2 docstring.
- **The m=0 "off" test never calls a link.** Open: ROUND-SPEC §6, decision needed.
- **Q3 ledger "completed" with an unexplained mismatch.** Explained here (Q3).

**Low**
- A bare-repo store and `GIT_DIR`/`GIT_WORK_TREE` are not refused.
- A run_id ending in a newline was accepted. Fixed with `\Z`.
- NaN in the Q3 entry. Fixed: strict JSON from `c28ba4d`.
- Same-second ledger file overwrite. Fixed: milliseconds plus pid.
- `ref.pt` could be read half-written. Fixed: atomic replace.
- The top-k shadow covers only a block's last position. Note.
- ROUND-SPEC's prompt estimate (about 70) was low; it is 93 tokens. Fixed in ROUND-SPEC.

## Reduction pass findings (not applied)

1. The seal's `last_record_sha256` always equals its `prev_record_sha256`. Kept: dropping it changes the on-disk format after real runs; decide at the build.
2. Purge filters capture names twice, by glob and by fullmatch. Kept: one line saved in a delete path is not worth the risk.
3. `Links.inner/out_sr/out_rs` repeat one line. Merging adds indirection, not reduction.
4. The gold-ids and prefill-pair idioms repeat in four scripts. Helpers would add abstractions.
5. `calib_scale` lives in `q3_memory.py` but serves Q3b and Q5. Moving it is relocation, not reduction.
6. `common.greedy` is a device-aware twin of `test_a_v4.greedy_from_embeds`, which is fenced (SYN-WO-0100 owns it).
7. Q3c–Q3f (`q3c_determinism.py`, `q3d_grad_repeat.py`, `q3e_nan_source.py`, `q3f_grad_mode.py`) repeat one setup block: load, item, prefill pair, calibrate, identity links. Not folded: they are spike diagnostics; fold into `common.py` if any survives into §1.

## Deviations from the work order

- **New code ahead of §1:**
  - `clearsynapse/paths.py`, `clearsynapse/capture.py` and its tests were built in the spike, because Q5 asks for the capture implementation.
  - The ledger writer lives in `spike/common.py`. `clearsynapse/ledger.py` and the §5.4 validator are still §1 work.
- **Spike items are gen_synth seed 0, not a committed dev split** (§1.3 builds that). Q6's 200 items overlap the June 80 and Q1's 20. All of them are dev-visible, none sealed.
- **I stopped two of my own runs:**
  - Q1's first single-process run was stopped by its pid, to keep the B70 free. Its ledger entry is `interrupted`.
  - The first queue's shell was stopped, so the queued steps ran on the fixed code.
  - One Q5 run crashed on my argument-shadowing bug; its `crashed` entry is kept.
- **No change to Furnace:** no sudo, no service touched, no package outside the venv. No hosted model in any loop.


---

# Spike round 2 (§10) — FEEDBACK

**Builder:** Claude Code (Opus 5.5) on Furnace as `forge`, 2026-12-22. **Branch:** `feat/syn-wo-1000-round2`, rebased onto main `492cbeb` after PR 4 merged (it was built on `f1809f3`); WO text read from main `15e62d1`. No training. Every run named below has its ledger entry in `experiments/rung1_5r_recursion/results/spike/` under the id given.

## Headline

1. **The B70 gradient blow-up (F-1) has a root cause: torch 2.14.1+xpu computes the fp32 softmax backward wrong** for row lengths 257–384 (all of them) and many lengths in 513–896 and 1025, some returning inf (`r2-softmax-sweep-…020635702Z`). The forward is right. Attention computes its softmax in fp32 (SDPA and HF eager alike), and this round's attention rows are 330–573 long, so nearly every latent step's attention backward is wrong: dq and dk come back 4–36× too large (`r2-attn-repro-…020532829Z`, B70; CPU bf16 at the same inputs is within 1–5%: `…020536260Z`). Through 245 latent steps that compounds to inf, and an inf gradient meeting a zero (for example the zero-initialised W2) gives the NaN. Anomaly mode named `AddmmBackward0` (the link's W2) in one run and `MulBackward0` in its re-run on committed code: the backward is not deterministic, so the first op to emit NaN varies (`r2-nan-isolate-…014855047Z`, `…030326277Z`).
2. **A workaround is in hand and validated:** `spike/xpu_attn.py` registers `eager_decomposed`, Granite's eager attention with the fp32 softmax written as exp/sum (its backward never calls the broken kernel). Softmax-level error 1.7×10⁻⁶ over lengths 257–600 (`r2-softmax-fix-…020703015Z`); full-prompt forward within bf16 error of CPU fp32 (`r2-attn-forward-…021929978Z`); the (40, 3) backward is finite twice in one process. Over the first 200 of 245 hops (backward order) its largest hop gradient is 0.39–0.88 across backwards, against 0.32 for CPU fp32 (`r2-nan-isolate-…021947208Z` and its re-run on committed code `…031013787Z`, vs `…015426931Z`). The two runs follow different trajectories, so hop-by-hop ratios vary (median about 5×).
3. **The fp32 backward at (80, 3) on the B70, measured in a card window: peak 11.15 GiB allocated (11.32 reserved), 18.0 s forward + 36.7 s backward, gradients finite** (`r2-fp32-window-20261222T022556603Z-3486609`). It does not fit beside the resident model (7.70 GiB free). The service was down **75 s** and is back (details below).
4. **Consolidated K/V halves the largest cell's step time** (SDPA, bf16: 92.2 s → 44.7 s at (80, 3)). Bitwise exact against naive autograd on CPU fp32; on the B70, `eager_decomposed` gives the identical loss at block 0 and 16 (10.3).
5. **Capture overhead is 2.6%** with the top-k batched per shard (was 10.8%), bitwise-neutral.
6. **One epoch of the matrix at 1,000 items is about 52 hours of B70 time with the resident model off** (fp32, the workaround attention, consolidated K/V, capture on). The window request is below.
7. **New finding F-13: every result in this repo depends on the calendar date.** Granite's chat template writes "Today's Date: …" into the system prompt, so the same item gives a different prompt, and different numbers, each day.

## Answers to §10

### 10.1 — The carried-state NaN

**Round 1's "carried state" was not state.** Today the first backward in a fresh process is NaN as well, in all six plans (`r2-nan-isolate-…014246954Z` to `…014855047Z`). Nothing between backwards changes it:
- an AdamW step and a fresh optimizer;
- `gc` + `torch.xpu.empty_cache()`;
- filling the allocator's free pool with NaN before the first backward, or with zeros before the second.

The first non-finite hop is deterministic for a first backward (hop index 116 in backward order, in all nine first backwards, re-runs on committed code included) and varies for later ones (the backward is not deterministic). The `bwd-anom` steps record `grads_finite: true` with no w2 norm: that is vacuous, because anomaly mode aborts the backward before any gradient lands. Round 1's finite-first pattern (3 of 3) belonged to Dec 21's prompt (F-13): the gradient was on the edge of overflow (1.7×10²⁶ when finite) and run-to-run backward variation decided which side it fell.

**Narrowing, in order** (all ledgered):

| Probe | Result |
|---|---|
| Anomaly mode on the second backward | first NaN in `AddmmBackward0`, output 1 (the link Linear's input gradient, `grad_out @ W2` with W2 = 0, so `grad_out` already held inf); in the re-run on committed code, `MulBackward0`, output 1. Either way an inf gradient was already there |
| Hop gradients in backward order, (40, 3), B70 bf16 | ×4×10¹⁹ in the **first** backward step (0.0058 → 2.2×10¹⁷), plateaus, ×10⁶ at hand-offs, inf around 10³⁵ |
| Same, CPU fp32 / CPU bf16 | largest hop gradient 39.8 / 61 at (12, 1), 53.5 / 724 at (40, 3); no jump (the B70 bf16: 2.3×10³ at (12, 1), 7×10³⁴ at (40, 3)) |
| Eager attention instead of SDPA (B70) | non-finite from the first step: not SDPA-specific |
| One latent step alone, replayed (`r2-one-step`) | sane (0.08 at h38) until the teacher-forced answer forward is included; then ×10 per layer down to 7.8×10²¹ on the B70, 0.002 on CPU fp32 and bf16 |
| Attention alone at those shapes (`r2-attn-repro`) | B70 bf16: dq 5–36×, dk 4–9× too large in SDPA (bool or additive mask), eager, and with or without GQA; dv right. CPU bf16: within 1–5% |
| Each op alone (`r2-attn-ops`) | bmm (3-D, 4-D), bf16 softmax: right. **fp32 softmax (input cast up) backward: 6.4× off** |
| Softmax sweep, sizes 1–1100 (`r2-softmax-sweep`) | fp32 backward wrong at 257–384 and scattered 513–1025 (some inf); bf16 wrong only at 513 |

**Narrowest reproduction** (B70, torch 2.14.1+xpu, driver 1.14.37020):
```python
x = (torch.randn(64, 331) * 3).to("xpu").requires_grad_()
torch.softmax(x, -1).backward(g := torch.randn(64, 331).to("xpu"))
# x.grad's max error is 1.2-2.9x the gradient's own max (CPU fp32 reference); at some lengths (517, 526, 542, ...) it is inf
```
This belongs upstream (intel-extension / PyTorch XPU). It is not reported from here: filing an external issue is outside this WO.

**What remains after the workaround.** With `eager_decomposed`, B70 bf16 hop gradients stay in CPU fp32's range over the first 200 of 245 hops in backward order (largest 0.39–0.88 over five backwards in three processes, against 0.32; hop-by-hop ratios vary, median about 5×, because the bf16 and fp32 trajectories differ). They then grow faster than CPU fp32 over round 1's first ~25 sender steps, where contexts are short (93–133): 4×10⁷ against 54. CPU bf16 shows the same region growing too (6×10² against 54: `r2-nan-isolate-…020926281Z`), so part of it is bf16 itself; the extra ×10⁵ on the B70 is **not isolated**. Hence the recommendation to train in fp32 (below).

**F-2 side result.** With eager or `eager_decomposed` attention, the B70 forward is bitwise the same with and without grad-requiring inputs; SDPA's is not (`r2-attn-forward-…021929978Z`). Round 1's train/eval numerics gap (F-2) comes from SDPA's kernel selection, and the workaround attention removes it.

### 10.2 — fp32 backward at (80, 3), in a card window

**The window** (`r2-fp32-window-20261222T022556603Z-3486609`, events with UTC timestamps in the entry). Okay: Scotty, 2026-12-22 01:38Z, for this measurement only. The mechanism is furnace777's `evalrun.Card` (FUR-WO-1101/1103/1111), used unmodified from a read-only export of furnace777 `c705ab3`. It takes the 1101 GPU lock, refuses a failed unit, spaces windows by the unit's start limit (3 per 10 min: 300 s), stops and starts the unit through polkit, and restarts it on every exit path.

| UTC | Event |
|---|---|
| 02:26:02.230Z | preflight: unit active, `/health` 200 `{"status": "ok"}`, B70 8.72 GiB free |
| 02:26:02.247Z | `furnace-inference-bench.timer` not paused: next firing 7,783 s away, after the window's latest possible end (12 min hard deadline + 10) |
| 02:26:02Z | GPU lock taken, unit stopped (`service_before: active`, `stopped: true`) |
| 02:27:02.909Z | measurement done, model released |
| 02:27:17Z | unit started again: `active`; lock released |
| 02:27:17Z (first probe) | **restore confirmed**: unit `active`, `/health` 200 `{"status": "ok"}`, `/v1/models` answering (401) on the first probe. The ledger stamps the event 02:27:37.292Z, after a 20 s wait the driver of that run did not follow with a second probe (fixed since: see the adversarial pass). My own check after the driver exited, about 02:27:40Z: unit `active`, `/health` 200 |

- **Down about 75 s.**
- "Answering a request" is `/health` 200 plus the authenticated endpoint answering 401. A completion request needs the API key, which forge must not read.
- Free B70 memory: 8.72 GiB at preflight, read inside the driver (which had its own XPU context open); 7.23 GiB inside the driver after the restore; 7.70 GiB from a fresh process after. So the service is back on the card, but the before and after figures are not like for like, and about 1 GiB of the difference is not explained. The driver records free memory; it does not gate on it.
- The driver was rehearsed beforehand beside the resident model in bf16 at (12, 1), with no window (`r2-fp32-window-…022458679Z`, `rehearsal: true`).

**The measurement:**
- fp32, `eager_decomposed`, block 16, identity links, capture on.
- Peak **11.15 GiB** allocated (11.32 reserved).
- Forward 18.0 s, backward 36.7 s. That is 0.98× the bf16 time at the same cell: the loop is bound by per-step dispatch, not FLOPs.
- Gradients finite. r_in.w2 norm 3.3×10⁵, against 9.4×10⁴ for CPU fp32 at (40, 3).
- Capture: 485 records, `verify` ok.

**Not compared element by element:** the CPU fp32 reference at (80, 3) was OOM-killed by its 32 GiB cap after 75 s (`q3d-grad-repeat-20261222T022133572Z`, status `started`; journal `oom-kill`). The fp32 B70 gradients are finite and of the expected order, nothing more.

### 10.3 — Consolidated K/V

- Every B=16 latent steps a role's trailing per-step K/V chunks are merged into one tensor (an autograd `cat`, so gradients reach every step).
- A step then passes about n/16 + 16 tensors per layer instead of n.
- One growing tensor per prefix, read literally, would be quadratic: each checkpointed step keeps its input alive, and each step's input would be a fresh full-length copy (about 20 GB at (80, 3)).
- **Exact:** on CPU fp32 with perturbed links at (12, 2), ckpt at B = 0, 4 and 16 gives loss and every link gradient **bitwise equal** to naive autograd (`r2-kv-exact-…014420560Z`).
- Memory is unchanged within 0.06 GiB.
- **On the B70 (bf16, (80, 3))**, `eager_decomposed` gives the identical loss at block 0 and block 16 (7.948296). SDPA at block 16 repeats exactly (9.561233 twice). SDPA at block 0 gives 10.580244 when it is the first configuration in the process and 10.518813 when it runs third, bit for bit in both processes (`r2-step-time-…025418616Z`, `…031614369Z`); `…020926281Z` also gave 10.5188 after other cells had run. So SDPA's result at block 0 depends reproducibly on what ran earlier in the process (a kernel or allocator state), not on random noise. That is separate from 10.1: the NaN does not depend on prior state, and the first backward in a fresh process is already NaN. Consolidation does not change the values that reach attention: it is bitwise exact on CPU, and on the B70 the eager-family path is identical across blocks. What SDPA does with them is another matter. Its block-0-versus-16 gap (about 1.0 in loss) is much larger than its process-history effect (0.06) and **is not explained**: a kernel choice that depends on how the K/V tensor was built is the obvious suspect, untested. It is one more reason to leave SDPA out of training on the B70. The adversarial pass raised it (M3).

**Step times, B70 bf16 beside the resident model** (fwd + bwd seconds, one item; `r2-step-time-…020926281Z` for SDPA, `…031318512Z` (re-run on committed code, no other load on the machine) and `…023705154Z` for `eager_decomposed`. The first ledger's `eager_decomposed` rows predate the mask fix (F-15). The earlier `…022133650Z` ran while the CPU fp32 reference was loading the CPU: its losses equal the re-run's, but its small cells were up to 57% slower):

| Cell | SDPA, chunk lists (round 1) | SDPA, B=16 | eager_decomposed, B=16 |
|---|---|---|---|
| 12, 1 | 2.65 | 2.48 | 3.10 |
| 12, 2 | 4.72 | 4.42 | 6.05 |
| 12, 3 | 7.53 | 6.69 | 8.31 |
| 40, 1 | 9.35 | 7.98 | 8.91 |
| 40, 2 | 18.50 | 14.12 | 17.65 |
| 40, 3 | 32.53 | 21.66 | 27.05 |
| 80, 1 | 23.31 | 17.57 | 17.75 |
| 80, 2 | 48.86 | 28.62 | 36.48 |
| **80, 3** | **92.16** | **44.66** | **55.84** |
| nine cells, per item | 239.6 | 148.2 | 181.1 |

- fp32 on the B70 was measured only at (80, 3) (54.7 s, the window). The other cells' fp32 times are taken as equal to their `eager_decomposed` bf16 times, using that cell's measured ratio of 0.98. **That is an assumption.**
- Peak memory in bf16 is 4.99–5.87 GiB for every cell. In fp32 it is 11.15 GiB at (80, 3); the smaller cells were not measured in fp32, because the okay covered step 2 only.
- Round 1's step times were inflated by concurrent CPU load: its (80, 3) was 132 s, against 92 s now for the same chunk-list code.

### 10.4 — Capture top-k batched per shard (F-8)

- `topk_fn` now takes a shard's list of tensors and returns one shadow per tensor. It is called once per shard in `_flush`, before the index lines are hashed. A wrong count fails the writer.
- The batched shadows equal round 1's per-tensor shadows exactly on the real LM head (tokens equal, probability difference 0.0).
- **Overhead at m=80, r=3, identity links:** 2.56% and 2.60% in two runs (`q5-capture-…023238744Z`, `…023451864Z`). The off-versus-off spread was 1.2–1.9%. Round 1 measured 10.77% (`q5-capture-20261221T190604720Z`).
- Capture-on outputs are bitwise equal to capture-off; `verify` ok.

## 10.5 — The window request

**What I would ask Scotty for**, from the measurements above:

| | Per item (9 cells) | Items | B70 hours, resident model off |
|---|---|---|---|
| Training, one epoch (fp32, `eager_decomposed`, B=16, capture on at 2.6%) | 181.1 s × 1.026 ≈ 186 s | 1,000 | **≈ 52 h** |
| Dev evaluation of the nine frozen cells (fp32, same numerics as training per F-2(a)) | ≈ 92 s (estimate: forward 55.1 s measured + 36 s for the 160-token readouts, not measured) | 200 | ≈ 5.1 h per pass |
| F-2(b): three reruns of each frozen cell on dev | | | ≈ 15 h |
| **Full request** | | | **≈ 72 h**, e.g. nine nightly windows of about 8 h |

**Staged option first:**

| Stage | What | B70 hours |
|---|---|---|
| 0 | One short window (minutes): fp32 gradients on the B70 against CPU fp32 at (40, 3) (CPU fits there), element by element. Confirms the workaround before hours are spent | ≈ 0.2 |
| 1 | All nine cells, 200 training items, one epoch, plus one dev pass on 50 items | ≈ 10.3 + 1.3 ≈ **12 h** (two nights) |
| 2 | The full request above, only if stage 1 shows any cell learning above the masked floor | ≈ 72 h |

**Caveats:**
- Windows are logged through `evalrun.Card`, spaced by the start limit.
- The bench timer is paused if a window could cover 04:30Z ± 20 min.
- fp32 times for cells other than (80, 3) are assumed from bf16 (see 10.3).
- The warm-start phase is not costed; it is forward-only on the inner link and small next to CE.
- A bf16 run would fit beside the resident model with no window (≤ 5.9 GiB). But its gradients still diverge from fp32 at the chain's start, even with the workaround (10.1). **I do not recommend training in bf16.**

## Round 2 gates

- **Tests:** `pytest -q tests`: 40 passed (CPU).
- **Mutation (sized to the diff):** the one new guard in `clearsynapse/`, the top-k count check in `CaptureWriter._flush`, was disabled. `test_topk_wrong_count_fails_the_writer` failed, so the mutant was caught. The crash-path fix in `common.guarded` (below) was checked by a scripted crash in the scratchpad, not by a suite test: the spike's `common.py` has no suite.
- **Adversarial pass:** a fresh Opus agent reviewed `f1809f3..5858ef8` (CPU only, read-only). It found 3 high, 5 medium and 6 low. None of them touched the window that ran: that run took the happy path, and its code hash matches commit `02f18c1`. Status of each:

| # | Finding | Status |
|---|---|---|
| H1 | On any failure, `common.guarded` rewrote the ledger as `crashed` with empty results, erasing the window's take-down and restore events | **fixed** (`89b0613`): a crash keeps the last config, results and status written; checked with a scripted crash |
| H2 | On a failed restore, a raise from `mem_get_info` or `cap.close()` could pre-empt the `RESTORE-NOT-CONFIRMED` entry and exit 3 | **fixed**: the verdict and its ledger entry come first, free memory is read under `try`, and `os._exit(3)` follows at once, before capture is closed. Only the confirmed path has run (two rehearsals and the window); the not-confirmed path and exit 3 are unexercised |
| H3 | SIGALRM cannot cut a running backward or a hung kernel short; a SIGKILL of the driver leaves the unit stopped | **documented** in the driver's docstring, not fixed. Fixing it needs a watchdog outside the process, which belongs with furnace777's Card, not this spike. For §1's windows: recommendation below |
| M1 | Card's TERM/INT/HUP handlers could `sys.exit()` out of the restore check | **fixed** for the restore check: ignored there (at most 320 s). Still live during the timer resume and the error handler, before the ignore is installed. Not exercised by a test |
| M2 | The verdict was taken before a 20 s wait and never re-probed; the memory claim in FEEDBACK did not follow from the numbers | **fixed**: probed again after the wait, and that probe is the verdict; FEEDBACK corrected (10.2) |
| M3 | On the B70, block 16 changed SDPA's loss at (80, 3) | **measured** (10.3): not the consolidation; SDPA's gap remains unexplained |
| M4 | Provenance: the "marked superseded" claim was false; many ledgers ran uncommitted code | **corrected and re-run**: see "Provenance" below |
| M5 | An unreadable timer was logged as "not paused, next firing after the window" | **fixed**: an unreadable timer refuses the window. Not exercised: the timer has always been readable |
| L1 | The rehearsal ledger used take-down event names | **fixed** in code (`rehearsal-no-card`, `rehearsal-done`). The old rehearsal ledger `…022458679Z` still says `lock-taken-and-service-stopped` for 02:25:02Z: **no take-down happened then**; its `rehearsal: true` and empty `card` show it |
| L2 | On the error path, a traceback may hold XPU memory while the service restarts | open; probably under 2 GiB at (80, 3) |
| L3 | A failing `topk_fn` now surfaces at the shard's flush, not the next tap | accepted: it still fails the writer |
| L4 | "Batched equals per-tensor top-k" had no ledger | accepted: a one-off check, stated as such in 10.4 |
| L5 | `r2_attn_repro` scales by 1/√64, not Granite's 0.015625 | accepted: a kernel reproduction on random inputs; the softmax sweep carries the root cause |
| L6 | The workaround was validated at lengths 257–600 only; the bug reaches 1025 | open: covers every context in the matrix (the longest is 573 + answer), not longer ones |

- **Recommendation for §1's windows (H3):** run training under a watchdog outside the training process, for example Card's own restart on a timer, so that a hung kernel or an OOM-kill cannot leave the service down. That is a furnace777 change, so this round only records it.
- **Reduction pass (diff):** −4 net · 1 duplicate removed (the decomposed softmax lived in `xpu_attn.py` and again in `r2_softmax_fix.py`; it now lives only in `xpu_attn.py`) · 0 dead paths removed · 0 protected kept · 1 finding below.
  - Finding: the nine `r2_*` diagnostics each repeat a few lines of setup. They are one-off evidence producers, each tied to its ledgers, so merging them would change the code those ledgers name for no gain in this round.

## Provenance

Every ledger records `code_sha256`, a hash over all the spike's code. While I iterated, any edit to any spike file changed that hash. So 31 of the 49 ledgers written on Dec 22 before the close-out ran code that matches no commit, though most of those edits were to other scripts. The window run itself matches `02f18c1`.

To give every number this section cites a known version, I re-ran the cited evidence on committed code (`89b0613`) after the adversarial pass. The re-run ledgers are listed in "Re-run on committed code" below, and the tables cite them where the numbers moved.

The fp32 window was not re-run: the okay covered one measurement.

**Re-run on committed code** (`89b0613`, code hash `e5f997e`; B70 runs one at a time beside the resident model, 03:03–03:24Z):

| Evidence | Original | Re-run | Same? |
|---|---|---|---|
| softmax sweep | `…020635702Z` | `…030302358Z` | identical |
| workaround check | `…020703015Z` | `…030305215Z` | identical |
| attention repro, B70 / CPU | `…020532829Z` / `…020536260Z` | `…030308169Z` / `…030311620Z` | identical |
| op split, B70 / CPU | `…020552331Z` / `…020610052Z` | `…030313774Z` / `…030316253Z` | identical |
| forward per attention | `…021929978Z` | `…030318446Z` | identical |
| NaN plans: anomaly, empty, opt | `…014855047Z`, `…014359023Z`, `…014545895Z` | `…030326277Z`, `…030705548Z`, `…030817810Z` | same losses, NaN every time; anomaly op differs (10.1) |
| eager attention hops | `…015926022Z` | `…030930204Z` | non-finite at hop 1, as before |
| workaround (40, 3) backward | `…021947208Z` | `…031013787Z` | same loss 9.4432, finite twice; hop maxima within the backward's run-to-run spread |
| one-step probe (six variants) | `r2-one-step-…0200*`–`…020307024Z` | `…031137366Z`–`…031251585Z` | same losses; gradients equal to 2–3 digits |
| `eager_decomposed` step times | `…022133650Z` | `…031318512Z` | same losses; faster on the small cells (no CPU load) |
| block determinism at (80, 3) | `…025418616Z` | `…031614369Z` | identical losses |
| driver rehearsal | `…022458679Z` | `…032340643Z` | current event names; restore confirmed |

## New and changed findings

| # | Finding | Evidence | Kind | Recommendation | Decision needed |
|---|---|---|---|---|---|
| F-1 (round 2) | Root cause: torch 2.14.1+xpu fp32 softmax backward wrong at many row lengths (all of 257–384); attention dq/dk 4–36× off; compounding to inf, then inf × 0 = NaN at W2 | 10.1 | risk | Train with `eager_decomposed` attention, in fp32, inside windows (10.5). Report the kernel bug upstream (outside this WO) | **yes** (precision and window) |
| F-2 (update) | SDPA on the B70 picks a different kernel for grad-requiring inputs; eager-family attention does not. The workaround removes the train/eval numerics gap | `r2-attn-forward-…021929978Z` | note | F-2(a) is satisfied by construction with `eager_decomposed`; keep the per-cell gap measurement as a check | no |
| F-13 | Granite's chat template inserts today's date: every prompt, and therefore every number, depends on the day it ran. Round 1's "forward shifted" (10.0333 on Dec 21 → 9.8088 on Dec 22 at (12, 1), same code) is this, verified with round 1's exact code from a `git archive` of `f1809f3` | `q3d-grad-repeat-20261222T015329619Z`; the decoded prefill | risk (invariant 9) | Pin the date in the template (a fixed `date_string`, or a fixed system prompt) for every run from §1 on, and record it in the ledger. `test_a_v4.build_prefill` is fenced, so this needs a ruling on where the pin lives | **yes** |
| F-14 | Residual: with the workaround, B70 bf16 gradients still grow ×10⁵ beyond CPU bf16 over round 1's first sender steps (short contexts). Not isolated | 10.1 | risk | Train in fp32 (stage 0 checks it); do not train in bf16 on the B70 | with F-1 |
| F-15 | A custom attention name gets no mask at all unless registered with `AttentionMaskInterface` too (transformers' `_preprocess_mask_arguments`). Caught by the forward check and fixed. The ledgers themselves carry no mark; the runs made with the maskless version are `r2-nan-isolate-…020733606Z` and the `eager_decomposed` rows of `r2-step-time-…020926281Z`, and nothing in this section rests on them | `r2-attn-forward-…021847993Z` (wrong) vs `…021929978Z` | note | Keep the forward check as a test in §1 | no |
| F-16 | CPU fp32 results depend on the thread count: the same pinned item at (12, 2) gives a naive loss of 8.42 at 8 threads and 9.12 at 16. The latent loop amplifies reduction-order differences, as on the B70 (F-2) | `r2-kv-exact-…070626882Z` vs `…073015767Z` | risk (invariant 9) | Fix `OMP_NUM_THREADS` (or `torch.set_num_threads`) for every CPU reference run in §1 and record it; `env.torch_num_threads` is now in every ledger | no (a builder default) unless the architect wants it in ROUND-SPEC |

## Round 2 rulings (architect review of PR 6 at `85e36df`, 2026-12-22)

The review passed PR 6 and gave two technical rulings, folded into the same PR. The work was CPU only: no card window, no training. The watchdog (H3) stays a recommendation for a furnace777 change, which is Scotty's to decide; furnace777 was not touched.

**Ruling 1: numerics for §1.** Training on the B70 uses fp32 with `eager_decomposed`; SDPA and bf16 are not used for training there. This settles F-1 and F-14 on the technical side. The window itself stays with Scotty.
- Recorded in `ROUND-SPEC.md` §7. §4's "cast to bf16 at the model boundary" now says the base runs in fp32 as well.
- **The F-15 check is now a suite test,** `tests/test_xpu_attn.py`, on CPU. It builds a tiny random Granite (8 query heads over 2 KV heads, 300 tokens; the kernel bug is XPU-only, so this checks the workaround's semantics, not the bug) and checks `eager_decomposed` against eager attention on four things:
  - the prefill logits;
  - a cached 10-token step;
  - causality: changing tokens 200 and later leaves positions before 200 bitwise unchanged;
  - the gradients of the input and of every q/k projection. Those reach the loss only through the softmax, so they test its backward.

**Ruling 2: the F-13 date pin.**
- `experiments/rung1_5r_recursion/pinned_prefill.py` calls `test_a_v4.build_prefill` unchanged (the fenced file is untouched) on a tokenizer wrapper. The wrapper hands the chat template a `strftime_now` that formats the pinned date, **2026-12-21**. A template variable shadows transformers' jinja global of the same name, so the template text is unchanged and only the date is fixed.
- `pin(tok)` covers the one prompt built outside `build_prefill`, the Q6 receiver.
- **Used everywhere the spike builds a prompt:** `common.prefill_ids`, which every probe calls, and `q6_nl_arm.receiver_ids`.
- **Recorded in every ledger config** as `prompt: {pinned_date, chat_template_sha256}`, crash entries included. The current template's hash is `0bea7711…02fc5b56`.
- **Tests** (`tests/test_pinned_prefill.py`):
  - With the clock set to the pinned date, it is token-for-token equal to `build_prefill` for 3 questions in both modes. Given today's date on the real clock, it is equal as well.
  - Its output is the same under four different system dates, while the unpinned prefill changes with each, which shows the test really moves the clock. The rendered text reads "Today's Date: December 21, 2026."
  - Both spike prompt paths produce the pinned prompt under a moved clock.
  - `tests/test_spike_ledger.py` checks that a ledger config carries the provenance. It also puts round 2's crash-preservation fix (H1) under a suite test.
- **Real runs** (CPU fp32, `r2_kv_exact`). Configs carry the pinned date and the template hash, and checkpointed K/V stays bitwise equal to naive with pinned prompts:

| Ledger | Date in prompt | Threads | Naive loss |
|---|---|---|---|
| `r2-kv-exact-20261222T014420560Z` (round 2, unpinned) | Dec 22 | 16 | 5.4016 |
| `…070626882Z` (pinned, clean tree) | Dec 21 | 8 | 8.4211 |
| `…073015767Z` (pinned, code `6ac8c2f`; dirty flag from FEEDBACK.md only) | Dec 21 | 16 | 9.1203 |

  - At a fixed 16 threads the date moves the loss from 5.40 to 9.12: that is F-13.
  - At a fixed date, the thread count moves it from 8.42 to 9.12: that is the new **F-16**. The adversarial pass caught my first draft quoting 8.42 against 5.40, which mixes the two.
- **Earlier numbers are unpinned.** Round 1's belong to Dec 21 and round 2's to Dec 22. None of them is re-run here: the ruling applies "from now on".
- The code hash now also covers `experiments/rung1_5r_recursion/*.py`, which is where `pinned_prefill.py` lives.

**Gates for this diff:**
- Tests: 55 passed (40 before; 15 new).
- **Mutation:** one mutant per new guard, 11 of 11 caught:
  - the mask registration removed;
  - the softmax denominator detached. The first version of the gradient test, on the input gradient only, missed this mutant, so it now checks the q/k gradients;
  - the date override dropped;
  - the wrong date format;
  - `prefill_ids` left unpinned;
  - Q6 left unpinned;
  - the ledger provenance dropped;
  - a crash wiping the entry;
  - `torch.softmax` restored in place of the exp/sum. That is numerically identical on CPU; a graph test now catches it, because the workaround's point is that no `SoftmaxBackward` node appears;
  - the `started` entry without provenance;
  - the thread count dropped from the ledger.
- **Adversarial pass** (fresh Opus agent, CPU only, read-only) on `85e36df..fdf2ef5`. No high findings; it confirmed that the pin holds on every transformers 5.20.2 call path it tried. Status of each finding:

| # | Finding | Status |
|---|---|---|
| M1 | FEEDBACK compared 8.42 (Dec 21, 8 threads) with 5.40 (Dec 22, 16 threads): two variables at once. CPU fp32 loss depends on the thread count, and an unset `OMP_NUM_THREADS` left no trace in the ledger | **fixed**: wording corrected with a same-thread-count run (above); `env.torch_num_threads` is now recorded in every ledger; new finding F-16 |
| M2 | Provenance was asserted, not observed: `pin` and `build_prefill_pinned` took a `date`, so a caller could build another date while the ledger said 2026-12-21; the tests checked only the hash's length | **fixed**: the spike-facing API has no date argument, and the tests assert the exact template hash |
| L3 | Nothing stopped a new spike script from calling `apply_chat_template` unpinned | **fixed**: a static test over `spike/*.py` |
| L4 | `torch.softmax` in place of exp/sum survived the attention tests | **fixed**: graph test (above) |
| L5 | The `started` placeholder carried no prompt provenance | **fixed** |
| L6 | The `_Pinned` proxy recursed under `copy` and `pickle`; it is also not a `PreTrainedTokenizerBase` and has no `len` | recursion **fixed**; the rest accepted, because the proxy is short-lived and used only by `build_prefill` and Q6 |
| L7 | Stale text: ROUND-SPEC §1 and the Q1 ledger label. The code hash did not cover `test_a_v4.py`, which builds the prompt | **fixed**: `test_a_v4.py` is now hashed. That changed the hash's definition, so hashes from before `6ac8c2f` reproduce only with the `common.py` of their own commit. The earlier "`e5f997e…` is the code of `89b0613`" was computed that way |
| L8 | `start_run` probes the XPU even in the CPU suite; the real-clock test could fail across midnight; the pin tests skip if the HF cache is missing | accepted: harmless here, and there is no CI for this repo |

- **Reduction pass (diff):** ±0 net lines · 2 duplicates removed:
  - `common.py` no longer imports `test_a_v4` itself; the pin is the one route.
  - The provenance fallback now derives its keys from `provenance()` instead of listing them again.
  - 0 dead paths · 0 protected kept · 0 findings.

## Stage 0: the check run (2026-12-22)

**Okay:** Scotty, 2026-12-22 07:12Z ("Check, then 12 hours", "plus the watchdog"). It covers the check run only. No training was done: the 12 hours wait for the watchdog, FUR-WO-1134. On the architect's instruction, **no further window was opened**; everything after the window ran on CPU or from the ledgers.

### Verdict and diagnosis, in short

- **Under the rule fixed before the window, every tensor fails.**
- **No difference between the two runs explains it.** The inputs, the pinned prompt, the perturbation draw and its seed, the scale and the code all match. No loss or gradient scale is applied on one path only. The thread count doesn't matter. Old and new code give bitwise-identical CPU results.
- **What explains the miss, shown on CPU:** at this cell, with these links, the latent loop is chaotic in fp32.
  - Moving one scalar by 1–24 ulps on CPU alone, or a static weight jitter the size of the B70's measured fp32 matmul error, moves the loss across 7.7–10.6.
  - It moves the inner-link gradient's norm from 0.0025× to 10⁴× and flips its sign, while its axis stays fixed.
  - It moves the outer-link cosines from −0.36 to 0.96.
  - In 1 of 4 jitter seeds, it overflows fp32.
- **The B70's loss (9.125) and its outer-link cosines (0.36–0.64) lie inside the CPU spread.**
- **The B70's inner-link factor (21.8×, sign kept, cosine +0.99995) is within the range of CPU magnitudes, but above 9 of the 10 finite CPU runs.**
  - Only one CPU run went higher: 1.03×10⁴×, with the sign reversed.
  - With the sign kept, the largest CPU factor was 5.6×.
  - n = 10, so this places the B70 in the tail; it does not settle it.
- **The inner-link factor and the outer links' poor direction are one mechanism, not two faults.** Several CPU runs show both at once.
- **What this rules out, and what it doesn't:**
  - The miss is explained without assuming any card fault.
  - Whether the card also contributes is **undetermined**: at this cell the check cannot see a card fault if there is one.
- **A repeat on the stated terms (same cell, the bar exactly as written) cannot pass, whatever the card does.** The CPU fails that bar against itself on every tensor in every run, by a factor of 20 to 2×10⁷, or overflows. I recommend not repeating it unchanged (see the end of this section). Whether to repeat is the architect's decision.

### The window (`r2-stage0-20261222T075032666Z-2271882`)

| UTC | Event |
|---|---|
| 07:50:33.817Z | preflight: unit active, `/health` 200 ok, 7.7 GiB free; bench timer not paused (next firing in 20.8 h) |
| 07:50:33Z | GPU lock taken, unit stopped (`evalrun.Card`, the same read-only furnace777 export as round 2) |
| 07:51:08.686Z | measurement done, model released |
| 07:51:23Z | unit started again: active; lock released |
| 07:51:44.032Z | **restore confirmed**: re-probed after a 20 s wait. Unit active, `/health` 200 ok, `/v1/models` 401. My check from the shell at 07:51:45Z gave the same |

**The resident model was down about 50 s.**

**What ran on the B70:** cell (40, 3), fp32, `eager_decomposed`, ckpt with block 16, the pinned prompt (2026-12-21, template hash `0bea7711…`), identity links plus 10⁻³·N(0, 1) on every parameter (generator seed 1). It was finite on all 245 hops; loss 9.1254 (CPU 10.4835); peak 10.36 GiB; 29.0 s forward and backward. Code hash `880291b`, a clean tree.

### The rule (unchanged; it stays as written)

For each tensor t (the loss, each link gradient, and the vector of per-hop gradient maxima):

- relative L2 ≤ T_t, with T_t = max(10 × CPU spread_t, 10⁻⁴);
- cosine ≥ max(1 − T_t, 0.999).

**The spread** was CPU fp32 at 16 threads against 8, same inputs (`…074352949Z`, `…074610959Z`, `…074817570Z`). That made T_t 10⁻⁴ to 5.2×10⁻⁴.

**Where it is recorded.** The numeric thresholds are in the window ledger's `config.threshold`, and in `~/clearsynapse-run/stage0/threshold.json`, written at 07:48 before the window opened. **Correction:** the ledger's `rule` text field holds a slice of the docstring's phase description, not the rule. The code split on the first "RULE" in the docstring; it now splits on the right one. The rule itself is in `r2_stage0.py` at commit `31ce479`, which predates the window.

**The justification given was weaker than it looked:**
- The only fp32 B70-against-CPU agreement measured beforehand was at kernel level: the decomposed softmax, 1.7×10⁻⁶. Round 2's (80, 3) fp32 window had run a full model, but with no CPU counterpart to compare.
- Changing the thread count turned out to barely change each op's reduction order (spread 1.8×10⁻⁷ on the loss). **The yardstick was therefore wrong, and that error is mine.**

### The result against the rule

| Tensor | B70 vs CPU: rel L2 (cosine) | T |
|---|---|---|
| loss | 0.13 | 10⁻⁴ |
| R_in gradients | 20.8 (0.99995): the same axis, 21.8× the norm | 5.2×10⁻⁴ |
| R_out S→R gradients | 1.5–1.9 (0.36–0.64) | 10⁻⁴ |
| R_out R→S gradients | 1.0–1.1 (0.38–0.44) | 2.1×10⁻⁴ |
| per-hop maxima | 20.8 (0.99999) | 5.1×10⁻⁴ |

The per-hop maxima are not an independent check. One hop (round 1, sender step 0) holds 84% of that vector's squared norm, so its numbers repeat R_in's. Hop by hop, the B70/CPU ratio runs from 0.02 to 206.

### Diagnosis, step by step (CPU and ledgers only)

**1. Run differences: none.** Compared between the window ledger and the CPU reference ledger (`…074352949Z`), and from the artifacts:

| Item | Result |
|---|---|
| cell, attention, ckpt, block, item, fp32, model revision, code hash `880291b` | identical |
| scale | identical to the last digit, 0.0013714654085478122 |
| link perturbation and seed | the same text in both configs. The window asserted, before the window opened, that the links' state (the scale buffer included) equals the reference's bitwise, and it went past the assert |
| pinned prompt | the same date and template hash. The token ids are not stored, but they come from the same deterministic, pinned builder |
| thread count | 8 in the window process, 16 for the reference. It affects only CPU-side work, not the episode, which ran on the B70. On CPU, 8 against 16 threads changes the loss by 1.8×10⁻⁷ |
| hop structure | the same 245 tags on both, 245 hook calls each |

**2. No scale divided out on one path only.**
- There is no device-dependent branch in the code the episode runs: `rounds.py` (episode, Role, Links), `xpu_attn.py`, `common.load` (`.to(device)` only), `r2_stage0.run`, and `HopGrads` (it only records maxima).
- The loss is the same cross-entropy of `lm_head / logits_scaling` on both paths.
- At the hop nearest the loss (round 3, receiver step 39), the B70/CPU gradient ratio is 0.98. The factor builds up along the chain; it is not applied at the end.

**3. Old and new code agree.** The CPU reference was re-run on today's code (commit `1669796`; ledger `r2-stage0-20261222T081729040Z-2670818`; artifact `cpu-t16-rerun-1669796.pt`). It is bitwise identical to the original from code hash `880291b`: loss, every gradient, every hop maximum, the link state and the scale.

**4. What explains the miss: the loop is chaotic at this cell with these links.**

CPU fp32 at 16 threads, same inputs, changed only as stated, each compared against the unchanged CPU reference:
- **scale rows:** the RMS scale moved by a relative 10⁻⁷ to 2×10⁻⁶, which is 1–24 ulps of the fp32 buffer. These runs are deterministic.
- **jitter rows:** every `nn.Linear` weight (289 matrices, base and links) multiplied once by 1 + σ·N(0, 1), with σ = 5×10⁻⁷. That is matched to the B70's measured fp32 linear error, 8.1×10⁻⁷ against float64, where the CPU's is 2.5×10⁻⁷ (`r2-fp32-kernels-…075226505Z`). Code hash `8b35d22`.

| Change | Ledger | Loss | R_in norm ratio | R_in cosine | Outer cosines |
|---|---|---|---|---|---|
| **B70 (the window)** | `…075032666Z-2271882` | **9.125** | **21.8×** | **+0.99995** | **0.36 to 0.64** |
| scale × (1 + 10⁻⁷) | `…075511039Z-2475716` | 7.722 | 5.59× | +0.9993 | −0.04 to 0.60 |
| scale × (1 − 10⁻⁷) | `…080534766Z-2616459` | 7.673 | 5.16× | −0.9979 | 0.01 to 0.50 |
| scale × (1 + 3×10⁻⁷) | `…080749226Z-2620754` | 10.580 | 1.31× | −0.9992 | −0.36 to 0.10 |
| scale × (1 − 3×10⁻⁷) | `…081005204Z-2633447` | 9.623 | 3.49× | −1.0000 | 0.31 to 0.86 |
| scale × (1 + 10⁻⁶) | `…083323289Z-2843154` | 9.079 | 0.105× | +0.9993 | 0.39 to 0.69 |
| scale × (1 − 10⁻⁶) | `…081218775Z-2659152` | 10.187 | 2.89× | −1.0000 | 0.84 to 0.96 |
| scale × (1 + 2×10⁻⁶) | `…081433828Z-2663254` | 10.505 | 1.03×10⁴× | −1.0000 | 0.21 to 0.45 |
| weight jitter, seed 0 | `…083535493Z-2854716` | 10.294 | 1.25× | −0.9998 | −0.04 to 0.90 |
| weight jitter, seed 1 | `…083755530Z-2867311` | 9.421 | 0.0025× | −0.9874 | 0.29 to 0.80 |
| weight jitter, seed 2 | `…084015402Z-2877969` | 5.137 | non-finite: fp32 overflow on 125 of 245 hops; no finite gradient | — | — |
| weight jitter, seed 3 | `…084235623Z-2890169` | 9.674 | 0.216× | +0.9987 | 0.51 to 0.76 |

**Corrections and void runs:**
- **The +10⁻⁶ row was corrected.** The first run (`…075257753Z`) saved no norm, and the ratio read back from its rel L2 and cosine was ambiguous between 1.89× and 0.105×. The re-run, which saves it, gives 0.105×.
- **The first jitter runs are void:** `…081946741Z`, `…082204623Z`, `…082420494Z`, `…082637354Z`, code hash `99ff446`.
  - They multiplied each Linear *output* by fresh noise on every call.
  - ckpt recomputes the forward during backward, so their gradients came from a different trajectory than their loss.
  - The static weight jitter above replaces them.

**Reading the table:**
- **Loss:** finite runs span 7.67–10.58. The B70's 9.125 lies inside.
- **Outer cosines:** −0.36 to 0.96. The B70's 0.36–0.64 lies inside.
- **R_in:**
  - Its axis never moves (|cosine| at least 0.987). Its sign and norm do: 0.0025× to 1.03×10⁴×, with both signs (3 kept, 7 reversed).
  - The B70's 21.8× is inside that range but above 9 of the 10 CPU values. No CPU run fell between 5.6× and 1.03×10⁴×.
  - That puts the B70 in the upper tail of a heavy-tailed spread. At n = 10 that is neither normal nor anomalous with any confidence.
- **This cell, at these links, sits at the edge of fp32 overflow:** one jitter seed in four overflowed on the CPU. The B70 run stayed finite.

**Why the axis stays fixed while the norm varies.**
- On CPU the hop gradient grows backward from about 10⁻⁴ near the loss to 3.9×10⁴ at the early round-1 sender steps, and those steps carry essentially all of the norm.
- So R_in's gradient is set by those few hops: its axis by where the burst sits, its size by a product of about 200 step Jacobians, which is exponentially sensitive.
- The "constant factor, same direction" on the inner link and the poor direction on the outer links therefore come from **one mechanism**. Several CPU runs show both at once (for example, scale +10⁻⁷ and jitter seed 1). There are not two faults.

**5. At exact identity (ε = 0) the loop is calmer, but the bar still cannot be met** (`…075755919Z`).
- One ulp moves the loss by 7×10⁻⁴ and the gradients by 5–14%, cosine at least 0.997: 100 to 1,000 times the bar.
- All w1 gradients there are exactly 0, because w2 = 0, so they would "pass" trivially. That is why the stage 0 spec asked for a perturbation.
- **Correction to an earlier claim:** ε = 10⁻³ is not near identity in effect. R_in's gradient norm is about 1,500× the ε = 0 one.
- "Training would run in the chaotic regime once the links leave identity" is an inference, not a measurement: random noise on every parameter is not an optimizer step.

**6. The B70's fp32 kernels: what was and was not shown** (`r2-fp32-kernels-…075226505Z`).
- Forward GEMMs at 512 tokens show no TF32-style reduction: about 8×10⁻⁷ against float64, roughly 3× the CPU's 2.5×10⁻⁷.
- The precision settings are `highest` and `none`.
- Batched matmul, softmax forward, RMS norm and SiLU match the CPU's error.
- **Not tested:** backward kernels, single-token (GEMV) shapes, GELU/erf, the decomposed softmax itself, RoPE and cross-entropy.
- So this probe does not certify the card, and the diagnosis does not rely on it doing so.

### On the repeat the architect offered

**Terms:** the same cell, one window under 15 minutes, the same restore probe, and the pass bar exactly as written.

**On those terms it cannot pass, card or no card:**
- With the scale moved by 1–24 ulps, or with device-sized weight jitter, the CPU fails the bar against itself on every tensor in every finite run, by a factor of 20 to 2×10⁷.
- One run in four overflowed.
- At exact identity it still misses by 100–1,000×.
- **No code fix changes that.** What fails is the check's ability to discriminate at this cell.

**Against the architect's stop rule (item 5):**
- The cause of the miss is known, and it does not point to the card or its driver.
- Whether the card contributes anything on top is unknown, and this check cannot find out.
- No fix within the stated terms exists, so I stop here: **no repeat proposed on those terms.**

**Options for a meaningful stage 0, for the architect** (each changes the terms, so each is a ruling):
- **(a) A distributional check:** N device-sized CPU jitter runs make a cloud; the B70 passes if it falls inside the cloud on every tensor. That needs one window of about the same length, and about 2.5 minutes of CPU per cloud member. With the tail seen here, N would need to be in the tens.
- **(b) A shorter cell, or exact identity, with a bar derived from CPU jitter runs rather than thread spread.** At (40, 3) even identity misses this bar.

**Code changes from this diagnosis** (commits `1669796` and `b1426e0`):
- the rule text in the ledger, fixed;
- the stage 0 links now released from the card along with the model. They had stayed on the card through the restore; nothing was observed to go wrong. The new release path has not run on the card, and no rehearsal was done, per the hold;
- the docstring's ε claim, corrected;
- a `--tag` option, so CPU re-runs cannot overwrite the reference;
- the jitter phase (static weight jitter);
- a norm ratio added to each comparison.

**Adversarial pass on this diff** (fresh Opus agent, CPU only):
- It confirmed the verdict, the pre-registration (by the numeric thresholds, the file time and the commit) and the input match.
- It raised the corrections folded in above: the rule-text slice, the limits of the kernel probe, the "as far as the B70" overclaim at n = 3 (now n = 11, with the B70's tail position stated), identity still missing the bar, the ε claim, the links left on the card, hop maxima repeating R_in, ulp counts, and the earlier fp32 window.
- A second review, before the push, caught the void jitter runs and the ambiguous +10⁻⁶ ratio. Both are fixed above.
- Not fixed, all low: edge cases in `compare()` (a true 0.0 hop maximum read as non-finite; a zero-norm reference; a non-finite spread mapping to the tightest bar) and no suite tests for `card_window`, `compare`, `threshold` or `verdict`. None of them triggered in these runs.

**Reduction pass (diff):** −117 net in `r2_fp32_window.py` · 1 duplicate removed (the card-window plumbing, now shared by both drivers in `card_window.py` instead of copied into the stage 0 driver) · 0 dead paths removed · 0 protected kept · 2 findings:
- the `hop_maxima` metric repeats R_in. It stays, because it is part of the pre-registered rule.
- the `sensitivity` and `noise` phases each rebuild the base run setup, and a ε ≠ 10⁻³ sensitivity run builds twice. These could be one helper; left as is, since they are diagnosis-only code.

### Findings

| # | Finding | Kind | Recommendation | Decision needed |
|---|---|---|---|---|
| F-17 | The Rung 1.5R loop at (40, 3) is chaotic in fp32 with links 10⁻³ off identity. Moving one scalar by an ulp, or device-sized weight jitter, moves the loss 7.7–10.6 and the gradients 0.0025×–10⁴× with sign flips, and overflowed fp32 in 1 of 4 jitter seeds. At identity: 7×10⁻⁴ on the loss and 5–14% on the gradients | risk, for training (the gradient signal, overflow) | Before any training window, measure on CPU how this sensitivity grows with m, r and the distance from identity, and decide gradient clipping or norm control from that. The 12 h look gated on it as well as on the watchdog | **yes** |
| F-18 | Stage 0 as specified (one episode, element by element, the bar from thread spread) cannot pass at this cell for any device | method | Do not repeat it unchanged. A distributional check (a) or a different cell and bar (b) | **yes** (the window is Scotty's) |
| F-19 | The B70's 21.8× R_in factor, sign kept, sits above 9 of 10 CPU jitter or ulp runs (sign kept, the CPU maximum is 5.6×; any sign, 1.03×10⁴×) | consistent with F-17; a card contribution is not excluded | Decided together with F-18: a distributional check would place it | with F-18 |


## Stage 0 redesign and the stabilizer (CPU only, 2026-12-22)

Architect notes 1–3 on PR 6. **No card window of any kind was opened, nothing was trained, and the resident model was not touched.** The card was not used for any computation, but it was not untouched: every run's record opened the card device (F-26, below). Every job ran on CPU under `nice -n 19` in a capped scope (MemoryMax 32G, swap 0). The only connector used was S25 token minting, for the push.

Ledger ids below are `s0-redesign-20261222T<id>` in `experiments/rung1_5r_recursion/results/spike/`. Tensors are in `~/clearsynapse-run/stage0/redesign/`, not in git.

Which code produced what:
- **The final evidence** ran at `c4573cc`, clean (code `65c397…`).
- **The jitter members behind the bars** came from phase 1 at code `d31314…`. That covers the (c) step passes for seeds 0–4, the (40, 3) and (12, 1) clouds, and the records. These ledgers read "dirty" only because of F-20.
- **What changed between the two** on the path that produced those members:
  - `metric()` now flags a non-finite reference. No reference was non-finite: every (c) quantity got a finite bar.
  - Memory is freed between jittered reloads.
  - Ledger fields and the `verify` phase were added.
  - The only branch that could change a number is `metric()`'s new one, which needs a non-finite reference (`git diff 0cdac0b c4573cc -- spike/s0_redesign.py`).
  - `verify` ties the phase 1 records (by hash) to the final code.
- **After the evidence**, HEAD changed only `stabilizer.py` (docstring) and `card_window.py`, which no evidence run imports. `s0_redesign.py`, `s0_analysis.py`, `s1_smoke.py`, `r2_stage0.py` and `common.py` are byte-identical to code `65c397…`.
- **Two ledgers are void:**
  - `…092313492Z` is the (40, 3) ε = 10⁻³ cloud that was killed for memory after seed 4 (status "started"). Its seeds 0–4 were saved before the kill and feed (a); seeds 5–9 are `…095929332Z`.
  - `…095851024Z` is the old-rule bars, which crashed and wrote nothing.
- **Validation runs before the bars:** `…090001644Z` and `…090114462Z` ran `inject:copy` (registered, identical attention) before the bars existed. It is bitwise equal to the reference, so it carries no information about the bar. No error injection existed before the bars.

### Verdict, in short

- **(c), the step-by-step check, works at both training cells.**
  - The control passes. Leave-one-out finds no false alarm (0 of 5 at each cell).
  - It catches the scale error at 10⁻³ and the bf16 softmax at every step, by factors of 75–4,700 over the bar.
  - It misses the 10⁻⁵ scale error, which reaches 0.83–0.90 of the bar. Its resolution is about 10× one step's B70-sized rounding.
- **(b), end to end at (12, 1):**
  - **At ε = 10⁻³ it is uninformative.** The cell is chaotic there too: no tensor has a bar under 0.1.
  - **At identity, only the loss has a bar.** The gradients are zero, or differ between jitter seeds by up to 0.6–1.65 in relative L2. On the loss it catches all three injections, including the 10⁻⁵ one that (c) misses (observed; not explained). The control passes, with 0 of 10 false alarms.
  - It cannot see a fault that touches only the gradients.
- **(a), the CPU-cloud check at (40, 3), is unusable.** Its envelope is 2.8×10⁸ wide with cosines down to −0.9998. It fails the control, and 5 of 9 honest members under leave-one-out. Its "catches" of the injections therefore mean nothing.
- **Recommendation for the window Scotty is asked for:** (c) at (40, 3) and (12, 1), plus (b) at (12, 1) at identity, in one window. That is about 45 s of card time, plus the 20 s restore re-probe.
- **C, the training signal:** truncation does not help.
  - At identity, full backprop is reproducible at (40, 3), with seed cosines of at least 0.98 on every link. At (12, 1) it is reproducible in 9 of 10 jitter seeds, but seed 7 flips the sign of R_in's gradient (cosine −0.994).
  - The truncated R_in gradient agrees across seeds but points elsewhere: cosine about 0 with the full gradient. The truncated R_out gradients keep more of the full one: 0.38–0.57 at (40, 3) K = 82, and 1.0 at (12, 1) K = 13, where the last 13 steps already hold R_out's only step.
  - At 10⁻³ off identity, neither full nor truncated backprop gives a stable direction.
- **F-21, the stabilizer smoke:** finite, but three AdamW steps at §1's learning rate reach that unstable regime. **This needs a decision before any training.**

### A. The step-by-step check (c), and the bars

**Method**
- The CPU fp32 chain was recorded at (12, 1), 28 steps (`…091334492Z`), and at (40, 3), 248 steps (`…093720130Z`). For each step the recording holds the input state, the prefix K/V and the output cotangent, plus the loss step.
- A device run then repeats every step from that same recorded input and cotangent. It is compared, one step at a time, on:
  - the step output, h and K/V;
  - the VJP into the link input, into the prefix K/V and into the link parameters;
  - the loss and its VJP.
- **Tie-back.** Summed over steps, the one-step parameter VJPs equal the chain's link gradients to within 3×10⁻⁸ relative, cosine 1.0 (`verify`, `…101851055Z` and `…101916681Z`). The recorded state is hashed into every steps ledger (`record_sha256`).

**The bars** (`…102253003Z`, written at 10:23:01Z, before the first control or injection ledger at 10:23:03Z)
- The rule: bar = max(10 × the largest relative L2 over B70-sized jitter seeds 0–4, 10⁻⁷), per step and per quantity. It is quoted into the ledger from `s0_analysis.py`.
- Every quantity got a finite bar: 134 at (12, 1) and 1,234 at (40, 3). They run from 1.7×10⁻⁶ (the loss) to 1.3×10⁻² (a VJP).
- The jitter seeds are `…091353146Z`–`…091603251Z` and `…093954672Z`–`…095535222Z`.

**(b)'s bars**
- Rule: 10 × the largest relative L2 over seeds 0–9. A tensor counts as "trivial" if it is zero in every run, and "uninformative" if a member is non-finite or the bar exceeds 0.1.
- At ε = 10⁻³ (`…090842884Z`): every tensor is trivial or uninformative. The largest seed difference is 0.53 relative on the loss and 475–1,360 relative on the gradients.
- At identity (`…090546098Z` and `…101211763Z`): only the loss is informative. Its largest seed difference is 8.7×10⁻⁴, so the bar is 8.7×10⁻³. The W2 and W3 gradients differ by 0.60–1.65.

### B. Power: can each check fail?

Control and injection ledgers: e2e `…102303683Z`, `…102411532Z` and `…102519614Z`; steps `…103355412Z`, `…103441423Z`, `…103514490Z` and `…104145379Z`. Power: `…112340813Z`. The injections are attention functions registered next to the eager decomposed path (F-15).

| Device run | (c) at (12, 1) | (c) at (40, 3) | (b) at (12, 1), identity | (b) at (12, 1), 10⁻³ | (a) at (40, 3) |
|---|---|---|---|---|---|
| control, jitter seed 100 | pass (max 0.15 of bar) | pass (0.20) | pass (loss 6.1×10⁻⁵ vs 8.7×10⁻³) | uninformative | **FAIL** |
| scale × (1 + 10⁻³) | FAIL, 132 of 134, worst 82× | FAIL, 1,232 of 1,234, 75× | FAIL (0.47) | uninformative | FAIL |
| scale × (1 + 10⁻⁵) | **pass (0.90 of bar)** | **pass (0.83)** | FAIL (0.029, 3.4×) | uninformative | FAIL |
| bf16 softmax | FAIL, 132 of 134, worst 1,153× | FAIL, 1,232 of 1,234, 4,675× | FAIL (0.44) | uninformative | FAIL |
| false alarms, leave-one-out | 0 of 5 | 0 of 5 | 0 of 10 | uninformative ×10 | **5 of 9** |

In (c), the two quantities that pass under the gross injections are the loss step's own outputs, which an attention error does not reach. The fractions of the bar for the (c) passes (0.15, 0.20, 0.90, 0.83) are computed from the step-pass files against `bars.json`; the power ledger records pass or fail.

**Caveats**
- The "device" in all of this is a CPU with a static weight jitter of σ = 5×10⁻⁷. That is the B70's measured fp32 matmul error, used as a proxy. The jitter also perturbs the tied input embeddings, which a real B70 would not.
- Every injection is an attention error, in the forward pass and its recompute. No gradient-only fault was injected. (c)'s VJP quantities would see one, but (b) at identity would not.

### C. The training signal: truncated vs full backprop

Ledgers are `…104459611Z` to `…111603925Z`. Each length K was run as the reference plus jitter seeds 0–3. K counts the last K `Role.forward` steps (thoughts and hand-off blocks alike). The cosine is pairwise between seeds; "vs full" is the reference's truncated gradient against its own full one.

| Cell | K | R_in: min seed cos | R_in: vs full | R_out (s→r): min seed cos | R_out (r→s): min seed cos |
|---|---|---|---|---|---|
| (12, 1), identity | 4 / 12 | 0.996 / 0.947 | −0.10 / −0.12 | (no gradient) | — |
| (12, 1), identity | 13 / full | 0.947 / **0.998** | −0.12 / 1 | 0.835 / **0.835** | — |
| (40, 3), identity | 16 / 82 / full | 0.991 / 0.997 / **1.000** | 0.04 / 0.02 / 1 | — / 0.981 / **0.993** | — / 0.932 / **0.957** |
| (12, 1), 10⁻³ | 4 / 12 / full | −0.08 / −0.15 / −1.00 (\|cos\| ≥ 0.999) | 0.04 / −0.14 / 1 | — / — / −0.90 | — |
| (40, 3), 10⁻³ | 4 / 16 / 41 / 82 / full | −0.12 / 0.01 / −0.15 / −0.09 / −1.00 (\|cos\| ≥ 0.98) | −0.07 / −0.09 / −0.09 / −0.10 / 1 | full: 0.55 | full: −0.002 |

What the table shows:
- **At identity, where §1 starts, full backprop is mostly reproducible across rounding seeds.**
  - At (40, 3), every one of 4 seeds against the reference: R_in ≥ 0.9998, R_out ≥ 0.98; norms 0.78–1.04 of the reference.
  - At (12, 1), 10 seeds against the reference (`…090546098Z` and `…101211763Z`): R_in ≥ 0.9994 in 9, and **−0.994 in seed 7**; R_out (s→r) 0.81–0.9997; norms 0.61–1.41. The table's rows use only the reference and seeds 0–3.
- **Truncation does not give a cleaner version of the same gradient; it gives a different one.**
  - At identity, the truncated R_in gradient is consistent across seeds but nearly orthogonal to the full one. The R_out gradients keep more (vs full: 0.38 and 0.57 at (40, 3) K = 82).
  - At 10⁻³ off identity, truncation does not restore agreement. The cosines scatter around 0, and the norm ratios between seeds reach 10²⁵ at K = 82.
- **At 10⁻³, the full R_in gradient keeps its axis but flips its sign between seeds** (F-17).
- **The direction risk is therefore the distance from identity, not the backprop length.**
- Design only: §1 is unchanged.

### D. Card time for one window

The B70's measured (40, 3) forward and backward time is 29.0 s. Card time here is that, scaled by the CPU time ratio of 0.173, plus 21 s of overhead. The overhead is stage 0's card-off time minus its compute: stop, model to the card, release, start.

| Check | One window |
|---|---|
| (c) at (12, 1), one device pass of 28 steps, as its own window | about 23 s, plus 47 MB of recorded state |
| (c) at (40, 3), 248 steps, as its own window | about 41 s, plus 200 MB |
| (b) at (12, 1), identity, as its own window | about 23 s |
| (a) at (40, 3) | about 50 s (not recommended) |
| **(c) at both cells and (b), in one window** (the 21 s overhead counted once: 21 + 1.7 + 19.7 + 2.5) | **about 45 s**, plus the 20 s restore re-probe |

The one-step VJP on the B70 is not measured, and uploading the recorded state is not counted.

### The stabilizer (ROUND-SPEC §9) and the smoke run

`stabilizer.py`:
- clips each episode's link gradient to `CLIP = 1.0` before accumulation;
- logs every hop's gradient norm into each step record;
- stops on the first non-finite loss, link gradient or hop gradient, with a recorded `stopped-nonfinite` and no skip.

`common.ledger` refuses a `training` ledger without the per-hop log.

**Smoke run** (`s1-smoke-20261222T112214032Z-538848`): (12, 1), identity links, AdamW at lr 5×10⁻⁴, 3 steps × 2 episodes.
- Every loss, gradient, hop and parameter is finite.
- Every episode was clipped. Before clipping, the global norm ran from 3.1×10⁴ to 4.9×10¹². This cannot be read as growth with training: each episode is a different item, and at identity, in step 0, items s0-0 and s0-1 already differ by 10³× (3.0×10⁷ vs 3.1×10⁴).
- Each step record has 25 hop norms.
- **After 3 steps, each trained W2 is 1.5–2.0 from identity in Frobenius norm.** Stage 0's 10⁻³ perturbation is 2.05.
  - Adam moves every element about lr per step, whatever the clip.
  - So §1 at this learning rate reaches the regime where C finds the gradient direction unreproducible within a few steps.
  - The perturbation directions differ (trained against random), so this places the regime, not the outcome. That is F-21.

### Training windows and the card watchdog (ROUND-SPEC §10, note 3)

`card_window.Window(training=True, max_s=…, heartbeat_s=…)` refuses with a message before anything is taken, unless all of these hold:
- It passes its own `max_s` and `heartbeat_s`: finite, above 0, `heartbeat_s` below `max_s`, and the in-process deadline before `max_s`.
- The loop calls `beat()` at least every `heartbeat_s`. Late beats are recorded, including the tail before the window ends. A rehearsal never touches the shared heartbeat.
- The furnace777 copy's `evalrun` is the file inside that copy, and it writes a lease, has `beat()`, and its `Card` takes the limits. Otherwise it is refused as predating PR 200.
- Every process below the window's process is either a child it spawned (`Window.spawn`) or holds the GPU lock's fd. A child is matched by pid and start time.
  - `Window.spawn` works only inside the card and from the main thread. It sets `PR_SET_PDEATHSIG`, gives the child its own process group, and passes it the lock's fd, so grandchildren inherit it.
  - This is checked at entry and at every beat.
  - Every descendant is ended (TERM, then KILL) before the card is released, because `Card.__exit__` starts the unit.

Tests use fakes, plus real processes: the death signal, a grandchild inheriting the fd, a zombie being ignored, and the group's end.

**No training window can open yet.** PR 200 is not merged, and the export in use (`c705ab3`) predates it; the code refuses it.

### Gates

- **Suite:** 117 passed, 1 skipped (the real-model smoke test, `SYN_REAL_MODEL=1`). Tests cover `compare`/`threshold`/`verdict` (including the three edge cases), `card_window` with fakes, the stabilizer on a tiny Granite, and the analysis rules (`tests/test_s0_analysis.py`).
- **Mutation, sized to the diff:**
  - stabilizer and compare guards: 27 of 27 killed;
  - training-window guards: 18 of 18;
  - the review-fix guards and the reduced code: 31 of 31.
  - The survivors of the first rounds were closed by tests: the hop-only non-finite stop, the bar for a non-finite spread, the restore lost on the re-probe, the exact refusal messages, each old-export case, and the cosine gate in (a).
- **Adversarial pass** (fresh Opus agent, read-only):
  - Fixed, 3 high:
    - `judge_c` crashed;
    - (b) passed vacuously on all-zero tensors;
    - `verdict()` no longer failed a non-finite tensor first.
  - Fixed, 6 medium:
    - a non-finite reference was not flagged;
    - an infinite bar was serialised as a string;
    - children outlived the window;
    - grandchildren were invisible;
    - (a) had no false-alarm measure (now leave-one-out for all three);
    - truncation crashed with fewer than 2 finite runs, and was measured off identity only.
  - Fixed, low: the rehearsal heartbeat, the tail gap, the deadline against `max_s`, `beat()` outside training, zombies, reused pids, the `evalrun` path, empty hop logs, and the hop log not reset per episode.
  - Kept as caveats: the jitter proxy perturbs the tied embeddings; `holds_fd` matches by path.
- **Reduction pass (diff):** −18 net lines · 5 duplicates removed · 0 dead paths removed · 0 protected kept · 6 findings below.
  - Removed:
    - the CLIP basis duplicated in the `stabilizer` docstring;
    - the entry conditions duplicated in the `card_window` header;
    - §10's list of tests;
    - the late-beat check written twice;
    - the heartbeat limits recorded twice.
  - Findings, not applied because they touch code the evidence ran on (it stays byte-identical):
    - `s0_redesign.metric` duplicates `r2_stage0.compare`'s rule;
    - `s0_analysis.cos` duplicates `metric`'s cosine;
    - `jitter(sigma=)` and `smoke(ledger=)` are parameters nobody sets;
    - the "informative iff bar ≤ 0.1" rule lives in both `threshold` and `b_bars`.
  - Deferred: `stabilizer.HopNorms` and `r2_nan_isolate.HopGrads` could be one tap; that touches the stage 0 ledger format.

### Findings

| # | Finding | Kind | Recommendation | Decision needed |
|---|---|---|---|---|
| F-20 | `common.git_dirty` excluded `experiments/*/results`, which matches no file under it, so untracked ledgers marked every run "dirty". Fixed (`results/**`), with a test | bug (provenance), fixed | The "dirty" flags on the phase 1 ledgers (code `d31314…`) are this bug; their code hash is exact | no |
| F-21 | Three AdamW steps at §1's lr 5×10⁻⁴ move each W2 nearly as far from identity as stage 0's 10⁻³ perturbation (R_in 2.5 of 2.9, r_out_sr 2.6 of 3.5). There, C finds the link gradient's direction not reproducible across rounding (sign flips on R_in; R_out cosines down to −0.9). At identity it already flips R_in in 1 of 10 seeds at (12, 1). Clipping bounds size, not this. Measured (architect notes 4 and 5): see "F-21: the reproducibility radius, candidate schedules, and whether the gradient is useful" below. No schedule stays inside the radius; §1's lr moved the loss at (12, 1) on one path; (40, 3) overflows within two steps | risk, for training | A smaller learning rate does not help: SGD at 1.4×10⁻⁴ per step already flips R_in's sign by seed after one step. Scotty's choice between options A–C in that section (my pick: A at (12, 1), starting with three jittered CPU replicates). (40, 3) needs B first | **yes** |
| F-22 | (a), the CPU-cloud distributional check, fails honest members 5 of 9 times at (40, 3), with an envelope 10⁸ wide | method | Drop (a). Use (c) at both cells plus (b) at (12, 1), identity | **yes** (the window is Scotty's) |
| F-23 | (c) misses a 10⁻⁵ systematic error (0.83–0.90 of the bar), which (b) at identity catches (loss 3.4× its bar; not explained). (b) sees only the loss | method | Run both. Neither alone covers forward-small and gradient-only faults | with F-22 |


## The check window driver and planted errors outside attention (CPU only, 2026-12-22)

Architect notes 5 (A) and 6 (the coordinator's review of `880568a`). **No card window of any kind was opened, nothing was trained, and the resident model was not touched.** The card was not used for any computation, but it was not untouched: every run's record opened the card device (F-26, below). Every job ran on CPU under `nice -n 19` in a capped scope (MemoryMax 32G, swap 0). The supervisor was tested with fakes for the unit, the probes and the bench timer; the driver process, the GPU lock and the process group in those tests are real. The only connector used was S25 token minting, for the push.

**The bars did not move.** `bars.json` is the file the power run used (SHA-256 `e95e7421…`, mtime 10:23:01Z, the bars ledger `…102253003Z`), and every judgement below checks that hash.

Ledger ids are `s0-redesign-20261222T<id>` and `s0-window-20261222T<id>` in `experiments/rung1_5r_recursion/results/spike/`. Tensors are in `~/clearsynapse-run/stage0/redesign/`, not in git.

Which code produced what:
- **The planted errors** ran at `5a050c0`, clean: `…120043835Z` (b), `…120139739Z` and `…120233674Z` (c), judged in `…121002102Z`. Since then the injection code changed by one line, an assertion that refuses nested patching.
- **The references and the dry runs** ran at `672dfe2`, clean: refs `…122739619Z`, dry `…122948139Z`, dry with an early stop `…123547978Z`.
- **The planted error through the window's own pipeline** ran at `6efebc4`, clean: `…125107075Z`.
- **Between `672dfe2` and `6efebc4`** the window's parts, steps and judge did not change. What changed:
  - the reference manifests' pin;
  - the refusal of an unsupervised window;
  - the dry run's `--inject`;
  - the supervisor's timer rule;
  - two unused imports.
- **One ledger is void:** `s0-window-…121005345Z` (status "crashed"). That was the first driver's `refs`, which I stopped when the review below found its outputs too large to hold. It wrote nothing.

### Verdict, in short

- **The window driver exists and works end to end on the CPU.** `spike/s0_window.py` runs, in one window:
  - (c) at (12, 1);
  - (b) at (12, 1), identity;
  - (c) at (40, 3).

  Each runs twice back to back. Both passes are judged with the existing c and b judges against the frozen bars.
  - **Dry run on the CPU** (`…122948139Z`): every pass passes, with relative difference exactly 0 against the CPU reference at both cells. The (b) loss difference is 0, and pass 2 against pass 1 is exactly 0 everywhere. **That zero is true by construction:** the references and the parts come from the same code on the same CPU. It shows the plumbing runs, not that the driver can fail.
  - **The driver can fail, and it ties to the frozen bars** (`…125107075Z`). The dry run with the bf16 MLP planted, through the window's own pipeline and judge, gives:
    - (c): 132 of 134 failing at (12, 1) and 1,232 of 1,234 at (40, 3), worst 539.417× at both;
    - (b): FAIL, loss 0.07944951…;
    - the same numbers to every printed digit as `s0_redesign`'s own steps and judge (`…121002102Z`).

    So the new reference shards reproduce the reference the bars were calibrated on.
  - **Dry run with a stop at 120 s** (`…123547978Z`): (c) at (12, 1) and (b) finish and pass. (c) at (40, 3) stops after 73 of 249 steps, is saved unfinished, and reads **"not run"**.
- **The cap works on a hung driver.** `spike/s0_supervise.py` is a separate process. At 600 s it:
  1. ends the driver's process group (TERM, then KILL);
  2. waits until no member of the group is left;
  3. takes the GPU lock;
  4. writes evalrun's start stamp and starts the unit;
  5. confirms health.

  Tested with a fake driver that holds the GPU lock, ignores TERM and hangs: KILL is used, then the lock is taken, the stamp written, the unit started and health confirmed.
- **Planted errors outside attention (A).** The bars did not move.

| Planted error | (c) at (12, 1) | (c) at (40, 3) | (b) at (12, 1), identity |
|---|---|---|---|
| MLP down projection run as a bf16 GEMM, every layer | FAIL, 132 of 134, worst 539× the bar | FAIL, 1,232 of 1,234, worst 539× | FAIL: loss 0.079, 9.2× its bar |
| Every RMSNorm's output × (1 + 10⁻³), i.e. its weight scaled | FAIL, 132 of 134, worst 367× | FAIL, 1,232 of 1,234, worst 293× | **pass: loss 1.5×10⁻⁴, 0.018 of its bar. A blind spot of (b).** |
| Control: the same patching, forward unchanged | pass, 0.0 of the bar | pass, 0.0 | pass, loss 0 |

  In (c), the two quantities that pass under both errors are the loss step's own outputs, as with the attention errors. **(c) catches all five planted errors so far except the 10⁻⁵ scale error; (b) catches the attention errors and the bf16 MLP but not the norm scale.** The two checks still cover each other only in part (F-23, F-24).
- **Card time for this window: about 2.4 minutes off,** plus the 20 s restore re-probe. Most of it is the CPU grading the card's outputs while the card is held (D below, F-25).

### What the driver does (note 6, items 1–3)

**Order of a window.** The window runs only as the supervisor's driver; `s0_window.py window` refuses unless its parent is `s0_supervise.py`. The judge comes afterwards, as its own step:

```
python s0_supervise.py --furnace DIR -- python s0_window.py window --furnace DIR --okay "…"
python s0_window.py judge --out window-<stamp>
```

**A deviation from notes 5B and 6.1:** each **step** is run twice back to back, not each whole **pass**.
- The second pass of a step starts from the same uploaded input right after the first, and the two are compared there.
- Two whole passes would need the first pass's outputs kept until the second ends: about 17 GB at (40, 3).
- The repeat measures the same thing, the card's own noise on identical inputs, a few milliseconds apart instead of about 20 s apart. Slow drift across a pass, such as from heat, is not seen.

**Before the card is taken**, all on the CPU:
- **Pins.** `bars.json`, both recorded-state files (`steps-12x1.pt` `f1c62235…`, `steps-40x3.pt` `e68d5605…`) and (b)'s CPU reference (`e2e-12x1-eps0-ref.pt` `1beeb05e…`) must have the SHA-256 the power run used, or the driver refuses. The two steps hashes are the ones the power run's steps ledgers record. Neither `bars.json` nor the (b) reference is hashed in any earlier ledger. Their pins are the files' bytes as they stand, written at 10:23:01Z by the bars run and at 09:06:00Z by `…090546098Z`, and not rewritten since.
- **References.** The CPU reference one-step outputs are precomputed (`refs`) as one shard per step, with a manifest that holds every shard's SHA-256 and the record's. The window refuses unless every shard matches its manifest, the manifest names the pinned record, and the manifest's own SHA-256 is pinned in the driver (`3ee072e1…` and `765d3dbc…`, from `…122739619Z`). The shards are 1.3 GB at (12, 1) and 16.9 GB at (40, 3).
- **Everything else.** The model is loaded, along with the links, the records and (b)'s inputs.

**On the card:**
- The recorded state is uploaded once per cell (47 MB and 200 MB).
- Every step is run twice back to back from the same uploaded input, with every prefix rebuilt on the card from the recorded outputs.
- **Only metrics are kept.** As each step finishes, its two passes come back to the CPU and are compared with that step's reference shard and with each other. Then they are dropped. A (40, 3) pass's full outputs are about 17 GB and are never held.
- (b) gets a fresh copy of the identity links for each pass.

**Saving and verdicts:**
- Each part is saved the moment it finishes. A part stopped by the driver's own deadline is saved as unfinished; a part after that is not run.
- In the judge, a part that is missing, unfinished, or shorter than its bars reads **"not run"**. One with no informative quantity reads **"uninformative"**. Neither ever reads "pass".
- The card's own noise is pass 2 against pass 1, per quantity, both as the largest relative difference and as that over the CPU jitter's (the bar ÷ 10). For (b), it is `compare()` of pass 2 against pass 1.
- The judge runs after the window, as its own step, never while the card is held.

### The hard cap (note 6, item 4)

The supervisor runs the driver in its own process group and holds no GPU memory, so a hung kernel cannot hang it. Every wait in it is bounded, and it ignores TERM and HUP: a closed terminal must not leave the driver uncapped.

The driver also stops itself between steps 300 s after it has taken the card. The rest of the 600 s, which the supervisor counts from the driver's start, pays for `prepare()` before the card, the release, the unit's start (evalrun allows up to 180 s in "activating") and the probes. So the supervisor's KILL is for a driver that cannot stop. The clock changed after the coordinator's review of `e81388a`: see "The driver's stop clock" below.

The supervisor's ledger (`s0-supervise`) records every event. Its status is one of:
- completed (driver exited 0), `driver-exit-N`, or capped-restored;
- `restore-not-confirmed`, `restore-blocked-lock-held`, `restore-refused-unit-failed`, or `driver-unkillable`.

It exits 0 only when the service is confirmed.

Each case is tested:
- **A hung driver** that holds the lock and ignores TERM: KILL, then lock, stamp, start, health; the bench timer resumed.
- **A capped driver whose unit is still active:** nothing is started, and a timer the operator had stopped is left alone.
- **A driver that exits cleanly:** not touched.
- **A driver that left the unit down:** the unit is started.
- **The lock held by another process:** waited for while it is held briefly. If it is held past the limit, nothing is started and the exit is 3.
- **A failed unit:** not started (evalrun refuses one too); left to the operator.
- **A driver that cannot be ended** (as a process stuck in the kernel): nothing is started and the exit is 3.
- **A grandchild in the driver's group:** ended. A zombie is not counted as alive.

### D. Card time, redone (note 6, item 5)

| Item | Time | Basis |
|---|---|---|
| Overhead: stop, model to the card, release, start | 21 s | stage 0's card-off time minus its compute |
| Recorded state upload, about 250 MB | 0.04 s | stage 0's 7 GB/s to the card |
| Compute, two passes each: (c) (12, 1) 2 × 1.7, (b) 2 × 2.5, (c) (40, 3) 2 × 19.7 | 48 s | CPU time × 0.173 (the B70's measured (40, 3) fwd+bwd ratio); the one-step VJP on the B70 is not measured |
| Outputs back to the CPU, 2 × 18.2 GB | about 5 s | assumes the 7 GB/s measured towards the card also holds back; not measured |
| **The CPU grading each step while the card is held** (three float64 metrics + the shard read) | **70 s** | measured here: 0.24 s per (40, 3) step × 249, plus 5.7 s at (12, 1); the shards were in page cache, a cold read adds up to about 9 s |
| **Total** | **about 144 s (2.4 min), up to about 2.6 min with cold shards** | plus the 20 s restore re-probe; well inside the driver's own 300 s stop |

**The grading is half the window.** It could run on the card instead, in fp32: fp32 resolves these relative differences, and it would take a few seconds. But then the device under test would grade itself. **My pick: keep the grading on the CPU, in float64.** The cost is about 70 s of card-off time; the gain is that a card fault cannot hide in its own check. A second way to cut it, overlapping each step's CPU grading with the next step's card compute, would hide up to about 45 s but adds threading to the driver. I have not built it (F-25).

### The driver's stop clock (coordinator review of `e81388a`)

**The finding:** the driver's own 300 s stop counted from before `prepare()`. That meant the pin checks, hashing the 18 GB of reference shards, the model load and the (b) inputs all came out of the card's 300 s. A slow `prepare()` could have stopped (c) at (40, 3) early, and it would read "not run".

**Measured, `prepare()` in a fresh process on the CPU.** The cold runs came after evicting the page cache with `posix_fadvise(DONTNEED)` on all 296 files it reads: the shards, the step records, the pinned files, `cpu-t16.pt` and the model's blobs, 22.6 GiB in all. fincore showed 0.00 GiB of it still resident. During all four runs an F-21 AdamW trajectory (16 threads, nice 19) was running beside it and competing for the CPU, so these are upper-side numbers.

| Run | `prepare()` | Pin checks | Shard hashing | Model load | (b) inputs | Records and the rest | Python and torch import, before it |
|---|---|---|---|---|---|---|---|
| cold 1 | 21.8 s | 0.44 | 18.05 | 1.76 | 0.40 | 1.11 | 2.8 |
| cold 2 | 23.1 s | 0.44 | 17.60 | 2.73 | 0.47 | 1.89 | 2.9 |
| warm 1 | 19.2 s | 0.46 | 14.02 | 2.06 | 0.84 | 1.80 | 3.4 |
| warm 2 | 19.2 s | 0.41 | 14.34 | 1.93 | 0.50 | 2.04 | 3.2 |

Hashing dominates, and it is mostly CPU: the disk reads the shards at about 1 GB/s. A side effect is that hashing leaves the shards in the page cache for the in-window reads.

The device-part times from the CPU dry run (`…122948139Z`) were c-12x1 23 s, b 27 s and c-40x3 226 s. On the card the expected total is about 144 s (table D).

**Against the caps,** counted from the driver's start, which is the supervisor's 600 s:

| Path | Prepare and import | Card | Release, unit start, probes | Total |
|---|---|---|---|---|
| Expected | 26 s | about 144 s | about 21 s overhead and the 20 s re-probe | **about 210 s** |
| Driver's own stop, worst | 26 s | 300 s, plus at most one step (about 1 s) | up to 180 s for the start, 20 s of probes, and the stop and release (part of the 21 s overhead) | **about 530–550 s** |
| Alarm, a step that does not return | 26 s | 330 s | the same | **about 560–575 s**, 25–40 s inside 600 |
| Hung kernel | | | | supervisor KILL at 600 s, as before |

**The change.** The driver's own stop now counts from `measure()`, i.e. once the card is taken: `stop_at = time.time() + DRIVER_STOP_S`. The supervisor's 600 s cap is unchanged and still counts from the driver's start. The window ledger's config now records `prepare_s`.

**One thing beyond the instruction:** `card_window.Window`'s in-process alarm used to be armed for `DRIVER_STOP_S` at the card's entry. With the stop now counted from the same moment, the alarm would fire first. A step running at 300 s would then raise TimeoutError instead of finishing and having its part saved. So the alarm is now `DRIVER_STOP_S + ALARM_MARGIN_S` (30 s). A step is about 1 s, so the own stop always comes first, and the alarm is kept only for a step that does not return. This adds 30 s to the worst alarm path; the table above includes it.

New test: `test_the_drivers_stop_counts_from_the_card_not_from_prepare`. It runs a fake 250 s prepare and a fake card; the stop must be 300 s after the card is taken, `prepare_s` must be in the config, and the alarm must fall after the own stop and inside the cap. Mutants against it: the old clock, the alarm back at the stop, `prepare_s` not logged, and the margin past the cap. All 4 killed.

### Gates

- **Suite:** 141 passed, 1 skipped.
- **Mutation, sized to the diff:** 32 of 32 killed on the window, supervisor and injection guards. That includes the manifest pin, the refusal of an unsupervised window, the timer after a dead driver and the refusal to nest. `phase_judge`'s `max(default=None)` has no test. The first round, at `5a050c0`, left 3 survivors in the supervisor: the lock-wait limit, the start of a unit already active, and the timer resume condition. A second round left 3 more: an unfinished part of full length, an unfinished (b) part, and the zombie filter. Each was closed by a test.
- **Adversarial pass** (a fresh Opus agent, read-only, against `5a050c0`).
  - Fixed, high:
    - **(b) pass 2 reused pass 1's links,** so its gradients added onto pass 1's. Pass 2 would have failed and the card's repeat would have read about 0.5. Each pass now gets a fresh copy, with a test.
    - **The (c) outputs were held whole:** about 17 GB per (40, 3) pass, about 34 GB inside the window and about 55 GB in the judge, on a 60 GB box with the resident service on it. Now only metrics are kept (above).
  - Fixed, medium:
    - the CPU references were not pinned (now a manifest);
    - the supervisor's wait after KILL was unbounded (now bounded, and it starts nothing on an unkillable driver);
    - a window that finished could be killed in its own restore by a 150 s margin (now the driver stops at 300 s and the judge runs after);
    - the tests did not exercise the window's parts and no dry run had been done (now both).
  - Fixed, low:
    - the driver's exit code was ignored;
    - a failed unit would have been started;
    - the bench timer could be restarted after the operator had stopped it (now it is resumed only after a cap);
    - the supervisor could be ended by TERM or HUP;
    - grandchildren were not confirmed gone;
    - a part shorter than its bars could pass;
    - a pass with nothing informative read "pass";
    - nested patching would drop the outer patch;
    - `phase_judge`'s `max()` failed on an empty sequence.
  - Kept, and stated above: the `bars.json` and (b) reference pins are traceable to file times, not to a ledger hash.
- **Advisor review of `144567d`**, all taken:
  - the dry run's zero is by construction, so a planted error now goes through the window pipeline;
  - the timer was left paused after a driver that died (now resumed when the supervisor had to start the unit);
  - the reference manifests were checked only against themselves (now pinned);
  - the cap could be skipped (now a window refuses to run outside the supervisor);
  - the per-step repeat is a deviation (stated above).
- **Reduction pass (diff), on the commits before `6efebc4`:** −2 net lines · 1 duplicate removed (the service probe, now shared by the window's restore and the supervisor) · 2 dead imports removed · 0 protected kept · 0 findings.

### Findings

| # | Finding | Kind | Recommendation | Decision needed |
|---|---|---|---|---|
| F-24 | (b) at identity misses an RMSNorm weight scaled by 1 + 10⁻³ (loss 0.018 of its bar), which (c) catches at both cells (293–367×). With F-23, (b) misses a norm scale and (c) misses a 10⁻⁵ attention scale | method (power) | Keep both in the window. Neither is redundant | with F-22 |
| F-25 | The CPU's float64 grading of each step, while the card is held, is about 70 s of the 2.4 min window: more than the card's own compute | cost | Keep it on the CPU so the card does not grade itself. Overlap it with the next step's compute only if the card-off time matters more | **yes** (the window is Scotty's) |
| F-26 | CPU-only runs opened the card device: every run record called `torch.xpu.is_available()` and `get_device_properties(0)`; the paused F-21 probe held 4 handles on `/dev/dri` during the window. The window's result is unaffected | correction | Fixed in the record code from `f89059f`; closed by `CLEARSYNAPSE_DEVICE=cpu` (architect ruling), which stubs transformers' import-time probe too. **Reopened (about 19:47Z):** a CPU backward pass enumerates the card from C++, past the stub. **Ruled: option 2** (`ZE_AFFINITY_MASK=99`; claim narrowed to no runtime, no card memory, no held handle); option 1 parked ("F-26 reopened" below) | closed (narrowed) |

## The check window (2026-12-22, 15:11 UTC) and a correction: CPU runs opened the card device

### The window

Architect's GO for one window, after Scotty's okay at 14:59:55 UTC ("Run the 3-minute check"). It ran once, at the reviewed head `e81388a`, from a detached worktree, under `s0_supervise.py`. The F-21 queue was paused (SIGSTOP) from 15:11:02.9Z and resumed (SIGCONT) at 15:14:29.3Z. The coordinator has checked and accepted it.

| | |
|---|---|
| Supervisor | exit 0, status `completed`, not capped, driver exit 0 after 182.0 s |
| Unit stopped | 15:11:19.6Z |
| Unit active again | 15:13:45Z, about 146 s (2.4 min) off |
| On the card | 130 s: model to the card 1.4 s, c-12x1 10.8 s, b-12x1 5.8 s, c-40x3 107.7 s |
| Restore probes | the window's own at 15:14:05.660Z, then the supervisor's at 15:14:26.760Z; both: unit active, /health 200 ok, /v1/models 401, confirmed |
| Verdicts | c-12x1 pass ×2 (134 judged, 0 failing); b-12x1 pass ×2 (loss rel 8.7×10⁻⁵ and 1.2×10⁻⁴ against a bar of 8.66×10⁻³); c-40x3 pass ×2 (1,234 judged, 0 failing). Nothing reads "not run" |
| Card repeat (pass 2 against pass 1) | (c): at most 4.7×10⁻⁶ (`out_h`), 1.25× the CPU jitter. (b): R_in.w2's gradient differs by 0.41 between passes, a row the CPU jitter already rates uninformative |
| Ledgers | `s0-supervise-20261222T151104537Z-680134`, `s0-window-20261222T151106344Z-680275` (the window), `s0-window-20261222T151447162Z-684505` (the judge); all clean at `e81388a` |

### F-26: the CPU runs opened the card device

**I claimed above that the card was "not touched" by the CPU-only work. That was wrong.** Every run record (`common._env`, from the start of SYN-WO-1000) called `torch.xpu.is_available()` and `torch.xpu.get_device_properties(0)`. That includes every CPU-only run. During the window, the paused F-21 probe process (pid 676649) held 4 handles on the card device (`/dev/dri`).

- **It did not affect the window's result.** That process was stopped throughout, held no card memory the window needed, and computed nothing on the card. All six passes pass against the frozen bars, and the restore was confirmed twice.
- **It is fixed from `f89059f`** (the commit after `d522370`). A run's record now asks about the card only if the run has itself started the XPU runtime. It checks with `torch.xpu.is_initialized()`, which reads a Python flag and opens nothing. A CPU-only record now says `"xpu_device": "not queried: this run did not use the card"`.
- **Test:** `test_a_cpu_only_run_record_never_touches_the_card` replaces `torch.xpu` with an object that records any use but that flag, then writes a CPU run's record. A broad `except` in the record code cannot swallow the failure. A second test checks that a run that did use the card still names it. One mutant (probe whenever `is_available()`, the old condition) is killed: 2 tests fail.
- **Which F-21 runs used the old code:** all of them up to this commit. That is every `f21-…` ledger from `…130058175Z` through the probe of the AdamW 5×10⁻⁴ trajectory (`…150652108Z-676649`), plus the line runs (`s0-redesign-…` from queue 1) and the radius phase. The runs that start after this commit use the fixed record: the useful-step test, the (40, 3) trajectory and its probe, and both SGD trajectories and their probes. The running study was not restarted.
- **Not fixed, outside the record code: transformers also asks.** `transformers/masking_utils.py` (line 38) calls `torch.xpu.is_available()` when it is imported, in every run that loads the model. I found it with a CPU run in which every torch.xpu entry point was a stand-in that only logged its caller, so nothing reached the card. The record probe and this import were the only two calls into torch.xpu in a model load and forward. I have not established which of the two opened the 4 handles: finding out would mean touching the card again. To keep a CPU run off the card entirely, the run would have to declare itself CPU-only before transformers is imported, e.g. `CLEARSYNAPSE_DEVICE=cpu` making `common` stub `torch.xpu.is_available` to False. That patches torch for the whole process, so it is your call, not done here.

### F-26: `CLEARSYNAPSE_DEVICE=cpu` (architect ruling); reopened, see "F-26 reopened" below

- **What it does.** When `CLEARSYNAPSE_DEVICE=cpu` is set, `common` reports the card absent before transformers is imported (`torch.xpu.is_available` returns False, `device_count` returns 0). Anything that would start the XPU runtime then raises `RuntimeError("CLEARSYNAPSE_DEVICE=cpu: this run is CPU-only and may not use the card (torch.xpu)")` instead of opening `/dev/dri`. That covers `.to("xpu")`, `torch.xpu.synchronize`, `get_device_properties` and the rest, which all go through `torch.xpu._lazy_init`.
- **Unset: today's behaviour.** The window driver is unchanged.
- **Import order.** `common` refuses to start (SystemExit) if transformers' `masking_utils` was imported before it, because by then the card has already been asked. `s0_redesign.py` imported transformers first, so it now imports `common` first. No other entry script did.
- **Test:** `tests/test_cpu_only.py`. A fresh process first blocks torch's own way to the card: Level Zero discovery, the device count and the runtime's init. Then, with the variable set, it imports `common` and `s0_redesign` (so transformers' `masking_utils` too), writes a run record, and tries three card uses. The check: no `/dev/dri` handle in `/proc/self/fd` (0), `is_available()` False, the record says "not queried", and all three card uses raise the clear error. A second test checks that unset changes nothing.
- **Mutant** (the guard switched off): killed. Its failure also answers what my earlier fix left open. Without the guard, importing transformers reaches Level Zero device discovery (`torch.xpu._device_count_zes`), the code that enumerates the card. So the old handles most likely came from there as well as from the record probe. That is an inference: no run was made to touch the card to confirm it.
- **Which runs started with it.** From now on, every CPU-only queue and script I start sets the variable. The runner (`q.sh`) sets it, so every F-21 queue item that starts after this commit has it. Each run's record shows it under `env.CLEARSYNAPSE_DEVICE`, because the record keeps every `CLEARSYNAPSE_*` variable. The exact list is in the F-21 section when the study ends. The running study was not restarted.
- **Three of my CPU processes asked for the card after the guard (2026-12-22, about 19:38Z).**
  - These were a bare `pytest -q -x` and two `pytest --co` runs from the repo root, each with `CLEARSYNAPSE_DEVICE=cpu`. All three stopped at collection on the guard ("transformers was imported before common, so it has already asked for the card").
  - Run from the root, pytest also collects the fenced `experiments/rung1_nl_vs_latent/test_a_v4.py`, which imports transformers before anything imports `common`. So transformers' import-time `torch.xpu.is_available()` ran unstubbed, in each process for a second or two.
  - Whether a `/dev/dri` handle opened was not measured.
  - The suite is `pytest tests` (as in every count in this file). From the root the guard stops the run, as designed.
- **A fourth one, and the gap behind all four (about 19:43Z).** Running `tests/test_stabilizer.py` and `tests/test_stage0_compare.py` on their own, with the variable set, also stopped on the guard.
  - `test_stabilizer.py` imports transformers before `common`.
  - `test_xpu_attn.py` and `test_pinned_prefill.py` import transformers and never import `common`. On their own they would ask the card silently.
  - `pytest tests` hid this, because `test_card_window` imports `common` first.
  - **Fix:** `tests/conftest.py` imports `common` first whenever `CLEARSYNAPSE_DEVICE=cpu` is set, so any test file collects CPU-only.
  - **Test:** `test_cpu_only.py::test_any_test_file_alone_collects_cpu_only`. In a child process with the card's discovery poisoned, it collects those four files with the variable set.
  - **Mutant** (the conftest switched off): killed. The child reached Level Zero discovery.
  - With the variable: `pytest tests` gives 154 passed, 2 skipped. `tests/test_stabilizer.py` alone gives 10 passed, 1 skipped, and `tests/test_stage0_compare.py` alone gives 10 passed.
  - Separately, the F-21 checking agent read saved tensors with `CLEARSYNAPSE_DEVICE=cpu` set, but it imported only torch, not `common`, so the stub was not installed. Whether a plain `import torch` touches the card was not tested. That is the agent's own account.

### F-26 reopened: a CPU backward pass opens the card's device (measured about 19:47Z)

**The guard does not keep a CPU run off `/dev/dri` once the run does a backward pass. My "closed" above was wrong.**

**What I measured.** In each case the process had `CLEARSYNAPSE_DEVICE=cpu` and had imported `common`. I counted `/dev/dri` entries in `/proc/self/fd`.
- **Imports and the CPU tests open nothing.** After `import torch`, `common` and `transformers.masking_utils`: 0 handles. The same at the end of running `test_stage0_compare.py` or `test_pinned_prefill.py`.
- **A backward pass opens 4.** At the end of `test_stabilizer.py` and of `test_xpu_attn.py::test_gradients_equal_eager` (the only test there with a backward), 4 handles are open. Running the whole suite ends with 4 too.
  - The smallest case: `x = torch.ones(3, requires_grad=True); (x * 2).sum().backward()`. That gives 0 handles before the backward and 4 after.
  - Throughout, `torch.xpu.is_initialized()` stays False and the stub's error never fires.
- **Why:** with this torch build (2.14.1+xpu), autograd's first backward counts the devices of every backend it knows, from C++. That call goes to the oneAPI runtime directly, so the Python-level stub cannot intercept it.
- **strace** (open and openat), same snippet:
  - Without help, the process opens the render nodes of both GPUs (`pci-0000:00:02.0`, the iGPU, and `pci-0000:04:00.0`, the B70) 20 times, and keeps 4 open.

**Two environment variables I tried:**
- `ZE_AFFINITY_MASK=99` (no such device): 0 handles at the end, but strace shows 12 opens. The runtime still opens both render nodes to enumerate them, then closes them.
- `ONEAPI_DEVICE_SELECTOR=opencl:cpu`: 2 handles at the end.
- So no variable I tried keeps the process off the card.

**What this means.**
- **The F-21 runs.** Every run since the guard that does a backward opened the card's render node despite the variable. That is the useful-step test, the (40, 3) trajectories and probes, and the SGD trajectories and probes.
- **My earlier "0 handles" check was wrong.** I counted 0 on the useful-step run 60 s in, before its first backward, so it proved nothing.
- **The F-26 test (`test_a_cpu_only_run_opens_no_card_handle…`)** passes because its child process never runs a backward. Its claim is true only for runs without a backward.
- **What is not affected.** Neither the earlier runs nor these started the XPU runtime, took the card's memory, or touched `furnace-inference`. This is device enumeration through a render node, the same as the 4 handles the paused probe held during the check window, which had no effect on that window.

**Options; this needs a ruling, so I have not changed any code.**
1. **A CPU-only torch build for CPU runs**, in a second venv under `~/clearsynapse-run/`, selected by `q.sh` and the test runner.
   - It is the only route I found where the card's device is never opened.
   - It costs an install from the network and a second set of versions to keep in step. Each ledger records its packages, so runs stay traceable.
2. **`ZE_AFFINITY_MASK=99` in the runner and set by `common`.** No handle is held, but the render nodes are still opened briefly to enumerate.
3. **Accept enumeration.** Narrow the ruling to "no XPU runtime and no card memory", and fix the F-26 test's claim to say so.

**My pick: 1.** It is the only option that meets the ruling as written. Until the architect rules, I will start no CPU run that does a backward.

**Ruling (architect, after Scotty's go at 19:51Z for CPU work): option 2 now, option 1 parked.**

**The claim, narrowed.** With `CLEARSYNAPSE_DEVICE=cpu`, a run:
- starts no XPU runtime (`torch.xpu.is_initialized()` stays False);
- takes no card memory;
- holds no handle on `/dev/dri`.

It does **not** "never open the card": the runtime still opens and closes the render nodes to enumerate them. The comment in `common`, the F-26 tests' docstring, and the first test's name (`…holds_no_card_handle…`, was `…opens_no_card_handle…`) now say exactly that.

**The mask is set in three places:**
- **`common`:** `os.environ.setdefault("ZE_AFFINITY_MASK", "99")` whenever the variable is set, before it imports torch. Level Zero reads the mask at enumeration, so it also works when torch was imported first, as in `f21`, `s0_redesign` and `r2_stage0`. Measured: 0 handles held after a backward.
- **The runner (`q.sh`):** it sets the mask, from 19:56Z.
- **The test runs:** they get it through `tests/conftest.py`, which imports `common`.

Each ledger now records `ZE_AFFINITY_MASK` under `env`.

**Test.** `test_cpu_only.py::test_a_cpu_backward_under_the_variable_ends_holding_no_card_handle`. A child process with the variable set and no mask inherited imports torch before `common` (`f21`'s order), then runs one backward. It must end with the mask at 99, 0 handles, the runtime not started, and the right gradient.
- **Mutant** (the `setdefault` removed): killed. The child ended holding 4 handles.

**Suite** (`pytest tests`, with the variable): 155 passed, 2 skipped.

**Backlog: option 1, a CPU-only torch build for CPU runs.** It is parked. A second torch build would confound option A's comparison with the F-21 runs, which were made on this build (2.14.1+xpu). Take it up when no comparison with this build's runs is pending.

## F-21: the reproducibility radius, candidate schedules, and whether the gradient is useful (CPU only, 2026-12-22)

Architect notes 4 and 5. All CPU, under `nice -n 19` in a 32 GiB capped scope, 16 threads. No card, no training kept: every trained link state stays in `~/clearsynapse-run/`, outside git. Budget: about 8 hours of wall time (one 16-thread job at a time), hard stop at 9 h, from 13:00:56Z. Used: about 6.5 hours (13:00–19:30Z), including the 3.5-minute pause for the check window.

Rules fixed before any result was read (in `f21.py` from `e81388a`, and in my note to the architect):
- **Radius:** the Frobenius distance from identity, per link, at which the median pairwise jitter-seed cosine of that link's gradient first falls below 0.9. It is reported as a bracket (last point at or above, first point below), with n and the sign-flip count.
- **SGD step sizes:** lr = R/20 and 0.1·R/20, with R = 0.028982, the low end of the (12, 1) R_in bracket. With the clip always active (global norm 1.0), an SGD step moves exactly lr in Frobenius distance.
- **Held-out items:** `synth_items(2, 4)`, the same four throughout. Jitter is σ = 5×10⁻⁷ static weight jitter (the B70-sized one from `s0_redesign`).

### Verdict, in short

- **The question as asked: no schedule stays inside the radius long enough to move the loss.**
  - Every AdamW and SGD schedule fails the rule after its first or second step.
  - Even SGD at 1.4×10⁻⁴ per step does: after one step, at 1.4×10⁻⁴ from identity, 200 times inside the line's bracket, R_in's gradient already flips sign by seed. It flips at 19 of the 20 states.
  - No small-step schedule clearly moved held-out loss beyond the jitter noise (about 1.0–1.2 on the four-item mean).
    - The best end values are 1.6–2.1 below the start, about 1.3–2.1σ, and none moves monotonically.
    - That is a judgement on one path each, with four items.
  - So along a trajectory there is no usable radius: one step is enough to reach the failing states.
- **What the failure is: R_in's gradient keeps its axis but loses its sign.**
  - Within about 0.07 of identity (the SGD and AdamW 5×10⁻⁶ probes), the seeds agree on the axis (|cos| ≥ 0.85 in every state, usually ≥ 0.99), but the sign depends on rounding.
  - Further out, the axis goes too: |cos| drops to 0.43 in the 5×10⁻⁵ probe and to 0.30 in the 5×10⁻⁴ one.
  - At identity itself, 1 seed in 10 flips (9 of 45 pairs). One step along the gradient makes flips the rule rather than the exception.
  - Under the rule's n = 4, a single flipped run sets the median to about 0.
  - My reading is that the gradient sits at the bottom of a very narrow valley along that axis. This is a hypothesis, not measured. It fits three things measured here: SGD's distance going back and forth (0.0027 → 0.0018), the step that overshoots its prediction by 20×, and −g lowering the loss too.
- **Outside the question:** AdamW at §1's lr 5×10⁻⁴ left identity at once and lowered held-out loss from 8.51 to 1.34 in 20 steps. From step 8 on, its gradients reproduce across jitter seeds (cosine ≥ 0.9999).
  - That is one path, at (12, 1) only, on teacher-forced loss over four items.
- **(40, 3) became non-finite within two steps at both lrs tried** (AdamW, one path each).
  - AdamW 5×10⁻⁴ gives a non-finite gradient after one step.
  - AdamW 5×10⁻⁶ gives one after two steps, at 0.018 from identity. Its gradient norm went 3.4×10⁵ → 3.0×10⁶ → non-finite.
- **Is the steady gradient useful?**
  - On the training item, only near identity (ε = 0 and 10⁻⁵), and not linearly: the step overshoots its first-order prediction by up to 20×, and −g lowers the loss too. Further out, a full step can raise it.
  - On held-out loss, no effect can be detected. At identity, the jitter alone gives one held-out item's loss a standard deviation of up to 2.6 (over 3 models).
- **Growth per chained step, while the perturbation is still small, is above 1 everywhere measured** (1.37–2.70), at identity and off it. Fewer hops do not bring it below 1, and neither does the non-expanding constraint.
- **float64 does not remove it.** With fp64 and the same jitter, the gradient flips sign across seeds at 10⁻³ just as fp32 does. Only with jitter shrunk to 10⁻¹² does it reproduce. The chain amplifies a perturbation of the B70's size whatever the arithmetic.

### 1. The radius along the line (`f21-20261222T143306722Z-664869`)

The source is the line runs' saved gradients, identity + ε·N(0,1) with generator seed 1. That is 10 jitter seeds at (12, 1) and 3–4 at (40, 3).

**The radius pools gradients from five commits.**
- At (12, 1), ε = 0: seeds 0–3 at `367cf88` (`s0-redesign-20261222T090546098Z`) and seeds 4–9 at `c4573cc` (`…101211763Z`).
- At (12, 1), ε = 10⁻³: all seeds at `367cf88` (`…090842884Z`).
- At (40, 3), ε = 0 and 10⁻³: `0cdac0b` (`…091635748Z`) and `c4573cc`.
- At 10⁻⁵, 10⁻⁴ and 3×10⁻⁴: seeds 0–2 at (12, 1), and (40, 3) at 10⁻⁵, are clean runs at `880568a` (`…113305012Z`, `…114652616Z`, `…114809784Z`, `…114956305Z`).
- The rest are runs at `e81388a` (`…132753389Z` through `…135810384Z`).

**Why the pooled gradients are comparable.** For the reference and the jitter seeds, the e2e code path does the same arithmetic at all five commits:
- `367cf88` → `0cdac0b` changed tests only.
- `0cdac0b` → `c4573cc` added a `gc` before reloading the model, plus a docstring.
- `c4573cc` and `880568a` → `e81388a` changed only how injected variants run (`attn_for()` and `injected()` are no-ops for the reference and seeds).

**The dirty flags.** The "dirty" flags on `…090842884Z` and `…091635748Z` are F-20: their code hash `d313147…` equals the clean `…090546098Z`'s. The one truly dirty run used here, at `880568a` (3×10⁻⁵ at (12, 1)), and the crashed (40, 3) 10⁻⁴ run were rerun in full at `e81388a`, and their saved gradients were overwritten.

| Cell | Link | Bracket (distance) | n | Sign flips at the first point below |
|---|---|---|---|---|
| (12, 1) | R_in | (0.029, 0.087] | 10 | 24 of 45 pairs |
| (12, 1) | r_out_sr | (0.035, 0.106] | 10 | 4 of 45 |
| (12, 1) | r_out_rs | none: its gradient is zero at one round | – | – |
| (40, 3) | R_in | (0.029, 0.087]: the gradient is non-finite at 0.087 | 3 | – |
| (40, 3) | r_out_sr | (0.035, 0.106] | 3 | 2 of 3 |
| (40, 3) | r_out_rs | (0.035, 0.106] | 3 | 2 of 3 |

**A bracket is the most this line supports; agreement is not a function of distance.**
- At (12, 1), R_in agrees in axis (|cos| ≥ 0.987 everywhere) but flips sign by seed: 9 of 45 pairs at identity, 0 at 0.029, 24 at 0.087, 21 at 0.29, **0 at 0.87** (both links, cos ≥ 0.9997), then 25 at 2.9.
- The median sits on whichever sign the majority of seeds took.
- So the "radius" is the first failing point of a pattern of patches, not the edge of a single safe ball.

### 2. Candidate schedules from identity at (12, 1)

Each trajectory runs 20 steps on `synth_items(1, n)`, one clipped episode per step, from the clean model, with held-out loss every 5 steps. Its probe then takes every saved state and computes the link gradient on the stage 0 item, under the clean model and 3 jitter seeds (n = 4, 6 pairs).

**Noise floor.** At identity, jitter alone moves the four held-out losses by a standard deviation of 1.15, 2.26, 0.11 and 2.58 (useful-step ledger). Measured directly, the four-item mean under the three models (clean, seeds 1 and 2) is 8.51, 8.19 and 6.22. That is a jitter spread of about 1.0 (population) to 1.2 (n − 1). It is larger than the 0.9 that independent items would give, because the items move together.

| Schedule | First state below 0.9 (link, distance) | Held-out loss at steps 0 / 5 / 10 / 15 / 20 | Reproducible states after that | Ledgers (traj, probe) |
|---|---|---|---|---|
| AdamW 5×10⁻⁶ | r_out_sr at step 1 (0.013); R_in at step 2 (0.019) | 8.51 / 7.56 / 6.82 / 7.85 / 6.90 | none in full; R_in alone at step 7 (r_out_sr 0.894) | `…140651140Z-659131`, `…141311270Z-660489` |
| AdamW 5×10⁻⁵ | r_out_sr at step 1 (0.130); R_in at step 2 (0.159) | 8.51 / 8.61 / 6.17 / 7.51 / 6.39 | none in full; R_in at steps 1 and 7, r_out_sr at step 4 | `…143328022Z-664930`, `…144007740Z-665863` |
| AdamW 5×10⁻⁴ | both at step 1 (1.02, 1.30) | 8.51 / 3.53 / 3.38 / 2.69 / **1.34** | steps 3–4 and **8–20** | `…150016475Z-672068`, `…150652108Z-676649` |
| SGD lr = R/20 = 1.449×10⁻³ | both at step 1: R_in at 0.0014; r_out_sr at 6×10⁻⁶ (the clipped step goes almost all to R_in) | 8.51 / 8.72 / 7.13 / 5.58 / 7.74 | R_in flips by seed at 13 of 20 states | `…180200784Z-1152267`, `…180822097Z-1153957` |
| SGD lr = 0.1·R/20 = 1.449×10⁻⁴ | both at step 1: R_in at 0.00014 | 8.51 / 7.78 / 8.17 / 7.50 / 7.89 | R_in flips by seed at 19 of 20 states | `…182844253Z-1158460`, `…183505902Z-1159907` |

- **5×10⁻⁶ and 5×10⁻⁵, and both SGD steps**, end 0.6–2.1 below the start, but not monotonically. The larger SGD step dips to 5.58 at step 15 (about 2.5–3σ) and goes back to 7.74. The best end value (5×10⁻⁵: 6.39) is about 1.8–2.1σ below the start. With one path each and four items, I don't count any of them as moving the loss; that is a judgement, not a test.
- **SGD barely leaves identity.** After 20 steps the larger step is 0.005 from identity and the smaller one 0.0005, against 20 × lr = 0.029 and 0.0029 if every step went the same way. The steps keep reversing, and the stage 0 item's loss jumps between 4.9 and 11.8 from one state to the next.
- **5×10⁻⁴.** At steps 8–20 the four runs' gradients agree with cosine ≥ 0.99993 and a norm ratio of at most 1.03. Their losses differ only around the fourth or fifth decimal: the jitter is applied, and its effect does not grow along the chain.
  - It did not re-enter a failing state in the 13 probed states from step 8 to step 20.
  - The training loss fell from 9.76 to between 1.67 and 4.41 over steps 8–20.
  - The line agrees: at 0.87 from identity (ε = 3×10⁻⁴) both links reproduce with cos ≥ 0.9997.
- **What this does not show** (the limits on the 5×10⁻⁴ result):
  - *One path.* At steps 1, 2, 5, 6 and 7 the gradient fails the rule (by sign flips, except R_in at step 6, whose median is 0.78), so a run under different rounding would take a different path. Whether that path also lands somewhere reproducible with a low loss is untested: `traj` has no jitter-seed option.
  - *Loss is not "works".* 1.34 is teacher-forced loss on four items. There is no free-running decode.
  - *"Contracts" is an inference.* Agreement to 10⁻⁵ with equal norms could also mean the links have collapsed, so that the chain no longer depends on its input. Telling these apart needs `growth` run on the saved step-20 state, which takes a code change; it was not run.
  - *(12, 1) only.* At (40, 3), one AdamW 5×10⁻⁴ step (distance 1.02) gives a non-finite gradient: the largest hop norm is 4.2×10³⁴. The run stopped there (`…173730341Z-1145779`; probe `…174423399Z-1147311`, R_in non-finite, r_out_sr median 0.15).
- **(40, 3) at a small step (AdamW 5×10⁻⁶, 3 steps; added to cover note 4's (40, 3) trajectory).**
  - After step 1 (0.010 from identity), R_in is reproducible (median 1.000, no flips) and r_out_sr is not (median 0.46).
  - At step 2 (0.018) the gradient is non-finite for every run, and the trajectory stopped.
  - So for R_in the (40, 3) trajectory radius is between 0.010 and 0.018, bounded by overflow rather than by sign flips. For r_out_sr it is below 0.0095: it already fails at step 1. Held-out loss was read only at step 0 (8.50).
  - Ledgers: `…185528213Z-1163783` (trajectory), `…190427463Z-1166021` (probe).

### 3. Is the steady gradient useful? (`f21-20261222T153111394Z-695173`)

The points are on the line at (12, 1): ε = 0, 10⁻⁵, 3×10⁻⁵, 10⁻⁴, 3×10⁻⁴, 10⁻³. From each, the run steps c/|g_ref| (c = 0.1 and 1, so the first-order loss change is −c) along six directions:
- the full gradient of the clean model, and of jitter seed 0;
- the truncated (K = 13) gradient of both;
- −g;
- a random direction.

It scores each step on the stage 0 item and on the held-out mean, under the clean model and jitter seeds 1 and 2.

- **Held-out: no measurable use.** No direction separates from the random one at any point.
  - At identity, a random step changes the held-out mean by +0.83 on average over the three models, and the clean gradient step by −0.18 to +0.08.
  - The jitter-only spread is larger than either.
  - Four held-out items cannot detect an effect of this size.
- **Training item: the step works only near identity, and not as a linear model predicts.**
  - At ε = 0, c = 0.1, the full-gradient step lowers it by 1.2–2.1 where −0.1 was predicted. At 10⁻⁵ it lowers it by 0.25–0.28 (c = 0.1) and 0.9–5.7 (c = 1).
  - Further out it fails: at 3×10⁻⁵, c = 1, it raises the loss by about 1.0–1.1 (−1 predicted); at 10⁻⁴, c = 1, it moves by −0.01 to −0.25.
  - −g also lowers it: by 0.6 at ε = 0, c = 1, and by 2.7 at 10⁻⁵, c = 1.
  - At 3×10⁻⁴ the c = 0.1 step matches its prediction (−0.087 against −0.1), and c = 1 overshoots into a rise (+0.39).
  - At 3×10⁻⁵, seed 0's gradient points opposite to the clean one: its predicted change is +0.1.
- **The truncated gradient (K = 13) points almost at right angles to the full one.**
  - Its cosine with the full gradient, read from the predicted change (−pred/c), is between −0.08 and +0.13 at every ε. That is over all links together: for r_out_sr, the last 13 steps carry its whole gradient.
  - At 3×10⁻⁴ its realised change matches the prediction and the seeds agree (−0.10 realised against −0.126 predicted).
  - Elsewhere at c = 1 it does not (at identity: −0.105 realised against +0.082 predicted).

### 4. Growth per chained step (`growth`, forward only)

The run perturbs the first inner-link output by δ = 10⁻⁴ (relative, in a fixed direction) and reads the relative difference at every later hop. "Growth" is the geometric mean ratio per sender step in round 1. The arrows show the relative difference at the first hop → at the last.

| Run | ε = 0 | ε = 10⁻⁴ | ε = 10⁻³ | Ledger |
|---|---|---|---|---|
| (12, 1) fp32 | 1.82 (1.4×10⁻⁵ → 0.019) | 1.51 (→ 0.054) | 2.57 (→ 1.29) | `…132103420Z-645962` |
| (12, 1), non-expanding link | 1.82 | 1.44 (→ 0.0063) | 1.87 (→ 0.50) | `…132136206Z-646249` |
| m = 4, one round | 2.33 | – | 2.70 | `…132210122Z-646448` |
| m = 40, one round | 1.37 | – | 2.57 | `…132223658Z-646610` |
| (40, 3) | 1.37 | 1.52 (→ 0.24) | 2.57 (→ 1.23) | `…132318606Z-646784` |
| (12, 1) fp64 | 1.78 (→ 0.0074) | – | 2.22 (→ 0.88) | `…132711562Z-647809` |

- **The window.** Growth is the geometric mean over the sender's first-round steps while the relative difference is still below 10⁻² (the linear regime). That is 3 steps for m = 4 at both ε. For the longer chains it is 11 steps for (12, 1) and 19 for m = 40 and (40, 3) at ε = 0, and 5–9 at 10⁻³. After it the ratios hover near 1. At 10⁻³ the difference settles near 1 relative, which is saturation, not stability.
- **Fewer hops only cap the total.** Every window's mean is above 1. Comparing m = 4 with m = 40 per step mixes windows of 3 and 19 steps, so it says nothing about which grows faster.
- **The non-expanding constraint** bounds each inner link's Jacobian. That cuts the off-identity growth (2.57 → 1.87 at 10⁻³) but leaves it above 1. The expansion comes from the frozen base model between the links, not only from the links.

### 5. One float64 reference at (12, 1) (`f21-20261222T130250444Z-639801`)

End to end in float64, with every hard fp32 cast lifted (RoPE's cos and sin stay fp32-computed constants), for the reference and 3 jitter seeds at each σ. The table gives the median pairwise cosine of each link's gradient over those 4 runs (6 pairs).

The ledger holds the losses. I computed the cosines afterwards from the run's saved gradients (in `~/clearsynapse-run/f21/`, outside git), so they are not in a ledger. The script is saved beside the tensors as `~/clearsynapse-run/f21/fp64_cos.py`. It imports `f21`, so run it from `spike/` with `CLEARSYNAPSE_DEVICE=cpu`. Its first run predates that guard, so like every run before `e778434` it asked for the card.

| ε | σ = 5×10⁻⁷ | σ = 6×10⁻⁸ | σ = 10⁻¹² |
|---|---|---|---|
| 0 | R_in 0.949, r_out_sr 0.740 | 1.0000, 0.9992 | 1.0, 1.0 |
| 10⁻³ | R_in −0.00001 (3 negative pairs), r_out_sr 0.054 | −0.99998 (4 negative pairs), −0.31 | 1.0000, 0.9997 |

**Better arithmetic does not fix it.**
- fp64 with a B70-sized perturbation fails at 10⁻³ as fp32 does.
- The gradient becomes reproducible only when the perturbation shrinks to 10⁻¹².
- σ = 5×10⁻⁷ is far above fp64's own rounding, so this does not isolate rounding as such. It shows that the chain amplifies a perturbation of the size the B70's rounding produces, in any precision.

### 6. Options for Scotty

**A. Train at §1's lr (AdamW 5×10⁻⁴) and gate on the seed cosine.**
- *What it trains:* the links at (12, 1) only, moving fast away from identity.
- *Costs:* the first test needs no card. A 20-step (12, 1) trajectory took about 6.5 minutes here (16 threads), so three replicates under different jitter seeds take about 20 minutes. That needs one small change: `traj` gets a jitter-seed option. Add a free-running decode on the held-out items. Card time for training follows only if those pass, with a seed-cosine check every few steps (one extra backward per jitter seed).
- *What it teaches:* whether the reproducible patch that this run found is where training usually ends up, and whether the loss drop decodes.
- *What it gives up:* (40, 3), which overflows at both lrs tried, and any guarantee along the way. Steps 1, 2 and 5–7 fail the rule, so each run's path is set by its rounding.

**B. Re-shape the chain before training: a contracting link or fewer hops, then measure again.** This is the only option that reaches (40, 3).
- *What it trains:* nothing yet. It is a design change, followed by this same CPU study.
- *Costs:* a code change and about another day of CPU measurement. It also departs from the paper's architecture.
- *What it teaches:* whether growth per step can be brought to 1 or below. The current non-expanding cap does not get there, because the base model expands too.
- *What it gives up:* time, and fidelity to the RecursiveLink design it was built to test.

**C. Train the truncated (K = 13) gradient only.**
- *What it trains:* the last 13 steps' credit only.
- *Costs:* the same as A, with less backward memory.
- *What it teaches:* whether a reliable but short-sighted signal can move held-out loss at all.
- *What it gives up:* most of the chain's credit assignment. The truncated gradient points almost at right angles to the full one, so it may learn something other than what the recursion is for.

**My pick: A, at (12, 1) only, starting with the three jittered CPU replicates and a decode check.** The one run that moved the loss left the failing states by step 8 and stayed reproducible through step 20; finding out whether that holds costs about 20 CPU-minutes. (40, 3) waits for B either way.

**What says stop:** any of these ends A and moves to B.
- The three jittered runs disagree on held-out loss at step 20 by more than the jitter-only spread (about 1.0–1.2).
- Any run has not returned to a median seed cosine of 0.9 or above by step 10.
- Any gradient is non-finite.
- The trained links decode no better than identity on the held-out items.

### 7. Which runs used which code

- **Old record code** (`common._env` probed the card; `CLEARSYNAPSE_DEVICE` not set). Every F-21 ledger from `f21-20261222T130058175Z` through `f21-20261222T150652108Z-676649`, the radius phase `…143306722Z-664869`, and the line runs `s0-redesign-20261222T132753389Z` through `…135810384Z-657611`. Their records name the card (`env.xpu_device`).
- **Started with `CLEARSYNAPSE_DEVICE=cpu`** (record says "not queried"):
  - `f21-20261222T153111394Z-695173` (useful)
  - `…173730341Z-1145779` and `…174423399Z-1147311` ((40, 3) AdamW 5×10⁻⁴)
  - `…180200784Z-1152267`, `…180822097Z-1153957`, `…182844253Z-1158460` and `…183505902Z-1159907` (SGD)
  - `…185528213Z-1163783` and `…190427463Z-1166021` ((40, 3) AdamW 5×10⁻⁶)
  - All are clean at `e778434`. Each record shows `env.CLEARSYNAPSE_DEVICE = cpu` and `xpu_device = "not queried"`.
- **Void, committed for completeness:**
  - `f21-20261222T130058175Z-638810`: the first fp64 run (at `3ce5199`). It died before its final write, so its status is still "started". It was rerun at `4c3a35d` as `…130250444Z-639801`.
  - `f21-traj-20261222T113412211Z-558539`: crashed, dirty tree.
  - `s0-redesign-20261222T113834394Z-558854`: dirty tree.
  - `s0-redesign-20261222T115951488Z-578361`: crashed, dirty tree.
  - The clean `s0-redesign-…T113305012Z`, `…T114652616Z`, `…T114809784Z` and `…T114956305Z` ledgers are line runs at `880568a` that the radius uses (section 1).

### Gates (F-21 write-up)

- **Adversarial pass.** A fresh agent checked every number, id, status and claim in this section against the ledgers.
  - It found 9 wrong and 11 overstated claims, and about 95 that checked out.
  - All of them were corrected before the commit: the pooled commits, the window of the growth mean, the training-item and truncated-gradient claims, the counts of reproducible states, and wording that was too strong.
  - The corrected text was not checked again independently.
  - A second review then corrected the noise floor (0.9 → 1.0–1.2) and the (40, 3) radius (R_in only).
- **Reduction pass (diff, prose): nothing to remove · 0 duplicates removed · 0 dead paths · 1 duplicate kept, reported below.**
  - The list of F-21 runs on the old record code is both here (section 7) and in the F-26 note above.
  - That note is the record the architect asked for, so I left both. Whether to cut one is the architect's call.
- **Mutation:** the write-up itself adds no guard. The conftest guard added afterwards was mutation-checked once (killed).
- **Tests:** `pytest tests` with `CLEARSYNAPSE_DEVICE=cpu`: 154 passed, 2 skipped, with the conftest fix and its test (F-26 note above). I did not rerun the unset count, because its "unset" test asks for the card.

## Option A, CPU part: the code, for review before any run (architect ruling after Scotty's go at 19:51Z)

**Nothing has run on the real model.** The new code has run only in the test suite, on the tiny Granite and on synthetic ledgers. The plan, once reviewed: (12, 1), AdamW 5×10⁻⁴, 20 steps, jitter seeds 0, 1 and 2, then `astop`.

**What was added to `f21.py`:**
- **`traj --jitter-seed S`.** Before step 0, the model and the identity start links are jittered once, as `s0_redesign.jitter(model, links, S)`. This uses the split form already tested equal to it, so a seed means what it meant on the line.
  - Without a seed, the start, the training path and the tag are unchanged (tested); with one, the tag gets `-jS`.
  - The items are the same for every replicate (`synth_items(1, 20)`), so only the rounding differs.
  - Distances are measured from the unjittered identity.
- **A decode at the end of every completed `traj`.**
  - Greedy, free-running, through `episode(decode_max=8, eos=tokenizer eos)`: 8 is q5's `MAXANS`.
  - On the four held-out items, `synth_items(2, 4)`.
  - Run twice: with the trained links, and with the start links (`state-0`, the replicate's own jittered identity).
  - Under the run's own model, scored by `common.first_int == gold`.
  - Each item's decoded text is stored, so identical texts across items, a direct sign of collapse, are visible.
- **`probe --states 10,20`** probes only those saved states.
- **`growth --state FILE,...`** measures saved link states instead of the ε line, and records each file's sha256.
- **`astop --traj ID,ID,ID --probe ID,ID,ID`** reads the replicates' ledgers by run id. It refuses mismatched tags, a dirty tree, different code hashes across the replicates, or a repeated seed. It writes the rules and the verdict into its own ledger.

**The stop rules (`stop_rules`).** A rule that cannot be evaluated is a stop; fewer than three replicates is a stop.
1. **Held-out disagreement.**
   - Statistic: the sample SD (n − 1) of the three replicates' step-20 held-out means, each under its own jittered model.
   - Threshold: the same estimator on the useful-step ledger's three four-item means at identity (clean, seeds 1 and 2). That is **1.2404**, read from `…153111394Z-695173` at run time.
   - Stop if the replicates' SD is above it.
2. **Seed cosine at step 10.** Each replicate's probe at state 10 (clean plus 3 jitter seeds). Stop if R_in's or r_out_sr's median pairwise cosine is below 0.9 (`RADIUS_COS`), not finite, or missing, in any replicate.
3. **Non-finite.** Stop if any replicate's trajectory did not complete, its final links are not finite, or any probed state has a non-finite gradient.
4. **Decode.** Stop if any replicate's trained links get no more held-out items right than its start links (≤, not <).

**Tests.** One planted failure per rule, plus the cases that can't be evaluated. **Mutants**, one each (rules 1–4 and the jitter seed): all killed. **Suite:** 167 passed, 2 skipped.

**For the architect to rule on; I changed none of the rules myself:**
- **Rule 1 has little power.** Its threshold is the spread at identity, where the loss is about 8.5. At the trained state, where the loss was about 1.3, the jitter's effect was about 10⁻⁴.
- **Rule 4 turns on one item of four.**
- **What counts as collapsed.** Growth perturbs the first thought's link output. My proposed reading: if the relative difference at the last hop is more than 100 times below the first hop's, the chain ignores its thought. I'd call that collapsed links, not agreement. I'd also check the stored decode texts for being identical across items. Growth gives no verdict, and this reading is not in the code.
- **Time.** About 20 minutes for the three trajectories, about 3 minutes per probe at 2 states, and a few minutes for growth: about 35–40 minutes in all, one 16-thread job at a time.

### The architect's review of `817a97c` (PASS) and the rulings, committed before any replicate ran

1. **Rule 1 is unchanged.** `astop` also reports, for information only, each replicate's step-20 held-out mean and their SD.
2. **Rule 4 is evaluated on a new decode set:** `synth_items(3, 32)`.
   - The code asserts that no question in it appears among the training items (`synth_items(1, 20)`) or the held-out items (`synth_items(2, 4)`).
   - Every completed `traj` decodes the 32 (`decode32`) as well as the 4 (`decode`), and stores the decoded texts.
   - Rule 4 stops if, in any replicate, the trained links get no more of the 32 right than the start links.
   - Note: the 32 include one question twice, so there are 31 distinct questions. It is the set as ruled.
3. **Rule 5, links that ignore their thought.** Read from the growth ledgers: stop if, in any replicate, the step-20 state's last-hop relative difference is more than 100 times below its first hop's. As always, a missing or non-finite value is a stop. `astop` also reports, without stopping, the largest group of identical decoded texts among the 32, and how many are distinct.
4. **`astop` asserts the setup.** Every replicate must be (12, 1), AdamW, lr 5×10⁻⁴, 20 steps (`traj` now records `opt` and `lr` explicitly). Each replicate's step-20 state file must be named by sha256 in exactly one growth row.

**Tests:** 170 passed, 2 skipped. Mutants for rule 5 (`last × 100 < first` → `last < first`) and rule 4 again (now on the 32): both killed.

### The plain-model baseline (architect, measurement for option B): code and the decisions fixed before its result

**Why.** In replicate j0's ledger (read by the architect, the rules already committed), both the trained links and the start links get 0 of the 32 decode items right, and the start links' texts are garbage. So the episode breaks free-running output, and rule 4 cannot tell trained links from identity. The `plain` phase measures what the frozen model does with no latent episode at all.

**What `f21.py plain` does.**
- The clean frozen model alone, with no jitter and no links, decodes greedily from the pinned prefill in `cot` mode. That is the episode's template: the same `C.prefill_ids(tok, q, "cot")` call as `ids()`.
- It decodes `DECODE_MAX` = 8 new tokens, stopping at the tokenizer's eos, scored with `common.first_int == gold`.
- Items: option A's 32 decode items, `synth_items(3, 32)` (built through `decode_set`, so the overlap assert holds), and the 4 held-out items, `synth_items(2, 4)`.
- Each is decoded twice: from the full question, and from the masked question (`common.mask_q`), which is how the episode's receiver starts.
- It is measurement only: no training, CPU, under the same guards. Test: the full and masked prefills reach `greedy` unchanged and are scored. The mutant that ignores `masked` is killed.

**Decisions fixed by the architect before the baseline is read:**
1. **If the plain model scores below 24 of 32 on the decode set,** the items or the prompt and decode format are the problem, and rule 4 told us nothing. Then:
   - First, check the format once: the template, the pinned prefill, whether 8 new tokens are enough for the gold, and the scorer.
   - One fix is allowed, written down here before the rerun.
   - If it still scores below 24 of 32, build a new frozen set of 32 items that the plain model answers correctly. Draw them from a fresh seed range not used anywhere so far, select them on the plain model only, and commit the set before any B run.
   - The plain model then scores 32/32 *by construction*, and B is judged on keeping that.
2. **For B, measure the zero-init gate variant at gate values fixed in advance:** 0, 10⁻³, 10⁻², 10⁻¹ and 1 (1 is today's chain). Gate 0 passes "no harm" by construction, so on its own it proves nothing.
3. **For every B variant, report both the growth per step and the total growth over the chain,** from the first hop to the last, so that a short chain cannot pass just by being short.

**No B run starts** until the architect has reviewed the B plan (variants, measurements, stop rules). That plan goes here after the baseline.

### Option A: the `astop` verdict is STOP (code 162147d, ledgers ad414d9)

`astop` run `f21-20261222T205625409Z-1244160`. Replicates j0, j1, j2 (seeds 0, 1, 2): trajectories `…200636882Z-1192040`, `…202038967Z-1205535` and `…203503450Z-1227653`; probes `…204850802Z-1239543`, `…205111355Z-1241327` and `…205330959Z-1243224`; growth `…205552605Z-1244005`.

| Rule | Stop? | Numbers |
|---|---|---|
| 1, held-out disagreement | **yes** | step-20 held-out means 5.143, 2.599 and 4.434 (each from about 8.2 at step 0); SD 1.313, against the jitter-only spread of 1.240 |
| 2, seed cosine at step 10 | **yes** | j2: R_in median −0.971 (4 of 6 pairs negative, \|cos\| min 0.948); r_out_sr median −0.626. j0 and j1 pass: R_in 0.991 and 0.999999, r_out_sr 0.9997 and 0.999999 |
| 3, non-finite | no | all completed and finite |
| 4, decode on the 32 | **yes** | trained and start both 0 of 32 in every replicate; on the 4, also 0 and 0 everywhere |
| 5, links ignore their thought | **yes** | j1: first hop 3.83×10⁻⁵, last hop 2.26×10⁻⁷, ratio 169.5 (more than 100). j0 and j2 *amplify* instead: last hop 0.849 and 1.27 against a first hop of about 10⁻⁴ |

- **Report only:** the largest group of identical texts among the 32 decoded, trained against start. j0: 9 against 7. j1: 15 against 5, with only 5 distinct texts. j2: 4 against 7.
- The texts are garbage throughout: newlines, comma runs, foreign-script repeats, dash runs.
- **Seed 2's step-10 gradients point the opposite way across the jitter seeds.** That is the sign dependence found on the line in F-21, now at a trained state.
- **Nothing further runs on A.**
- **Correction (architect, after the plain baseline): rule 4's 0/32 was confounded by the `cot` template.** The plain model under `cot` also scores about 0: 1 of 32, and that one a false hit. So A's STOP rests on rules 1, 2 and 5.
- **Correction (coordinator): there are two separate findings.**
  - (a) Under the `cot` prompt with 8 tokens the test could not have scored a right answer.
  - (b) The loop **also** breaks the output. Under the same `cot` prompt the plain model writes fluent text, even from the masked question ("To solve this problem, we need to"). The episode's texts are garbage: newlines, comma runs, foreign-script repeats.
  - The earlier wording, "mostly the prompt's fault, not the loop's", went too far.

### The plain baseline, first result (`f21-20261222T205734887Z-1244695`, code 15299ce): 1 of 32, a false hit

| | 32 decode items | 4 held-out items |
|---|---|---|
| plain, full question (`cot`) | **1** | 0 |
| plain, masked question (`cot`) | 0 | 0 |
| the episode's start links, each replicate | 0, 0, 0 | 0, 0, 0 |
| the episode's trained links, each replicate | 0, 0, 0 | 0, 0, 0 |

- Full question: "To find out how many shells Le", "1. Lily initially has 1", "1. Ed starts with 32".
- Masked question: "To solve this problem, we need to", three times.
- **The one hit is false.** Item s3-6, "Ava initially had 18 cookies", restates the question's starting count, which happens to equal the gold.

**Decision 1 fires: below 24 of 32. The format check, done once, from the stored texts and the prefill code, with no new run:**
- **Template:** the episode's `cot` prompt says "Think step by step, then state the final numeric answer." The model starts by restating or reasoning, so the answer cannot arrive within 8 tokens.
- **Pinned prefill:** correct. It is the same `C.prefill_ids(tok, q, "cot")` as the episode's `ids()`.
- **The budget of 8:** enough for the answer itself. The golds take at most 3 tokens (the largest is 64).
- **The scorer:** `first_int` takes the first number in the text, which under `cot` is a number restated from the question.

**The one fix, written before the rerun: `plain --mode direct`.**
- It uses the fenced prefill's own answer-only template ("Reply with only the final number, no explanation."), with the same pinned date, the same 8 tokens and the same `first_int`.
- It is a single change. Keeping `cot` would take two: a long budget *and* the last-number scorer.
- It departs from the architect's "same template". The rerun is no longer the episode's template, so if B is judged against it, the B plan must say which template the episode uses.
- `--mode` defaults to `cot`, so the first result stays reproducible. Test: the mode reaches the prefill. Mutant (hard-coded `cot`): killed.
- **If the rerun is still below 24 of 32,** build the new frozen set, as decision 1 says. No second fix.

**For the B plan:** the episode's training target is `" " + gold`, placed right after the `cot` prefill, which asks for reasoning first. The episode was trained toward an answer the prompt does not ask for, so the template is a variable B has to name.

### The plain baseline after the one fix (`f21-20261222T210220381Z-1247156`, code b28ee50, `--mode direct`): 24 of 32, the bar met exactly

| | 32 decode items | 4 held-out items |
|---|---|---|
| plain, full question, `direct` | **24** | 2 |
| plain, masked question, `direct` | 0 | 0 |
| plain, full question, `cot` (first result) | 1, a false hit | 0 |
| the episode, start and trained links (`cot`, masked receiver), each replicate | 0 and 0 | 0 and 0 |

- **No false hits.** No correct item's gold appears among its question's numbers.
- Full question: "13", "27", "24" (golds 13, 27, 24).
- Masked question: "2", "1 (initial apples) + x", "10 (assuming Ed started with".
- **Decision 1 does not fire again:** 24 is not below 24. No new item set is built, and the one fix stands.
- **The bar is met with no margin.** On the 4 held-out items the plain model gets 2. Rule 4's old 4-item decode could not have shown anything either way.

### The B plan, for the architect's review. Nothing in it runs until it is reviewed

**What the episode's receiver holds** (`rounds.episode`): the *masked* question's pinned prefill, then the sender's hand-off block, then its own m thoughts, each fed back as an input vector. It decodes from its last thought, on that cache. So:
- **B's yardstick needs a ruling.** A gate at 0 that leaves the receiver as the plain model gives the plain *masked* score: 0 of 32. "No harm" against 0 is empty.
- **"Keeping 24/32"** (decision 1) only has teeth for a receiver that holds the **full** question.
- **Proposal: measure both receivers.**
  - *Full receiver*, the "no harm" test: it must keep 24 of 32.
  - *Masked receiver*, the transmission test: anything above 0 of 32 is information the chain carried.
- **The template must match the baseline that met the bar: `direct`.** The episode so far used `cot`, while its training target was `" " + gold` straight after the prompt, an answer the `cot` prompt does not ask for.
  - Proposal: every B decode uses `direct`, and `cot` is not run in B.

**What "the zero-init gate" scales needs a ruling.** Two readings fit "1 is today's chain":
1. **(proposed) An attention gate on the latent positions.** Each latent position the receiver holds (the hand-off block and its thoughts) gets the additive attention bias log g, in every layer, for every later query.
   - g = 1 adds 0, so it is today's chain exactly.
   - g = 0 adds −∞: the receiver cannot see the latents, and its decode is the plain decode exactly. RoPE is relative, so the shifted positions change nothing beyond rounding; a test asserts that.
   - Between the two, the chain itself changes, because the receiver's thoughts see the hand-off only through the gate. So growth depends on g, as decision 3 needs.
   - Cost: a custom attention mask through `Role.forward`, about 60 lines plus tests.
2. **A gate on the links' residual branch,** R(x) = A x + g · W2 gelu(W1 x). At g = 0 the links are identity. This **fails "no harm" by construction**: the identity start links already decode 0 of 32 (option A, rule 4). I don't propose it.

**Measurements, at g = 0, 10⁻³, 10⁻², 10⁻¹ and 1** (fixed in decision 2), with no training, the clean model and identity links, at (12, 1):
- The decode of the 32 under `direct`, scored by `first_int`: correct count, three example texts, and the identical-text count. Both receivers.
- Growth (decision 3): growth per step over the sender's first round in the linear window (as F-21), **and the total growth over the chain**, the last hop's relative difference over the first hop's. Both receivers.
- **(40, 3): growth only,** at the same g values. B is the only option that reaches it.
- Cost: about 8 s per decode at (12, 1), so 5 × 2 × 32 decodes is about 45 minutes. The growth runs take a few minutes each. One 16-thread job at a time, under the same guards.

**Proposed stop rules, to be fixed in code before any run:**
- **B1, harm:** at any g, the full receiver decodes fewer than 24 of 32. Report the largest g that keeps 24, and the number at each g.
- **B2, no transmission:** at every g > 0, the masked receiver decodes 0 of 32. The chain carried nothing the receiver could use; in that case gate 0's "no harm" proves nothing (decision 2).
- **B3, growth:** total growth over the chain above 1 at every g > 0, at (12, 1) or at (40, 3). The gate did not make the chain contract.
- **B4, non-finite:** anything non-finite.
- As in A, a rule that cannot be evaluated counts as a stop.

**For the architect:** the receiver (both, as proposed?), the template (`direct`?), the gate's meaning (the attention gate?), and B1–B4.

### B: the architect's rulings, the code, and an open fork (code for review; no B run yet)

**Rulings committed in code and tests before any B run:**
1. **Receivers:** both. The full-question receiver is the harm test; the masked receiver is the transmission test. **Template:** `direct` for every B decode; `cot` is not run in B.
   - **Finding for any later training:** the old training target, `" " + gold` straight after the `cot` prompt, does not match what the `cot` prompt asks for.
2. **The gate:** an attention gate on the receiver's latent positions, in `rounds.Role.gate_mask`.
   - The receiver's latent positions are its hand-off block and its thoughts.
   - Each gets the additive bias log g, in every layer, for every strictly later query. A latent position sees itself unscaled. g = 0 masks it like a future key.
   - **This gate departs from the RecursiveLink design,** which has no gate.
   - Only the receiver is gated (`episode(gate=g)`). The sender's own latent hand-off at (40, 3) is marked latent but not gated; see the open question below.
3. **Stop rules (`bgate.b_rules`), where a rule that cannot be evaluated counts as a stop:**
   - **B1, harm.** A gate g > 0 is harm-free if the full receiver scores at least 22 of 32 (the plain 24 less 2). Stop if no g in {10⁻³, 10⁻², 10⁻¹, 1} is harm-free. Every count is reported.
   - **B2, transmission.** Stop unless at least one harm-free g passes all of these:
     - the masked receiver scores at least 2 of 32;
     - with **no** false hits. A false hit is a correct answer whose gold appears among the numbers of the whole decoded receiver prompt, pinned date included;
     - **the wrong-question control (coordinator):** it beats the same gate's wrong-question score by at least 2. In that control the sender gets the next item's question that has a different gold.
     - If the control is missing at a harm-free g where the masked receiver scored at all, B2 stops.
     - **Wording of a B2 stop:** the links are untrained identity links. A stop shows that nothing gets through *before training*, not that a trained gate could not.
   - **B3, growth.** A gate contracts if its total growth over the chain (last hop over first hop) is at most 1 at both cells, (12, 1) and (40, 3), and with both receivers. Stop if no g > 0 contracts. Growth per step (sender round 1 and receiver round 1) and the total are reported at every cell, receiver and g.
   - **B4:** anything non-finite.
   - **Reported:** the g, if any, that passes B1, B2 and B3 together.
4. After B's verdict, nothing new starts (no training, no new variant): report and wait.

**Tests** (`tests/test_gate.py`, `tests/test_bgate.py`; suite 187 passed, 2 skipped):
- g = 1 through the mask path is today's episode, bit for bit, in both cache modes, for decode and for loss. A separate test asserts that g = 1 really builds the mask, so it cannot skip the path.
- The mask is causal and scales only latent keys, for strictly later queries.
- A gate below 1 changes the episode and tends to g = 0 as g → 0.
- The receiver's hand-off and thoughts are marked latent; its prompt and decode tokens are not.
- Each rule has its planted failures and cases that cannot be evaluated. The false-hit scan, the wrong-question partner, growth's total, and `plain_gap(0)` equal to the plain decode are tested too.
- **Mutants**, one each for B1, B2's margin, B2's false hits, B3, B4, the gate's strictly-later rule, and g = 1 skipping the mask: all killed. The last one survived at first and was killed by the mask-path test.

**The open fork: the two exact tests the architect ruled cannot both hold. B waits on this.**
- **The read point.** The receiver's first answer token comes from its *last thought* (`rounds.py`, `h_last`). That position's own input is a link output, so hiding every other latent cannot make it the prompt's last position.
  - Measured on the tiny Granite: at g = 0 the episode decodes `[23, 31, 48, 43, …]`, the plain decode is `[35, 60, 33, 46, …]`, and the plain decode after a 2m position gap matches plain.
- **Positions. My B plan was wrong here.** It said "RoPE is relative, so the shifted positions change nothing beyond rounding". The latents still take positions, so the decode starts 2m positions after the prompt, and RoPE sees that distance.
- **(a) Keep today's read point and positions (built; my recommendation).** g = 1 is exactly today's episode. The g = 0 test becomes "every latent hidden", which the mask test covers. Two measured controls come in, because B1's 22 is no longer anchored to plain 24 by construction:
  - plain `direct` with the 2m gap, both receivers (`bgate control`);
  - g = 0 itself, which is in every decode run.
- **(b) Change the read point and positions so that g = 0 is exactly plain.** Then g = 1 is no longer today's chain.
- **Also for the ruling:** whether the sender's latent hand-off positions at (40, 3) are gated too.

**The planned order, once ruled:**
1. `control`;
2. `decode --receiver full` and `--receiver masked` (all six g);
3. `growth` at both cells, both receivers;
4. then `decode --receiver masked --wrong` at the harm-free g where the masked receiver scored at all;
5. `bstop`.

Same guards. Estimate: about 50 minutes of decoding, plus about 20 minutes of growth.

### B: the architect's ruling on the fork (after reviewing 3b4e121)

1. **(a): today's read point and positions are kept,** so g = 1 is exactly today's chain.
   - The architect's premise, "RoPE is relative", was wrong, as was my plan's line built on it.
   - The ruled test "g = 0 is exactly the plain decode" is **replaced** by "every latent hidden" (the mask test) plus the two measured controls.
2. **B1 stays anchored to the real plain model:** harm-free means the full receiver keeps at least 22 of 32. The plain control after the 2m gap, with both receivers, is **report only**: it says whether any harm comes from the position gap or from the read point. It is not a threshold.
3. **Only the receiver is gated.** The sender's latent hand-off at (40, 3) is not gated; every B ledger says so (`gated`).
4. **(b), reading from a real token after the latents so that g = 0 is plain,** is recorded as a candidate for after the verdict. It is not run now.
5. **Order:** `control`; `decode` with both receivers at every g; `growth` at both cells with both receivers; the wrong-question pass where it applies; `bstop`.

### B: the verdict is STOP (code 30ab2e2, ledgers 0a3d20f; `bgate-bstop-20261222T221235863Z-1340039`)

Decode on the 32 items, `direct`, (12, 1), identity links (correct of 32; false hits 0 everywhere except one, noted):

| g | 0 | 10⁻³ | 10⁻² | 10⁻¹ | 1 |
|---|---|---|---|---|---|
| full receiver | 15 | 3 | 9 (1 false hit) | 3 | 1 |
| masked receiver | 0 | 0 | 0 | 0 | 0 |

- **B1, harm: STOP.** No g > 0 keeps 22 of 32.
- **B2, transmission: STOP.** The masked receiver scores 0 at every g, so the wrong-question pass did not apply. **Nothing gets through before training.** The links are untrained identity links, so this does not show that a trained gate could not.
- **B3, growth: STOP.** Total growth over the chain (last hop over first) is about 7.3×10³ to 1.8×10⁴ at every g > 0, at both cells and with both receivers. The one value below 1 is g = 0 at (40, 3) with the masked receiver (0.012). Growth per step over the sender's first round is 2.54 everywhere; the sender is not gated, as ruled. The receiver's per-step figure is mostly empty: its relative difference is already above 10⁻² after the hand-off, so it has no linear window.
- **B4, non-finite: passes.**
- **No g passes B1, B2 and B3 together.**
- **Controls (report only):** the plain model, `direct`, with the episode's 2m = 24 gap left empty: full receiver 24 → 2 of 32, masked 0 → 0.
  - So most of the full receiver's harm is already there from the position gap alone.
  - g = 0 scores 15, more than the plain gap control's 2. There the read point (the last thought) and the receiver's own latent inputs are both still in play.
  - The full gap-0 control flags 1 false hit: the false-hit scan counts the pinned date's numbers, so this is a conservative count of a bare correct answer.

### The position gap is real (`gapcheck-20261222T221754190Z-1344073`, code 0a3d20f)

- **(a) Reproduced independently.** It runs through the stock `transformers` `generate` path with explicit `position_ids`, on `sdpa` attention, with no `rounds.py`, no gate mask and no spike decode loop: one token from the prompt, then the rest from prompt + that token at positions [0 … P−1, P + gap].
  - Tests check that the path agrees with `bgate.plain_gap` at every gap and equals the plain greedy decode at gap 0.
  - A position-id spy checks that the tokens land at P + gap on. The mutant that drops the offset is killed; it survived the agreement test alone, because a gap does not move the tiny model's tokens.
- **(b) Dose response, full question, `direct`:** 24, 24, 23, 8 and 2 of 32 at gaps 0, 1, 4, 12 and 24.
  - At gap 24 the texts equal the control's ("12", "2023.\n27", "2").
  - The first token, read at the prompt, is unaffected; the damage starts at the second answer token ("13" becomes "12").
- **Verdict: a real effect of the frozen model, not a masking or position bug in our code.** A bug shared by both paths would have to be in `transformers`' Granite RoPE itself.

### The round is parked (architect, after Scotty: ClearSynapse is not a priority now)

- The measured lessons of options A and B are in `docs/theory-map.md` §2, under "Rung 1.5R spike", each with its tag and ledger.
- The pick-up note, `experiments/rung1_5r_recursion/README.md`, is linked from theory-map. It gives the best next experiment (a real-token readout with positions closed up, so g = 0 is exactly plain), its CPU cost, and what needs Scotty's word: the card, any training, the model.
- **Nothing new runs:** no new runs, no new variants, nothing on the card. PR 6 stays unmerged, for the architect's final review.
- **Reduction pass (diff, 23eb8a9 → here): nothing removed, 0 protected kept, 1 finding.** The linear-window growth formula is stated twice, in `f21.phase_growth` and `bgate.growth_rows`. It was left as is, because both have written ledgers and the round is parked. Whoever picks up should make `f21` call one shared function.

## Commit ids after the rebase

Round 2 was built on `f1809f3` and rebased onto main `492cbeb` (PR 4's squash) before parking. The rebase changed no file of round 2; the only tree difference is main's own WO text. The ledgers' `git_sha_at_start` names the pre-rebase commits, which are not on the remote. Their `code_sha256` is content-based and unchanged: `e5f997e…` is the code of `89b0613` (was `2d01146`). Old to new:

| Before | After | | Before | After |
|---|---|---|---|---|
| `9b9ac40` | `fee2501` | | `d5c9e07` | `5858ef8` |
| `58233e7` | `e5d99a7` | | `15f29f1` | `bf1c5f1` |
| `a3bd2b2` | `85dcc27` | | `2d01146` | `89b0613` |
| `6aaeb37` | `9782886` | | `683033a` | `11a8da6` |
| `98f8c1a` | `9eaca6a` | | `2394ead` | `b630ea2` |
| `9fe1716` | `02f18c1` | | | |
