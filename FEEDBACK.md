# SYN-WO-1000 spike — FEEDBACK

**Builder:** Claude Code (Opus 5.5) on Furnace as `forge`, 2026-12-21. **Branch:** `feat/syn-wo-1000-rung15r` off `89a7055`.
**Cadence:** spike only (§0). §1 has not been started; it waits for ratification (§9).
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
