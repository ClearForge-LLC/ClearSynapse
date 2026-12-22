# Rung 1.5R — what a recursion round is (SYN-WO-1000 spike Q4)

**Status:** proposed, for the architect's ratification. Once ratified it is a decision; any change is an amendment. §7 and §8 were ruled by the architect on PR 6 (2026-12-22).
**Source:** RecursiveMAS, arXiv:2604.25917v2, §3.1 (Eq. 3–4), §3.2, §4 (Eq. 5–6), §5. The quotes below were checked by the builder against the arXiv HTML on 2026-12-21, not taken from a summary.
**Code:** the spike prototype is `spike/rounds.py` (`episode`).

## 1. Roles

One frozen Granite 3.3 2B (revision `707f574c`), two roles:

- **Sender (S):** reads the full question in the Rung 1 CoT chat template (`build_prefill(..., "cot")`, with the date pinned: §8).
- **Receiver (R):** reads the same template with every integer replaced by `some` (`mask_q`, as in June).

The paper's agents are different models, each with its own links. Here both roles are one model, so they share one inner link (choice C1).

## 2. One round, r = 1 … n

| Step | What happens | Paper |
|---|---|---|
| a | **Sender thinks.** From its last hidden state h_t, S rolls out **m** latent thoughts auto-regressively, e_{t+1} = R_in(h_t), each fed as the next input embedding. Its thoughts are H_S = [h_{t+1} … h_{t+m}], last layer, post-norm. | §3.2: "we insert h_t into the inner link R_in … yielding e_{t+1}=R_in(h_t). Agent A1 repeats this process auto-regressively for m forward steps" |
| b | **Outer link S→R.** R_out^{SR}(H_S) maps all m thoughts into R's input space as one block of m embeddings. | §3.2: "we first pass H_A1 through the outer link R_out to transform it into input embeddings aligned with agent A2" |
| c | **Receiver keeps its context, thoughts are added.** R's context becomes E_R ⊕ R_out^{SR}(H_S), appended after its masked question. **Never replaced.** | §3.2: A2 is "conditioned on both its own input contexts and transferred information from A1 (i.e., E_A2 ⊕ R_out(H_A1))" |
| d | **Receiver thinks.** R rolls out m latent thoughts H_R with the same R_in. | §3.2 "We continue this interaction process across all consecutive agents" |
| e | **Loop closure** (only if r < n). R_out^{RS}(H_R) is appended to S's running context, and round r+1 starts at step a. | §3.2: the last agent's "latent outputs … are passed back to the first agent A1 through the inner-outer RecursiveLink, thereby closing the recursive loop" |

**Both contexts are append-only across rounds.** Each role keeps its own KV: its prompt, everything it received and its own earlier thoughts (choice C4). At m=80 and n=3, R's context ends at 93 + 3·(80+80) = 573 positions and S's at 93 + 80 + 2·(80+80) = 493 (prompt 93 tokens, measured in Q3).

## 3. Where text is emitted

Only once: **R, after its m thoughts in round n**, greedy from its last hidden state, with no answer cue (Rung 1 `cond_B` no-cue readout).

**Proposed readout and oracle (decision needed):** exactly those of the Q6 floor, ceiling and NL arms. Free-running greedy up to 160 new tokens, scored by `data/scoring.py` in both modes, with the primary mode named per arm before any sealed run: last-number for CoT-style output, first-number if the trained readout answers first (CLAUDE.md rule 5). A shorter readout (June's MAXANS=8) would score a different oracle from the arms it is paired with (north-star invariant 1). Paper §3.2: "Only after the final recursion round, the agent A_N decodes the textual output as the system's final answer."

## 4. Links and choices where the paper is silent or ambiguous

- **Links** (paper-exact form):
  - R_in(h) = h + W2·GELU(W1·h) (Eq. 3).
  - R_out(h) = W3·h + W2·GELU(W1·h) (Eq. 4).
  - Hidden width d → d (the paper does not give it).
  - Identity at initialisation: W2 = 0 and W3 = I (north-star invariant 7).
  - fp32 parameters and optimizer. The frozen base runs in fp32 as well on the B70 (§7); nothing is cast to bf16 for training.
- **C1. One R_in shared by both roles; two outer links (S→R, R→S).** Same model, same embedding space; per-role inner links would double the parameters for no stated benefit. The paper says each agent "is paired with an inner RecursiveLink", but its agents are different models.
- **C2. R_in(h) feedback, not soft tokens.** June's `seq_additive` fed soft-token mixtures (top-50 of `head(h)`). The paper feeds R_in(h). Rung 1.5R follows the paper. The June soft-token rollout survives only in the Q2 port, where it is kept on purpose.
- **C3. A fixed RMS match in front of every link** (Granite-specific; the paper does not face it):
  - Granite multiplies every `inputs_embeds` by `embedding_multiplier` = 12. A post-norm h is about **730×** larger than an embedding row (measured in Q3 on the B70: mean ‖h_last‖ 723.0 over 8 dev prompts against a mean ‖embedding row‖ of 0.991).
  - At identity, raw h would therefore enter the model at about 730 times the norm of a real token.
  - So every link sees s·h, with s = mean‖embedding row‖ / mean‖h_last‖. s is computed once from the frozen model (mean over the vocabulary, and over the last hidden state of 8 fixed dev prompts) and is not trained.
  - Precedent: LatentMAS's fixed closed-form alignment W_a (arXiv:2511.20639 §3.1).
  - **Decision needed:** the alternative is paper-literal R_in(h) with no scale, leaving the learned branch to absorb a ~10³ norm mismatch.
- **C4. Each role sees its own earlier thoughts in later rounds** (append-only KV). The paper only says rounds "condition on information produced in previous rounds". Appending is the additive reading and costs no extra compute.
- **C5. The block hand-off is inserted after the role's existing context** (⊕ read as concatenation in sequence order). The paper does not give the order. Appending keeps RoPE positions monotone and the KV cache valid.
- **C6. m counts thoughts produced, not h_t.** The paper's H_A1 = [h_t … h_{t+m}] lists m+1 vectors; we transmit the m new ones.

## 5. Training order (ratified in the work order: warm-start, then end-to-end CE)

1. **Inner-loop cosine warm-start** (§4, Eq. 5): L_in = 1 − cos(R_in(H), Emb(y)).
   - Only R_in is trained. H is rolled out under `no_grad` with the current R_in (treated as data), for both roles' thoughts.
   - **C7.** y = the answer tokens " {gold}". Each of the m thoughts is compared with the mean of Emb(y) over y's tokens, and the loss is averaged over thoughts. The paper does not say how m thoughts align with |y| target embeddings.
   - Warning carried from June: warm-start reached held-out cosine 0.760 but decoded the wrong number, and a warm-started CE trained worse than a cold one. The dev split decides whether the warm-start length is zero-or-short; the order stays fixed.
2. **End-to-end CE** (§4, Eq. 6): L_out = CE(S^(n)(…S^(1)(x)), y), on the receiver's logits for y, teacher-forced after its last round-n thought.
   - Gradients flow through every round and every latent step (full BPTT, frozen base). §4: "the computation graph is preserved along the full recursive paths."
   - R_in, R_out^{SR} and R_out^{RS} are all trained (**C8**). Eq. 6 names the outer links; §5 says "update only the inner/outer RecursiveLink".
   - AdamW at 5e-4 with a cosine schedule, as in §5. The paper's batch size of 4 becomes gradient accumulation of 4 at batch size 1 (memory, Q3).

## 6. What "off" means here (north-star invariant 7)

With an additive receiver, identity-mapped thoughts still occupy positions in R's context, so they change its output. The thoughts are real inputs, not a residual that vanishes at zero.

"Off means unchanged" therefore tests the rig **with m = 0** (no thoughts, no hand-off). R decodes from its own masked prompt through the rig's code path, and that must equal the base model token for token on 50 fixed items.

**Decision needed (yes):** the alternative is a gate on the appended block, which the paper does not have.

## 7. Numerics on the B70 (ruled by the architect on PR 6, 2026-12-22)

**Ruling:** §1 trains in **fp32 with `eager_decomposed` attention** on the B70. SDPA and bf16 are not used for training there.

- `eager_decomposed` is registered by `spike/xpu_attn.py`. It is Granite's eager attention, except that its fp32 softmax is written as exp/sum. The reason is that torch 2.14.1+xpu computes the fp32 softmax backward wrong: for every row length from 257 to 384, and for many lengths up to 1025 (FEEDBACK, round 2, §10.1).
- **Why fp32.** With the workaround, B70 bf16 gradients still grow about 10⁵ beyond CPU bf16 over the first sender steps (F-14). fp32 at (80, 3) fits only with the resident model off: peak 11.15 GiB, against 7.7 GiB free beside it. Training therefore runs inside card windows. **Those windows are Scotty's to grant;** this ruling settles only the numerics.
- **Why not SDPA.** It hits the broken kernel. On the B70 its grad-mode forward also differs from its no-grad forward (F-2), and its block-0 result depends on what ran earlier in the process (10.3).
- **Guards:**
  - `tests/test_xpu_attn.py` (CPU) checks `eager_decomposed` against eager attention on a tiny Granite: prefill, a cached multi-token step, causality (the F-15 mask), and the q/k gradients.
  - §1 must record `attn` and `dtype` in every ledger config. The spike's NaN and window ledgers already do (step-time records `attn` per row); nothing enforces it yet.

## 8. Prompts carry a pinned date (F-13, ruled by the architect on PR 6, 2026-12-22)

- **The problem.** Granite's chat template writes "Today's Date: …" from the system clock, so an unpinned prompt changes every day.
- **The fix.** Every Rung 1.5R prompt is built through `experiments/rung1_5r_recursion/pinned_prefill.py`. Its `build_prefill_pinned` is Rung 1's fenced `test_a_v4.build_prefill`, called unchanged on a tokenizer whose chat template gets `strftime_now` for the pinned date. Prompts built in other ways go through `pin(tok)`. The template text itself is unchanged.
- **Pinned date: 2026-12-21**, the ratification day.
- **Recorded in every ledger config** as `prompt.pinned_date`, with `prompt.chat_template_sha256`. A change to either is an amendment.
- **Tests** (`tests/test_pinned_prefill.py`):
  - Given the same date, the pinned builder is token-for-token equal to `build_prefill`.
  - Its output does not change when the system date does.
  - The spike's own prompt builders use it.
- **Spike runs before this ruling are unpinned.** Their numbers belong to the day they ran: Dec 21 for round 1, Dec 22 for round 2.


## 9. Training stabilizer (ruled by the architect on PR 6, 2026-12-22)

**Ruling:** §1 training uses three things:
- global gradient-norm clipping on the link parameters;
- a per-hop gradient-norm log in every training ledger;
- a hard stop on the first non-finite loss or gradient, recorded and never skipped silently.

The reason is F-17: the latent loop is chaotic in fp32 at the training cells.

**Implementation:** `experiments/rung1_5r_recursion/stabilizer.py`. Every training episode goes through `backward(loss, links, HopNorms(capture_tap))`.

- **Clipping, per episode.** The episode's link gradient is clipped to global L2 norm `CLIP`, then added to `p.grad`. With accumulation 4 (§5), an optimizer step adds four clipped episode gradients.
  - Why per episode and not per optimizer step: the chaos is per episode, so a single burst inside an accumulated batch would otherwise set that step's direction.
  - This is a choice within the ruling; per optimizer step is the alternative.
- **`CLIP = 1.0`.** The CPU fp32 link-gradient norms measured at the training cells are all far above it:
  - at identity, where §1 starts, on the stage 0 item: 1.9–4.4×10⁴ at (12, 1) (`s0-redesign-20261222T090546098Z`, `…101211763Z`; 10 seeds) and 1.8–2.3×10⁵ at (40, 3) (`…091635748Z`, `…101421396Z`), across B70-sized weight-jitter seeds;
  - on other items: 3.0×10⁷ at identity on item s0-0, and up to 4.9×10¹² in the smoke run's later steps (`s1-smoke-20261222T112214032Z-538848`). Those steps are different items, so growth with training is not separated from the item;
  - 10⁻³ off identity at (40, 3): 3×10⁵ to 10¹² (FEEDBACK, Stage 0).
  - So the clip is always active, and every episode adds a gradient of norm 1. The step size comes from AdamW's learning rate and moments, never from an episode's magnitude. The magnitude is the part one ulp of rounding changes by up to 10⁴×.
  - Under AdamW a constant scale changes nothing. What clipping removes is a burst inflating the second moment for thousands of steps.
  - Clipping does not fix the direction. Whether the direction is reproducible is measured separately (FEEDBACK, Stage 0 redesign, C).
- **Per-hop log.** `HopNorms` is a tap that forwards to the capture tap. It records the L2 norm of the gradient at every latent hop, in backward order. It goes into each step record as `hop_grad_norms`, beside `grad_norm` (before clipping), `clip` and `clip_factor`.
  - `common.ledger` refuses a ledger whose config kind is `training` if any step record lacks them.
- **Hard stop.** On a non-finite loss, link gradient or hop gradient, `backward` raises `NonFiniteStop` before anything is accumulated. The exception carries the step record: the reason, the parameters or hops affected, and the hop log.
  - The caller writes that record to the ledger with status `stopped-nonfinite` and stops.
  - A non-finite step is never skipped and never zeroed.
- **Tests:**
  - `tests/test_stabilizer.py` runs on a tiny Granite through the real `rounds.episode`. It covers clipping, accumulation, the hop log, forwarding to the capture tap, all three stop reasons, and the ledger guard. Every guard was mutation-tested.
  - The same file holds a smoke test on the real model at (12, 1): a few clipped AdamW steps must stay finite. It runs only with `SYN_REAL_MODEL=1`. Its CPU run is `spike/s1_smoke.py`: 3 steps × 2 episodes at (12, 1), all finite, every episode clipped (`s1-smoke-20261222T112214032Z-538848`).
  - **Finite is not enough.** In those 3 steps AdamW at lr 5×10⁻⁴ moved each W2 by about the norm of stage 0's 10⁻³ perturbation, the regime where the gradient direction does not survive rounding (FEEDBACK, Stage 0 redesign, F-21). The learning rate is §1's; it is not changed here.

## 10. Training windows and the card watchdog (architect, PR 6, 2026-12-22)

furnace777's card watchdog (FUR-WO-1134, PR 200) brings the resident model back when a long window overruns, stops beating, or loses its process. A ClearSynapse training window must let the watchdog see it.

`spike/card_window.Window(..., training=True, max_s=..., heartbeat_s=...)` refuses, with a message and before anything is taken, unless all of these hold:

1. **Its own limits.** It passes its own `max_s` and `heartbeat_s` to `evalrun.Card`, never evalrun's 4-hour default.
   - Both must be finite seconds above 0, with `heartbeat_s` below `max_s`.
   - The training loop calls `Window.beat()` at least every `heartbeat_s`, at least once per optimizer step.
   - A late beat is recorded as an event. The watchdog acts after 3 × `heartbeat_s` without one.
2. **A post-merge copy.** It runs from a furnace777 copy taken after PR 200 merged. The copy's `evalrun` must have `lease_write` and `beat`, and its `Card` must take `max_s` and `heartbeat_s`. An older copy is refused.
   - **Until PR 200 merges and a new read-only export is taken, no training window can open.** The round 2 and stage 0 export (`c705ab3`) predates it.
3. **No invisible processes.** Every process below the window's process (children and grandchildren) must be one of two kinds:
   - a child the window started through `Window.spawn`, matched by pid and start time, so a reused pid does not count;
   - a process that holds the GPU lock's fd.
   - `Window.spawn` works only inside the card window and from the main thread. It sets `PR_SET_PDEATHSIG`, as evalrun's own server does. It also gives the child its own process group and passes it the lock's fd, which the child's own children inherit. The watchdog therefore sees the lock held while any of them lives.
   - This is checked before anything is taken and at every beat. A process that fails it ends the window, and the restore runs as on any error. Zombies are ignored, since they hold no GPU memory.
   - **Before the card is released, every descendant is ended**, because `Card.__exit__` starts the unit. Spawned process groups get TERM, then KILL after 10 s; anything left is killed by pid.
   - Why: the watchdog cannot see a process that does neither, and would start the model beside it.
4. **Other refusals:**
   - the in-process deadline must fall before `max_s`;
   - the `evalrun` loaded must be the file inside the given copy.
   - In a rehearsal (no card, no lease), `beat()` never touches the shared heartbeat file.

Tests: `tests/test_card_window.py`.

Every guard was mutation-tested.
