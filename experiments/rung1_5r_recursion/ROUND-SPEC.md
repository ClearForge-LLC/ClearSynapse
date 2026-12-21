# Rung 1.5R — what a recursion round is (SYN-WO-1000 spike Q4)

**Status:** proposed, for the architect's ratification. Once ratified it is a decision; any change is an amendment.
**Source:** RecursiveMAS, arXiv:2604.25917v2, §3.1 (Eq. 3–4), §3.2, §4 (Eq. 5–6), §5. The quotes below were checked by the builder against the arXiv HTML on 2026-12-21, not taken from a summary.
**Code:** the spike prototype is `spike/rounds.py` (`episode`).

## 1. Roles

One frozen Granite 3.3 2B (revision `707f574c`), two roles:

- **Sender (S):** reads the full question in the Rung 1 CoT chat template (`build_prefill(..., "cot")`).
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
  - fp32 parameters and optimizer, cast to bf16 at the model boundary.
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
