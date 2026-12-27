# ClearSynapse — Theory Map

**Status:** draft for review, 2026-12-21. **Author:** Claude (co-architect). **Gate:** Scotty. **Read first:** `north-star.md`. **Read next:** `architecture.md`, `roadmap.md`.

This document ties together the threads the project draws on and says, claim by claim, how much we actually know. It holds no rulings (those are in `architecture.md`) and no sequence (that is `roadmap.md`). It is the map the rungs are planned against.

**Every claim carries a tag:**

- **[measured]**: run in this repo; the result file or record is named.
- **[cited]**: from a published source; the source is named, and **(abstract)** means only the abstract or a summary page was read, not the paper.
- **[hypothesis]**: what we believe and intend to test. Not evidence.

## 1. The goal, decomposed

Scotty's goal (2026-12-21): improve an existing tunable light-to-mid model so it thinks in recursive hidden states instead of natural language, for much faster, far lower-token reasoning, with internal passes that compound until a small model is strong enough for local, sovereign inference.

That goal rests on four separable levers and one outer discipline:

| Lever | What changes | Saves |
|---|---|---|
| A. Latent thought sequences | The model feeds its last hidden state back as the next input embedding for several steps, instead of decoding a token | Decoded tokens; latency |
| B. In-model depth recursion | A block of the model's own layers runs several times on the same position | Parameters (more compute per parameter, no extra tokens) |
| C. Latent passing between agents | Agents hand each other hidden states or KV caches instead of text | Decode + re-encode at each hop |
| D. Adapter tuning | Small trainable modules (bridges, LoRA) shape A–C while the base stays frozen | Training cost; reversibility |
| E. Outer improvement loop | A harness that improves the system around the model, scored on sealed held-out work | Keeps A–D honest |

A and B are two different meanings of "recursive hidden states". A recurses along the sequence (thinking time without tokens). B recurses through depth (more thinking per token without more parameters). They can be combined, and the project should not let one word hide the difference.

## 2. Lever A: latent thought sequences

- **[cited]** Coconut ("Chain of Continuous Thought", Hao et al., Meta, arXiv:2412.06769) feeds the last hidden state back as the next input embedding and trains it with a curriculum that replaces written reasoning steps with latent ones. It reports better results than written chain-of-thought on logical reasoning that needs search and backtracking, with fewer tokens, but not better on arithmetic word problems at small scale. **(abstract and our earlier reading; numbers not re-checked for this document)**
- **[cited]** RecursiveMAS (arXiv:2604.25917) uses an inner link, a two-layer residual projection `h + W2·σ(W1·h)`, to map last-layer hidden states back into embedding space so one model can roll out a sequence of latent thoughts (stable around m≈80). It warm-starts that link with a cosine loss to the answer embeddings, then trains end to end, and reports gains that grow with recursion rounds (+3.4, +6.0, +7.2 points over 1–3 rounds). See `CREDITS.md`.
- **[measured]** Without training, a latent hand-off does not carry reasoning on Granite 3.3 2B: soft-token hand-off keeps easy-task competence but does not reproduce chain-of-thought gains, and restoring the answer cue does not rescue it (`experiments/rung1_nl_vs_latent/`, v1–v4).
- **[measured]** A trained bridge passing **one** vector **once** collapses wherever the receiver needs it: lone vector 0/24; masked receiver 0/16 (floor 0.062); cosine warm-start aligns representations (held-out cosine 0.079 → 0.760) but decodes the wrong number; warm-start then CE 0/16; a sequence of 12 thoughts added to the masked receiver 0/16 (`experiments/rung1_5_trained_bridge/seq_additive.json`; the other runs' result files are on the Precision, not yet in git, see `architecture.md` §2). All on 2B, CPU, small n.
- **[measured]** In the full-context lane the trained bridge learns cleanly but adds about nothing over the receiver's own context (+0.083 on 12 items, one flipped row).
- **[hypothesis]** The collapse is a property of what we built, not of the mechanism: one vector and one round is the most degenerate deployment of RecursiveLink. The three axes we have not exercised together are sequence length near m≈80, recursion rounds, and enough n and model capacity to see a signal. **This is what Phase 1 tests**, and it is the most important open question in the project.

**Rung 1.5R spike (SYN-WO-1000, PR 6, December 2026).** Granite 3.3 2B, CPU only, untrained or briefly trained links, small n. Every ledger is under `experiments/rung1_5r_recursion/results/spike/`; the full record is `FEEDBACK.md`. **Where to pick up:** [`experiments/rung1_5r_recursion/README.md`](../experiments/rung1_5r_recursion/README.md).

- **[measured]** The latent chain amplifies small perturbations, in any precision.
  - Growth per step is above 1: 1.37–2.70 per thought in the linear window across F-21's runs, and 2.54 in option B. A non-expanding inner link still leaves it above 1, because the frozen base model between the links expands too.
  - A perturbation of the size the B70's rounding makes changes the result in fp64 as in fp32. The gradient becomes reproducible only when the perturbation shrinks to 10⁻¹².
  - Over a whole chain the amplification is about 10⁴ (option B, below).
  - Source: FEEDBACK F-21; `bgate-growth-*`.
- **[measured]** Training the links does not reproduce. Three jittered replicates of the same 20-step run (AdamW 5×10⁻⁴, (12, 1)) end at held-out losses of 5.1, 2.6 and 4.4, against 1.34 for the earlier run. Their spread is above the jitter-only spread (1.31 against 1.24), and one replicate's gradients point the opposite way across seeds (median cosine −0.97). The earlier good run was luck (`f21-20261222T205625409Z-1244160`).
- **[measured]** Two separate faults hid behind "the trained links decode 0 of 32":
  - (a) The test could not score. The `cot` prompt asks for reasoning first, so 8 new tokens never reach the answer: the plain model alone scores 1 of 32 there, and that 1 is a false hit. With the answer-only `direct` prompt it scores 24 of 32 (`f21-20261222T205734887Z-1244695`, `…210220381Z-1247156`).
  - (b) The loop also breaks fluent output. Under the same `cot` prompt the plain model writes fluent text, even from the masked question. The episode, at identity or trained, writes newlines, comma runs and foreign-script repeats.
  - The old training target (`" " + gold` straight after the `cot` prompt) does not match what that prompt asks for.
- **[measured]** **Moving the answer away from the prompt alone breaks the plain model.**
  - Today's readout puts the answer 2m positions after the prompt. Leaving that gap empty, with no latents at all, the plain model with the full question scores 24, 24, 23, 8 and 2 of 32 at gaps of 0, 1, 4, 12 and 24 positions.
  - The first answer token is untouched; the damage starts at the second ("13" becomes "12").
  - It is reproduced through the stock `transformers` `generate` path with explicit `position_ids` and `sdpa` attention, independent of our episode and mask code. **It is a real effect, not a bug in our code** (`gapcheck-20261222T221754190Z-1344073`, `bgate-control-20261222T212112447Z-1254023`).
- **[measured]** An attention gate on the receiver's latent positions (bias log g; g = 1 is today's chain), with identity links and no training: **STOP** (`bgate-bstop-20261222T221235863Z-1340039`).
  - The full-question receiver scores 15, 3, 9, 3 and 1 of 32 at g = 0, 10⁻³, 10⁻², 10⁻¹ and 1, against 24 for the plain model.
  - The masked receiver scores 0 of 32 at every g. Nothing gets through *before training*; that does not show that a trained gate could not.
  - Total growth over the chain is about 7×10³ to 1.8×10⁴ at every g, at (12, 1) and (40, 3).
  - The gate departs from the RecursiveLink design.
- **[hypothesis]** Most of what sank options A and B is the readout, not the latent channel: the 2m-position gap, and reading the answer off the last thought. A readout from a real token after the latents, with positions closed up, makes g = 0 exactly the plain model and isolates what the latents add. That is the next experiment (see the README above); transmission still needs training.

## 3. Lever B: in-model depth recursion

- **[cited]** Recurrent-depth models (Geiping et al., arXiv:2502.05171) iterate a block of layers at test time and get better at reasoning benchmarks as the iteration count rises. Their model was trained from scratch at a scale (hundreds of billions of tokens) far beyond one B70. **(abstract)**
- **[cited]** Retrofitting recurrence into an *existing* small model works on controlled tasks (Shapiro, arXiv:2608.11233, July 2026): Qwen2.5-0.5B split into prelude, a weight-tied 12-layer recurrent block and coda, with an identity-biased re-entry gate so one loop reproduces the base exactly. A full-block arm (~181M trainable) and a LoRA-only arm (~6M trainable) both reached about 84% on a synthetic multi-step task where the dense 0.5B scored 28% direct and 72% with a written scratchpad. At depths 11–14 the looped model scored 53% against 2.5% for the scratchpad, and answered about 7.6× faster. It extrapolated to about 1.5× the trained depth. Learned halting failed (forced depth only), and learning a second skill alongside erased the first. Single seed on key arms; synthetic and templated tasks only. **(summary page, not the full paper)**
- **[hypothesis]** Lever B is the closer fit to Scotty's goal than lever A: it keeps one model, needs only small adapters (north-star invariant 7: one loop at identity means "off is unchanged"), and its savings show up directly as latency. It is also untested here. Phase 3 is where it gets its first honest run.
- **[hypothesis]** The retrofit paper's retention failure is a warning for us: adapters taught a second job may erase the first. Any multi-skill tuning needs a retention check on the sealed set.

### 3.1 A worked example at product scale: NVIDIA's Dory

Nemotron-Labs Dory is NVIDIA's family of small open-weight models built around lever B. It is a clear public example of a model that does more of its thinking in hidden states and writes less. It is an example of **one** lever, not of the whole ClearSynapse idea; both halves are set out below.

**How NVIDIA built Dory2.0-4B** (released 2026-12-22):

- **[cited]** **Shape.** About 4B parameters in 52 layers: 14 input, 24 shared, 14 output. The layers are 23 Gated DeltaProduct (a recurrent, linear-attention type), 6 attention and 23 MLP. Context up to 256K tokens; 8.2 GB of BF16 weights; OpenMDW-1.1 license. (model card, `config.json`)
- **[cited]** **What loops.** Only the 24 shared layers, on the hidden state the input block produces. Each pass adds the input block's output back in, runs the shared layers, then moves the state toward the result by a learned step, set per token and channel. One loop runs 52 layers and four loops run 124, on the same weights. (ELR paper, arXiv:2610.12582; model card)
- **[cited]** **Who sets the loop count.** The caller, from 1 to 4 per request. Each pass is told its position and the loop budget. There is no learned halting; the paper leaves adaptive depth as future work.
- **[cited]** **Training.** 7T tokens of pretraining, the first half at one loop and the second half at a mix of one to four, then 50B tokens to extend the context, supervised fine-tuning and 200 steps of reinforcement learning. The per-loop conditioning starts at zero, so adding it leaves the one-loop model's output unchanged at the moment of the switch. The data is NVIDIA's Nemotron 3 Ultra pretraining and Nemotron 3.5 Super post-training sets, which include synthetic data written by other models. (ELR paper; model card; blog)
- **[cited]** **"Teaches itself".** In a last stage, depth distillation, the model at loop k+1 scores its own answers from loop k, and the four-loop teacher is a frozen copy of itself. That stage has no larger teacher, verifier or reference answers. **(blog, summary page; the model card does not list this stage)**

**What NVIDIA claims.** Its own harness, public benchmarks, one run per setting:

- **[cited]** The 13-benchmark average is 43.3, 55.0, 57.8 and 58.6 at one to four loops **(blog, summary page)**. Output tokens fall 34%, 42% and 44% at two, three and four loops against one (model card).
- **[cited]** The controlled comparison is in the paper. A 4B base model trained with the core of this recipe (no per-loop conditioning) sits 0.52 points below a non-looped twin trained on the same data at one loop, and gains 7.25 points by four loops, on a ten-task average.
- **[cited]** Loops are not free. In that 4B model, four loops take 2.06× the decode time per token. In the paper's post-trained Koi-4B, shorter answers bring that to about 1.4× per answer at four loops and 1.06× at two.
- **[cited]** Its predecessor Dory1.0-4B (arXiv:2611.03998, a different 72-layer design) was trained as an ordinary model for about 4.5T tokens before loops were added for about 1.5T more. Its base model was trained at up to four loops and levels off there: six and eight loops bring no consistent gain.

**Where it matches ClearSynapse.** **[hypothesis, our reading]** Dory spends compute on refining a hidden state instead of on written steps, and its scores rise while its output shrinks. That is the trade §1 describes. Its zero start at the switch follows the same instinct as north-star invariant 7, but it is weaker: training then continues, so one loop ends up *similar* to the plain model, not identical to it.

**Where it does not.**

- **It still reasons in words.** The loops run inside each token, and in thinking mode the model still writes a reasoning trace, only a shorter one. There is no chain of latent thoughts (lever A).
- **Nothing passes between models.** Looping inside one model is not a latent hand-off (lever C), so Dory is no evidence for or against ClearAxon.
- **It is not a retrofit.** NVIDIA trained the whole model on trillions of tokens. We plan small adapters on a frozen base (lever D), and the paper itself separates its method from retrofits.
- **Fewer tokens is not the same as faster.** The timings above qualify the latency hypothesis in §3: a loop pays for itself only if the answer shortens enough.

**How it connects to the programs already mapped here:**

| Program | Lever | What Dory shares with it | Where they part |
|---|---|---|---|
| Geiping et al. (§3) | B | The same family: a shared block run repeatedly, with the input fed back in | That model trails its fixed-depth baseline at one loop, as the ELR paper reports; Dory's recipe was designed to close that gap |
| Shapiro's retrofit (§3) | B | The same three-part split, and a start that leaves one loop unchanged | The retrofit adds loops to an existing 0.5B model with small modules, which is closer to our budget; Dory is evidence of scale, not of that method |
| Coconut (§2) | A | Hidden-state work in place of some written steps | Coconut adds latent steps along the sequence; Dory adds passes in depth |
| RecursiveMAS (§2, §4) | A, C | Reported gains that grow with repeated passes | Its rounds run through trained links and across agents; Dory's stay inside one model |
| LatentMAS (§4) | C | Hidden state kept in KV caches | LatentMAS shares those caches between agents, with no training; Dory's never leave the model |
| Recurva (§6) | E | **[hypothesis]** A system improving itself: depth distillation is a small inner loop | Dory's distillation used only math and code prompts, and NVIDIA reports instruction following (IFBench) fell at every loop count afterwards **(blog, summary page)**. We read that as a mild case of Recurva's warning about inner loops |

This entry changes no ruling, phase or model choice. NVIDIA's numbers are not ClearSynapse results: they were not scored on a sealed set (north-star invariant 2).

## 4. Lever C: latent passing between agents

- **[cited]** RecursiveMAS's outer link transfers latent state between agents and is co-trained with the inner link in an inner–outer loop; it reports +8.3% accuracy, up to 2.4× speed-up and up to 75.6% fewer tokens across nine benchmarks. Only the last agent emits text.
- **[cited]** LatentMAS (Zou et al., arXiv:2511.20639, ICML 2026) is **training-free**: agents generate latent thoughts from last-layer hidden states and share them through a latent working memory (KV caches), and it reports up to 14.6% higher accuracy, 70.8–83.7% fewer output tokens and about 4× faster inference across nine benchmarks. **(abstract)**
- **[measured vs cited — divergence, stated plainly]** LatentMAS reports training-free latent collaboration working; our Rung 1 found no training-free readout. **[hypothesis]** The deployments differ: LatentMAS keeps the receiver's own context and adds the sender's thoughts as working memory (additive, many positions, larger models), while Rung 1 handed over a soft-token stream in place of written reasoning on a 2B model. We have not tested a LatentMAS-style shared KV working memory. It is cheap to try (no training) and belongs in the Phase 1 matrix as a reference arm if VRAM allows.
- **[cited]** A trained bridge is bespoke to one model, version and size; two different models do not share a latent space, so cross-model passing needs a learned map. vec2vec (arXiv:2505.12540) shows embeddings can be translated without paired data, which we treat as a **security** finding (north-star invariant 4), not a feature.

## 5. Lever D: adapter tuning

- **[cited]** Both RecursiveMAS's links and the retrofit paper's LoRA arm train a small fraction of parameters with the base frozen, and both report this is enough for their mechanism. RecursiveMAS reports its training cost below LoRA or full fine-tuning. **(abstract-level for the cost claim)**
- **[measured]** In our own pilots, a frozen Granite 2B plus a residual-MLP bridge trains cleanly on CPU in minutes, but teacher-forced loss fell while free-running decode collapsed. Loss is not evidence (north-star invariant 1).
- **[hypothesis]** Freezing the base and training only adapters is what makes this affordable on one B70 and what keeps every change removable. Full fine-tuning is out of scope until a phase gate shows adapters are the binding limit.

## 6. Lever E: the outer improvement loop (Sinapi, Recurva)

- **[cited]** Recurva (Xu et al., arXiv:2612.29132, December 2026) is infrastructure for recursive self-improvement built as nested loops: each layer improves the layer beneath it and is scored by running it. It separates method-visible feedback from a sealed held-out evaluation and keeps immutable snapshots and event logs. Its case study (Harness², a two-layer harness improver) raised CyberGym reproduction from 28.47% to 42.87% but found no significant gain on a second benchmark. **Its central lesson: inner-loop updates overfit the visible feedback and do not carry to held-out tasks.** **(abstract and summary page; code not yet released at time of writing)**
- **[measured, elsewhere]** Sinapi (ClearForge-LLC/sinapi) is live on the Sinapi Dell as Scotty's self-building harness: a frontier engine grows its own harness inside hard edges. It is an outer loop over a *harness*, not over model weights.
- **[hypothesis]** ClearSynapse and Sinapi meet at one seam: Sinapi calls models through Furnace's router by role name. A ClearSynapse model that earns a role can be swapped in behind that name without Sinapi changing. ClearSynapse's own tuning is an inner loop and must obey Recurva's lesson: its sealed set is generated and scored outside the builder's reach (north-star invariant 2, `architecture.md` §5.3).

## 7. The compounding hypothesis

**[hypothesis]** Internal recursive passes compound: accuracy on hard items keeps rising with the number of latent rounds (lever A) or loops (lever B), past the depth the model was trained on, while tokens stay flat, until a light-to-mid model matches or beats its own written chain of thought at a fraction of the cost.

What supports it: RecursiveMAS's gains growing over three rounds [cited]; recurrent-depth models improving with test-time iterations [cited (abstract)]; the retrofit paper extrapolating to about 1.5× trained depth [cited (summary)]; Dory2.0's average rising with every loop from one to four while its output shrinks, *within* its trained range [cited (summary), §3.1].

What cuts against it: our every single-round variant collapsed [measured]; the retrofit paper's extrapolation is bounded and its learned halting failed [cited (summary)]; Coconut did not beat written reasoning on arithmetic at small scale [cited (abstract)]; Recurva's inner loops overfit [cited (abstract)]; Dory's gains shrink after the second loop, and Dory1.0's base model shows no consistent gain past the depth it was trained on [cited, §3.1].

**What would falsify it here:** on the sealed set, accuracy at round (or loop) 3 is not higher than at round 1, with a confidence interval that excludes zero, for any configuration in a pre-registered matrix. Phase 1 (lever A) and Phase 3 (lever B) each carry this test with the stopping rule fixed before the first run (`roadmap.md`).

## 8. The audit substrate and the drift observer

- **[design, from this repo]** Capture every latent hop off the hot path: hash the raw tensor at capture, store provenance and cheap anchors (a top-k vocabulary shadow and an optional one-line sender note), and decode later, on demand, offline. This decouples capture from interpretation and is what lets the loop stay latent with no encode/decode cost per pass (Scotty, 2026-12-21). Detail: `architecture.md` §5.
- **[measured]** The top-k vocabulary shadow is computable today: `cache_states.py` already stores one beside each cached state.
- **[hypothesis]** The shadow and provenance give a useful audit before any faithful decoder exists, and the audit sharpens on its own as the bridge improves.
- **[hypothesis]** A tiny probe on the worker's hidden states can predict eventual degradation early enough to ground the loop only when needed (`docs/drift-observer.md`). Labels are the hard part: induce drift with long ungrounded runs and label by final outcome.
- **[measured, elsewhere — design caution]** A decodable store is the most sensitive artifact the project makes; it becomes more readable as our own decoder improves (north-star invariant 4).

## 9. Open theory questions

| Question | Why it matters | Settled by |
|---|---|---|
| Does sequence + recursion + scale clear the masked-receiver floor on a 2B model? | It decides whether lever A is alive at our scale | Phase 1 matrix, sealed set |
| Does a LatentMAS-style training-free KV working memory beat our Rung 1 arrangement? | If yes, lever C may not need training at all for same-model agents | Phase 1 reference arm |
| Does a retrofitted looped block help on tasks Scotty cares about, not only synthetic depth tasks? | The retrofit evidence is synthetic; Dory's covers public benchmarks, but for a model trained with loops (§3.1) | Phase 3, on the own-task baseline |
| Do levers A and B combine, or compete for the same capacity? | Decides the end-state architecture | After Phases 1 and 3 |
| Can drift be labelled cheaply enough to train the probe? | The long-form claim rests on it | Phase 4 spike |

## 10. Amendments

| Date | Change | Reason |
|---|---|---|
| 2026-12-21 | Created. | Revival of ClearSynapse; the threads it draws on were scattered across the README, `CLAUDE.md`, the 2026-06 docs and the main chat. |
| 2026-12-22 | §2: the Rung 1.5R spike's measured lessons (options A and B, the plain baseline, the position gap) and the pointer to where to pick up. | The round was parked (ClearSynapse not a priority now); the architect asked that the research be durable in the repo, outside FEEDBACK. |
| 2026-12-27 | §3.1 added: NVIDIA's Dory as a worked example of lever B, with its links to the mapped programs. §7 and §9 updated to match. | The project owner asked for it as another example of the idea behind ClearSynapse. |

## 11. Provenance

Written 2026-12-21 by Claude (Opus 5.5) in the revival thread. Sources read that day: this repo's README, `CLAUDE.md`, `CREDITS.md`, all of `docs/`, the Rung 1.5 scripts' headers; the arXiv abstract page for LatentMAS (2511.20639); summary pages for Recurva (2612.29132) and the recurrent-depth retrofit paper (2608.11233); search results confirming Coconut (2412.06769) and Geiping et al. (2502.05171). Statements tagged **(abstract)** or **(summary)** were not checked against the full paper; check them before any of them carries a ruling.

§3.1 was added 2026-12-27 by Claude. Read that day: the Dory2.0-4B model card and `config.json` (Hugging Face, `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`); the main text of the ELR paper (arXiv:2610.12582); the Dory1.0 paper (arXiv:2611.03998) through its quantization section. NVIDIA's Dory2.0 blog post (research.nvidia.com/labs/nemotron/dory2.0/) was read only through a summary tool, so claims resting on it are tagged **(blog, summary page)**. No Dory code or weights are used in this repo.
