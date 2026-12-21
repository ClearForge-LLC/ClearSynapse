# ClearSynapse
Teaching a small, locally owned model to think in its own hidden states instead of in words, and proving every gain against a plain-language baseline on held-out work, with every latent step captured for audit. ClearAxon = the trained bridge/transport module within.

**Status (2026-12-21):** revived after a pause since July. Research, not a product: Rung 1 (no-training latent hand-off) and the single-round Rung 1.5 arc both closed with honest negatives; the next test, Rung 1.5R (latent sequences + recursion rounds on Furnace's B70), is written as `docs/work-orders/SYN-WO-1000.md` and not yet run.

**Start here:** `docs/north-star.md` (why, and what must stay true) → `docs/theory-map.md` (what we know, claim by claim) → `docs/architecture.md` (shape and rulings) → `docs/roadmap.md` (order and exit gates). Agents: read `CLAUDE.md` first. The results record below predates the revival and is kept as written.

## Credit & lineage

This work builds on **RecursiveMAS** (the **RecursiveLink** module) -- arXiv:2604.25917, https://recursivemas.github.io. Independent implementation, **not a fork**. Full credit, related work, and the term mapping are in `CREDITS.md`.

## Rung 1.5 -- trained readout (the ClearAxon mechanism proof)

Rung-1 proved there is no good *zero-train* readout. Rung 1.5 asks: does a *trained* readout clear that floor? A small residual-MLP bridge maps the sender's latent `h` into a soft embedding so the frozen model emits the answer (`experiments/rung1_5_trained_bridge/`).

Objective ladder, by what must be **resident** -- the unlock that lets a capable/8B model train cheaply (cache once, then the base evaporates):

| objective | what it optimizes | resident |
|---|---|---|
| `regress` | MSE(bridge(h), gold first-token embedding) | base-free (cache only) |
| `head_ce` | CE(LM_head(bridge(h)), gold first token) -- the sweet spot | base-free (cache + cached head) |
| `full_ce` | teacher-forced CE through the frozen base over the whole answer | base resident -> int8 (QLoRA-style), fits <=4B on 8GB |

Eval: `head` (base-free) or `decode` (base resident). Read `val_acc` against the recorded zero-train no-cue B for the same model/corpus.

**Bespoke by construction:** a trained bridge is tied to one model / version / size. Multi-model comms is the *real* ClearAxon (a learned cross-model map) and is a separate problem from this same-model rung -- see `docs/north-star.md`.

## Rung 1.5 — results so far (2026-06-07, CPU dry-runs, Granite 3.3 2B)

CPU pilots on a 2B model with small n — **directional, not definitive**. The definitive runs wait for GPU (bigger model, harder tasks, larger n). Recorded so the dead ends are not re-walked.

### Honest-probe correction (the "1.0" was an artifact)
An early probe scored a trained bridge at head-acc **1.0** — but that was `head_ce` trivially saturating the *first-token* argmax (numeric answers have a tiny first-token vocab) while `decode_acc` stayed **0.0**. First-token head accuracy is uninformative for this task; the honest readout is `decode` / `full_ce`. Two corrections fell out of chasing it:
- The lone-vector `decode_from_soft` readout is **not** an unfaithful harness — it is the *designed* Rung-1.5 mechanism (the cache stores only the final hidden `h`, discards the question KV-cache, and feeds `bridge(h)` cold). Its ~0 zero-train floor is honest.
- **GSM8K has no headroom on a 2B model.** Even with the question still in context, a 2B can't solve GSM8K through a lossy latent loop (val ≈ 0.0). The non-trivial floor (~0.5) lives on **easy synthetic arithmetic**, not GSM8K. Match the task to the model's band.

### Two lanes, two outcomes

**Lone-vector lane** — `train_bridge --objective full_ce --eval decode`; `bridge(h)` → answer with **no** question context. 120 easy synthetic tasks, 2B, CPU: teacher-forced loss fell cleanly (1.59 → 1.05) but free-running decode was **0/24 every epoch** (first- and last-number). The identity floor decoded noise; the trained bridge learned to *open* with a digit then collapsed into degenerate repetition (`"1888…"`, `"288…"`). **Verdict: no mechanism life at this scale.** The failure is qualitative decode-collapse, not a near-miss — teacher-forced loss *masks* free-running collapse. This lowers confidence in the pure lone-vector lane even at GPU (caveat: 2B / CPU / short latent budget).

**Context-ful lane** — the `cond_B` readout (question still in the KV-cache) with `bridge(h)` injected before the answer cue. 60 easy synthetic (n_val=12), 2B, CPU, **first-number** scored:

| readout | first-num acc |
|---|---|
| pure `cond_B` (no bridge) — the floor | 0.833 |
| identity-inject (raw `h`) | 0.417 |
| trained bridge | 0.917 |
| Δ vs floor | +0.083 |
| Δ vs identity | +0.500 |

Loss trained clean (0.95 → 0.05), **no collapse** — the lane is healthy (opposite of lone-vector). **But** the honest "does the bridge transmit useful thought" metric is trained-vs-the-**no-bridge** floor = **+0.083 on 12 rows = one flipped row = noise** (per-epoch acc jittered 0.92/0.83/0.83/0.92). Most of the +0.5 vs identity is the bridge *undoing the damage* that injecting raw `h` causes (a raw hidden state is off-distribution as an input embedding), landing back at ≈ the floor. Net value over simply retaining context: ~0 — with the full question in the cache the model already answers at 0.833 *without* the thought.

### The insight that matters (drives the next test)
Neither lane has tested the core ClearSynapse claim — **transmit a thought to a receiver that is missing the context.** Lone-vector (no context) collapses; context-ful (full context) is dominated by the retained context. The discriminating regime is **in between: a lossy / partial-context receiver**, where the injected thought must carry information the context does not already provide. That is the next experiment — and it needs real n (12-row deltas cannot carry a conclusion).

### Standing constraint
Everything runs **CPU-only on a 2B model until the GPU (A1000 8 GB + 64 GB RAM) is installed.** CPU pilots de-risk designs cheaply — the lone-vector lane was killed for the price of CPU time, not GPU time. At GPU: bigger model, harder tasks, larger n, and the partial-context regime.

### Scoring note
`data/scoring.py` supports `mode="first"` and `mode="last"`. The `cond_B` readout answers-first-then-rambles, so **last-number under-counts it** — use first-number for that readout. (This is why the context-ful floor reads 0.833 first-number vs an earlier 0.542 last-number on the same regime.)

## Rung 1.5 -- partial-context test + RecursiveLink gap analysis (2026-06-08, CPU)

### Partial-context (masked-receiver) test -- the discriminating run
To test the actual ClearSynapse claim (transmit a thought to a receiver that is
missing the context), the sender runs the latent loop on the full question while
the receiver sees the same question with all numbers masked ("Ben has some
pens...") -- so the receiver cannot compute the answer without the transmitted
thought. 80 easy synthetic tasks (64 train / 16 val), granite-3.3-2b, fp32 CPU,
first-number scored. Script: experiments/rung1_5_trained_bridge/partial_ctx_pilot.py

| readout                          | first-num acc |
|----------------------------------|---------------|
| full_ceiling (full Q, no bridge) | 0.750         |
| masked_floor (masked, no bridge) | 0.062         |
| masked + identity (raw h)        | 0.000         |
| masked + trained bridge          | 0.000         |
| transmit_gain (trained - floor)  | -0.062        |

Teacher-forced loss fell cleanly (1.76 -> 1.14) but free-running decode was 0/16
every epoch; the trained bridge emits digit-soup ("29, 29, 19,", "1500.501000").
Same collapse signature as the lone-vector lane. The masking worked (floor 0.062
confirms the receiver is genuinely starved), so this is a clean discriminating
test, not a broken harness.

### Triangulation across all three lanes
- Lone-vector (no context):          decode collapses -> 0
- Partial-context (masked receiver): collapses -> 0
- Context-ful (full context):        bridge ~= floor (+0.083, one row on n=12 = noise), redundant

The trained bridge never beats the floor. Wherever the receiver actually NEEDS
the thought it collapses; where it "works" it is redundant (the full question is
already in the receiver's cache).

### BUT -- we tested a strawman of the real mechanism (RecursiveLink gap analysis)
A close read of RecursiveMAS (arXiv:2604.25917, sections 3-4) shows our three
pilots built the most degenerate possible version of RecursiveLink. The
architecture matches exactly -- inner link R_in(h) = h + W2 * sigma(W1 * h),
residual 2-layer GELU, base frozen, their Table 4 confirms res+2-layer is best
-- but the deployment diverges on four axes:

| axis             | RecursiveLink (works)                              | our pilots (collapsed)       |
|------------------|----------------------------------------------------|------------------------------|
| transmitted      | sequence of ~80 latent thoughts (stable ~m=80)     | a single final hidden vector |
| warm-start       | inner-loop cosine: L_in = 1 - cos(R_in(H), Emb(y)) | none -- straight to CE       |
| recursion        | 2-3 rounds; gains grow +3.4 -> +6.0 -> +7.2        | single hand-off              |
| receiver context | keeps own context and ADDS thoughts (E + R_out(H)) | starved / replaced           |

So the negatives are real for what they tested -- a single cold vector, no
warm-start, no recursion, context replaced -- but that is not RecursiveLink's
claim. We under-built the mechanism. This is a mis-built experiment, not a
refutation. The single-vector bottleneck is the most likely #1 cause of collapse.

### Corrected roadmap (start where the paper starts)
1. Inner-loop cosine warm-start (NEXT): train R_in with
   L_in = 1 - cos(R_in(H), Emb(answer)), gradient only through the bridge (cheap,
   CPU; the base model is not in the training loop). Score on REPRESENTATION
   ALIGNMENT (cosine to real token embeddings; nearest-token decode of R_in(H)
   reads the answer) -- NOT task accuracy. The warm-start is not meant to produce
   accuracy; it makes the latents in-distribution so the rest of the stack has a
   foundation. We skipped this in every prior pilot.
2. Transmit the sequence, not the single vector.
3. Additive conditioning: the receiver keeps its own context and adds the thoughts.
4. Recursion rounds -- where task accuracy is expected to appear.

Each step is CPU-prototypable at 2B before the GPU lands.

### Inner-loop cosine warm-start -- result (2026-06-08, CPU)
Ran the warm-start (experiments/rung1_5_trained_bridge/warm_start_pilot.py):
train R_in with L_in = 1 - cos(R_in(H[-k:]), Emb(answer)), gradient only through
the bridge (base model out of the training loop), scored on representation
alignment (held-out cosine + nearest-token decode), n_train=64 / n_val=16, M=12.

| metric                        | identity (raw h) | trained bridge |
|-------------------------------|------------------|----------------|
| mean cosine to answer emb     | 0.079            | 0.760          |
| decode_hit (nearest = answer) | 0.000            | 0.000          |

The cosine objective trained and GENERALIZED (held-out cos 0.079 -> 0.76). The
real signal is qualitative: identity decodes to word-soup (" you can to",
" buying", " left after we"); the trained bridge decodes to NUMBERS (" 86",
"226", " 27", " 11") -- wrong numbers, but numbers. The warm-start pulled the
latent thought out of word-soup and INTO the in-distribution numeric region,
which is exactly its documented job.

decode_hit stays 0 because number-token embeddings are densely clustered: a
vector can score 0.76 cos to "49" while its single nearest neighbor is "86".
Cosine-to-embedding can say "this is a number" but not "this is THE number."
Pinpointing the exact answer is the OUTER-loop CE's job (CE goes through the LM
head, which contrasts the right token against all wrong ones -- the
disambiguation cosine cannot do). So the warm-start behaves precisely as the
paper describes: an in-distribution shaper, not an answer producer. The
foundation step works.

Note on scope: this is the single-thread, last-k, short-numeric-answer version
(last-k latent thoughts aligned to the k answer tokens). The cluster-saturation
finding is sharpest because answers are numbers; on richer answer tokens cosine
would disambiguate better. The "CE needed for exact readout" conclusion is general.

Next: warm-start-initialized outer-loop CE (warm_start_ce.py) -- reuse
warm_start_bridge.pt as init, train transmission end-to-end with CE-through-model
on the gold answer, two arms (warm-init vs random-init), compare free-running
decode to the cold-start collapse. Discriminating question: does warm-starting
escape the collapse cold-start CE always fell into?

### Warm-start-initialized outer-loop CE -- result (2026-06-08, CPU)
Tested whether warm-starting escapes the collapse: two arms, identical lone-vector
harness (receiver gets only the transmitted thought), CE through the frozen base
into the bridge. Script: experiments/rung1_5_trained_bridge/warm_start_ce.py

| arm                           | free-running first-num | final CE |
|-------------------------------|------------------------|----------|
| random-init (control)         | 0.000                  | 0.89     |
| warm-init (warm_start_bridge) | 0.000                  | 2.06     |
| floor                         | 0.000                  | --       |

Both collapse to 0/16 (digit-soup: "2456888", "1111111"). The random control
reproduced the known cold-start collapse, so the harness is honest. Warm-starting
does NOT escape it: the single-vector bottleneck is the binding constraint, not the
initialization.

Notable: warm-init made CE WORSE (final 2.06 vs the control's 0.89). The cosine
warm-start and the CE-generation objective pull the bridge toward different targets
-- cosine puts the output in the answer token's INPUT-embedding region; CE wants a
hidden state that makes the model EMIT the answer next. So the cosine warm-start is
a bad init for a single-vector CE. (In the paper the warm-start feeds a sequence +
recursion pipeline, never a single-vector CE -- we pointed it at the wrong downstream.)

So within this rig (2B, CPU, synthetic, single hand-off) every single-vector variant
-- plain CE, cosine warm-start, warm-start->CE -- lands on 0. The two paper axes we
have NOT yet tested are the lever: transmit the SEQUENCE (axis 1) and ADDITIVE
conditioning (axis 4). Next (running): the partial-context receiver keeps its masked
question AND adds the full M-thought sequence, CE on the answer, vs the 0.062 masked
floor -- the most faithful RecursiveLink test this rig can run (seq_additive_pilot.py).
