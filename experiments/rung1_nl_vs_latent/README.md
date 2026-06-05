# Rung 1 / Test A — NL handoff vs latent handoff (same model, no bridge)

## The testing reframe
You do NOT need a production agentic harness to test the ClearSynapse thesis. A harness *deploys* multi-agent loops; the *science* — does a latent handoff beat an NL handoff? — is a **measurement** question answerable with a minimal script. Build the rig the experiment needs, not the harness the product needs.

Two test targets:
- **Test A (this dir):** efficiency + a first quality look, same model, 2-step, no bridge. CPU now.
- **Test B (later):** drift over long-form loops; needs a looping script that logs hidden states (still not a framework).

## What Test A measures (honest scope)
- **PRIMARY — decoded-token count.** Latent handoff replaces a decoded reasoning trace with non-decoded latent steps, so it should produce far fewer decoded tokens. Cleanest signal of the NL tax.
- **REAL-ish — wall-clock.** Condition A re-encodes (prefills) its own reasoning text in step 2; condition B carries a KV cache instead. That re-encode is a genuine tax v1 captures. The *other* tax — skipping the vocab/LM head on latent steps — is gated behind `--skip-lm-head` (experimental).
- **EXPLORATORY — quality.** The model was NEVER trained to consume its own hidden state as input (cond B feeds raw last-layer hidden states back in), so B accuracy may be poor. That does NOT falsify the thesis; it motivates the trained bridge (Rung 2) and the soft-token variant (v2).

## Conditions
- **A (nl):** step1 decodes a reasoning trace as TEXT; step2 re-reads (re-encodes) question+trace and decodes the final answer.
- **B (latent):** step1 runs k latent steps (feed last hidden state back as next input embedding, NO decoding); step2 decodes only the final answer, continuing from the cached latent context.

## Why Granite 3.3 2B (default model)
Nothing magic — it's *clean*. The test depends on cleanly reading/injecting hidden states. Granite 3.3 2B is a small, dense, standard transformer with a documented residual stream and Apache-2.0 license: clean hidden states, mature HF support, CPU-friendly. The Granite-4 H-series (tiny-h/small-h) are hybrid **Mamba-2** — their "hidden state" is a recurrent SSM state, not a clean residual stream, which complicates the very thing we measure. Wrong tool for the first clean read. Qwen3-dense / phi4-mini are fine alternates.

## Trying other models
`--model` parametrized. Re-running across other **dense transformers** (gpt2, qwen dense, phi4-mini, granite3.3:8b) is nearly free and tests cross-family generalization — do this. Re-running on **Mamba-2 hybrids** is a separate, deliberate port: results will NOT transfer 1:1; hidden-state extraction must be re-derived for SSM state.

## Run
```
python3 -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r requirements.txt
python test_a_v1.py --model gpt2          # fast smoke test (validates the rig)
python test_a_v1.py                        # default: ibm-granite/granite-3.3-2b-instruct
python test_a_v1.py --model <other> --skip-lm-head   # experimental latent optimization
```
Results land in `results/`.

## Versioning
This is `test_a_v1.py`. If methodology changes (soft-token handoff, chat-template prompting, making `--skip-lm-head` the default), add `test_a_v2.py` and note the delta here. Keep old versions for reproducibility.

## v1 first-run findings (2026-06-05, CPU, Precision777)
Models: `gpt2` (smoke), `ibm-granite/granite-3.3-2b-instruct` (real). Params: max_think=48, n_latent=48, max_ans=16.

| model | mode | token_reduction | speedup | A acc | B acc |
|---|---|---|---|---|---|
| granite-3.3-2b | default | 3.34x | 0.86x | 0.75 | 0.0 |
| granite-3.3-2b | skip-lm-head | 3.34x | 0.89x | 0.75 | 0.0 |
| gpt2 | default | 3.67x | 1.01x | 0.0 | 0.0 |
| gpt2 | skip-lm-head | 3.67x | 1.28x | 0.0 | 0.0 |

**Reads (honest):**
- **Token reduction ~3.3-3.7x is robust** across both model families — the cleanest confirmation of the NL tax (decoded tokens are the cost; latent handoff cuts them).
- **Wall-clock is NOT a win in this single-model 2-step rig.** Two reasons: (1) default-mode latent steps still run the vocab head (`--skip-lm-head` only shaved ~4% off B on Granite); (2) bigger confound — B uses a FIXED 48-step latent budget while A EARLY-STOPS (A averaged 53.5 decoded tokens vs the 64 cap). A's adaptive halting beats B's rigid budget. The real multi-agent RE-ENCODE saving is not exercised here (that is Rung 2). Treat v1 wall-clock as a lower bound that understates the latent advantage; it is not the headline.
- **Quality: A (NL) 0.75, B (raw latent) 0.0.** Raw hidden-state injection into an untrained consumer is noise. Confirms the thesis structure: value is a TRAINED bridge (ClearAxon), not skipping it. CAVEAT: v1's B-prompt is crude, so the 0.0 is partly methodology -> v1 is a clean EFFICIENCY test, NOT a clean quality test.

**v2 / next:**
- Adaptive latent halting (B needs an "I'm done thinking" signal for a fair wall-clock comparison).
- Soft-token grounding variant (project hidden state through vocab head -> expected embedding, so the untrained model can actually consume it).
- Then Rung 2: trained ClearAxon, two agents, where the real re-encode saving lives.

## v2 findings (2026-06-05, CPU, Granite 3.3 2b) — adaptive halting + soft-token grounding

| handoff | halt | A acc | B acc | token_red | speedup | B latent steps |
|---|---|---|---|---|---|---|
| raw  | fixed (v1) | 0.75 | 0.00 | 3.34x | 0.86x | 48 |
| soft | fixed | 0.75 | **0.75** | 4.37x | 0.91x | 48 |
| raw  | cosine+skip | 0.75 | 0.00 | ~3.3x | **~2.7x** | ~6 |
| soft | cosine | 0.75 | 0.75 | 4.37x | 0.91x | 48 (never halts) |

**1. Soft-token grounding is the win.** B went 0.00 -> 0.75 (parity with NL CoT). Re-legalizing the latent into embedding space (top-k expected embedding) makes it consumable by an untrained model; raw injection does not.
**2. Adaptive cosine halting works for RAW** (~6 steps, ~2.7x speedup) but raw quality stays 0.
**3. Cosine halting does NOT fire for SOFT.** Soft injects fresh embedding mass each step so the hidden-state trajectory keeps moving and never converges by cosine -> runs to cap. Cosine-of-hidden-states is the wrong halting signal for soft handoff. Fix candidates: soft-token DISTRIBUTION convergence, eos halting, or a tuned lower budget.

**OPEN CONFOUND (drives v3):** these arithmetic tasks are within a 2B model's direct-answer range, so "parity" most defensibly means soft-token PRESERVES competence (vs raw destroying it), NOT yet that latent reasoning matches CoT. v3 adds a no-think DIRECT condition (C) + a harder reasoning-required task set to measure the reasoning GAP (A-C) and whether latent recovers it (B-C).

## v3 control (no-think DIRECT condition + harder tasks) — 2026-06-05, Granite 3.3 2b CPU
HARD set (8 multi-step tasks): **A_nl=0.125, B_soft=0.125, C_direct=0.0** — all at the FLOOR.
- The script's built-in interpretation flagged "latent does real work," but that is UNRELIABLE: A=B=0.125 is 1/8 each = noise, not signal. (Lesson: the heuristic needs an N / floor guard.)
- DIAGNOSIS: A (the NL baseline) fails even simple algebra under CoT (e.g. multiply-by-3-add-6=21 -> 5). Root cause is almost certainly HARNESS UNFAIRNESS: the rig uses RAW prompting (chosen in v1 for gpt2 cross-model uniformity), but Granite-3.3-2b is an INSTRUCT model needing its chat template. Raw-prompted it behaves like a weak base completer -> limps on 1-step arithmetic, collapses on multi-step. So A is not a fair NL baseline on hard tasks, and "does latent reason?" is NOT cleanly answered here.
- WHAT STILL STANDS: v2's result -> soft-token handoff PRESERVES competence (B 0.0 -> 0.75 on easy) where raw destroys it. The direct-vs-CoT and latent-reasoning claims require a fair harness first.

NEXT (v4): chat-templated prompting for A + answer cue; re-run the control with adequate think/latent budget and tasks calibrated to the model's actual CoT band. The clean "does latent reason" test is partly model-capability-bound -> revisit on a stronger model once GPU lands.

## v4 — fair (chat-templated) harness — 2026-06-05, Granite 3.3 2b, CPU

v3 floored because RAW prompting handicaps an instruct model. v4 builds the prefill with the tokenizer chat template so A (NL CoT) is a FAIR baseline. All three conditions share the same templated user turn + assistant generation prompt:
- A = think in TEXT then answer; B = think in LATENT (soft-token) steps then answer (decoded straight from the last latent logits, NO cue); C = answer directly (no thinking).
Robust scoring = last-number match (was a brittle lookaround regex). Auto-interpretation now has an N / floor guard (v3's heuristic had misfired on noise).

HARD set (8 multi-step, reasoning-required): A=0.75 | B(latent,no-cue)=0.375 | C(direct)=0.25 ; reasoning_gain A-C=0.5 ; latent_gain B-C=0.125.
EASY set (8 one-step): A=0.875 | B=0.5 | C=0.875 ; A-C=0.0.

FINDINGS:
1. The fair harness WORKS: on hard tasks CoT gives a real +0.5 over direct answering. The v3 floor was a harness artifact (raw-prompting an instruct model), now confirmed and fixed.
2. Zero-train soft-token latent (no-cue) recovers almost none of the reasoning gain: B sits far closer to C (direct) than to A (CoT). Robust claim: B != A (multi-task gap; and A is if anything UNDERcounted -- it lost 2 hard tasks to the 160-token generation cap, not to bad reasoning). The "B slightly > C" margin rests on ~1 task; treat as noise.
3. EASY set: C (direct) is high -> easy tasks are directly answerable and do NOT require reasoning. This confirms the v2 reading that easy-task "parity" was competence-preservation, not reasoning.

CONCLUSION (this rung, zero-train): soft-token latent handoff PRESERVES competence but does NOT replicate chain-of-thought reasoning. This is the empirical case FOR a trained bridge (Rung 2 / ClearAxon) -- independently echoing why RecursiveMAS trained their projection rather than reading raw latents.

OPEN CONFOUND -> addressed by the v4 cue-restored control (next): v4 changed TWO things vs v2 (chat template AND removal of the "Final answer:" cue). So B's drop vs v2 cannot be cleanly attributed -- it may be "latent does not reason" OR "decoding straight from the latent state without a re-anchoring cue is a weak readout." The control restores ONLY the cue (fair harness held fixed) to isolate the cause.

## v4 cue-restored control (readout confound) — 2026-06-05, Granite 3.3 2b, CPU

To attribute B's drop, the fair harness was held FIXED and ONLY the explicit "Final answer:" cue was restored for B (--b-cue), B-only (A/C unchanged from the full run).

| set  | B no-cue | B cue | A (CoT) | C (direct) |
|------|----------|-------|---------|------------|
| HARD | 0.375    | 0.25  | 0.75    | 0.25       |
| EASY | 0.5      | 0.5   | 0.875   | 0.875      |

FINDING: the cue does NOT rescue B. HARD: cue 0.25 <= no-cue 0.375 (the cue triggers TEXTUAL CoT that the 48-token answer budget truncates). EASY: cue 0.5 = no-cue 0.5, both far below direct 0.875.

WHY (from inspecting B-cue outputs): the cue re-anchors the model into textual chain-of-thought (e.g. "120 * (1/3) = 40 apples sold in the morning. 3. ...") instead of reading out the latent state. The cue makes B ABANDON the latent and reason in text (then gets truncated) -- it is not a latent readout.

=> CONFOUND RESOLVED: B's underperformance is NOT merely a no-cue readout artifact. Across BOTH zero-train readouts tested (terse no-cue / cue-into-CoT), latent handoff fails to yield reliable cheap answers. The READOUT is the crux and zero-train has no good one. This is the empirical case for a TRAINED bridge (Rung 2 / ClearAxon) -- echoing RecursiveMAS, which trained its projection rather than reading raw latents.

CAVEATS for future readers: n=8/set (small); last-number scoring is fair for A (reasons-then-answers) and C (terse) but can UNDER-credit B-cue when it answers-then-explains (e.g. an easy task emitted "30" first then kept talking -> scored on a later number); B-cue is truncation-limited at max_ans=48 (a larger budget would let cue-triggered CoT finish, but that measures CoT-with-a-latent-prefix, not a latent readout); CPU + a 2B model -- the definitive A-vs-B test wants a stronger model on GPU with a TRAINED readout.
