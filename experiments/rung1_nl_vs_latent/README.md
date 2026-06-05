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
