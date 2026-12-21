# ClearSynapse — Architecture

**Status:** draft, 2026-12-21; rulings in §6 marked with Scotty's date are ratified, the rest are proposals. **Author:** Claude (co-architect). **Gate:** Scotty ratifies the rulings in §6; until then they are proposals a work order may cite only as "proposed". **Rests on:** `north-star.md` (invariants cited by number, never redefined here), `theory-map.md` (the evidence behind the choices). **Read next:** `roadmap.md`.

## 1. How to use this document

This is the source of truth for what ClearSynapse is shaped like and why each choice was made. Implementation detail belongs in work orders; this document constrains them. The roadmap tracks sequence; this tracks shape.

**Divergence rule:** any deviation from this document is recorded as a dated amendment (§10) with its reasoning. Undocumented drift is a defect, not a shortcut. A change to something that must stay true is not an amendment here: it goes to `north-star.md` and is re-ratified there.

Older design notes (`thesis.md`, `design.md`, `rig-gameplan.md`, `drift-observer.md`) stay as the reasoning record. Where they disagree with this document, this document wins and the disagreement is listed in §2.

## 2. Ground truth (measured 2026-12-21)

Measured by Claude through the Precision's command connector and `ssh furnace-forge`, around 08:54–08:57 UTC.

| What | Measured | Command |
|---|---|---|
| Repo `main` | `3a61c00` (merge of the audit-additions PR, 2026-07-03) | `git log -1` |
| Precision working clone `~/clearsynapse-run/repo` | at `fc27adb`, one merge behind `main`; venv is CPU torch | `git -C ~/clearsynapse-run/repo log --oneline -3` |
| Rung 1.5 result files in git | only `seq_additive.json` | `git ls-files` |
| Rung 1.5 result files on the Precision | `ctx_pilot.json`, `partial_ctx.json`, `mech.json`, `pilot_lonevec.json`, `firstnum_reeval.json`, `seq_additive.json` plus logs, in `~/clearsynapse-run/`. **No result file found for the two warm-start runs**; their numbers exist only in the README narrative. | `ls ~/clearsynapse-run` |
| Precision GPU | NVIDIA RTX A1000, 8188 MiB, 779 MiB in use | `nvidia-smi` |
| Furnace GPU | Intel Arc Pro B70 (`0xe223`), 30.3 GiB total, **7.7 GiB free**; the resident inference service holds the rest | `torch.xpu.mem_get_info()` in `~/inference/image/comfy-venv` |
| PyTorch on the B70 | `torch 2.14.1+xpu` sees the B70 (`xpu.is_available() == True`) in the image-generation venv; transformers 5.20.2 there. **No ClearSynapse venv exists on Furnace.** | `python -c "import torch; ..."` |
| Furnace toolchain | Python 3.14.4, uv 0.13.5; 854 GiB free on `/`; 60 GiB RAM | `python3 --version`, `uv --version`, `df -h`, `free -g` |
| Hardcoded paths in the Rung 1.5 scripts | Every pilot hardcodes `~/clearsynapse-run/...`; `run_probe.sh` writes to `/tmp`, against the repo's own rule | read the scripts |

**Corrections: what the docs believed, against what was measured.**

| Assumed (where) | Measured | Why it matters |
|---|---|---|
| CPU-only until the GPU is installed (`CLAUDE.md`) | The A1000 is installed on the Precision and the B70 runs on Furnace | The standing CPU-only constraint is retired; the rig moves to Furnace (§6) |
| The 8 GB A1000 is the binding wall (`rig-gameplan.md`) | On Furnace the wall is **free** B70 memory: 7.7 GiB beside the resident model, about 30 GiB only if the service is taken down | Memory planning must start from 7.7 GiB, and any run that needs more needs a window Scotty okays (§6) |
| "Finish Rung 1.5" is the next step (revival brief) | Rung 1.5's single-round arc **closed** on 2026-06-08: every variant scored 0. What is open is recursion plus a longer sequence plus scale | The first work order is a new, pre-registered recursion test, not a continuation of the old pilots (`roadmap.md` P1) |
| Rung 1.5 is auditable from the repo (implied by the README) | Five of six decisive results live only on the Precision; two have no result file anywhere | Evidence hygiene is its own work order (`roadmap.md` SYN-WO-0100) |

## 3. Shape and seams

```
            dev split (visible)              sealed split (architect-held seed)
                  │                                     │
                  ▼                                     ▼
 ┌──────────────── Rig (per work order) ────────────────┐   ┌──────────────┐
 │  Task loader ─► Roles (sender / receiver / …)         │   │ Sealed scorer│
 │                 │   one frozen base model             │   │ (run by the  │
 │                 ▼                                      │   │  architect)  │
 │            Channel: NL | Latent(adapters)             │   └──────┬───────┘
 │                 │            │                          │          │
 │                 │            └─► capture tap ──────────┼──► Capture store (outside git)
 │                 ▼                                      │
 │            Oracle / scorer (data/scoring.py)           │
 └─────────────────┬──────────────────────────────────────┘
                   ▼
           Results ledger (in git: experiments/<rung>/results/)
```

- **Model under test.** One frozen base model plus small trainable adapters: the inner link (latent thought → input embedding), the outer link (agent → agent), and later a LoRA on a looped block (lever B, `theory-map.md` §3). Adapters start at identity so one pass reproduces the base (north-star invariant 7).
- **Channel.** `NLChannel` and `LatentChannel` behind one interface, so the NL baseline and the latent arm run through the same loop, items and oracle (invariant 1). This is `rig-gameplan.md`'s design, kept.
- **Capture tap.** Sits on every latent hop, hands a copy to a background writer and returns at once (invariant 3). §5.
- **Sealed scorer.** Runs outside the builder's loop (invariant 2). §5.3.

**Which seams are boundaries:**

1. **The capture store is a security boundary.** Its contents are the most sensitive thing the project makes (invariant 4). It is reached only through the writer and a read tool that logs who read what.
2. **The sealed split is an integrity boundary.** The builder never holds the seed or the items that produce reported numbers. This is what stops the inner loop overfitting visible feedback from becoming a reported result.
3. **The Channel interface is a module boundary only**, not a trust boundary: both sides run in one process as one user.
4. **The seam with Sinapi and the Furnace router is an integration boundary, not yet built.** ClearSynapse produces a model and its evidence; the router serves it by role name; Sinapi is one caller. ClearSynapse never edits Sinapi or Furnace's router; changes there go through their own repos (furnace777, sinapi).

## 4. Target topology and the surfacing gate (north-star destination, not yet buildable)

Moved here from the 2026-06-05 north star (verbatim history in `history/north-star.md`).

A shared latent field (a "mesh"): agents deposit latent states with provenance into a store and retrieve by similarity, instead of only point-to-point hand-off. A per-hop **surfacing gate** decides keep-latent or decode-to-text. Same-model hops use an identity or minimal projection; different-model hops need a trained bridge.

**Hard gate.** The mesh rests on a faithful latent readout, which nothing in this repo has yet shown. The mesh is a destination; the rungs are the path.

The surfacing gate uses the same machinery as the drift observer (`drift-observer.md`): the worker is the plant, a cheap trained probe is the controller, and "surface" is the control action fired on a threshold. Capture (forensics, complete, after the fact) and the surfacing gate (intervention, selective, in the moment) are complementary: capture removes the audit burden from the gate, so the gate only has to decide whether to intervene now.

## 5. Measurement and audit design

### 5.1 Capture record

One JSON line per latent hop, appended to a hash-chained index:

| Field | Meaning |
|---|---|
| `record_id`, `prev_record_sha256` | sequence number and the previous line's hash (tamper-evident chain) |
| `tensor_sha256`, `shard`, `offset`, `shape`, `dtype` | hash of the raw bytes taken at capture, and where the bytes are stored |
| `model_id`, `model_revision`, `adapter_id`, `adapter_sha256` | exactly which weights produced it |
| `run_id`, `task_id`, `split` (`dev` / `sealed` / `public-test`) | which run and item |
| `hop_kind` (`inner-step` / `round-handoff` / `agent-handoff`), `round`, `step`, `layer` | where in the loop |
| `sender_role`, `receiver_role` | who sent it, who received it |
| `topk_shadow` | the top 10 tokens and probabilities from projecting the state through the LM head: a lossy, cheap anchor |
| `sender_gloss` | optional one-line note; **null in Phase 1** (it would cost a decode) |
| `retention_class`, `content_class` (`synthetic` / `public-benchmark` / `non-synthetic`), `captured_at_utc` | for purge and for invariant 4 |
| `record_sha256` | hash of this line without this field |

The top-k shadow is computed from the logits the model already produces where it produces them; where it would need an extra LM-head pass, the writer computes it off the hot path from the stored tensor.

### 5.2 Capture store

- Lives in the run directory (`$CLEARSYNAPSE_RUN_DIR/capture/`, default `~/clearsynapse-run/capture/` on Furnace), mode `0700`. **The writer refuses any target inside a git work tree** (invariant 4).
- Tensors go into `safetensors` shards keyed by run; the JSONL index points into them.
- `verify` walks the chain and re-hashes every tensor; any mismatch is a failure, never a warning.
- Retention: `synthetic` and `public-benchmark` content defaults to 90 days, then purge. **The writer refuses `non-synthetic` content until encryption at rest is implemented and ratified** (invariant 4; §8).
- Overhead is measured on every run: loop wall-clock with capture on against capture off, reported in the ledger. Design target: under 5% of loop time. Above that is a finding to report, not a reason to skip capture.

### 5.3 Sealed evaluation

- **Dev split:** visible to the builder, used for all training, tuning and choice of configuration.
- **Sealed split:** generated by the architect at review time with a seed that appears in no repo, work order or kickoff, using the repo's generator (`gen_synth.py` for synthetic arithmetic). The builder ships a `score_sealed` entry point that takes a frozen configuration and an items file; **the architect runs it once per frozen configuration** and records the run in the ledger. A configuration is frozen (its adapter hash recorded) before its sealed score exists.
- **Public test items** (e.g. the GSM8K test split) are useful but cannot be sealed, because they are public. They are reported as `public-test`, never as sealed.
- Paired scoring: the floor, the NL baseline and every latent arm are scored on the same items; uncertainty is a paired bootstrap 95% interval. Both first-number and last-number scoring are reported (`data/scoring.py`), with the one matched to the readout's habit named as primary.

### 5.4 Results ledger

Every run, failed or not, writes one JSON file under `experiments/<rung>/results/` in git (invariants 8 and 9): run id, git SHA, model revision and adapter hashes, every seed, package versions, device and dtype, the measured run-to-run spread, split sizes, the configuration, every arm's numbers with intervals, token counts and wall-clock per arm, capture overhead, and ten sample free-running decodes per arm. Raw tensors and checkpoints never go in git.

### 5.5 Decision rules are written before the run

Each phase's stopping and success rule is fixed in its work order before the first run against the sealed set, so a near-miss cannot be argued into a pass afterwards (the lesson Scotty drew on 2026-12-20 from the ClearSeal re-test rounds). Phase 1's rule is in `roadmap.md`.

## 6. Rulings (proposed; ratification pending)

| Question | Ruling | Reason |
|---|---|---|
| Where experiments run | Furnace, as `forge`, on the B70 through PyTorch XPU, in a project venv at `~/clearsynapse-run/.venv` built with uv | Furnace is the fleet's model training and inference box by Scotty's 2026-09-19 role split; the Precision stays production. The XPU path is proven on this machine (§2). |
| Which PyTorch | Pin the version already proven on the B70 (`torch 2.14.1+xpu`) and a matching transformers; record both in the ledger | A version that works on this exact driver stack is worth more than the newest one |
| Sharing the B70 | Runs fit inside the free memory beside the resident service by default (7.7 GiB measured). **A run that needs more may take the resident model off the B70, but only inside a window Scotty has okayed for that run, with the take-down and the restore logged, and the model put back the moment the run ends** (Scotty, voice call, 2026-12-21). Short benchmark checks stay under his 2026-11-07 ruling. The Precision's A1000 (8 GiB, lightly used) is also open to this work where it fits better (same call). | Without this the research is capped at whatever fits beside the resident model. Scotty confirmed nothing leans on the resident model live yet, so a bounded, logged window costs nothing in service; the window and the log keep it bounded as callers arrive. |
| Phase 1 model | Granite 3.3 2B instruct, the model behind every prior result | Changing model and mechanism together would leave any result uninterpretable. The target light-to-mid model is a separate choice (§8) |
| Phase 1 mechanism | Paper-faithful RecursiveLink first (latent sequences, additive receiver, recursion rounds, warm-start then end-to-end), before the depth-recurrence retrofit | It is the open axis of a rig that already exists, and the cheapest decisive test. Lever B gets its own phase (`theory-map.md` §3) |
| Phase 1 task family | Easy synthetic arithmetic with a masked receiver, as in Rung 1.5 | It is the 2B model's headroom regime and the masked receiver forces real transmission; GSM8K has no headroom at 2B (measured in June) |
| Own-task baseline (SYN-WO-1100 onward) | Two sources: an automatically scored slice of Furnace's existing model test suite, and code-with-tests tasks drawn from Scotty's own repos. **The set is frozen before the first run, and a held-back chunk is sealed and never tuned against** (scored only as §5.3 describes). | Scotty agreed on a voice call, 2026-12-21. Without the freeze and the held-back chunk the scores drift toward whatever was trained on, which is the Recurva failure (north-star invariant 2). |
| The NL baseline in Phase 1 | The sender writes its reasoning as text and the masked receiver reads it | That is the plain-language version of exactly the hand-off the latent arm makes, so the token and accuracy comparison is like for like (invariant 1) |
| Capture format | JSONL hash chain plus safetensors shards, outside git | Simple, inspectable, verifiable with standard tools |
| Work-order ids | Prefix `SYN`, scheme `SYN-WO-PSNN[a]` as defined in the repo-genesis skill | `CS` and `CSR` are already taken by other ClearForge repos |
| Builder model | Opus 5.5 as the main builder, per Scotty's 2026-11-01 builder ruling | House default |

## 7. Runtime, deployment and security posture

- **Runtime:** batch experiments only, started by a builder in a `forge` tmux session on Furnace. No service, port or listener is added (Furnace's no-listener invariant stays untouched). Nothing is deployed to the Precision.
- **Furnace itself is not changed.** No system packages, services, firewall rules, router configuration or drivers. A need for any of those becomes a PR on the furnace777 repo with its architect informed, per Scotty's routing rule.
- **Model weights** come from Hugging Face by exact revision; the revision is recorded in every ledger entry.
- **Secrets:** none are needed for Phase 1. If a gated model needs a token, it is read from the environment by name, never written to the repo or the ledger.
- **Capture store:** §5.2. Today every builder running as `forge` can read it. That is acceptable for synthetic content only; before any non-synthetic capture, the store needs its own user or encryption key (§8).

## 8. Open questions, with deciders

| Question | Decider | Blocks |
|---|---|---|
| Which light-to-mid model is the long-term target? (Candidates should be dense or MoE models with clean, open weights that the B70 can hold for adapter training, e.g. a 4–8B Qwen or Granite.) | Scotty, from an architect shortlist after Phase 1 | Phase 2 own-task baseline and Phase 3 |
| Encryption at rest and a dedicated reader for the capture store | Scotty, on an architect proposal | Any non-synthetic capture (Phase 2 onward) |
| Should Rung 2 be split into 2a (same-model multi-agent channel swap) and 2b (cross-model ClearAxon)? Proposed yes, as in `roadmap.md` | Scotty | Naming only; nothing is blocked |
| Licence, and whether any of this goes public | Scotty | Any publication |

## 9. Traceability

No governing external standard applies. The internal controls trace to north-star invariants as follows: §5.1–5.2 → invariants 3, 4; §5.3 → 2; §5.3–5.4 → 1, 8, 9; §6 "off means unchanged" (adapters at identity) → 7; §7 → 6; the observer (Phase 4) → 5.

## 10. Amendments

| Date | Change | Reason |
|---|---|---|
| 2026-12-21 | §5.4 ledger fields extended (seeds, package versions, run-to-run spread); traceability maps invariant 9. | North-star invariant 9 ratified 2026-12-21. |
| 2026-12-21 | §6 "Own-task baseline" ruled and its §8 question closed: Furnace test-suite slice plus code-with-tests from his repos, frozen before the first run, with a sealed held-back chunk. | Scotty, voice call, 2026-12-21 17:58Z, agreeing to the architect's recommendation. |
| 2026-12-21 | §6 "Sharing the B70" ruled and its §8 question closed: a run may take the resident model off the B70 inside an okayed, logged window, restored at once; the A1000 is also allowed. | Scotty's answer on a voice call, 2026-12-21 17:58Z, agreeing to the architect's recommendation and adding that nothing leans on the resident model yet and the A1000 is available. |
| 2026-12-21 | Created, with ground truth measured the same day. Took in the topology and surfacing-gate text from the 2026-06-05 north star (§4). | Revival of ClearSynapse; the repo had no architecture document. |

## 11. Provenance

Written 2026-12-21 by Claude (Opus 5.5) in the revival thread, from the repo at `3a61c00`, measurements in §2, `docs/audit-additions.md` (its EV-01–03 and capture-schema suggestions are folded into §2 and §5), and Scotty's standing rulings on Furnace (role split 2026-09-19, builder model 2026-11-01, service downtime for tests 2026-11-07, Furnace change routing 2026-11-30).
