# Credit & Lineage

ClearSynapse is an **independent research implementation**. Its core mechanism --
a small *trained projection* that maps a model's last-layer hidden state back into
embedding space, so latent "thoughts" can be generated and transferred between
agents without decoding to text -- was introduced by **RecursiveMAS** as the
**RecursiveLink** module. Full credit for that mechanism belongs to its authors.

- **RecursiveMAS**, "Recursive Multi-Agent Systems," arXiv:2604.25917.
  Project: https://recursivemas.github.io  Code: https://github.com/RecursiveMAS/RecursiveMAS
  (RecursiveLink: a lightweight two-layer residual module; inner link projects the
  last-layer hidden state back to the input embedding space for same-model latent
  recursion, outer link transfers latent state across agents; trained via an
  inner-outer loop. Reported +8.3% acc, up to 2.4x speedup, up to 75.6% fewer tokens.)
- Related work we build on conceptually: LatentMAS (training-free latent working
  memory); vec2vec (unsupervised embedding translation), arXiv:2505.12540 -- which
  we treat as a **security** consideration (latent stores are translatable), not a feature.
- Related work we cite as an example, not a basis: **Nemotron-Labs Dory** (NVIDIA), a looped
  4B language model, and its training recipe, "One Model to Loop Them All: Elastic Latent
  Recurrence for Language Models," arXiv:2610.12582; predecessor "Dory1.0-4B: A Looped
  Normalized-GPT," arXiv:2611.03998. Weights are under OpenMDW-1.1. We use none of its code
  or weights. See `docs/theory-map.md` §3.1.

**This repository is NOT a fork of the RecursiveMAS code.** The harness here is
written from scratch from the paper's ideas. We rename concepts for a different
purpose -- sovereign, multi-node, audit-first latent comms -- and the renaming
claims no novelty over their mechanism:

| ours (purpose-specific) | basis |
|---|---|
| ClearSynapse (the comms thesis) | RecursiveMAS latent-space collaboration |
| ClearAxon (our trained bridge) | RecursiveLink (inner: same-model embedding projection; outer: cross-agent transfer) |
| Rung ladder 0 / 1 / 1.5 / 2 | our own experimental decomposition |

If we later incorporate RecursiveMAS code or checkpoints, we will fork properly and
carry their license. Where our findings **diverge** from theirs (e.g. our zero-train
negative result in Rung 1), we say so plainly and never attribute our results to them.
