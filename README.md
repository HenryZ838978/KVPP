# KVPP — Constant KV Slots replace Prefix Prefill

### Turn-Count-Invariant Response Latency in Native Voice Agents

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.24935784-blue)](https://doi.org/10.5281/zenodo.24935784)
[![Paper](https://img.shields.io/badge/paper-PDF-black)](paper/kvpp_turn_count_invariant_latency.pdf)
[![License](https://img.shields.io/badge/license-CC--BY--4.0-green)](https://creativecommons.org/licenses/by/4.0/)

> **Can an LLM answer like a person — the same speed at turn 200 as at turn 1, no matter how large the prefix has grown?**
>
> On one RTX 4090 with Qwen3-8B, at conversation depth 200:
> **2511 ms → 47.6 ms**, and the KV cache stops growing (**17,294 → 172 tokens**).

![KVPP showcase — 200 turns in 30 seconds](docs/media/kvpp_showcase.gif)

*Measured-data replay, 200 turns in 30 seconds. Left: a full prefix with prefix caching
— the KV block keeps stacking and the wait keeps growing. Right: KVPP — the slot count
never changes, only its contents do. Every latency in the clip is a measured value from
the result JSON in `experiments/`, not a simulation.*
[▶ full video (MP4)](docs/media/kvpp_showcase.mp4) · [interactive version](showcase/index.html)

![KVPP latency invariance](paper/figures/fig1_latency_invariance.png)

---

## The problem

In a voice conversation the thing a user feels is one number: **how long they wait between finishing their sentence and hearing you start talking.** That number is not throughput, and server-side serving metrics do not measure it.

It also gets worse every turn, because the whole history sits in the prefix.

## What KVPP does

Move the history **out of the prefix** and into a **constant bank of KV slots** (M = 64) plus a short window, and run retrieval **while the user is still speaking** (on partial-ASR output), so it is finished by the time they stop.

KVPP does not replace the KV cache. It replaces **the prefill pass that builds one from the raw history**. The slot count is constant by construction, so the KV token count — and the latency — stop tracking turn count.

## Measured (single RTX 4090, Qwen3-8B, depth 200)

| | first token | KV tokens | memory |
|---|---|---|---|
| Full prefix, no cache | **2511 ms** | 17,294 | 19.44 GiB |
| Full prefix + prefix cache | 78.1 ms | 17,294 | 19.43 GiB |
| **KVPP** | **47.6 ms** | **172** | **15.40 GiB** |
| **KVPP + retrieval (k=5)** | **75.6 ms** | 156–273 | 17.99 GiB |

The number that matters is not 47.6 — it is the **slope**. Against conversation depth, log-log: **−0.041** for KVPP, **+0.028** for prefix cache. Prefix caching does not solve this; it postpones it.

Same story inside the streaming budget. Within a 200 ms ASR chunk at depth 200, KVPP spends **45.4 ms** while prefix cache has climbed to **73.3 ms** — history is eating the budget that lets you think while the user talks.

## What it costs

Stated up front, because it is real:

| probe accuracy | KVPP + retrieval | full prefix |
|---|---|---|
| persistent profile facts | **0.775** | 0.736 |
| mid-conversation detail | 0.454 | 0.440 |
| a pre-registered profile guardrail | **FAILS** | — |

Persistent facts come back **better** than with full prefix and stay flat across depth tertiles (0.75/0.73/0.71 against the baseline's 0.68/0.55/0.52). Mid-conversation detail is roughly at parity, and one pre-registered criterion fails. We report it rather than move the goalposts.

**The contribution is latency invariance at an acceptable, quantified memory cost** — not memory parity.

## The negative result that bounds the approach

Five pre-registered rounds, each frozen before the test set was read:

- Drive retrieval recall to **1.000** — every gold turn in context — and accuracy is still **0.462**. **192 of 357** probes are answered wrong *with the evidence already present*. The gap is **readout**, not retrieval.
- Compress the inserted context **4.8×** (367 → 76 tokens) and the profile interference does not shrink at all. So interference is driven by **relevance and noise**, not token volume.
- Three unrelated compact-state designs all land at ≈ 0.23, against 0.373 for constant slots and **0.511** for an uncompressed full prefix. That band looks like a property of compact state, not an implementation bug.
- Teacher-forced KL and LLM-judge win rates both **failed guardrails** — one scored 60.30% while carrying someone else's history, the other tracked fluency rather than recall.

## Repository

```
paper/        PAPER.md, PDF, and the figure-generating script
showcase/     interactive replay of the measured latencies + headless video renderer
report/       technical report (HTML slides)
experiments/  five rounds: task definitions → pre-registrations → reports,
              per-round code, frozen splits + md5s, and every result JSON
              behind the numbers above. DEVLOG.md is the development log.
```

Every figure in the paper resolves to a committed JSON file. Held-out sets were read exactly once per round.

**Reproduce the showcase video:**

```bash
bash showcase/render_video.sh
```

## Scope

This is the **LLM layer** of a native voice pipeline. Turn-taking/VAD, ASR and TTS are separate lines of work.

It is **not** a server-side serving optimisation and is not compared against one. vLLM, SGLang, paged attention and prefix caching optimise throughput and memory across concurrent requests; KVPP optimises the wait inside a single conversation. They compose rather than compete.

## Citation

```bibtex
@techreport{zhang2026kvpp,
  title     = {Turn-Count-Invariant Response Latency in Native Voice Agents:
               KVPP --- Constant KV Slots replace Prefix Prefill},
  author    = {Zhang, Jing},
  year      = {2026},
  doi       = {10.5281/zenodo.24935784},
  url       = {https://doi.org/10.5281/zenodo.24935784}
}
```

## Acknowledgement

Experimental compute for this work was provided by **ModelBest**.

The complete development log — including process incidents, failed rounds, and pre-registration records — is open-sourced in [`DEVLOG.md`](experiments/DEVLOG.md). It is published so that other agents can audit the process and reproduce the results, and so that the conclusions here can be improved upon rather than merely inherited.

---

*Licensed CC-BY-4.0.*
