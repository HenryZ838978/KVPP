# Turn-Count-Invariant Response Latency in Native Voice Agents
## KVPP — Constant KV Slots replace Prefix Prefill

**Jing Zhang** (Henry Z.)
2026-12 · DOI: `10.5281/zenodo.24935784`

---

## Abstract

Native voice agents are judged on a quantity that server-side serving metrics do not
measure: how long a user waits between finishing their sentence and hearing the agent
begin to speak. In a conversational deployment this wait grows with dialogue depth,
because the whole history must be in the prefix. We introduce **KVPP** (*Constant KV
Slots replace Prefix Prefill*): the history is moved out of the prefix and into a
**constant bank of KV slots** (M = 64) plus a short window, with text retrieval that
completes *while the user is still speaking* (driven by partial-ASR output). KVPP does
not replace the KV cache — it replaces the prefill pass that builds one from the raw
history. The KV token count then becomes constant by construction — 156–273 tokens
across the entire depth range — and response latency stops tracking turn count.

On a single RTX 4090 with Qwen3-8B, time-to-first-token at depth 200 is **47.6 ms**
for KVPP without retrieval and **75.6 ms** with retrieval enabled, against
**78.1 ms** for a full-prefix baseline with prefix caching and **2511 ms** without it.
The log-log slope of TTFT against conversation depth is **−0.041 ≈ 0** for KVPP and
**+0.028** for prefix cache (Figure 1a); against utterance length it is **−0.005** for
KVPP versus **+0.084** for prefix cache; with retrieval, the saturated-region slope is
**−0.011 ms/turn**. The
same invariance holds inside the streaming budget: within a 200 ms ASR chunk KVPP
spends 45.4 ms at depth 200, while prefix cache has risen to 73.3 ms — history is
consuming the streaming budget. We argue that these interaction-layer quantities
(chunk budget, whether writes hide inside TTS playback, post-utterance TTFT) constitute
an evaluation protocol in their own right, and that they are not covered by server
throughput metrics.

We are explicit about the cost. All memory numbers in this paper are **probe accuracy**
— the fraction of held-out probe questions answered correctly — not retrieval recall;
the two are reported separately and never mixed. Static profile accuracy under constant
slots is *higher* than full prefix (0.775 vs 0.736) and stays flat across depth tertiles
(0.75/0.73/0.71, against the baseline's 0.68/0.55/0.52), while mid-conversation detail
accuracy is **0.454 vs 0.440** — a paired difference of only **+1.36 pp,
95% CI [−1.48, +4.14]** — and our pre-registered profile guardrail **fails**
(−1.31 pp against the primary baseline; −5.24 pp, CI [−9.60, −1.08], against the
constant-slot baseline, a statistically significant regression). Five pre-registered
rounds also establish a negative result that bounds the approach: with retrieval recall
driven to **1.000**, accuracy remains **0.462**, with **192 of 357** probes answered
incorrectly *while the gold turn was already in context*. Compressing the inserted
context **4.8×** does not reduce the profile interference at all, so the interference
is driven by relevance and noise content rather than token volume. The residual gap is
in readout and distractor robustness, not retrieval coverage. The contribution is
therefore latency invariance **at an acceptable, quantified memory cost** — not parity
with full prefix on memory.

---

![Figure 1](figures/fig1_latency_invariance.png)

**Figure 1 — Latency is independent of turn count.** Single RTX 4090, Qwen3-8B
(no-thinking), conversation depth 1→200, depth-sweep protocol. (a) Time to first token:
full prefix reaches 2511 ms and prefix caching 88.4 ms at the last turn, while constant
slots stay at 45.6 ms. (b) Peak GPU memory. (c) KV tokens actually in context —
constant by construction under KVPP. The claim is the **slope**, not the absolute
number: prefix caching does not remove the growth, it postpones it. (Headline figures
elsewhere in this paper — 78.1 ms and 47.6 ms at depth 200 — come from the streaming
protocol of §5.2, which measures the wait after the user stops speaking; the two
protocols agree on the shape and differ by a few ms in level.)

## 1. Introduction

### 1.1 The constraint comes from the scenario

This work is scoped to one deployment: a natural, fluent spoken conversation with an
agent. That setting supplies hard constraints that are not negotiable, and the metrics
follow from them rather than from serving throughput:

- Speech arrives in **ASR chunks of ~200 ms**. Any per-chunk work the LLM does must fit
  inside that budget or the stream falls behind.
- Synthesized speech plays back for roughly **15.75 s per turn** in our pipeline. Any
  write-side bookkeeping that fits in that window is effectively free.
- Human tolerance for the gap between "I stopped talking" and "it started talking" is
  on the order of **a few hundred milliseconds**. This is the quantity the user
  actually experiences.

None of these are throughput questions. They are single-user waiting-time questions,
and they are what a voice agent is graded on.

### 1.2 What this paper does not compare against

We do **not** position this work against vLLM, SGLang, modified attention kernels, or
KV-cache management systems, and we do not claim to outperform them. Those systems
optimize **server-side throughput and memory across concurrent requests**; we optimize
**the wait experienced by one user in one turn**. These are different objectives, and
the techniques compose rather than compete — a deployment can run our slot
representation *on top of* an optimized serving stack. Treating those systems as weak
baselines would be a category error.

Our actual point of comparison is **prefix caching**, because it is the honest
strong baseline for our objective: it is what you reach for first when you want a
conversational agent to stop re-prefilling its history. Our claim is that prefix
caching does not remove the dependence on turn count, it defers it — the KV tensor
still grows, memory still climbs linearly, and the streaming budget is still eroded.

### 1.3 Scope: the LLM layer only

The voice pipeline this work belongs to has five components (turn-taking/VAD, ASR, the
LLM, TTS, and the streaming orchestrator). **This paper covers only the LLM layer.**
The other four are separate work with separate reports; they share this narrative
setting but are not coupled to it, and none of their measurements are required for the
claims here. This is deliberate: each module can be revised later without invalidating
what is published about the others.

### 1.4 Contributions

1. **An architecture** in which conversation history lives in a constant-size KV slot
   bank plus a short window, with retrieval scheduled into the user's speaking window
   (§3), making KV token count constant by construction.
2. **A latency-invariance result** measured on fixed hardware across depths 1–200,
   with the per-chunk streaming budget and write-side costs reported alongside TTFT
   (§5).
3. **An interaction-layer evaluation protocol** — chunk budget occupancy, whether
   writes hide inside TTS playback, post-utterance TTFT — which we argue is the
   appropriate basis for grading a voice agent's LLM layer under these deployment
   constraints, and which server throughput metrics do not
   cover (§4).

Supporting analyses (§7) establish why simpler designs do not work and where the
residual error actually lives; §8 states the limitations, including a failed guardrail.

---

## 2. Related work and where the boundaries are

Four neighbouring literatures, and our relationship to each.

**Server-side inference optimization.** Continuous batching, paged attention,
quantized or restructured attention kernels, and KV-cache eviction or offloading
reduce cost per served token and raise aggregate throughput. We do not compare against
these and do not compete with them: their objective is throughput and memory across
requests, ours is one user's waiting time in one turn, and the two **stack**. Our
constant-slot representation reduces what any such system has to hold in the first
place.

**End-to-end speech models.** Systems in the Moshi family achieve very low interaction
latency by operating directly on audio with a tightly bounded context. That is a
genuine solution to the latency problem, obtained by **restricting how much history is
kept**. Our setting is the opposite constraint: we want the agent to remain a
long-memory conversational partner — to still know what you said two hundred turns
ago — while holding latency flat. Keeping the history *and* the latency is the harder
version of the problem, and §6 reports honestly how far we get on the memory half of
it. The two approaches answer different questions about the same scenario.

**External-memory agents.** MemGPT/Letta-style systems are the closest in intent: move
the long history out of the context window and page it back in on demand. The
difference is *when* the paging happens. There, retrieval is triggered by the model
itself, mid-turn, as a function call — so the fetch, and the LLM call that decides to
fetch, both sit on the critical path between the user finishing and the agent speaking.
KVPP fixes the slot budget in advance and runs retrieval **while the user is still
talking**, so neither cost is in that window. We did not benchmark these systems:
their latency is dominated by an extra model call whose cost is set by the agent
framework rather than by the memory design, which would make the comparison
uninformative. The effect is measurable in our own system instead — the identical
retrieval on the critical path costs **269.1 ms** against **75.6 ms** asynchronously
(§5.3) — and that gap, not a framework benchmark, is the argument.

**Long-context and compressed memory.** This is the literature we are genuinely
comparable to: recurrent memory transformers, AutoCompressor-style summarization into
soft prompts, gist tokens, and streaming-attention / sliding-window schemes all
compress or bound history so that cost stops scaling with it. **We ran this comparison
on the same backbone and the same data**: on our held-out test set, a raw sliding window
scores **0.195** and a recurrent-slot rewrite chain **0.233**, against **0.373** for
constant slots and **0.511** for an uncompressed full prefix (§7.2). Constant slots are
the highest of the three compact-state routes we implemented and still 13.8 pp below the
uncompressed ceiling — the only point in this comparison that is neither at the
compact-state floor nor at full cost. We report the less convenient half of the
comparison in the same breath, because it is what makes the result interpretable: all
three compact-state routes land in the same ~0.23 band, and it is the presence of the
uncompressed 0.511 that lets us read that band as a property of compact state rather
than a defect of one implementation.

---

## 3. Method: KVPP

KVPP has three parts: a constant bank of KV slots that replaces the prefilled
history (§3.1), retrieval scheduled into the speaking window (§3.2), and the
state router used to write the slots (§3.3).

### 3.1 Constant KV slots

A bank of **M = 64 KV slots** is prepended to every forward pass. The slots carry
persistent user state — the things that are true across the whole relationship
(identity, standing preferences, long-running commitments). They are produced by a
small trained writer and are **fixed in number**: the slot bank does not grow as the
conversation proceeds. Together with a short window of recent raw turns, this gives a
prefix whose KV length is constant by construction. Measured across depths 1–200, the
total KV token count stays within **156–273 tokens**.

This is the structural reason the latency result holds. If the paper is reduced to one
number, it is this one: the comparison baseline reaches **17,294** KV tokens at depth
200 on the same conversations, against **156–273** for the slot bank.

### 3.2 Asynchronous retrieval inside the speaking window

Constant slots alone lose mid-conversation detail (§6). We recover part of it with
ordinary text retrieval over past turns — bge-m3 embeddings, a bge-reranker-v2-m3
cross-encoder, top-k = 5 turns inserted immediately before the current question.

The scheduling is the part that matters for latency. Retrieval is **not** run after the
user stops speaking. It runs *during* speech, every 4 ASR chunks (~800 ms), using the
partial-ASR transcript available at that moment; by the time the user finishes, the
retrieved turns are already in hand. We report both protocols, because the difference
carries the claim: at depth 200, running retrieval on the critical path costs
**269.1 ms**, while the partial protocol costs **75.6 ms**.

Write-side bookkeeping — indexing a completed turn — costs **4.4 ms/turn**, against
15.75 s of TTS playback. It disappears into the gap entirely.

### 3.3 The state router

An earlier round of this project evaluated a learned recurrent state as the memory
substrate: a **delta-rule state router**, i.e. a DeltaNet-style matrix state updated by
the delta rule. It is not part of the final architecture — §7.2 reports why — and the
shipped design is constant KV slots plus retrieval.

(Terminology note: this component is *not* Mamba and not a selective SSM. There is no S6
mechanism, and `mamba_ssm` is not installed in the experimental environment. We state
this because linear-attention state variants are frequently conflated under that name.)

---

## 4. An interaction-layer evaluation protocol

We grade the LLM layer on three quantities derived from §1.1, not on throughput:

1. **Post-utterance TTFT** — milliseconds from end of user speech to first generated
   token. This is the wait the user feels.
2. **Chunk budget occupancy** — forward time per 200 ms ASR chunk during speech. If
   this approaches the budget, the agent cannot think while listening, and all work is
   pushed onto the critical path.
3. **Write-side hiding** — whether per-turn bookkeeping fits inside TTS playback.

The second is the one most often missed, and it is where prefix caching quietly
degrades: per-chunk forward time rises from **44.4 ms at depth 30 to 73.3 ms at depth
200**, while KVPP stays at **47.7 → 45.4 ms**. Aggregate tokens/second would
report both systems as healthy.

Memory quality is scored separately by a rule-based protocol over three probe classes —
`profile` (persistent facts), `mid` (something stated mid-conversation), and `update`
(a fact whose value was later revised) — each further split into `direct` and
`implicit` phrasing. Generation hygiene (looping rate, reasoning-tag leakage, response
length) is tracked as a guardrail. We do **not** use an LLM judge as a primary
criterion, for reasons given in §7.4.

---

## 5. Latency results

Single NVIDIA RTX 4090, Qwen3-8B (no-thinking, greedy decoding), a 220-turn
concatenated conversation sampled at depths 5/30/80/130/199.

### 5.1 Depth scaling

| Condition | TTFT @ depth 200 (ms) ^a | Peak VRAM (GiB) | KV tokens in context | log-log slope, TTFT vs utterance length ^b |
|---|---|---|---|---|
| Full prefix, no cache | 2511 | 19.44 | 17,294 | — ^c |
| Full prefix + prefix cache | 78.1 | 19.43 | 17,294 | **+0.084** |
| **Constant slots** | **47.6** | **15.40** | **172** | **−0.005** |
| **Constant slots + retrieval, k=5** | **75.6** | 17.99 | 156–273 | — ^d |

^a Streaming protocol (§5.2): elapsed time from the user finishing their utterance to
the first output token, at conversation depth 200.
^b Slope against **utterance length** within the streaming protocol — the quantity the
streaming budget depends on. The slope against **conversation depth**, which is the
invariance claim of this paper, is **+0.028** for prefix cache and **−0.041** for
constant slots (Figure 1a, depth-sweep protocol). The two protocols answer different
questions; their slopes are not comparable with each other.
^c Not reported: this arm re-prefills the whole history every turn, so its cost is
dominated by depth rather than by utterance length.
^d The retrieval arm is characterised by a saturated-region slope of **−0.011 ms/turn**
against depth (§5.2) rather than by a log-log fit.

The constant-slot arm's TTFT is flat to measurement noise across the whole range
(45.1–57.0 ms over depths 13–199). Peak VRAM is likewise flat at 15.40 GiB, against a
linear climb to 19.43 GiB for the baseline.

With retrieval enabled, the partial-protocol series across depths 5/30/80/130/199 is
**63.2 / 77.4 / 62.2 / 62.4 / 75.6 ms** — non-monotone, within noise, and with a
saturated-region slope of −0.011 ms/turn. The depth-200 figure of 75.6 ms sits below
the same-run prefix-cache reference of 77.1 ms.

![Figure 2](figures/fig2_streaming_budget.png)

**Figure 2 — The speaking window.** (a) Work done per 200 ms ASR chunk while the user
is still talking: at depth 200 prefix caching has climbed to 73.2 ms of the budget
while KVPP stays at 45.4 ms. (b) The wait the user actually feels, after they stop
speaking.

### 5.2 Streaming budget

| | depth 30 | depth 200 |
|---|---|---|
| Constant slots, per-chunk forward | 47.7 ms | **45.4 ms** |
| Prefix cache, per-chunk forward | 44.4 ms | **73.3 ms** |

Against a 200 ms budget, both are nominally fine at depth 200 — but the trend is the
point. One of these systems can still afford to think while listening at depth 500;
the other cannot.

### 5.3 Protocol and cost accounting

Critical-path retrieval at depth 200 costs 269.1 ms, versus 75.6 ms for the partial
protocol: **the asynchronous schedule is a precondition for the claim**, not an
optimization on top of it. Component costs at depth 199, k=5: embedding-pool
construction 150.8 ms and partial retrieval 398.1 ms, both absorbed into the speaking
window; write-side indexing 4.4 ms/turn against 15.75 s of playback.

**Measurement caveat.** Depth sweeps were taken under `torch.no_grad()`. An earlier
round's retrieval timings were taken without it and carry autograd graph-construction
overhead (~25% on block means); those numbers are not directly comparable to these and
are reported separately. An out-of-memory failure in the baseline harness was traced to
autograd graphs accumulating across cached-prefix calls (+3.91 GiB on a 539-token
prefill); it was fixed before the reported runs, and post-fix memory accounting matches
theory.

---

## 6. Memory results

Held-out test set: 243 synthetic conversations, 1290 probes (mid 736 / profile 382 /
update 172), **read exactly once**. Paired differences are bootstrap CIs resampled over
conversations, 10,000 draws.

| Condition | mid acc. ^a | profile acc. ^a | update acc. ^a | Δ mid vs full prefix ^b |
|---|---|---|---|---|
| Constant slots, no retrieval | 0.254 | **0.775** | 0.081 | −18.61 pp [−23.77, −13.59] |
| Full prefix *(baseline)* | 0.440 | 0.736 | 0.337 | — |
| Oracle retrieval *(upper bound)* ^c | 0.519 | 0.775 | 0.314 | +7.88 pp [+2.75, +12.88] |
| **Constant slots + retrieval, k=5 *(proposed)*** | **0.454** | 0.723 | 0.302 | **+1.36 pp [−1.48, +4.14]** |

^a Probe accuracy: fraction of held-out probe questions answered correctly, scored by a
frozen rule-based scorer (§4). This is not retrieval recall; recall is reported only in
§7.3.
^b Paired difference against the full-prefix baseline on the same probes, 95% bootstrap
CI resampled over conversations (10,000 draws).
^c Oracle retrieval inserts the turn that actually contains the answer. It is an upper
bound on what any retriever could deliver, not a deployable condition.

*Note:* all four conditions share one backbone, one decoding setting and one held-out
set, read exactly once.

**We report this table in the abstract rather than an appendix.** Read plainly:

- **Static profile accuracy is the one place constant slots beat full prefix**: 0.775 vs
  0.736, and — measured across depth tertiles — 0.75/0.73/0.71 against the baseline's
  0.68/0.55/0.52. Full prefix *dilutes* attention over persistent facts as history
  grows; a fixed slot does not. This is a real, mechanism-level win.
- **Mid-conversation detail is a tie at best.** +1.36 pp with a CI that includes zero.
  Our pre-registered bar was a CI lower bound above −2 pp, which it clears at −1.48 —
  so the criterion passes, but it passes *weakly*, and we label it as such.
- **The gain is not where it appears to be.** Point-level pairing shows the mid gain is
  entirely on the `direct` side (net +10 flips). On `implicit` phrasing it is **31
  flips to correct and 31 to incorrect — net zero**. Retrieval perturbs implicit-probe
  answers effectively but without direction. An earlier round's apparent "retrieval
  closes the implicit gap" was this two-way churn averaging out.
- **The profile guardrail fails.** Against the primary baseline, −1.31 pp (a point
  comparison, pre-registered, FAIL). Against the constant-slot baseline the same
  quantity is **−5.24 pp, CI [−9.60, −1.08]** — upper bound below zero, a
  **statistically significant regression**. We changed this guardrail's denominator
  between rounds for a defensible design reason, and we state the consequence plainly:
  **switching the denominator converted a significant profile regression into a
  non-significant one.** The underlying degradation did not change.

The ordering of that failure suggested interference proportional to inserted volume:
inserting **1** gold turn leaves profile exactly at the constant-slot level (0.7749);
inserting **5** retrieved turns costs −1.31 pp; inserting **5 mismatched** turns costs
−13.35 pp. Insertion per se is not harmful. We tested the volume reading directly and
it does not survive — see §7.3.1.

---

![Figure 3](figures/fig3_memory_tradeoff.png)

**Figure 3 — The quantified memory cost.** (a) Probe accuracy by fact type. Constant
slots recall persistent profile facts **better** than a full prefix (0.775 vs 0.736);
retrieval recovers mid-conversation detail (0.454 vs 0.440) but costs some profile
accuracy (0.723). Update-type facts remain the weakest axis. (b) Profile accuracy against
how long ago the fact was stated: the full prefix decays as it grows, constant slots
do not.

## 7. Analysis: why the simpler designs do not work

### 7.1 Why not write residuals at every step?

Holding state, update rule, and backbone fixed and changing **only the delivery
mechanism** — per-step residual writes versus KV-slot delivery — looping rate moves
from **40% to 1%** and judged win rate from **5.99% to 23.47%**, with non-overlapping
CIs. Per-step residual injection damages generation itself. Delivery mechanism is
causal, and this is why the final design delivers through KV slots.

### 7.2 Why not just use a bigger compact state?

Three mutually independent compact-state routes — a recurrent slot-rewrite chain, an
exogenous projection of a frozen delta-rule state, and a raw sliding window — all land
at approximately **0.23** on the held-out set (0.233 / 0.233 / 0.195, against 0.373 for
constant slots and 0.511 for full prefix). Three unrelated mechanisms hitting the same
ceiling reads as a property of compact state, not a defect in one implementation. Note
that this argument rests on **independent routes converging**, not on an exhaustive
sweep of state variants.

### 7.3 Where is the residual error, really?

Our prior round attributed the mid-conversation gap to retrieval coverage, and this
round falsified that. Driving recall to its maximum:

| Arm | recall@k | mid | accuracy *given gold in context* |
|---|---|---|---|
| k=2 | 0.275 | 0.445 | 0.510 |
| k=5 | 0.625 | 0.476 | 0.480 |
| k=10 | 0.810 | 0.479 | 0.460 |
| **k=50 (ceiling)** | **1.000** | 0.476 | **0.462** |

With **every** gold turn in context, accuracy is **0.462**: **192 of 357** probes are
answered wrong with the evidence present. Worse, accuracy-given-gold **decreases
monotonically** as k grows (0.510 → 0.462) and the absolute count of in-context errors
rises monotonically (48 → 192). Adding retrieved turns both dilutes the gold turn and
manufactures new opportunities to answer incorrectly.

Decomposing the mid gap: a coverage term of +3.08 pp (CI includes zero), a presentation
term of +3.08 pp (CI includes zero), and a **residual term of 48.1 pp** — the share
that remains when retrieval is perfect and the evidence is presented in its cleanest
form. The residual term dominates. *(Caveat: in-context and out-of-context probes are
not randomly assigned, so the accuracy difference between them carries a selection
effect and should not be read causally.)*

**This is the structural ceiling of the constant-slots-plus-retrieval design.** The
remaining work is readout and distractor robustness, not retrieval.

### 7.3.1 Interference is not driven by inserted volume

§6 reported a monotone ordering — 1 gold turn costs nothing, 5 retrieved turns cost
−1.31 pp, 5 mismatched turns cost −13.35 pp — which invites the reading that
interference scales with the number of inserted tokens. We tested that reading
directly and it does not hold.

We compressed the same k=5 retrieved turns into a short summary with the frozen
backbone, reducing inserted context from **367 to 76 tokens** (compression ratio
0.207, a **4.8×** reduction) while keeping the retrieval chain, the insertion position,
and every other component fixed. If volume drove interference, profile should have
returned toward the 1-gold-turn level, where degradation was zero.

It did not move. On the held-out set, profile was **−13.3 pp against the constant-slot
baseline (CI upper bound −9.0)** and **−5.5 pp against full prefix (significant)** —
and **−3.4 pp against the uncompressed 5-turn condition (CI crosses zero)**, i.e. no
improvement whatever. The primary guardrail failed on **all six** prompt variants in
selection (−11.6 to −18.7 pp). Meanwhile mid and update retained their large gains
(+26.2 pp and +13.1 pp over the constant-slot baseline, both significant), so the
summaries did carry the facts — they simply did not stop the profile interference.

Two findings fall out of this. First, **interference is driven by the relevance and
noise content of what is inserted, not by its token count**; the monotone ordering in
§6 is confounded with relevance, since mismatched turns are both more numerous and
wholly irrelevant. Second, one mechanism in the summariser was isolated and repaired:
abstractive phrasing cost an additional −7.1 pp relative to uncompressed insertion,
and two independent fixes — constrained wording and verbatim extraction — removed that
penalty **equally**, which is what one expects when a single mechanism is responsible.
Neither rescued the primary guardrail.

Generative compression is also **latency-infeasible** in this setting, independent of
its accuracy: **97.4%** of its cost is token-by-token decoding (median **1615 ms**; an
80-token summary approaches 3.3 s). The tail window itself stays fast (46–48 ms across
five depth bands), but compression consumes **2.4–5.5×** the speaking-window budget and
the tail window leaves only 2.4 ms of headroom. Moving it to the inter-turn write path
would require a query-independent summary, which is the structured-write variant already
rejected in §7.5. The general lesson for this pipeline: **any component that generates
token-by-token cannot enter the real-time path.** An extraction-based compressor that
preserves temporal anchors remains untested and is the only latency-viable route.

![Figure 4](figures/fig4_coverage_ceiling.png)

**Figure 4 — Coverage is not the bottleneck.** Driving retrieval recall from 0.275 to
**1.000** — every gold turn present in context — leaves accuracy flat at **0.462**.
Accuracy *given the gold turn is already in context* even declines slightly as k grows,
because added turns dilute the evidence and create new ways to answer wrong.

### 7.4 Why rule-based scoring was used instead of KL or LLM judges

A teacher-forced KL recovery rate of 60.30% looked like a pass until a guardrail
substituted *another conversation's* history and the metric fell by only 0.69 pp
(ratio 0.9886) — the metric was not measuring memory. Separately, judged win rate
tracks **generation cleanliness** rather than recall: a fluent-but-amnesic configuration
scores 23.47% against a degraded-but-accurate one at 5.99%. And a rubric that showed
the judge the reference answer lost all discriminative power (win rates 0.500–0.511
across six pairings, 85–97% two-way ties). We therefore score memory with rules and
treat judges as inconclusive.

### 7.5 Rejected components

- **Alternative reranker (gemma-based):** worse on every axis — recall 0.770 vs 0.810,
  mid 0.435 vs 0.479, and 34 ms vs 16 ms per query. *Caveat: the scoring prompt format
  was chosen empirically, not taken from an official specification; the negative result
  does not extrapolate to that reranker family in general.*
- **Pseudo-relevance-feedback query expansion:** +0.34 pp on mid, recall identical to
  baseline to three decimals, no change in profile or update. Its premise — that
  embedding recall was the bottleneck — was already falsified by the ceiling arm.
- **Combination of the two:** cancelled with its components.
- **Rerank-score thresholding (insert nothing when the top-1 score is low):** the
  intent was to protect profile probes by skipping retrieval when nothing relevant was
  found. It does not separate the two cases. Scored over all mid probes, the top-1
  rerank score when the gold turn *is* in the candidate pool has median −0.63, and when
  it is *not* in the pool, median +5.81 — the distributions overlap, and the reranker
  scores wrong turns *higher* when the right one is absent. Across three thresholds,
  profile was not recovered and mid fell below the ungated condition (0.430/0.424/0.401
  against 0.459), i.e. the gate removed useful retrieval.
- **Wrapper formatting (retrieved turns packed into one reference message):** motivated
  by the observation that a structured-fact arm damaged profile far less (−2.9 pp) than
  raw-turn insertion (−6.1 pp), suggesting the insertion *form* was responsible. It is
  not: wrapping scored 0.695/0.439 (k=2) and 0.652/0.465 (k=3) on profile/mid against
  0.713/0.449 and 0.677/0.459 for ordinary turn-pair insertion — no better, and worse at
  k=2. The structured-fact advantage comes from its *content* (clean key–value facts
  rather than raw-turn noise), not from message structure.
- **Generative summary compression of retrieved turns:** rejected on the primary
  guardrail across six prompt variants and confirmed on held-out data, and
  latency-infeasible besides (§7.3.1). It is reported here because its negative result
  falsifies the volume reading of interference, not merely because it failed.

### 7.6 Deployment recommendation

Route by probe class, on the evidence above (routing itself requires validation on an
independent set): **profile questions → constant slots alone** (highest score of any
configuration at 0.775, and zero retrieval latency); **mid/direct and update →
retrieval at k=5**; **mid/implicit → retrieval may be disabled** (net zero gain, and 31
probes actively damaged, so disabling it saves ~75 ms of TTFT at no measured cost). Use
k=5 — chosen by the latency criterion, since k=10 buys +0.3 pp of mid for +40 ms of
TTFT. Run all retrieval on the partial protocol.

---

## 8. Limitations

1. **A pre-registered criterion failed.** The profile guardrail fails as described in
   §6, significantly so under the alternative denominator. We report it rather than
   retrofitting the guardrail, and we did not run additional arms after the test set
   was consumed.
2. **Same-family state variants were not measured.** Mamba2 and gated-linear-attention
   variants were not run. We expect no improvement, since the delta rule is the
   strongest member of that family for key-value recall — but this is an expectation,
   not a measurement. The "mechanistic ceiling" claim in §7.2 rests on three
   independent routes converging, deliberately *not* on an exhaustive state sweep.
3. **Single backbone.** The three most recent rounds use only Qwen3-8B. An earlier
   round covered four model families (Qwen2.5-7B, Llama-3.1-8B, Yi-1.5-6B, Qwen3-8B)
   with consistent direction but real between-family variation; the specific numbers
   here have not been reproduced across backbones.
4. **Thin long-depth buckets.** In the cross-family round, the long-conversation bucket
   held only 30 conversations and 10 probes — too thin to support conclusions in either
   direction.
5. **Synthetic data.** All conversations are synthetic, not collected from real users.
6. **Retrieval yields no net gain on implicit probes**, and the residual gap is in
   readout (§7.3). The approach as described does not close mid-conversation recall to
   full-prefix parity, and no configuration we tested does.
7. **We have not identified what the interference actually is.** §7.3.1 rules out
   inserted token volume, and the rejected-components list (§7.5) rules out the two
   cheap presentation fixes — rerank-score thresholding and wrapper formatting — but a
   positive account of why inserted turns
   degrade constant-slot profile readout — and a repair for it — remains open. One
   secondary observation points at temporal structure: summarisation appeared to cost
   update-type accuracy in selection (−15.4/−16.9 pp) but the effect did not reproduce on
   held-out data (−7.39 pp, CI upper bound exactly 0.00), so whether flattening turn
   order harms update-type accuracy is undecided at our sample size. If it holds, any
   compression or memory write would need to preserve turn-order anchors.

---

## 9. Conclusion

KVPP — moving conversation history from the prefix into a constant KV slot bank, and
scheduling retrieval into the window where the user is still speaking — makes an LLM's
response latency effectively independent of how long the conversation has been going —
flat TTFT, constant KV tokens, constant memory, and a streaming budget that does not
erode with depth. For a voice agent, that invariance is the property that decides
whether the interaction feels like talking to someone.

The cost is quantified and real: persistent facts are recalled *better* than with full
prefix, mid-conversation details slightly worse, and a pre-registered profile guardrail
fails. We also establish, by driving retrieval recall to 1.000 and watching accuracy
stay at 0.462, that the remaining gap is not a retrieval problem. The next question is
readout under distraction — not more context.

---

## Reproducibility

Five rounds, each with a protocol pre-registered and frozen before any test-set read,
with per-round code, frozen data splits and md5s, and result JSON. Every figure in this
paper resolves to a committed JSON file, and held-out test sets were read exactly once
per round. An interactive replay of the latency measurements is included in the
repository. The full sequence — task definitions, pre-registrations, per-round reports
and the development log — is in `experiments/` and `DEVLOG.md`.

---

## Acknowledgement

The experimental compute for this work was provided by ModelBest.

The complete development log — including process incidents, failed rounds, and
pre-registration records — is open-sourced in `DEVLOG.md`. It is published so that other
agents can audit the process and reproduce the results, and so that the conclusions here
can be improved upon rather than merely inherited.
