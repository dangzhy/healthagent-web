# Selective refresh after evidence edits

[Code](../scripts/evaluate_refresh.py) · [Measured results](RESULTS.md) · [Tests](../tests/test_refresh.py)

## Question and scope

For a deterministic report generator, can we reduce specialist executions without changing the reviewed content produced by running the current workflow from scratch? This is an engineering study of **derived memory**. A stored user fact is a source; a specialist's draft is a downstream artifact that may become outdated.

The app has two distinct safeguards. First, `ChatSession.update_inputs` removes the previous report from active retrieval and advances the history boundary. Old messages remain visible but are excluded from new model context. Second, a new full report can reuse eligible intermediate drafts. The benchmark covers the second safeguard; [separate tests](../tests/test_refresh.py) exercise conversational retrieval.

## Decision rule

For the current structured input x, let P(x) be the ordered plan and Cᵢ(x) the keyword arguments given to specialist i after parsing. Every full run computes P(x) again. For each active i, reuse the previous raw draft only if i was in the preceding successful cache, the class and offline/online mode match, and Cᵢ(x) equals the saved snapshot. An absent input is part of the comparison. Drop inactive and failed entries. Always build a new overview, assemble the report and apply the reviewer to all active sections.

| Agent | Profile | Parsed statement incl. raw text | Wearable | Exam | Clinician note | Motion features |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Diet | x | x | | x | | |
| Exercise | x | x | x | x | | x |
| Sleep | x | x | x | | | |
| Lifestyle | x | x | x | | | |
| Pre-consultation | x | x | x | x | x | |

The table documents **software dependencies**, not which evidence a clinician should consider. The implementation builds inputs using [the same projection](../agents/base.py) for execution and comparison. A specialist may ignore a received field. Keying on every supplied field sacrifices some reuse to avoid guessing which fields influenced an output.

If each specialist is a deterministic function of its supplied inputs, equality of its inputs implies equality of its output. Fresh assembly and deterministic review then preserve equality of report content. The replay tests whether the implementation satisfies those assumptions on specific examples. It cannot prove them for a stochastic model, an external tool or mutable knowledge.

**Scope of reuse.** A single active in-memory session, at most one draft per specialist from the last full run. Saved chat history does not serialize these drafts. A targeted task uses an additional expert note and a turn-specific query, so its answer cannot populate this cache. Sessions restored from disk start cold. Mutable model versions, prompt updates and external knowledge revisions are not independently tracked.

## Workload

1. Start with each of three synthetic states defined in `seeds()`: sparse, activity and mixed. No patient records are loaded. Each edit changes a structured value, not the raw sensor or video.
2. Use the twelve edits in source order. In the isolated design, reset to the same seed before each edit (36 comparisons). In the sequential design, retain the result of each edit for the next step (three 12-step trajectories). The first step overlaps the isolated design. These workloads are paired stress tests, not independent draws.
3. Start each policy from the same cold state. Exclude initial generation from all counts. Reparse, replan, assemble and review under every policy. Specialists that newly enter the plan must execute, even under the reuse baseline.
4. The experiment forces `MOCK_MODE=1` and suppresses report persistence. A specialist failure, a nonzero LLM call count or disagreement between start events and the decision log aborts the run.

| Policy | On an active draft already available |
| --- | --- |
| full | Always execute. This is the reference, not a medical ground truth. |
| reuse | Always reuse. This deliberately weak comparator does not model every aspect of the original app. |
| owner | Rerun only the single primary topic named by the edit, if active. |
| projected | Rerun on changed input projection, producer or backend mode. |

The primary topic is assigned before scoring: sleep and combined → sleep; steps, pulse, video and goals → exercise; exam and preference → diet; doctor and symptoms → pre-consultation; narrative and clear_text → lifestyle. This heuristic is not an optimized learned router. In particular, `combined` has multiple changes but still receives one label. All policy comparisons use the same updated input, including in multi-step trajectories.

## Metrics

- **Matching reports**: exact equality of all reviewed report fields after removing only `created_at` and `stats`. The latter contains timing, mode, counts and the refresh trace. Comparing the profile, overview, summaries, indicator table, ordered sections, risk notes, plan, safety changes and disclaimer does not use dependency labels as answers.
- **Different sections**: agent-keyed count of unequal reviewed sections, including missing sections. The denominator is the total number of sections in fresh reports.
- **Specialist runs**: observed specialist start events, checked against the trace. Reduction is one minus pooled runs divided by pooled full runs. This does not count the parser, coordinator or reviewer; it is not a measurement of tokens, money or elapsed time.

## Two checks worth inspecting

**Cross-agent effect.** Filter `outputs/refresh.json` for `mixed / isolated / steps`. The primary-topic policy reruns exercise only, leaving the lifestyle section inconsistent. The proposed policy reruns four specialists; only two sections actually change. The other two executions are conservative false positives.

**No savings.** Every specialist sees the profile and parsed user statement. A change to the preference list alone therefore triggers all active specialists (25/25 executions across the six preference updates). Across edits to motion features, the corresponding count is 6/26. Savings depend on the mix of edits.

## What would falsify a stronger claim?

Keep the same edits but introduce a pinned generator, record prompt and knowledge versions, and sample repeated full runs to measure natural variation. Annotate a held-out set of changed facts and invalidated claims independently of the policy. Compare stale-claim rate, unaffected-fact retention, end-to-end tokens and latency, including review. If the cheaper policy misses more corrections than fresh runs beyond a predeclared tolerance, reject it. This evaluation has not yet been run.

## Related work

- [Hammer et al., Adapton](https://www.cs.umd.edu/~mwh/papers/hammer13adaptontr.html): dependency-based incremental computation motivates selective reuse. This project uses explicit specialist inputs, not a general dynamic dependence graph.
- [Wu et al., LongMemEval, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/d813d324dbf0598bbdc9c8e79740ed01-Abstract-Conference.html): knowledge updates in conversational memory motivate the initial failure case. This project measures downstream artifact consistency on its own synthetic workload.
- [Workload-Aware Caching for Multi-Agent Systems](https://arxiv.org/abs/2607.20495): related work on retaining reusable agent outputs under cache constraints. Here capacity is fixed to the last plan and the decision is validity after an edit, not eviction priority.
