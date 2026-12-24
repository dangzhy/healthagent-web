# HealthAgent: Which agents need to rerun?

**A study of selective recomputation in multi-agent workflows when user evidence changes.**

[Evaluation protocol](research/PROTOCOL.md) · [Results by edit](research/RESULTS.md) · [Implementation](core/refresh.py) · [中文运行指南](README.zh-CN.md)

A user corrects their average sleep from 5.6 to 7.4 hours. In the original prototype, a follow-up could still retrieve **5.6** from a previous report. Updating the user record alone did not update what other agents had already written.

This project asks a narrower question than “can agents remember?”: **which derived outputs should they stop trusting after a correction?** A Chinese health assistant serves as a testbed with five specialists, shared self-reports, wearable summaries, exam records, clinician notes and motion features. It is a research prototype, not a clinical system.

## Approach

Each specialist's [context builder](agents/base.py) defines both the data it receives and the data checked for reuse. The [coordinator](core/pipeline.py) replans on every full report. A draft is reusable only when the same producer in the same mode receives an unchanged input projection. The final overview and review always run again.

```mermaid
flowchart LR
    A["Updated evidence"] --> B["Parse and replan"]
    B --> C{"Same specialist inputs?"}
    C -->|No or new| D["Run specialist"]
    C -->|Yes| E["Reuse raw draft"]
    D --> F["Reassemble and review"]
    E --> F
    F --> G["Current report"]
```

**Why routing by topic can fail.** In one replay, daily steps changed from 3,500 to 8,400. Rerunning only the exercise specialist left an obsolete statement in the lifestyle section. Checking input dependencies caught both changes. It also reran two specialists whose text did not change: a measurable cost of conservative reuse.

## Offline replay

Three synthetic starting profiles × twelve edits × two designs (isolated and sequential). All policies replan and review. Only the decision to rerun a specialist differs.

| Update policy | Reports matching fresh execution | Specialist calls | Fewer calls |
| :--- | ---: | ---: | ---: |
| Full recomputation (reference) | 72/72 | 297 | 0.0% |
| Reuse any available draft | 9/72 | 24 | 91.9% |
| Refresh the primary topic | 19/72 | 76 | 74.4% |
| **Refresh by input projection** | **72/72** | **238** | **19.9%** |

The 59 avoided calls are **specialist executions**, not LLM requests. These are deterministic rule-based replays, not 72 independent users. Agreement excludes timestamps and execution metadata. It measures consistency with the same system run from scratch, not medical accuracy, latency, token cost or performance with a live model.

## Reproduce

Python 3.12, from the repository root. The replay forces offline mode, uses only generated fixtures and writes no report history.

```bash
python -m pip install -r requirements.txt
python scripts/evaluate_refresh.py --trace
python -m unittest discover -s tests -v
```

Inspect `outputs/refresh.json` for per-update calls, differences and reuse decisions. [Regression tests](tests/test_refresh.py) also cover the stale follow-up, reloads, failed specialists and the separation between targeted answers and full-report drafts.

## Try the interface

With `MOCK_MODE=1`, run `python -m streamlit run chat_app.py --server.address 127.0.0.1`. Load **载入示例数据**, request **全面报告**, change the clinician note, then request a second report. The execution trace should show one specialist call and four reused drafts. See the [Chinese guide](README.zh-CN.md) for model setup, supported formats and limitations.

Use synthetic data only. The app stores plaintext session history locally without user isolation. Live mode may transmit context to an external provider. The demo uses simulated motion features; raw video recognition is not evaluated here.

## Research direction

The policy treats whole modalities as dependencies. What would change if an agent declared just the fields it used, and how could we detect an incomplete declaration? The next experiment would compare field-level and modality-level refresh with a fixed model, repeated sampling and independently scored stale facts.

The project applies ideas from [incremental computation](https://adapton.org/) to agent outputs. [LongMemEval](https://arxiv.org/abs/2410.10813) studies updates in conversational memory; this experiment instead tests the consistency of downstream drafts. It does not claim a new caching algorithm or a result on that benchmark.
