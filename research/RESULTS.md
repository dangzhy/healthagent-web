# Paired replay results

Offline rules only. Cold starts excluded. Each row is compared with a fresh run on the same updated inputs.

| Design | Policy | Matched reports | Different sections | Specialist runs | Fewer runs vs full |
| --- | --- | ---: | ---: | ---: | ---: |
| isolated | full | 36/36 | 0/132 | 132 | 0.0% |
| isolated | reuse | 9/36 | 53/132 | 16 | 87.9% |
| isolated | owner | 16/36 | 33/132 | 37 | 72.0% |
| isolated | projected | 36/36 | 0/132 | 106 | 19.7% |
| sequential | full | 36/36 | 0/165 | 165 | 0.0% |
| sequential | reuse | 0/36 | 142/165 | 8 | 95.2% |
| sequential | owner | 3/36 | 81/165 | 39 | 76.4% |
| sequential | projected | 36/36 | 0/165 | 132 | 20.0% |
| pooled | full | 72/72 | 0/297 | 297 | 0.0% |
| pooled | reuse | 9/72 | 195/297 | 24 | 91.9% |
| pooled | owner | 19/72 | 114/297 | 76 | 74.4% |
| pooled | projected | 72/72 | 0/297 | 238 | 19.9% |

## Audit by edit

Each cell reports matching updates / specialist runs, pooled across the two designs and three seeds.

| Edit | Full | Reuse | Owner | Projected |
| --- | ---: | ---: | ---: | ---: |
| sleep | 6 / 22 | 0 / 2 | 6 / 8 | 6 / 20 |
| steps | 6 / 22 | 0 / 1 | 0 / 6 | 6 / 20 |
| pulse | 6 / 22 | 0 / 1 | 0 / 6 | 6 / 20 |
| exam | 6 / 29 | 2 / 8 | 2 / 10 | 6 / 17 |
| doctor | 6 / 27 | 2 / 2 | 3 / 6 | 6 / 6 |
| video | 6 / 26 | 1 / 1 | 3 / 6 | 6 / 6 |
| preference | 6 / 25 | 2 / 0 | 2 / 4 | 6 / 25 |
| goals | 6 / 28 | 1 / 3 | 2 / 8 | 6 / 28 |
| narrative | 6 / 25 | 0 / 0 | 0 / 6 | 6 / 25 |
| symptoms | 6 / 27 | 0 / 2 | 0 / 6 | 6 / 27 |
| clear_text | 6 / 18 | 1 / 0 | 1 / 0 | 6 / 18 |
| combined | 6 / 26 | 0 / 4 | 0 / 10 | 6 / 26 |

Regenerate: `python scripts/evaluate_refresh.py`. See [protocol](PROTOCOL.md) for definitions and limits.
