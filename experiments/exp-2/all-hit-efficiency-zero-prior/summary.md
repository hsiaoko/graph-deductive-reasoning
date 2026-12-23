# Reference-solved all-hit efficiency

These subsets do not replace the original FinReflectKG and DBLP coverage datasets.
Every method uses the same goals and 900-second per-goal limit. Only all-hit methods have efficiency entries.
Numeric per-goal values are medians across the seeds listed for each method.

| Dataset | Goals | Method | Seeds | Hits | Derived | Exec wall s | Panel wall s | Sound |
|---|---:|---|---|---:|---:|---:|---:|---|
| dblp | 4 | dep-only | 7,13,42 | 0/4 | — | — | — | N/A |
| dblp | 4 | deterministic | 7,13,42 | 4/4 | 292356 | 112.022 | 114.507 | N/A |
| dblp | 4 | random | 7 | 0/4 | — | — | — | N/A |
| dblp | 4 | learned | 7,13,42 | 1/4 | — | — | — | N/A |
| dblp | 4 | learned-star | 7,13,42 | 4/4 | 292356 | 120.502 | 123.143 | N/A |
| dblp | 4 | hybrid-star | 7,13,42 | 4/4 | 292356 | 119.490 | 122.230 | N/A |
