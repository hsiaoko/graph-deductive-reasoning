# Reference-solved all-hit efficiency

These subsets do not replace the original FinReflectKG and DBLP coverage datasets.
Every method uses the same goals and 900-second per-goal limit. Only all-hit methods have efficiency entries.
Numeric per-goal values are medians across seeds 7, 13, and 42.

| Dataset | Goals | Method | Hits | Derived | Exec wall s | Panel wall s | Sound |
|---|---:|---|---:|---:|---:|---:|---|
| finreflectkg | 11 | dep-only | 11/11 | 24023299 | 893.687 | 893.687 | 11/11 |
| finreflectkg | 11 | deterministic | 11/11 | 4745160 | 1840.523 | 1862.095 | 11/11 |
| finreflectkg | 11 | random | 11/11 | 5233798 | 209.354 | 242.653 | 11/11 |
| finreflectkg | 11 | learned | 11/11 | 4745160 | 168.724 | 193.664 | 11/11 |
| finreflectkg | 11 | learned-star | 3/11 | — | — | — | 11/11 |
| finreflectkg | 11 | hybrid-star | 11/11 | 4745160 | 1817.369 | 1836.349 | 11/11 |
| dblp | 4 | dep-only | 0/4 | — | — | — | N/A |
| dblp | 4 | deterministic | 4/4 | 292356 | 110.881 | 113.452 | N/A |
| dblp | 4 | random | 0/4 | — | — | — | N/A |
| dblp | 4 | learned | 1/4 | — | — | — | N/A |
| dblp | 4 | learned-star | 4/4 | 470020 | 321.243 | 326.369 | N/A |
| dblp | 4 | hybrid-star | 4/4 | 292356 | 112.272 | 114.917 | N/A |
