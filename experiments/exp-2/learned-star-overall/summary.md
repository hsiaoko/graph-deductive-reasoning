# Four-dataset learned-star experiment

Numeric per-goal values are medians across seeds. Only full-hit methods are eligible for efficiency claims.

| Dataset | Method | Hits | Derived | Exec wall s | Panel wall s | Sound | Eligible |
|---|---|---:|---:|---:|---:|---:|---|
| finreflectkg | dep-only | 50/50 | 139912384 | 4972.765 | 4972.765 | 50/50 | True |
| finreflectkg | deterministic | 11/50 | 49361157 | 37007.283 | 37125.868 | 50/50 | False |
| finreflectkg | hybrid-star | 11/50 | 49150347 | 36931.474 | 37051.429 | 50/50 | False |
| finreflectkg | learned | 50/50 | 64627912 | 3945.448 | 4156.554 | 50/50 | True |
| finreflectkg | learned-star | 3/50 | 14867205 | 42342.394 | 42390.183 | 50/50 | False |
| finreflectkg | random | 50/50 | 70772219 | 5417.798 | 5588.090 | 50/50 | True |
| dbpedia | dep-only | 34/50 | 7738841 | 20633.639 | 20633.639 | N/A | False |
| dbpedia | deterministic | 50/50 | 155094 | 27.275 | 40.887 | N/A | True |
| dbpedia | hybrid-star | 50/50 | 155094 | 27.264 | 40.886 | N/A | True |
| dbpedia | learned | 50/50 | 155103 | 24.530 | 39.238 | N/A | True |
| dbpedia | learned-star | 50/50 | 155094 | 28.889 | 43.443 | N/A | True |
| dbpedia | random | 50/50 | 510064 | 28.419 | 42.535 | N/A | True |
| biokg | dep-only | 2/24 | 1498900 | 21173.480 | 21173.480 | 2/2 | False |
| biokg | deterministic | 24/24 | 23305007 | 654.217 | 726.530 | 24/24 | True |
| biokg | hybrid-star | 24/24 | 10443550 | 494.721 | 533.896 | 24/24 | True |
| biokg | learned | 24/24 | 22028268 | 875.054 | 971.580 | 24/24 | True |
| biokg | learned-star | 24/24 | 10443550 | 499.122 | 542.202 | 24/24 | True |
| biokg | random | 24/24 | 23745650 | 724.315 | 785.209 | 24/24 | True |
| dblp | dep-only | 0/12 | 0 | 11615.524 | 11615.524 | N/A | False |
| dblp | deterministic | 4/12 | 50655181 | 8048.287 | 8161.266 | N/A | False |
| dblp | hybrid-star | 4/12 | 50137597 | 8027.838 | 8171.894 | N/A | False |
| dblp | learned | 1/12 | 31944343 | 22005.526 | 11523.780 | N/A | False |
| dblp | learned-star | 4/12 | 9008056 | 9834.925 | 10002.276 | N/A | False |
| dblp | random | 0/12 | 39169032 | 33599.045 | 11525.773 | N/A | False |
