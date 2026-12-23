# Learned-star forward policy (64 goals)

| Method | Hits | Derived | Wall sum s | Wall geomean s |
|---|---:|---:|---:|---:|
| Deterministic | 64/64 | 6834 | 379.2078 | 1.052752 |
| LearnedStar | 64/64 | 1538 | 24.4446 | 0.252324 |
| HybridStar | 64/64 | 1488 | 16.5623 | 0.143144 |
| Oracle(D,L), diagnostic | 64/64 | 1459 | 17.4510 | 0.148865 |

Learned vs Deterministic: `{'paired_hits': 64, 'l_fewer_derived': 25, 'd_fewer_derived': 8, 'l_faster': 29, 'd_faster': 35}`

Hybrid best on both aggregate metrics: `True`

Hybrid active goals: `24/64`
