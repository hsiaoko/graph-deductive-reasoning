# Learned-star forward policy

| Method | Hits | Derived | Wall sum s | Wall geomean s |
|---|---:|---:|---:|---:|
| Deterministic | 24/24 | 2430 | 130.1113 | 0.948571 |
| LearnedStar | 24/24 | 683 | 10.3859 | 0.295207 |
| HybridStar | 24/24 | 648 | 8.2396 | 0.167032 |
| Oracle(D,L), diagnostic | 24/24 | 648 | 8.0788 | 0.164752 |

Learned vs Deterministic: `{'paired_hits': 24, 'l_fewer_derived': 8, 'd_fewer_derived': 3, 'l_faster': 9, 'd_faster': 15}`

Hybrid best on both aggregate metrics: `True`

Hybrid active goals: `8/24`
