| Scenario | Queries | p50 (ms) | p95 (ms) | Mean (ms) | p95 Reduction vs Baseline | Cache Hit Rate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (synthetic Python-loop BM25 + dense) | 60 | 35.195 | 46.972 | 35.952 | 0.0% | 0.0% |
| Optimized Cold (Inverted BM25 + BLAS dense) | 300 | 1.011 | 1.559 | 1.046 | 96.7% | 0.0% |
| Optimized + L1/L2 Cache (70/30 hot-pool mixed) | 300 | 0.024 | 1.602 | 0.477 | 96.6% | 63.7% |
| Optimized + L2 Cache (warm steady-state) | 200 | 0.011 | 0.018 | 0.011 | 100.0% | 100.0% |
