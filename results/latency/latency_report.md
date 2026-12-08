| Scenario | Queries | p50 (ms) | p95 (ms) | Mean (ms) | p95 Reduction vs Baseline | Cache Hit Rate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (Python-loop BM25 + dense) | 60 | 35.166 | 41.214 | 34.758 | 0.0% | 0.0% |
| Optimized Cold (Inverted BM25 + BLAS dense) | 300 | 1.124 | 1.818 | 1.182 | 95.6% | 0.0% |
| Optimized + L1/L2 Cache (70/30 mixed) | 300 | 0.016 | 1.541 | 0.445 | 96.3% | 63.7% |
| Optimized + L2 Cache (warm steady-state) | 200 | 0.007 | 0.013 | 0.008 | 100.0% | 100.0% |
