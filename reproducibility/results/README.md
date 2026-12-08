# DWASim experimental results

Tables 2–9 below reproduce the numerical entries and rounding of the companion article. The [run guide](../README.md) describes the benchmark sources, ordered splits, experimental settings, and commands. This archive includes selected run-level scores, not training traces or individual predictions.

- [Paper tables (JSON)](paper_tables.json) preserves the display precision, including paired intervals.
- [ogbn-mag run metrics (JSON)](ogbn_mag_run_metrics.json) contains the full-precision Accuracy, Macro-F1, and NDCG@10 values used for Table 8. The eight deterministic comparisons use the primary run; the neural comparisons use three fitting seeds per budget. All metrics are proportions, not percentages.

## Table 2: ACM and DBLP held-out test results

Three meta-paths. Profile-based affinities use complete profiles; PathSim and HeteSim keep their native half-path definitions.

| Method | ACM Macro-F1 | ACM NDCG@10 | DBLP Macro-F1 | DBLP NDCG@10 |
| --- | --- | --- | --- | --- |
| DWASim | 0.8840 | 0.7732 | 0.9411 | 0.9148 |
| Cosine | 0.8845 | 0.7730 | 0.9402 | 0.9230 |
| Bray–Curtis | 0.8515 | 0.7401 | 0.9276 | 0.9050 |
| Jaccard | 0.7119 | 0.7226 | 0.9048 | 0.8782 |
| Bhattacharyya | 0.8803 | 0.8000 | 0.9317 | 0.9042 |
| PathSim | 0.8507 | 0.7045 | 0.9459 | 0.9086 |
| HeteSim | 0.8655 | 0.7059 | 0.9442 | 0.9107 |

## Table 3: IMDB multi-label test results

The observed mean number of labels is 1.73. The Top2 rows and the two label-prevalence rows are prediction-rule controls.

| Method | Macro-F1 | Micro-F1 | Exact label-set accuracy | Hamming loss | Mean predicted labels |
| --- | --- | --- | --- | --- | --- |
| DWASim | 0.5882 | 0.6204 | 0.1340 | 0.3298 | 2.61 |
| Cosine | 0.5882 | 0.6204 | 0.1340 | 0.3298 | 2.61 |
| DWASim-1C | 0.5882 | 0.6204 | 0.1340 | 0.3298 | 2.61 |
| Bray–Curtis | 0.5867 | 0.6187 | 0.1415 | 0.3306 | 2.61 |
| DWASim-EqC | 0.5873 | 0.6195 | 0.1396 | 0.3302 | 2.61 |
| DWASim-GN | 0.5084 | 0.5327 | 0.0397 | 0.4613 | 3.21 |
| PathSim | 0.5808 | 0.6036 | 0.1196 | 0.3579 | 2.78 |
| HeteSim | 0.5806 | 0.6035 | 0.1193 | 0.3580 | 2.78 |
| DWASim-Top2 | 0.5588 | 0.6033 | 0.1477 | 0.2959 | 2.00 |
| Prior-Thr | 0.1412 | 0.3998 | 0.1636 | 0.3276 | 1.00 |
| Prior-Top2 | 0.2565 | 0.5097 | 0.0740 | 0.3657 | 2.00 |

## Table 4: Matched ACM and DBLP training-pool comparison

Means over five outer validation partitions of each training pool. The partitions overlap and are not independent graphs.

| Comparison | Path rule | ACM Macro-F1 | ACM NDCG@10 | DBLP Macro-F1 | DBLP NDCG@10 |
| --- | --- | --- | --- | --- | --- |
| Cosine | Equal | 0.8782 | 0.8015 | 0.9455 | 0.9236 |
| Cosine | Learned | 0.8796 | 0.7841 | 0.9420 | 0.9207 |
| Cosine | F1-first | 0.8796 | 0.7841 | 0.9420 | 0.9218 |
| Cosine | Retrieval-first | 0.8823 | 0.8071 | 0.9434 | 0.9258 |
| Cosine | Constrained | 0.8791 | 0.8043 | 0.9435 | 0.9248 |
| Bray–Curtis | Equal | 0.8593 | 0.7851 | 0.9310 | 0.9144 |
| Bray–Curtis | Learned | 0.8641 | 0.7864 | 0.9318 | 0.9124 |
| DWASim-1C | Equal | 0.8761 | 0.8019 | 0.9453 | 0.9228 |
| DWASim-1C | Learned | 0.8797 | 0.7831 | 0.9412 | 0.9207 |
| DWASim | Equal | 0.8761 | 0.8016 | 0.9414 | 0.9225 |
| DWASim | Learned | 0.8808 | 0.7826 | 0.9417 | 0.9222 |
| DWASim | F1-first | 0.8808 | 0.7826 | 0.9426 | 0.9217 |
| DWASim | Retrieval-first | 0.8804 | 0.8061 | 0.9450 | 0.9237 |
| DWASim | Constrained | 0.8771 | 0.8034 | 0.9450 | 0.9237 |
| Sampled HAN | Semantic attention | 0.7581 | 0.7267 | 0.9292 | 0.9126 |

## Table 5: Path fusion, calibration, screening, and shrinkage — absolute test scores

(a) Uniform fusion and shrinkage-only predictions coincide here. (b) Screening matches the single-component selector. (c) The combined rule matches screened uniform fusion and selector plus shrinkage.

| Rule | ACM Macro-F1 | ACM NDCG@10 | DBLP Macro-F1 | DBLP NDCG@10 |
| --- | --- | --- | --- | --- |
| Best single path | 0.8251 | 0.7223 | 0.9362 | 0.9097 |
| Original DWASim | 0.8840 | 0.7732 | 0.9411 | 0.9148 |
| Kernel power | 0.8882 | 0.7754 | 0.9414 | 0.9247 |
| Uniform / shrinkage (a) | 0.8719 | 0.7935 | 0.9429 | 0.9191 |
| Screening (b) | 0.8863 | 0.7741 | 0.9418 | 0.9148 |
| Screening + shrinkage (c) | 0.8715 | 0.7937 | 0.9422 | 0.9188 |
| Cosine + shrinkage | 0.8737 | 0.7943 | 0.9421 | 0.9187 |

## Table 5: Path fusion — paired differences

Original DWASim minus comparator; the reported bootstrap intervals condition on the observed graph.

| Dataset | Comparator | Δ Macro-F1 [95% interval] | Δ NDCG@10 [95% interval] |
| --- | --- | --- | --- |
| ACM | Best single path | 0.0589 [0.0448,0.0736] | 0.0509 [0.0420,0.0603] |
| ACM | Uniform fusion | 0.0121 [-0.0022,0.0263] | -0.0203 [-0.0290,-0.0111] |
| DBLP | Best single path | 0.0048 [-0.0025,0.0119] | 0.0052 [0.0006,0.0093] |
| DBLP | Uniform fusion | -0.0018 [-0.0064,0.0025] | -0.0042 [-0.0061,-0.0024] |

## Table 6: Half-profile minus complete-profile test differences

Positive differences favor half profiles; path schemas and selection rules are held fixed.

| Method | ACM Δ Macro-F1 | ACM Δ NDCG@10 | DBLP Δ Macro-F1 | DBLP Δ NDCG@10 |
| --- | --- | --- | --- | --- |
| DWASim | -0.0185 | -0.0671 | +0.0078 | +0.0054 |
| Cosine | -0.0191 | -0.0670 | +0.0071 | -0.0098 |
| Bray–Curtis | -0.0003 | -0.0354 | +0.0185 | +0.0061 |
| DWASim-1C | -0.0209 | -0.0680 | -0.0004 | -0.0116 |

## Table 7: Complete-pipeline and query-affinity costs

Each row is one observed run. The additional active-query pass is not part of total runtime and omits zero-weight terms.

| Dataset | Method | Total (s) | Query (s) | Active query (s) | Peak memory (GiB) |
| --- | --- | --- | --- | --- | --- |
| ACM | DWASim | 57.13 | 36.28 | 24.15 | 0.98 |
| ACM | Cosine | 20.75 | 12.91 | 12.09 | 0.69 |
| DBLP | DWASim | 112.30 | 75.42 | 10.91 | 1.07 |
| DBLP | Cosine | 19.71 | 10.78 | 10.74 | 0.68 |
| IMDB | DWASim | 25.35 | 3.69 | 0.48 | 0.87 |
| IMDB | Cosine | 14.78 | 0.31 | 0.23 | 0.57 |

## Table 8: ogbn-mag venue prediction and same-venue retrieval

The two nested reference budgets contain 12 and 24 papers per venue and share validation and test IDs. Only the last three rows average multiple fits: these are means over three seeds on the same split.

| Comparison | Accuracy (12) | Macro-F1 (12) | NDCG@10 (12) | Accuracy (24) | Macro-F1 (24) | NDCG@10 (24) |
| --- | --- | --- | --- | --- | --- | --- |
| DWASim-PAP | 0.0328 | 0.0336 | 0.0315 | 0.0562 | 0.0674 | 0.0401 |
| DWASim-PRP | 0.0712 | 0.0563 | 0.0489 | 0.0955 | 0.0768 | 0.0604 |
| DWASim-EqP | 0.0800 | 0.0700 | 0.0532 | 0.1062 | 0.0959 | 0.0658 |
| DWASim-FitP | 0.0788 | 0.0708 | 0.0530 | 0.1041 | 0.0957 | 0.0652 |
| Cosine-FitP | 0.0778 | 0.0694 | 0.0526 | 0.1046 | 0.0962 | 0.0652 |
| Bray–Curtis-EqP | 0.0829 | 0.0715 | 0.0544 | 0.1067 | 0.0958 | 0.0661 |
| Jaccard-EqP | 0.0832 | 0.0715 | 0.0546 | 0.1084 | 0.0960 | 0.0664 |
| DWASim-EqPC | 0.0820 | 0.0719 | 0.0539 | 0.1073 | 0.0959 | 0.0661 |
| Gradient-fitted mixture | 0.0770 | 0.0696 | 0.0524 | 0.1002 | 0.0958 | 0.0639 |
| Structural MLP | 0.0056 | 0.0039 | 0.0042 | 0.0069 | 0.0047 | 0.0049 |
| Sampled HAN | 0.0208 | 0.0158 | 0.0128 | 0.0346 | 0.0236 | 0.0205 |

## Table 9: Sensitivity to setting empty–empty affinity to zero

Δ Macro-F1 is the alternative minus the original score over the entire test set. Counts refer to the named path.

| Dataset (reference count) | Path | Empty references | Empty queries | Changed neighbor lists | Changed predictions | Δ Macro-F1 |
| --- | --- | --- | --- | --- | --- | --- |
| ACM (907) | PAP | 1 | 5 | 5 | 0 | 0.00000 |
| DBLP (1,217) | All three | 0 | 0 | 0 | 0 | 0.00000 |
| IMDB (1,371) | MKM | 27 | 81 | 81 | 81 | -0.00300 |
| ogbn-mag (4,188) | PRP | 908 | 221 | 221 | 186 | +0.00002 |
| ogbn-mag (8,376) | PRP | 1,789 | 221 | 221 | 201 | +0.00022 |

### Per-seed results for the three fitted ogbn-mag comparisons

These scores use the same evaluation papers for each seed and both budgets.

| Method | References per venue | Fit seed | Accuracy | Macro-F1 | NDCG@10 |
| --- | --- | --- | --- | --- | --- |
| Gradient-fitted mixture | 12 | 4732924 | 0.07699278 | 0.06957659 | 0.05242694 |
| Structural MLP | 12 | 4732924 | 0.00555569 | 0.00370453 | 0.00431631 |
| Sampled HAN | 12 | 4732924 | 0.02021984 | 0.01565146 | 0.01271482 |
| Gradient-fitted mixture | 12 | 4732925 | 0.07694509 | 0.06955480 | 0.05242365 |
| Structural MLP | 12 | 4732925 | 0.00515034 | 0.00371469 | 0.00404191 |
| Sampled HAN | 12 | 4732925 | 0.02122130 | 0.01551125 | 0.01297414 |
| Gradient-fitted mixture | 12 | 4732926 | 0.07711200 | 0.06973647 | 0.05249735 |
| Structural MLP | 12 | 4732926 | 0.00603257 | 0.00437414 | 0.00424070 |
| Sampled HAN | 12 | 4732926 | 0.02098286 | 0.01633821 | 0.01264486 |
| Gradient-fitted mixture | 24 | 4732924 | 0.09990701 | 0.09578008 | 0.06386840 |
| Structural MLP | 24 | 4732924 | 0.00667636 | 0.00439538 | 0.00479191 |
| Sampled HAN | 24 | 4732924 | 0.03514628 | 0.02433964 | 0.02124317 |
| Gradient-fitted mixture | 24 | 4732925 | 0.09995470 | 0.09578398 | 0.06386010 |
| Structural MLP | 24 | 4732925 | 0.00708171 | 0.00504162 | 0.00496956 |
| Sampled HAN | 24 | 4732925 | 0.03378717 | 0.02471972 | 0.01871031 |
| Gradient-fitted mixture | 24 | 4732926 | 0.10071771 | 0.09579181 | 0.06404228 |
| Structural MLP | 24 | 4732926 | 0.00681943 | 0.00467351 | 0.00494402 |
| Sampled HAN | 24 | 4732926 | 0.03476478 | 0.02184528 | 0.02152564 |

