# Project ORBIT — Figures and Visualisations

This directory contains visual representations of experimental findings.

## Planned Visualisations

1. Recovery cost comparison across maze difficulty levels.
2. Recovery performance under repeated environmental changes.
3. Comparison of RESET, Q-LEARNING-ONLY, and BFS-GUIDED-REPAIR.
4. Performance across different maze layouts.
5. Knowledge retention and adaptation trends.

## Purpose

These figures will help communicate experimental findings clearly and make comparisons between adaptation strategies easier to interpret.

## Data Integrity

All figures should be generated from recorded experimental results. Graphs must accurately represent the underlying data, including relevant averages, variability, and evaluation conditions.

No illustrative graph should be presented as an actual experimental result.

---

## Figure 1: Experiment 040C — Recovery Episodes

![Experiment 040C recovery comparison](ORBIT_Experiment_040C_Recovery_Comparison.png)

**Description:** Comparison of mean recovery episodes for RESET, Q-LEARNING-ONLY and BFS-GUIDED-REPAIR across four maze difficulty levels.

**Key observations:**
- Q-LEARNING-ONLY recorded fewer recovery episodes than RESET at every difficulty level.
- BFS-GUIDED-REPAIR recorded zero recovery episodes in the tested conditions.
- Recovery costs generally increased with maze difficulty for RESET.

**Data presentation:** Error bars represent ±1 sample standard deviation for RESET and Q-LEARNING-ONLY.

 ---

## Figure 2: Experiment 041 — Recovery Cost Across Repeated Environmental Changes

![Experiment 041 recovery cost](ORBIT_Experiment_041_Cumulative_Recovery_Cost.png)



**Description:** Comparison of mean recovery episodes across environmental phases 2–5 for RESET, Q-learning-only and BFS-guided repair.

**Key observations:**

## Figure 3 — Experiment 042: Cumulative Recovery Cost

![Experiment 042 Cumulative Recovery Cost](ORBIT_Experiment_042_Cumulative_Recovery_Cost.png)

This figure compares cumulative recovery cost across multiple environment sequences.

- RESET: 122.08 ± 17.42
- Q-learning-only: 57.50 ± 16.29
- BFS-guided repair: 0.00 ± 0.00

Error bars represent ±1 sample standard deviation.

## Figure 4 — Consolidated Recovery-Cost Reduction
![Figure 4 — Consolidated Recovery-Cost Reduction](ORBIT_Consolidated_Recovery_Cost_Reduction.png)

Compares the percentage reduction in mean recovery cost achieved by
Q-learning-only relative to RESET across six experimental conditions.

The largest reduction was observed in Experiment 040C — Very Hard
(80.0%).

Note: Comparisons are within experimental conditions because the
experimental protocols differ.
