# PROJECT ORBIT
## Master Experimental Results — Experiments 040C, 041 and 042

### 1. Experiment 040C — Controlled Maze Complexity

**Objective:** Investigate how maze difficulty affects adaptation and recovery cost.

| Difficulty | RESET | Q-learning-only | BFS-guided repair |
|---|---:|---:|---:|
| Easy | 47.40 ± 10.11 | 37.80 ± 14.95 | 0.00 ± 0.00 |
| Moderate | 68.00 ± 11.72 | 14.60 ± 8.46 | 0.00 ± 0.00 |
| Hard | 120.70 ± 17.77 | 25.30 ± 8.34 | 0.00 ± 0.00 |
| Very Hard | 198.60 ± 34.17 | 39.80 ± 25.02 | 0.00 ± 0.00 |

**Evaluation design:** Five target mazes per difficulty, evaluated using 20 pretraining runs per maze, giving 100 paired evaluations per strategy and difficulty.

**Main observation:** Q-learning-only recorded lower mean recovery cost than RESET at all four difficulty levels. BFS-guided repair recorded zero recovery cost in the tested conditions.

### 2. Experiment 041 — Repeated Environmental Changes

**Objective:** Investigate knowledge retention and adaptation across repeated environmental changes.

| Strategy | Mean cumulative recovery cost ± SD |
|---|---:|
| RESET | 264.20 ± 31.28 |
| Q-learning-only | 103.90 ± 34.52 |
| BFS-guided repair | 0.00 ± 0.00 |

**Evaluation design:** Five sequence designs, with 20 run-sequence evaluations per design, giving 100 run-sequence evaluations.

**Main observation:** Q-learning-only reduced mean cumulative recovery cost by approximately 60.7% relative to RESET. BFS-guided repair recorded zero cumulative recovery cost.

### 3. Experiment 042 — Robustness Across Environment Sequences

**Objective:** Investigate adaptation across multiple maze layouts and environment sequences.

| Strategy | Mean cumulative recovery cost ± SD |
|---|---:|
| RESET | 122.08 ± 17.42 |
| Q-learning-only | 57.50 ± 16.29 |
| BFS-guided repair | 0.00 ± 0.00 |

**Evaluation design:** Ten sequence families, with 20 run-sequence evaluations per family, giving 200 run-sequence evaluations across 40 unique maze layouts.

**Main observation:** Q-learning-only reduced mean cumulative recovery cost by approximately 52.9% relative to RESET. BFS-guided repair recorded zero cumulative recovery cost.

### 4. Consolidated Scientific Findings

1. Retaining and updating previously learned Q-values generally reduced recovery cost compared with resetting the agent.
2. The benefit of retaining knowledge varied across experimental conditions.
3. BFS-guided repair achieved zero recovery cost in the tested environments.
4. Model-informed BFS repair and model-free Q-learning are different approaches and should not be treated as equivalent algorithms.

### 5. Important Limitations

- These are controlled gridworld simulations, not real-world robotics experiments.
- The experiments use different designs and evaluation protocols; their absolute recovery costs should not be compared as though they came from identical conditions.
- The experiments do not establish that retained knowledge will always improve adaptation.
- BFS-guided repair has access to environment-layout information, giving it a different information advantage from model-free Q-learning.
- The findings are descriptive experimental results and should not be presented as proof of universal performance or statistical significance.

### 6. Overall Conclusion

Across Experiments 040C, 041 and 042, retaining and updating learned Q-values generally reduced recovery cost relative to resetting the agent. BFS-guided repair achieved immediate or zero-recovery-cost adaptation in the tested conditions.

Together, these experiments provide evidence that knowledge retention and planning-assisted policy repair are promising approaches for adaptation in changing gridworld environments.

### 7. Definition of Recovery Cost

Recovery episodes represent the number of training episodes
required for an agent to reach an evaluation success rate
of at least 90% following an environmental change.

Recovery cost is zero when the agent already meets the
90% threshold immediately after the intervention.

For Experiment 041B, phases that fail to reach the threshold
within the adaptation budget are charged the full
200-episode budget.

Checkpoint intervals and evaluation procedures vary
between experiments, as documented in the Technical Appendix.

### 8. Statistical Reporting

The reported values use mean ± standard deviation (SD).

- Experiment 040C uses sample standard deviation.
- Experiments 041B and 042 use population standard deviation.

These statistical conventions are retained as implemented
in the respective experiment analyses.

The reported statistics are descriptive summaries.
No inferential statistical tests or confidence intervals
are reported in this document.
