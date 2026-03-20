# Final System Performance Report

## Executive Summary
The multi-agent annotation system has completed 3 rounds of iterative refinement. Below are the performance metrics calculated against the ground truth dataset.

## Performance Metrics

| Round | NE Agreement | NP Agreement | NE Accuracy | NP Accuracy |
|-------|--------------|--------------|-------------|-------------|
| **1** | 70.00%       | 100.00%      | 50.00%      | 70.00%      |
| **2** | 80.00%       | 90.00%       | 20.00%      | 100.00%     |
| **3** | 40.00%       | 90.00%       | 10.00%      | 60.00%      |

**Legend:**
*   **NE**: Narrative Events (Multi-label classification)
*   **NP**: Narrator Perspective (Single-label classification)
*   **Agreement**: Inter-Annotator Agreement between Dr. Carter and Dr. Rodriguez.
*   **Accuracy**: Exact match against human ground truth.

## Analysis

### Round 1 (Baseline)
*   **Strong Consensus:** Agents agreed 100% on Narrator Perspective.
*   **Moderate Accuracy:** NE Accuracy was 50%, indicating some difficulty with complex narrative events.

### Round 2 (Refinement)
*   **NP Accuracy Spike:** Narrator Perspective accuracy hit **100%**, showing that the codebook refinement successfully clarified the definitions for "Survivor", "Family", etc.
*   **NE Accuracy Drop:** Narrative Event accuracy dropped to 20%. This suggests that while agents agreed more (80% agreement), they started "hallucinating" or misinterpreting specific event codes together (Shared Wrong Patterns).

### Round 3 (Stress Test)
*   **Divergence:** NE Agreement dropped significantly to 40%. This was expected as we introduced "Tension" and "Persona Diversity" to force the agents to challenge each other.
*   **Performance Dip:** The drop in accuracy suggests the "Strict" vs "Narrative" personas might have been too divergent, or the codebook became too complex.

## Recommendations
1.  **Review NE Definitions:** The drop in NE accuracy suggests the definitions for "Treatment", "Diagnosis", etc., might be drifting.
2.  **Analyze Disagreements:** Look at Round 3 disagreements to see if the "Strict" agent (Dr. Carter) was more accurate than the "Narrative" agent (Dr. Rodriguez).
