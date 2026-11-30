# Balancing AI Request Throughput and Response Time at Meta

**Author:** Isabelle Jean  
**Course:** Prescriptive AI  
**Project:** Multi-Objective Optimization and Constraint-Aware Decision Agent  
**Company:** Meta Platforms, Inc.

## Project Overview

This project explores how batching settings affect processing capacity
and response time for a representative Llama 3 8B inference service
on one NVIDIA A100 GPU.

The central business question is:

**How can an AI inference service accommodate increasing request
demand while maintaining response-time requirements and respecting
hardware limitations?**

I developed a two-phase decision-support system that combines
multi-objective optimization, Pareto analysis, operational constraint
filtering, heuristic decision-making, and explainable recommendations.

The project uses public workload data and measured performance
profiles to inform a simplified simulation. The results are analytical
estimates, not measurements of Meta's production systems.

## Final Recommendation at a Glance

For the representative demand-growth scenario, the DecisionAgent
recommends advancing configuration **C046** to workload-specific
benchmarking.

| Metric | Recommended value |
|---|---:|
| Configuration | C046 |
| Maximum batch size | 16 requests |
| Maximum batching wait | 200 ms |
| Estimated supported capacity | 1.25 requests/s |
| Simulated P95 TTFT | 8.393 seconds |
| Accounted GPU memory | 33.111 GB |
| Constraint compliance | 3 of 3 |

C046 is the only evaluated frontier configuration satisfying all
three requirements in the demand-growth scenario.

This recommendation supports further benchmarking, not immediate
production deployment.

![Executive Recommendation Summary](images/final_recommendation_summary.png)

[Read the complete executive recommendation](FINAL_RECOMMENDATION.txt).

---

# Part 1: Multi-Objective Optimization Engine

## Decision Variables and Objectives

| Type | Variable | Meaning |
|---|---|---|
| Decision | Maximum batch size | Maximum requests grouped in a batch |
| Decision | Maximum batching wait | Intentional delay allowed to collect requests |
| Objective | Maximize estimated supported rate | Requests per second that pass the capacity screen |
| Objective | Minimize P95 time to first token | First-response delay for the 95th-percentile request |

The analysis evaluates 50 configurations:

- Maximum batch sizes: 1, 2, 4, 8, and 16 requests.
- Maximum batching waits: 0, 10, 25, 50, 100, 200, 350, 500,
  750, and 1,000 milliseconds.

## Data Sources

See [Data Sources and Preparation](data/DATA_SOURCES.md) for source
versions, validation results, and transformations.

### Azure LLM Inference Trace

Source: [Azure LLM Inference Dataset 2024](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md)

I downloaded the first 10,000 records from the conversation trace.
The fields contain request timestamps, input token counts, and
generated token counts.

The sample covers approximately 392 seconds. Validation found
no missing values, exact duplicate records, or zero token counts.
I also examined token distributions and request arrivals over time.

The configuration analysis uses the first 500 requests from the
validated, chronologically sorted sample. Arrival spacing is rescaled
for load tests; request order and token counts remain unchanged.

### Vidur Performance Profiles

Source: [Microsoft Vidur](https://github.com/microsoft/vidur)

Profile version:
`abae7f63aa857300f5cdc6f5e0d27860cd24721b`

Profile directory:
`data/profiling/compute/a100/meta-llama/Meta-Llama-3-8B/`

I use the published MLP and attention timing profiles, selecting
one tensor-parallel worker and the FlashInfer attention backend.

Both downloaded profiles passed missing-value and nonnegative
timing checks. I removed 63 exact duplicate rows from the attention
working copy before selecting the single-GPU profiles. Original
downloads remain unchanged.

The final configuration dataset is simulation-derived from these
public inputs. It was not obtained from Meta or generated as an
LLM-written dataset.

## Technical Approach

1. Validate and explore the public request sample.
2. Prepare single-GPU processing-time lookup tables.
3. Estimate transformer processing times using 32 layers and
   linear interpolation between measured settings.
4. Simulate requests in arrival order using static batches.
5. Test nine arrival rates for each of the 50 configurations.
6. Identify dominated and efficient configurations.
7. Compare five strategic priorities and visualize the tradeoffs.

### Capacity Estimation

The tested arrival rates are 0.10, 0.25, 0.50, 0.75, 1.00,
1.25, 1.50, 2.00, and 3.00 requests per second.

A tested rate passes the capacity screen when:

- Observed completed throughput is at least 98% of the offered rate.
- The increase in average waiting time between the first and last
  quarters of requests is no more than 1% of the arrival period.

The highest tested rate that passes becomes the estimated supported
rate. These thresholds are modeling choices, not a proof of
long-term stability.

Each configuration's P95 response delay is evaluated at its own
estimated supported rate. These are not common-load latency
comparisons.

### Pareto Calculation

A configuration is dominated if another supports at least the same
arrival rate with no greater first-token delay and improves at least
one objective.

The function handles maximization and minimization directions and
retains identical objective pairs. Its time complexity is
O(n² × m), where n is the number of configurations and m is the
number of objectives.

Checks cover mixed objective directions, duplicate objective
values, empty input, and a single configuration.

### Strategic Analysis

Throughput and responsiveness are normalized to scores from 0 to 1
using the ranges across all 50 configurations. Higher scores
are better.

The five Phase 1 strategies are:

- **Balanced:** Maximize the sum of both normalized scores.
- **Equity:** Minimize the gap between the scores.
- **Throughput priority:** Maximize estimated supported arrival rate.
- **Response-time priority:** Minimize P95 first-token delay.
- **Custom weighted:** Give responsiveness 70% weight and
  throughput 30%.

Equity refers to balance between normalized objectives, not fairness
between users. The custom weights are analytical preferences,
not confirmed Meta policies.

## Phase 1 Key Findings

The analysis identified **2 efficient configurations and
48 dominated configurations**.

| Configuration | Batch size | Maximum wait | Supported rate | P95 TTFT |
|---|---:|---:|---:|---:|
| C046 | 16 | 200 ms | 1.25 req/s | 8.393 s |
| C050 | 16 | 1,000 ms | 1.00 req/s | 6.856 s |

Balanced, equity, throughput-priority, and custom weighted
strategies select C046. Response-time priority selects C050.

C046 supports 25% more requests per second than C050, with a
P95 first-token delay approximately 1.538 seconds longer at
their respective supported rates.

One dominated-point example is C026 versus C050. Both support
an estimated 1 request per second, but C050 reduces P95
first-token delay from 32.678 to 6.856 seconds, approximately
a 79% reduction.

These findings identify efficient options for further evaluation.
They do not independently establish operational feasibility.

### Optimization Tradeoffs

![Three-panel optimization analysis](images/optimization_tradeoffs.png)

The panels show:

1. Decision space: maximum batch size and batching wait.
2. Objective space: estimated supported rate and P95 first-token
   delay, with efficient configurations and strategy selections.
3. Batch-size relationships with the batching-wait limit held
   at 200 ms.

### Workload Exploration

![Azure workload exploration](images/azure_workload_exploration.png)

---

# Part 2: Constraint-Aware Decision Agent

## What It Does

Phase 2 extends the optimization engine into a context-sensitive
decision-support system.

The DecisionAgent evaluates the original Pareto frontier against
scenario-specific business constraints before applying strategic
preferences to recommend an appropriate configuration.

The system also generates executive-friendly explanations describing
the recommendation, expected outcomes, reasoning, rejected
alternatives, tradeoffs, risks, and validation requirements.

## Agent Architecture

The system implements three stages:

| Stage | Process | Output |
|---|---|---|
| 1. Optimization | Identify non-dominated configurations | Original Pareto frontier |
| 2. Constraint filtering | Evaluate operational requirements | Feasible frontier subset |
| 3. Heuristic selection | Rank feasible alternatives using strategic priorities | Explainable recommendation |

![Constraint-Aware Decision Agent Architecture](images/agent_architecture.png)

The architecture visualization was designed in Figma.

## Business Constraints

The agent applies three hard constraints.

| Constraint | Feasibility requirement |
|---|---|
| GPU memory | Accounted memory must not exceed usable GPU memory |
| Response time | P95 TTFT must not exceed the scenario latency limit |
| Demand coverage | Supported capacity must meet incoming demand plus capacity headroom |

The demand-coverage requirement is calculated as:

`Required capacity = Incoming demand × (1 + Capacity headroom)`

The tested scenarios use 20% capacity headroom.

Memory estimates are analytical rather than measured GPU memory
consumption. Demand and latency thresholds are representative
scenario assumptions, not disclosed Meta production requirements.

### Baseline Feasibility

![Baseline feasibility analysis](images/baseline_feasibility.png)

Under the baseline requirements, both Pareto-efficient
configurations satisfy all three constraints.

## Agent Decision Rules

1. Exclude any configuration violating at least one hard constraint.
2. If no configuration qualifies, return a no-feasible-option
   result and identify the failed constraints.
3. If exactly one configuration qualifies, recommend it.
4. If multiple configurations qualify, rank them using the
   established objective normalization and strategic weights.
5. Generate an explanation of the decision, alternatives,
   constraint margins, and limitations.
6. Require additional validation and human approval before
   production deployment.

Strategic preferences cannot override hard constraints.

## Multi-Scenario Testing

The agent was evaluated across five business scenarios.

| Scenario | Demand | Required capacity | P95 TTFT limit | Memory budget | Feasible options | Recommendation |
|---|---:|---:|---:|---:|---:|---|
| S1: Baseline operations | 0.75 req/s | 0.90 req/s | 9.000 s | 64 GB | 2 | C046 |
| S2: Demand growth | 1.00 req/s | 1.20 req/s | 9.000 s | 64 GB | 1 | C046 |
| S3: Tighter response requirement | 0.75 req/s | 0.90 req/s | 7.000 s | 64 GB | 1 | C050 |
| S4: Reduced memory budget | 0.75 req/s | 0.90 req/s | 9.000 s | 32 GB | 0 | No feasible option |
| S5: Interactive latency stress test | 0.75 req/s | 0.90 req/s | 0.350 s | 64 GB | 0 | No feasible option |

![Agent recommendations across scenarios](images/scenario_recommendations.png)

The results demonstrate that the agent adapts to changing
business requirements and identifies infeasibility rather
than forcing an invalid recommendation.

Detailed results are available in:

- [Scenario definitions](data/scenario_definitions.csv)
- [Scenario comparison](data/scenario_comparison.csv)
- [Constraint audit](data/scenario_constraint_audit.csv)
- [Executive summaries](data/scenario_executive_summaries.txt)

## Sensitivity Analysis

The what-if analysis examines how strategic weights influence
recommendations while business constraints remain fixed.

Under baseline constraints, the weighted-score crossover occurs
at approximately **84.84% responsiveness**. C046 has the higher
weighted score below the crossover, while C050 has the higher
score above it.

The sampled analysis first recommends C050 at 85% because
weights are evaluated in one-percentage-point increments.

This threshold depends on the Phase 1 dataset, normalization
ranges, and available configurations. It is not a universal
business preference threshold.

When only C050 satisfies the latency requirement, changing
strategic weights does not alter the recommendation. When both
configurations violate the memory constraint, no tested weight
produces a recommendation.

![Strategic priority sensitivity analysis](images/priority_sensitivity.png)

## Final Business Scenario: Demand Growth

Meta's Q3 2026 financial disclosures and November 2026 engineering
publication motivate evaluating efficient AI serving under
increasing demand and resource constraints.

The selected analytical scenario increases incoming demand
from 0.75 to 1.00 requests per second while maintaining the
same memory and response-time requirements.

These numerical assumptions are representative project values,
not disclosed Meta production targets.

### Recommended Configuration

| Constraint | C046 estimate | Requirement | Margin | Status |
|---|---:|---:|---:|---|
| Supported capacity | 1.25 req/s | At least 1.20 req/s | 0.050 req/s | Pass |
| P95 TTFT | 8.393 s | At most 9.000 s | 606.543 ms | Pass |
| Accounted memory | 33.111 GB | At most 64 GB | 30.889 GB | Pass |

C050 was excluded because its estimated supported capacity
falls short of the required capacity by 0.200 requests/s.

C046 should advance to controlled benchmarking at the intended
demand. Its capacity margin above the required threshold is
relatively narrow, making further validation important.

### Implementation Considerations

Before considering deployment:

- Benchmark the configuration under the intended workload.
- Measure actual peak GPU memory consumption.
- Evaluate P95 TTFT, supported capacity, and queue stability.
- Test performance under workload variation.
- Reassess the recommendation when requirements change.
- Obtain human approval before production implementation.

The complete recommendation is available in
[FINAL_RECOMMENDATION.txt](FINAL_RECOMMENDATION.txt).

## Agent Features

- **Constraint-aware:** Enforces operational requirements.
- **Context-sensitive:** Adapts to scenario-specific conditions.
- **Explainable:** Communicates reasoning and alternatives.
- **Auditable:** Records constraint evaluations and decision margins.
- **Sensitivity-tested:** Evaluates changes in strategic weights.
- **Infeasibility handling:** Reports when no evaluated option
  satisfies all requirements.
- **Reproducible workflow:** Integrates optimization, testing,
  visualizations, and recommendation generation in one notebook.

---

## Research References

### Optimization and Data Methodology

- [Meta Engineering: Scaling LLM Inference](https://engineering.fb.com/2025/10/17/ai-research/scaling-llm-inference-innovations-tensor-parallelism-context-parallelism-expert-parallelism/)
- [Meta: Quantization and Performance Optimization](https://dev.meta.ai/llama/docs/how-to-guides/quantization)
- [NVIDIA Triton Inference Server: Batchers](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html)
- [Microsoft Vidur](https://github.com/microsoft/vidur)
- [Azure LLM Inference Dataset 2024](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2024.md)
- [Google Cloud: Five Techniques to Reach the Efficient Frontier of LLM Inference](https://cloud.google.com/blog/topics/developers-practitioners/five-techniques-to-reach-the-efficient-frontier-of-llm-inference)

### Current Business Context

- [Meta Reports Third Quarter 2026 Results](https://investor.atmeta.com/investor-news/press-release-details/2026/Meta-Reports-Third-Quarter-2026-Results/)
- [Meta Platforms: Q3 2026 Form 10-Q](https://www.sec.gov/Archives/edgar/data/1326801/000162828026066773/meta-20260930.htm)
- [Engineering at Meta: Intelligent Delivery](https://engineering.fb.com/2026/11/11/ml-applications/intelligent-delivery-serve-better-ads/)

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.12 | Simulation and decision-agent development |
| pandas | Data preparation and analytical results |
| NumPy | Numerical computations |
| Matplotlib | Performance and executive visualizations |
| Jupyter Notebook | Integrated implementation and documentation |
| Figma | Agent architecture visualization |
| Git and GitHub | Version control and project publication |

The DecisionAgent uses heuristic, rule-based logic and
multi-objective optimization rather than a trained machine
learning model.

## Project Structure

```text
meta-inference-optimization/
├── optimization_engine.ipynb
├── README.md
├── FINAL_RECOMMENDATION.txt
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── DATA_SOURCES.md
│   ├── azure_conversation_sample.csv
│   ├── vidur_a100_llama3_8b_attention.csv
│   ├── vidur_a100_llama3_8b_mlp.csv
│   ├── attention_decode_single_gpu.csv
│   ├── attention_prefill_single_gpu.csv
│   ├── mlp_single_gpu.csv
│   ├── decode_timing_lookup.csv
│   ├── prefill_timing_lookup.csv
│   ├── mlp_timing_lookup.csv
│   ├── configuration_results.csv
│   ├── capacity_load_tests.csv
│   ├── pareto_frontier.csv
│   ├── strategic_comparison.csv
│   ├── dominated_comparisons.csv
│   ├── ranked_dominance_comparison.csv
│   ├── baseline_agent_comparison.csv
│   ├── baseline_constraint_evaluation.csv
│   ├── baseline_feasible_frontier.csv
│   ├── baseline_filtering_summary.csv
│   ├── scenario_definitions.csv
│   ├── scenario_comparison.csv
│   ├── scenario_constraint_audit.csv
│   ├── priority_sensitivity.csv
│   └── scenario_executive_summaries.txt
│
└── images/
    ├── azure_workload_exploration.png
    ├── optimization_tradeoffs.png
    ├── baseline_feasibility.png
    ├── scenario_recommendations.png
    ├── priority_sensitivity.png
    ├── agent_architecture.png
    └── final_recommendation_summary.png
```

## How to Run

Use Python 3.12 with VS Code's Python and Jupyter extensions.

1. Clone the repository:

   ```bash
   git clone https://github.com/mjeamnarie11-arch/meta-inference-optimization.git
   cd meta-inference-optimization
   ```

2. Install the dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

3. Open the repository folder in Visual Studio Code.
4. Open `optimization_engine.ipynb`.
5. Select the Python environment containing the dependencies.
6. Restart the kernel and run all cells in order.
7. Review Phase 1 optimization results.
8. Review Phase 2 constraint evaluations and scenario results.
9. Customize the business scenarios to explore different requirements.
10. Review the final recommendation and saved executive visualization.

Run the notebook from the repository folder because paths are
based on the current working directory.

The download cells reuse existing local input files. Internet
access is required if those files are missing.

The simulation runs on the CPU; an A100 GPU and model weights
are not required.

The configuration sweep performs 450 simulations and can take
several minutes. It prints progress and saves result checkpoints
after each configuration. Rerunning the sweep starts it again
from the beginning.

The Figma architecture visualization is included as an existing
image asset rather than regenerated by Python.

## Limitations

### Simulation and Data

- Azure requests may not represent Meta's production workload.
- The configuration analysis uses a contiguous 500-request sample.
- Static batching and separate prefill processing simplify real
  serving-system behavior.
- Timing interpolation and average decode context introduce
  approximation.
- Very short contexts use the minimum measured attention timing.
- Network, CPU scheduling, embedding, and final output-layer
  costs are excluded.
- Capacity estimates depend on tested rates and screening thresholds.
- Response delays are evaluated at different supported loads.
- Both efficient configurations use the largest tested batch size,
  so the search does not establish that 16 is the best possible limit.

### Constraint-Aware Decision Agent

- Accounted GPU memory is an analytical estimate rather than
  a measured peak GPU memory value.
- Business thresholds and strategic weights are representative
  analytical assumptions.
- Constraint margins are not statistical confidence intervals.
- The decision agent evaluates the original Phase 1 Pareto
  frontier rather than the complete configuration space.
- An empty feasible set does not rule out other configurations.
- Heuristic decision rules are manually designed rather than
  learned from operational feedback.
- Scenario recommendations reuse Phase 1 performance estimates
  instead of conducting new simulations at each scenario's demand.
- Results have not been validated against a deployed inference
  service.

## Future Improvements

- Conduct workload-specific benchmarking on representative
  inference hardware.
- Expand workload sampling and quantify performance uncertainty.
- Incorporate measured GPU memory and utilization data.
- Recompute efficient configurations when constraints change.
- Introduce dynamic constraint updates and adaptive decision logic.
- Explore continuous batching and more realistic serving schedulers.
- Include additional objectives such as energy consumption,
  cost per request, and end-to-end response latency.

## Conclusion

This project demonstrates how prescriptive AI can transform
multi-objective optimization into transparent, constraint-aware
business decision support.

By separating mathematical efficiency, operational feasibility,
and strategic preference, the system provides a structured
approach to balancing AI inference capacity and responsiveness.

The completed analytical framework integrates public data,
simulation, Pareto analysis, heuristic selection, sensitivity
testing, and executive communication.

It provides a foundation for further investigation rather than
claiming to optimize Meta's actual production infrastructure.

## Next Steps

- Prepare and record the Unit 14 executive presentation.
- Communicate the final recommendation, business value,
  technical findings, and methodological limitations.
- Demonstrate the complete decision-support system as a
  professional portfolio project.
- Explore opportunities for workload-specific benchmarking
  and future agent improvements.