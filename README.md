# Project 16: Energy-Aware Deadline-Aware Scheduling for Multiple Task DAGs on Heterogeneous Systems

**Course:** 40453 - Real-Time Systems

## Table of Contents

- [Problem Statement](#problem-statement)
- [Algorithm Overview](#algorithm-overview)
  - [Part 1: Priority Assignment (Upward Ranking)](#part-1-priority-assignment-upward-ranking)
  - [Part 2: Task and Message Scheduling (HEFT-like)](#part-2-task-and-message-scheduling-heft-like)
  - [Part 3: DVFS Energy Optimization (Slack Reclamation)](#part-3-dvfs-energy-optimization-slack-reclamation)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)
- [Benchmark Topologies](#benchmark-topologies)
- [Simulation Parameters](#simulation-parameters)
- [Energy Model](#energy-model)
- [Results](#results)
  - [Phase 1: Specific Benchmarks (GE & Laplace)](#phase-1-specific-benchmarks-ge--laplace)
  - [Phase 2: Energy Charts Across All Configurations](#phase-2-energy-charts-across-all-configurations)
  - [Multi-Graph Scheduling](#multi-graph-scheduling)
- [Mistakes Made & Key Takeaways](#mistakes-made--key-takeaways)

---

## Problem Statement

This project tackles the challenge of **energy-efficient real-time scheduling** for multiple Directed Acyclic Graph (DAG) task sets on heterogeneous multi-processor systems with shared communication gateways.

The goal is to **minimize total energy consumption** while **fully respecting all timing deadlines** through a three-phase approach:

1. Prioritize tasks using upward ranking (bottom-level) across all DAGs
2. Schedule tasks onto processors and messages onto gateways to minimize makespan
3. Intelligently exploit schedule slack via Dynamic Voltage and Frequency Scaling (DVFS) to reduce energy without violating deadlines

---

## Algorithm Overview

### Part 1: Priority Assignment (Upward Ranking)

Tasks are prioritized using **upward rank** (also called bottom-level), computed recursively from exit tasks backward to entry tasks:

```
rank_u(n_exit) = avg_computation(n_exit)
rank_u(n_i)    = avg_comp(n_i) + max over successors n_j of { c(i,j) + rank_u(n_j) }
```

Where:
- `avg_comp(n_i)` is the average computation cost of task `n_i` across all processors
- `c(i,j)` is the communication cost of the edge from `n_i` to `n_j`

**Message priorities** follow the handout's Phase-1 message-node rule:

\(PG(M) = \bar{c} + PG(T_{dst})\)

In the implementation this is approximated as:

`message_priority(src,dst) = comm_cost(src,dst) + rank_u(dst)`

So messages that are both **long (high comm cost)** and **feed high-rank destination tasks** are scheduled earlier when gateways are contended.

Tasks from all DAGs are merged into a single global priority list sorted by descending `rank_u`.

**Implementation:** `src/priority.py`

### Part 2: Task and Message Scheduling (HEFT-like)

This phase uses a **Heterogeneous Earliest Finish Time (HEFT)** inspired algorithm with explicit gateway scheduling:

For each task in priority order:
1. **For each candidate processor `p`:**
   - Compute the Earliest Start Time (EST) considering:
     - Processor availability (using insertion-based scheduling to fill gaps)
     - Data arrival from all predecessors
     - If predecessor is on a different processor: schedule a message on the best gateway
     - Messages are processed in priority order (from Part 1) to reduce gateway contention
   - `EFT(task, p) = EST(task, p) + computation_cost(task, p)`

2. **Assign the task** to the processor with the minimum EFT

3. **Commit** the task and all associated messages to the schedule

All tasks are scheduled at **maximum processor frequency** in this phase.

**Key features:**
- **Insertion-based scheduling** on both processors and gateways (finds gaps between existing tasks)
- **Gateway-aware communication**: inter-processor messages are explicitly scheduled on shared gateways
- **Message priority ordering**: higher-priority messages are scheduled first when multiple predecessors need to send data
- **Multi-DAG support**: tasks from multiple graphs compete for shared resources

**Implementation:** `src/scheduler.py`

### Part 3: DVFS Energy Optimization (Slack Reclamation)

This phase takes the max-frequency schedule from Part 2 and iteratively reduces processor frequencies to save energy:

**Algorithm:**
1. For each task, compute:
   - **Available slack** = max time extension without violating any constraint
   - **Candidate DVFS moves** (possibly jumping multiple levels) that respect the slack
   - **Energy savings** and **time penalty** for each candidate
   - **Efficiency ratio** = energy_saved / time_penalty (the handout's "cost" idea)

2. **Select** the task with the highest efficiency ratio (subject to `time_penalty <= slack`)

3. **Reduce** the selected task's frequency (to the best candidate level), extending its end time

4. **Repeat** until no more valid reductions exist (all slack consumed or all tasks at minimum frequency)

To keep the schedule consistent after changing task end-times, the gateway message schedule is rebuilt so that every inter-processor message still starts after its producer finishes and ends before the consumer starts.

**Slack constraints (3 types):**
- **Processor constraint:** gap to the next task on the same processor
- **Successor constraint:** for cross-processor successors: `succ.start - task.end - comm_time >= 0`; for same-processor successors: `succ.start - task.end >= 0`
- **Deadline constraint:** for exit tasks: `deadline - task.end >= 0`

**Implementation:** `src/energy_optimizer.py`

---

## Project Structure

```
.
├── main.py                    # Main runner (Phase 1 + Phase 2 experiments)
├── requirements.txt           # Python dependencies
├── src/
│   ├── __init__.py
│   ├── models.py              # Data models (Task, Edge, DAG, Processor, Gateway, Schedule)
│   ├── graph_generators.py    # Benchmark DAG generators (GE, Laplace, Stencil, Epigenomics)
│   ├── priority.py            # Part 1: Upward ranking priority assignment
│   ├── scheduler.py           # Part 2: HEFT-like scheduling with gateway support
│   ├── energy_optimizer.py    # Part 3: DVFS-based energy optimization
│   └── visualization.py       # Gantt charts and energy comparison plots
└── output/                    # Generated charts (created by main.py)
    ├── phase1/                # Gantt charts for specific benchmarks
    └── phase2/                # Energy comparison & savings charts
```

---

## How to Run

```bash
# Create virtual environment and install dependencies
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# Run the full pipeline
python main.py
```

All charts are saved to the `output/` directory. The console output includes detailed schedule summaries for every configuration.

---

## Benchmark Topologies

### 1. Gaussian Elimination (GE)

Standard DAG for matrix Gaussian elimination. For matrix size `n`:
- Total tasks = `(n-1)(n+2)/2`
- `n=3` -> **5 tasks**, `n=4` -> **9 tasks**, `n=5` -> **14 tasks**
- Structure: alternating division (pivot) and elimination tasks with specific dependencies
- Edges: `D_k -> E_{k,j}`, `E_{k,j} -> D_{k+1}`, `E_{k,j} -> E_{k+1,j}`

### 2. Laplace Equation Solver

Grid-based wavefront computation. For grid size `n`:
- Total tasks = `n^2`
- `n=2` -> **4 tasks**, `n=3` -> **9 tasks**, `n=4` -> **16 tasks**
- Dependencies follow a wavefront pattern: `(i,j) -> (i+1,j)` and `(i,j) -> (i,j+1)`

### 3. Stencil Computation

1D stencil over multiple time steps:
- Total tasks = `n_cells * n_steps`
- Each cell at time `t` depends on 3 neighbors at time `t-1`: `cell-1`, `cell`, `cell+1`
- Creates a layered DAG with cross-layer dependencies

### 4. Epigenomics Workflow

Simplified Pegasus-style bioinformatics pipeline:
- Total tasks = `3 * n_pipelines + 2`
- Structure: `Split -> Map[1..n] -> Filter[1..n] -> Count[1..n] -> Merge`
- Fork-join pattern with parallel pipeline stages

---

## Simulation Parameters

| Parameter | Values |
|-----------|--------|
| Number of processors | {4, 8, 16} |
| Number of gateways | {4, 8} |
| Task execution time | Random uniform [10, 50] ms |
| Communication-to-Computation Ratio (CCR) | {0.2, 0.5} |
| DVFS frequency levels | {1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4} |
| Processor speed factors | 0.8x to 1.5x (heterogeneous) |
| Static power (normalized) | 0.1 |
| Deadline factor | 1.5x HEFT makespan |

---

## Energy Model

The DVFS energy model uses the standard cubic power-frequency relationship:

```
Dynamic Power:  P_dyn(f) = f^3        (since V proportional to f, P proportional to V^2 * f)
Static Power:   P_static = 0.1        (constant, independent of frequency)
Total Power:    P(f) = P_static + f^3
Execution Time: t(f) = base_time / f   (inversely proportional to frequency)
Energy:         E(f) = P(f) * t(f) = (P_static + f^3) * (base_time / f)
                     = P_static * base_time / f  +  base_time * f^2
```

At lower frequencies:
- Dynamic energy decreases (proportional to `f^2`) -- **this is where savings come from**
- Static energy increases (proportional to `1/f`) because the task takes longer
- The optimal frequency depends on the balance between dynamic and static power

---

## Results

### Phase 1: Specific Benchmarks (GE & Laplace)

As required, the algorithm was tested with:
- **Gaussian Elimination** with 5 tasks (n=3) and 9 tasks (n=4)
- **Laplace** with 4 tasks (n=2) and 9 tasks (n=3)

#### Gantt Chart: GE(4) - 9 Tasks (Before DVFS)

All tasks run at maximum frequency (f=1.0), shown in dark red:

![GE4 Before DVFS](output/phase1/gantt_GE4-9tasks_before.png)

#### Gantt Chart: GE(4) - 9 Tasks (After DVFS)

Non-critical tasks are slowed down (yellow/green = reduced frequency), while critical-path tasks on P3 stay at high frequency:

![GE4 After DVFS](output/phase1/gantt_GE4-9tasks_after.png)

#### Gantt Chart: GE(3) - 5 Tasks (Before DVFS)

![GE3 Before DVFS](output/phase1/gantt_GE3-5tasks_before.png)

#### Gantt Chart: GE(3) - 5 Tasks (After DVFS)

![GE3 After DVFS](output/phase1/gantt_GE3-5tasks_after.png)

#### Gantt Chart: Laplace(2x2) - 4 Tasks (Before DVFS)

![Laplace 4 Before DVFS](output/phase1/gantt_Laplace2x2-4tasks_before.png)

#### Gantt Chart: Laplace(2x2) - 4 Tasks (After DVFS)

![Laplace 4 After DVFS](output/phase1/gantt_Laplace2x2-4tasks_after.png)

#### Gantt Chart: Laplace(3x3) - 9 Tasks (Before DVFS)

![Laplace 9 Before DVFS](output/phase1/gantt_Laplace3x3-9tasks_before.png)

#### Gantt Chart: Laplace(3x3) - 9 Tasks (After DVFS)

![Laplace 9 After DVFS](output/phase1/gantt_Laplace3x3-9tasks_after.png)

#### Energy Comparison: GE & Laplace Specific Benchmarks

![Specific Benchmarks Energy](output/phase2/specific_benchmarks_energy.png)

![Specific Benchmarks Savings](output/phase2/specific_benchmarks_savings.png)

**Summary (Phase 1):**

| Benchmark | Max Freq Energy | DVFS Energy | Savings |
|-----------|----------------|-------------|---------|
| GE - 5 tasks | 126.5 | 102.0 | **19.4%** |
| GE - 9 tasks | 194.3 | 155.1 | **20.2%** |
| Laplace - 4 tasks | 103.0 | 78.8 | **23.5%** |
| Laplace - 9 tasks | 228.5 | 204.2 | **10.6%** |

---

### Phase 2: Energy Charts Across All Configurations

All four benchmark topologies (GE, Laplace, Stencil, Epigenomics) at various sizes were tested across **six** system configurations (as requested in the handout).

#### Configuration 1: 4 Cores, 4 Gateways, CCR = 0.2

![Energy 4c 4gw CCR02](output/phase2/energy_4cores_4gw_ccr02.png)

![Savings 4c 4gw CCR02](output/phase2/savings_4cores_4gw_ccr02.png)

#### Configuration 2: 8 Cores, 4 Gateways, CCR = 0.2

![Energy 8c 4gw CCR02](output/phase2/energy_8cores_4gw_ccr02.png)

![Savings 8c 4gw CCR02](output/phase2/savings_8cores_4gw_ccr02.png)

#### Configuration 3: 4 Cores, 8 Gateways, CCR = 0.2

![Energy 4c 8gw CCR02](output/phase2/energy_4cores_8gw_ccr02.png)

![Savings 4c 8gw CCR02](output/phase2/savings_4cores_8gw_ccr02.png)

#### Configuration 4: 8 Cores, 8 Gateways, CCR = 0.2

![Energy 8c 8gw CCR02](output/phase2/energy_8cores_8gw_ccr02.png)

![Savings 8c 8gw CCR02](output/phase2/savings_8cores_8gw_ccr02.png)

#### Configuration 5: 16 Cores, 4 Gateways, CCR = 0.2

![Energy 16c 4gw CCR02](output/phase2/energy_16cores_4gw_ccr02.png)

![Savings 16c 4gw CCR02](output/phase2/savings_16cores_4gw_ccr02.png)

#### Configuration 6: 4 Cores, 4 Gateways, CCR = 0.5

![Energy 4c 4gw CCR05](output/phase2/energy_4cores_4gw_ccr05.png)

![Savings 4c 4gw CCR05](output/phase2/savings_4cores_4gw_ccr05.png)

---

### Multi-Graph Scheduling

Four different DAGs (GE-9, Laplace-9, Stencil-9, Epigenomics-8) were scheduled **simultaneously** on a shared system with 4 processors and 4 gateways.

#### Multi-Graph Gantt Chart (Before DVFS)

35 tasks from 4 different graphs compete for 4 processors. All at maximum frequency:

![Multi-Graph Before](output/phase2/multi_graph_gantt_before.png)

#### Multi-Graph Gantt Chart (After DVFS)

DVFS optimization reduces frequency for tasks with available slack (visible as lighter colored tasks):

![Multi-Graph After](output/phase2/multi_graph_gantt_after.png)

#### Multi-Graph Energy Comparison (Per-Graph Breakdown)

![Multi-Graph Energy](output/phase2/multi_graph_energy.png)

---

## Mistakes Made & Key Takeaways

### Mistake 1: Slack Computation Based on Message Placement Instead of Actual Constraints

**The problem:** The initial slack computation for Part 3 used the *scheduled message start time* as the constraint: `slack = msg.start_time - task.end_time`. Since HEFT schedules messages as early as possible (often immediately after the task finishes), this gave near-zero slack for almost every task, making DVFS essentially useless.

**The fix:** Slack should be computed from the *successor's actual start time* minus the *communication time*: `slack = succ.start_time - task.end_time - comm_time`. This correctly captures how much the task can be extended before data arrives late at the successor. The message itself can be rescheduled later within this window.

**Takeaway:** In DVFS slack reclamation, you must distinguish between the *scheduled placement* of a dependent operation and the *latest allowable time* for that operation. The schedule represents one valid execution order, not the only one.

### Mistake 2: Overly Extreme Processor Heterogeneity

**The problem:** The initial system model used speed factors ranging from 0.5x to 2.0x (a 4:1 ratio between slowest and fastest). This caused HEFT to assign nearly all tasks to the fastest processor (close to 100% utilization), leaving other processors almost empty. While this minimizes makespan, it leaves no slack on the critical processor and no opportunity for meaningful DVFS optimization.

**The fix:** Reduced the speed factor range to 0.8x-1.5x (roughly a 2:1 ratio). This creates enough heterogeneity for HEFT to differentiate between processors, while still distributing tasks more evenly. More processors get meaningful workloads, creating more diverse slack patterns for DVFS.

**Takeaway:** System model parameters directly affect algorithm behavior. A "more heterogeneous" system is not always better for demonstrating energy optimization -- it can actually make the schedule so lopsided that there is no room for improvement.

### Mistake 3: Deadline = HEFT Makespan Leaves Zero Slack for Exit Tasks

**The problem:** Setting `deadline = makespan` (deadline factor = 1.0) means the critical-path exit task finishes exactly at the deadline. Since exit tasks have no successors, their only slack source is the deadline constraint itself -- which is zero. This blocks frequency reduction on often-large exit tasks that could benefit most from DVFS.

**The fix:** Used `deadline = 1.5 * makespan`, which is standard practice in real-time systems literature. The deadline (and period) is set to 1.5x the HEFT makespan, giving 50% slack. This allows exit tasks to be extended and opens cascading slack for predecessor tasks.

**Takeaway:** In real-time DVFS scheduling, the relationship between deadline and WCET is critical. A deadline equal to the minimum makespan represents a maximally-tight constraint. Real systems typically have periods significantly longer than WCETs, and the energy optimization algorithm needs this slack to be effective.

### Mistake 4: Priority-Based Scheduling Can Skip Tasks When Predecessors Aren't Ready

**The problem:** When scheduling multiple DAGs together, the global priority list interleaves tasks from different graphs. A high-priority task might appear before its predecessors in the list (because a task from a different graph has even higher priority and its predecessor hasn't been scheduled yet). The initial implementation simply skipped these tasks, sometimes leaving them permanently unscheduled.

**The fix:** Added a two-phase scheduling approach: (1) schedule all tasks whose predecessors are ready in priority order, (2) iteratively process remaining tasks until all are scheduled or no progress is made. This ensures all tasks get scheduled even when the global priority ordering doesn't perfectly align with dependency ordering.

**Takeaway:** Global priority ordering across multiple independent DAGs does not guarantee a valid topological order for any individual DAG. The scheduler must handle tasks whose predecessors aren't yet ready -- either by deferring them or by interleaving passes.

### Mistake 5: Not Accounting for Communication Time in Cross-Processor Slack

**The problem:** An early version of the slack computation treated same-processor and cross-processor successors identically: `slack = succ.start - task.end`. This ignores the fact that cross-processor communication requires gateway transfer time, so the actual constraint is tighter: `task.end + comm_time <= succ.start`.

**The fix:** For cross-processor successors, the slack is: `succ.start_time - task.end_time - min_transfer_time`. The minimum transfer time across all gateways is used (optimistic, since the message might find a faster gateway).

**Takeaway:** Communication-aware scheduling requires communication-aware slack analysis. Ignoring gateway transfer times during DVFS optimization can lead to schedule violations where data arrives late because the task was extended without accounting for the message transfer overhead.

### Key Takeaways (Summary)

1. **DVFS effectiveness depends heavily on slack availability.** Tight deadlines and heavily-loaded processors leave little room for frequency reduction. The topology of the DAG, the number of processors, and the deadline factor all directly control how much energy can be saved.

2. **Stencil topologies benefit the most from DVFS** (up to 31% savings). Their regular, parallel structure creates natural slack between pipeline stages. In contrast, deep sequential chains (like large Laplace grids) have limited slack because each task tightly constrains the next.

3. **Higher CCR (more communication) can increase DVFS opportunity.** With CCR=0.5, communication gaps between tasks are larger, creating more inter-task slack that DVFS can exploit. This is counterintuitive -- more communication overhead actually helps energy optimization.

4. **More processors don't always mean more energy savings.** With 8 cores, tasks spread thinner across processors, but the critical path is dominated by communication overhead and dependencies. The interplay between parallelism, communication, and DVFS is non-trivial.

5. **The greedy "best ratio" selection in Part 3 works well in practice.** By always picking the task with the highest energy-savings-to-time-penalty ratio, the algorithm naturally prioritizes tasks that give the most benefit per unit of consumed slack. This is a simple but effective heuristic.

6. **Multi-graph scheduling amplifies resource contention.** When 4 DAGs share 4 processors, utilization exceeds 90% on most processors, severely limiting DVFS opportunity. Energy optimization is most effective when individual graphs are scheduled with some deadline relaxation.

7. **Insertion-based scheduling matters for both processors and gateways.** Without it, tasks and messages pile up at the end of each resource's timeline, missing opportunities to fill gaps. This is especially important for gateways, where short messages can slot between longer transfers.
