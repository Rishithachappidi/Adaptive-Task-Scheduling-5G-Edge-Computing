# Adaptive Task Scheduling in 5G Edge Computing

## A Lightweight Q-Learning Approach to Optimal Resource Management

A simulation-based task scheduling system for **5G Mobile Edge Computing (MEC)** that combines **Earliest Deadline First (EDF)** scheduling with a lightweight **Q-Learning** agent for adaptive resource management.
 
The proposed **AIDWECS** scheduler is designed to balance task completion and energy consumption while adapting server selection under changing workload conditions.

---

##  Project Overview

Mobile Edge Computing (MEC) brings computational resources closer to users to reduce latency in applications such as IoT, autonomous systems, AR/VR, and real-time surveillance.

However, edge servers have limited and heterogeneous resources. Traditional scheduling algorithms such as FCFS, SJF, and EDF rely on fixed rules and may struggle when workloads or server conditions change.

This project proposes **AIDWECS (Adaptive Intelligent Dynamic Weighted Edge Computing Scheduler)**, a hybrid scheduling approach that combines:

- **Earliest Deadline First (EDF)** for task prioritization
- **Cost-aware server selection** for balancing execution time and energy
- **Lightweight Q-Learning** for adaptive policy selection

The system is evaluated through simulation under normal workloads and high-congestion conditions.

---

## Objectives

- Develop a Q-Learning-based task scheduler for edge servers.
- Consider task deadlines, execution time, and energy consumption.
- Compare AIDWECS with traditional scheduling algorithms.
- Evaluate the scheduler under normal and highly congested conditions.
- Maintain low computational and memory overhead through a small state-action space.

---

##  Proposed Approach

AIDWECS follows a hybrid scheduling strategy.

### 1. EDF Pre-Queue

Incoming tasks are first sorted according to their deadlines using **Earliest Deadline First**.

This ensures that the most time-critical tasks are considered first.

### 2. Cost-Aware Server Selection

For each task, the scheduler evaluates all available servers.

The cost is calculated using normalized execution time and energy consumption:

```text
Cost = W_time × NormTime + W_energy × NormEnergy
```

The server with the lowest cost is selected.

### 3. Q-Learning Adaptation

The Q-Learning agent observes a simplified representation of the current workload and chooses the most appropriate time-energy weighting strategy.

This allows the scheduler to adapt its server-selection policy according to workload conditions.

---

##  System Workflow

```text
Task Generation
      ↓
State Discretization
      ↓
Q-Learning Action Selection
      ↓
EDF Task Ordering
      ↓
Cost-Aware Server Selection
      ↓
Task Execution
      ↓
Reward Calculation
      ↓
Q-Table Update
      ↓
Policy Evaluation
```

---

##  Simulation Environment

The simulation uses three heterogeneous edge servers with different CPU frequencies and power consumption.

| Server | CPU Frequency | Power |
|--------|--------------:|------:|
| Server 1 | 2.0 GHz | 10.0 W |
| Server 2 | 3.0 GHz | 15.0 W |
| Server 3 | 1.5 GHz | 7.5 W |

Tasks are generated in batches with varying computational loads and deadlines.

---

##  Q-Learning Model

### State Space

To keep the model lightweight, the state contains two discrete features:

- **Urgency Bin**
  - Tight deadline
  - Non-tight deadline

- **Load Bin**
  - Light
  - Medium
  - Heavy

This results in a small state space and therefore a compact Q-table.

### Action Space

The agent selects one of four predefined combinations of time and energy weights:

| Action | Time Weight | Energy Weight | Strategy |
|--------|------------:|--------------:|----------|
| A0 | 0.7 | 0.3 | Speed Priority |
| A1 | 0.5 | 0.5 | Balanced |
| A2 | 0.3 | 0.7 | Energy Priority |
| A3 | 0.1 | 0.9 | Extreme Energy Saving |

---

##  Training

The Q-Learning scheduler is trained for **10,000 episodes** using an **epsilon-greedy exploration strategy**.

During training:

- Early episodes favor exploration.
- Later episodes increasingly exploit learned Q-values.
- The Q-table is updated after each episode.

### Reward Function

```text
Reward = Tasks Completed − 0.002 × Energy Consumed (J)
```

### Q-Learning Parameters

```text
Learning Rate (α) = 0.1
Discount Factor (γ) = 0.9
Training Episodes = 10,000
```

### Q-Table Update

```text
Q(s,a) ← Q(s,a) + α[r + γ max Q(s',a') − Q(s,a)]
```

---

# Results

## 1. Task Completion Rate

The system was evaluated using two task batches under normal workload conditions.

### Batch 1

| Scheduler | Task Completion |
|-----------|----------------:|
| FCFS | 100.0% |
| SJF | 90.0% |
| EDF | 100.0% |
| DWECS | 80.0% |
| **AIDWECS** | **100.0%** |

### Batch 2

| Scheduler | Task Completion |
|-----------|----------------:|
| FCFS | 100.0% |
| SJF | 60.0% |
| EDF | 100.0% |
| DWECS | 50.0% |
| **AIDWECS** | **100.0%** |

### Result Visualization

![Task Completion Rate](results/task_completion_rate.png)

### Observation

Under normal conditions, **AIDWECS achieved 100% task completion in both batches**, matching the performance of EDF and FCFS.

The results show that the proposed scheduler successfully meets the fundamental real-time requirement under typical workload conditions.

---

## 2. Energy Consumption

### Batch 1

| Scheduler | Energy Consumption |
|-----------|-------------------:|
| FCFS | 227.9 J |
| SJF | 213.5 J |
| EDF | 200.6 J |
| DWECS | 240.0 J |
| **AIDWECS** | **200.6 J** |

### Batch 2

| Scheduler | Energy Consumption |
|-----------|-------------------:|
| FCFS | 140.0 J |
| SJF | 172.5 J |
| EDF | 109.2 J |
| DWECS | 133.3 J |
| **AIDWECS** | **109.2 J** |

### Result Visualization

![Energy Consumption](results/energy_consumption.png)

### Observation

AIDWECS achieved the **lowest measured energy consumption**, matching EDF in both evaluated batches:

- Batch 1: **200.6 J**
- Batch 2: **109.2 J**

Therefore, under normal conditions, AIDWECS matched EDF in both task completion rate and energy consumption.

---

## 3. Task Deadline vs Execution Time

The execution time of each task was evaluated across all three heterogeneous servers and compared with the task deadlines.

The evaluation considers:

- Server 1: 2.0 GHz
- Server 2: 3.0 GHz
- Server 3: 1.5 GHz
- Task computational load
- Task deadline
- Server availability

The results demonstrate how the heterogeneous server characteristics affect task execution time and server selection.

### Result Visualization

![Task Deadline vs Execution Time](results/deadline_vs_execution_time.png)

---

## 4. High-Congestion Stress Test

A specialized stress test was performed to evaluate the scheduler under severe server congestion.

### Stress Test Results

| Scheduler | Server | Deadline | Execution Time | Available At | Finish Time | Violation |
|-----------|--------|---------:|---------------:|-------------:|------------:|----------:|
| EDF | Server 2 | 12000 ms | 1333.33 ms | 13000 ms | 14333.33 ms | 2333.33 ms |
| **AIDWECS** | **Server 1** | **12000 ms** | **2000 ms** | **11000 ms** | **13000 ms** | **1000 ms** |

### Observation

EDF assigned the critical task to an overloaded server, producing a **2333.33 ms deadline violation**.

AIDWECS adapted its server-selection decision and selected a less-loaded server, reducing the violation to **1000 ms**.

The simulated deadline overrun fell by about 57%, from 2333.33 ms to 1000 ms. This measures the overrun in this scenario.

### Result Visualization

![High-Congestion Stress Test](results/high_congestion_stress_test.png)

This demonstrates the main advantage of the adaptive Q-Learning component: its value becomes more visible when the system experiences severe congestion and static scheduling rules begin to fail.

---

## 5. Overall Comparison

| Performance Aspect | AIDWECS Result |
|---------------------|----------------|
| Normal-load task completion | **100%** |
| Batch 1 energy consumption | **200.6 J** |
| Batch 2 energy consumption | **109.2 J** |
| Stress-test deadline violation | **1000 ms** |
| Deadline overrun reduction in this scenario | **about 57%** |
| Time complexity | **O(N log N + N × M)** |
| Q-table space complexity | **O(1)** |

---

## Key Findings

### Normal Workload

AIDWECS performed at the same level as EDF for the evaluated normal-load scenarios:

- **100% task completion**
- **Lowest measured energy consumption**
- Same measured performance as EDF

This also shows an important limitation of the current evaluation: when resources are plentiful, the Q-Learning component does not provide a measurable advantage over EDF.

### High Congestion

The adaptive component becomes valuable when the system experiences severe congestion.

AIDWECS:

- Adapted its server-selection policy.
- Selected a less-loaded server during the stress scenario.
- Reduced the deadline violation compared with EDF.
- Demonstrated improved reliability under the tested congested condition.

Therefore, the primary value of AIDWECS is its ability to adapt when fixed scheduling policies encounter changing resource conditions.

---

## Run the scheduler

Install the dependencies, then run a short experiment with a fixed seed:

```powershell
python -m pip install -r requirements.txt
python aidwecs.py --episodes 100 --seed 42
```

Run `python aidwecs.py` to use the default 10,000 episodes and 10 tasks per workload. To compare separate runs on the same generated workloads, use the same seed, episode count, and task count. Give each run a different CSV path:

```powershell
python aidwecs.py --episodes 100 --tasks 20 --seed 42 --csv run-42.csv
python -m unittest discover -s tests
```

The CSV includes the selected server, finish time, deadline, deadline overrun, energy, and status for each evaluated task.

To compare the learned policy with fixed balanced weights, give both commands
the same evaluation seed and workload size:

```powershell
python aidwecs.py --episodes 100 --seed 42 --eval-seed 9 --eval-tasks 20 --csv learned.csv
python aidwecs.py --episodes 100 --seed 42 --eval-seed 9 --eval-tasks 20 --balanced-baseline --csv balanced.csv
```

In both files, the deadline overrun is zero for an on-time task. The baseline
still orders tasks by deadline and uses fixed 0.5/0.5 time and energy weights
to select each server.

##  Implementation

The Python implementation contains the complete simulation pipeline:

- Heterogeneous edge-server configuration
- Random task generation
- State discretization
- EDF task ordering
- Cost-aware server selection
- Execution-time calculation
- Energy-consumption calculation
- Q-table initialization
- Epsilon-greedy action selection
- Q-Learning training
- Policy evaluation
- Task-level execution logging

The scheduler trains for 10,000 episodes and then evaluates the learned policy on a final generated task batch.

---

##  Technologies Used

- **Python**
- **NumPy**
- **Pandas**
- **Reinforcement Learning**
- **Q-Learning**
- **Mobile Edge Computing**
- **5G Networks**
- **Task Scheduling**
- **Resource Management**

---

##  Computational Complexity

### Time Complexity

The worst-case time complexity is:

```text
O(N log N + N × M)
```

where:

- `N` = number of tasks
- `M` = number of edge servers

### Space Complexity

The Q-table uses constant space because the state and action spaces are fixed:

```text
Q-Table Space Complexity = O(1)
```

This lightweight design reduces the memory requirements compared with more computationally intensive deep reinforcement learning approaches.

---

##  Repository Structure

```text
Adaptive-Task-Scheduling-5G-Edge-Computing/
│
├── README.md
├── aidwecs.py
│
└── results/
    ├── task_completion_rate.png
    ├── energy_consumption.png
    ├── deadline_vs_execution_time.png
    └── high_congestion_stress_test.png
```

The repository intentionally contains only the **source code and README**, with the important experimental results documented directly here.

---

##  Future Work

Possible extensions include:

### Multi-Agent Coordination

Extend the current single-agent model to cooperative multi-agent Q-Learning so that multiple MEC servers can coordinate their decisions.

### Advanced Learning

Explore lightweight neural-network-based approaches such as a shallow Deep Q-Network for more complex environments.

### Real-World Network Dynamics

Include real-time wireless channel conditions and changing network quality in the state representation.

### More Realistic MEC Simulation

Introduce more dynamic server conditions, workloads, and network behavior to move the simulation closer to real-world deployment scenarios.

---


##  Conclusion

AIDWECS demonstrates a lightweight approach to adaptive task scheduling in 5G Mobile Edge Computing.

The evaluated results show that the scheduler can match EDF under normal conditions while providing improved adaptability during the tested high-congestion scenario.

The central approach combines the predictability of **EDF** with the adaptive decision-making capability of **Q-Learning**, while keeping the learning model computationally lightweight.

AUTHOR 
RISHITHA C 
