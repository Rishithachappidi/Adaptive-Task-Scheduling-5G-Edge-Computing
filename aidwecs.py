import argparse
import math
import numpy as np
import random
import pandas as pd
from typing import List, Dict, Tuple

# ----------------- 1. ENVIRONMENT DEFINITIONS -----------------

# Heterogeneous Edge Servers (Realistic Setup)
SERVERS = [
    {"id": 1, "GHz": 2.0, "Power": 10}, # 2.0 GHz, 10W
    {"id": 2, "GHz": 3.0, "Power": 15}, # 3.0 GHz, 15W
    {"id": 3, "GHz": 1.5, "Power": 7.5} # 1.5 GHz, 7.5W
]

# Discrete action space: Cost Function Weights (w_time, w_energy)
# The agent learns which balance (action) is best for the current state.
ACTIONS = [
    {"w_time": 0.7, "w_energy": 0.3}, # Heavily prioritize time/deadline
    {"w_time": 0.5, "w_energy": 0.5}, # Balanced
    {"w_time": 0.3, "w_energy": 0.7}, # Heavily prioritize energy savings (Target)
    {"w_time": 0.1, "w_energy": 0.9}, # Extreme energy savings
]
BALANCED_ACTION_INDEX = 1

Q_TABLE = {} # Global Q-table for learning

# ----------------- 2. TASK & STATE MANAGEMENT -----------------

def generate_random_tasks(num_tasks: int = 10, rng=None) -> List[Dict]:
    """Generates a batch of random tasks for a realistic, dynamic scenario."""
    rng = random if rng is None else rng
    tasks = []
    for i in range(num_tasks):
        # Load: Randomly choose between 2 billion and 10 billion cycles
        load = rng.choice([2e9, 4e9, 6e9, 8e9, 10e9])
        # Deadline: Realistic range (4000ms to 10000ms) for these loads
        deadline = rng.randint(4000, 10000)
        tasks.append({"id": i + 1, "load": load, "deadline": deadline})
    return tasks

def discretize_state(tasks: List[Dict]) -> Tuple[int, int]:
    """
    Lightweight State Definition: (Urgency_Bin, Load_Bin)
    This creates a small Q-table for fast learning.
    """
    if not tasks:
        raise ValueError("state requires at least one task")
    total_tasks = len(tasks)
    
    # 1. Urgency Bin (Is the average deadline tight?)
    avg_deadline = sum(t["deadline"] for t in tasks) / total_tasks
    # Threshold set at 6000ms
    Urgency_Bin = 1 if avg_deadline < 6000 else 0 
    
    # 2. Load Bin (Is the average task load heavy?)
    avg_load = sum(t["load"] for t in tasks) / total_tasks
    # Bins based on average load: 0 (light), 1 (medium), 2 (heavy)
    Load_Bin = min(2, int(avg_load // 3e9))

    return (Urgency_Bin, Load_Bin)

# ----------------- 3. SCHEDULING LOGIC -----------------

def schedule_tasks(tasks: List[Dict], action_weights: Dict, log_output: bool = False) -> Tuple[float, float, int, List]:
    """
    Schedules tasks using EDF queueing (time-criticality) and Cost-Aware Server Selection (learned weights).
    """
    if not tasks:
        return 0.0, 0.0, 0, []
    for task in tasks:
        if not math.isfinite(task["load"]) or task["load"] <= 0:
            raise ValueError("task load must be finite and positive")
        if not math.isfinite(task["deadline"]) or task["deadline"] < 0:
            raise ValueError("task deadline must be finite and nonnegative")
    w_time = action_weights["w_time"]
    w_energy = action_weights["w_energy"]
    if not all(math.isfinite(weight) and weight >= 0 for weight in (w_time, w_energy)):
        raise ValueError("action weights must be finite and nonnegative")
    if w_time == 0 and w_energy == 0:
        raise ValueError("at least one action weight must be positive")
    
    # Queueing: Earliest Deadline First (EDF) - essential for real-time systems
    tasks = sorted(tasks, key=lambda x: x["deadline"]) 

    server_load_time = {s["id"]: 0 for s in SERVERS}
    total_energy = 0
    completed = 0
    logs = []

    # Calculate Max values for normalization across the task set
    max_exec_time = max(t["load"] / (s["GHz"] * 1e9) * 1000 for t in tasks for s in SERVERS)
    max_energy = max(t["load"] / (s["GHz"] * 1e9) * 1000 / 1000 * s["Power"] for t in tasks for s in SERVERS)
    
    for t in tasks:
        best_cost = float("inf")
        best = None
        
        for s in SERVERS:
            # Calculation based on physics: Time (s) = Load / Frequency (Hz)
            exec_time_ms = t["load"] / (s["GHz"] * 1e9) * 1000 
            energy_J = exec_time_ms / 1000 * s["Power"] 

            available_at = server_load_time[s["id"]]
            finish_time = available_at + exec_time_ms

            # Learned Cost Function: Minimized by the agent's action
            norm_time = finish_time / (available_at + max_exec_time) 
            norm_energy = energy_J / max_energy 
            cost = w_time * norm_time + w_energy * norm_energy
            
            if cost < best_cost:
                best_cost = cost
                best_finish_time = finish_time
                best = s
                best_exec_time = exec_time_ms
                best_energy = energy_J
                
        # Execute (Update status and load regardless of completion for logging)
        if best:
            server_load_time[best["id"]] = best_finish_time
            total_energy += best_energy
            
            status = "✔" if best_finish_time <= t["deadline"] else "✘"
            if status == "✔": completed += 1

            if log_output:
                logs.append((t["id"], best["id"], round(best_exec_time, 2), round(best_energy, 4), status, best_finish_time, t["deadline"]))
        
    completion_rate = completed / len(tasks)
    return completion_rate, total_energy, completed, logs

# ----------------- 4. TRAINING AND EVALUATION -----------------

def train_energy_q_scheduler(episodes: int = 10000, num_tasks: int = 10):
    """Training loop for the Energy-Q-Scheduler."""
    LR = 0.1     # Learning Rate
    GAMMA = 0.9  # Discount Factor
    
    print(f"Training Energy-Q-Scheduler for {episodes} episodes...")
    for episode in range(episodes):
        tasks = generate_random_tasks(num_tasks)
        state = discretize_state(tasks)

        if state not in Q_TABLE:
            Q_TABLE[state] = [0] * len(ACTIONS)

        # Epsilon-greedy exploration policy
        epsilon = max(0.1, 1 - episode / (episodes * 0.8))
        if random.random() < epsilon:
            action_index = random.randint(0, len(ACTIONS)-1)
        else:
            action_index = np.argmax(Q_TABLE[state])

        action_weights = ACTIONS[action_index]
        completion_rate, energy, completed_tasks, _ = schedule_tasks(tasks, action_weights)
        
        # Reward Function: Maximize completion (Primary) - Penalize energy (Secondary)
        # The penalty factor (0.002) is tuned to balance the two objectives
        reward = completed_tasks - 0.002 * energy 
        
        # Q-table update
        old_value = Q_TABLE[state][action_index]
        next_max = max(Q_TABLE[state])
        
        Q_TABLE[state][action_index] = old_value + LR * (reward + GAMMA * next_max - old_value)
    
    print("Training Complete.")

def evaluate_performance(test_tasks: List[Dict], csv_path=None, *, use_balanced=False):
    """Evaluates the final learned policy on a specific test set."""
    if not test_tasks:
        print("No tasks to evaluate.")
        return
    state = discretize_state(test_tasks)
    
    if use_balanced:
        action_index = BALANCED_ACTION_INDEX
        weight_source = "fixed balanced baseline"
    elif state in Q_TABLE:
        action_index = np.argmax(Q_TABLE[state])
        weight_source = "learned policy"
    else:
        action_index = BALANCED_ACTION_INDEX
        weight_source = "balanced fallback for unseen state"
        
    weights = ACTIONS[action_index]
    completion_rate, energy, completed_tasks, logs = schedule_tasks(test_tasks, weights, log_output=True)

    df = pd.DataFrame(logs, columns=["Task", "Server", "Exec Time (ms)", "Energy (J)", "Status", "Finish Time (ms)", "Deadline (ms)"])
    
    print("\n----------------- Final Performance Results -----------------")
    print(f"Final Q-Table Size (States): {len(Q_TABLE)} (Lightweight Proof)")
    print(f"Action weights used: {weights} ({weight_source})")
    
    # Print scheduling details
    df['Deadline Overrun (ms)'] = (df['Finish Time (ms)'] - df['Deadline (ms)']).clip(lower=0).round(2)
    df_output = df[['Task', 'Server', 'Exec Time (ms)', 'Finish Time (ms)', 'Deadline (ms)',
                    'Deadline Overrun (ms)', 'Energy (J)', 'Status']]
    if csv_path is not None:
        df_output.to_csv(csv_path, index=False, mode="x", encoding="utf-8")
    print("\nDetailed Task Execution:")
    print(df_output.to_markdown(index=False))

    print(f"\nTask Completion Rate: {completed_tasks}/{len(test_tasks)} = {completion_rate * 100:.1f}%")
    print(f"Total Energy Used: {round(energy, 2)} J")
    print("-------------------------------------------------------------")

def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the edge scheduler.")
    parser.add_argument("--episodes", type=int, default=10000)
    parser.add_argument("--tasks", type=int, default=10, help="tasks per workload (default: 10)")
    parser.add_argument("--eval-tasks", type=int, help="number of evaluation tasks (defaults to --tasks)")
    parser.add_argument("--csv", help="save detailed evaluation rows to a new CSV file")
    parser.add_argument("--seed", type=int, help="seed for workload and exploration randomness")
    parser.add_argument("--eval-seed", type=int, help="separate seed for the evaluation workload")
    parser.add_argument("--balanced-baseline", action="store_true",
                        help="evaluate with fixed 0.5/0.5 server selection weights")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    if args.tasks < 1:
        parser.error("--tasks must be at least 1")
    if args.eval_tasks is not None and args.eval_tasks < 1:
        parser.error("--eval-tasks must be at least 1")
    random.seed(args.seed)
    train_energy_q_scheduler(args.episodes, num_tasks=args.tasks)
    try:
        evaluation_rng = random.Random(args.eval_seed) if args.eval_seed is not None else None
        evaluation_tasks = generate_random_tasks(args.eval_tasks or args.tasks, rng=evaluation_rng)
        evaluate_performance(evaluation_tasks, csv_path=args.csv, use_balanced=args.balanced_baseline)
    except FileExistsError:
        parser.error(f"CSV output already exists: {args.csv}")


if __name__ == "__main__":
    main()
