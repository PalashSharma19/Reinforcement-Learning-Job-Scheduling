# RL Edge Scheduler Simulation

A Reinforcement Learning (RL) based job scheduler for Edge Computing environments. This project simulates a heterogeneous edge computing system and uses Proximal Policy Optimization (PPO) to schedule jobs efficiently, minimizing deadline misses and optimizing resource utilization.

It includes a complete Gymnasium environment, several classical scheduling baselines (Round Robin, FCFS, SJF, Best Fit), an evaluation suite, and a live interactive Pygame visualization.

## 🚀 Features

*   **Custom Gymnasium Environment**: Simulates 5 heterogeneous edge nodes with varying CPU, memory, and bandwidth capacities, plus inter-node network latency.
*   **Dynamic Workloads**: Generates realistic jobs (CPU-heavy, Memory-heavy, Bandwidth-heavy, Balanced) with dynamic traffic phases (Warmup, Normal, Burst, Recovery).
*   **RL Agent (PPO)**: Trains a PPO agent to make smart routing decisions based on live node utilization and queue lengths.
*   **Baseline Schedulers**: Compare the RL agent against Round Robin, First-Come-First-Served (FCFS), Shortest Job First (SJF), and Best Fit.
*   **Live Visualization**: A polished `pygame` dashboard showing live metrics, node loads, queue lengths, and job routing in real-time.

## 🛠️ Installation

**Prerequisites:** Python 3.8+

1. Clone the repository and navigate to the directory:
   ```bash
   cd RLJob
   ```

2. (Optional but recommended) Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS/Linux
   source .venv/bin/activate
   ```

3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 🎮 Usage

### 1. Training the Agent
To train the PPO model from scratch:
```bash
python train.py
```
This runs for 500,000 timesteps and generates `ppo_scheduler.zip` and `training_curve.npz`.

### 2. Evaluating Schedulers
To run a full 20-episode evaluation comparing all 5 schedulers and generate metric charts:
```bash
python evaluate.py
```
This will test the schedulers and generate summary output in the console, plus 6 evaluation charts.

### 3. Live Visualization
To watch the RL agent face off against a Round Robin scheduler in real-time:
```bash
python visualizer.py
```
*   **Spacebar**: Toggle Auto / Manual mode
*   **F**: Fast-forward
*   **R**: Restart
*   **ESC/Q**: Quit

## 📊 Evaluation Results

Here is how the PPO agent performs against standard baselines:

### Deadline Miss Rate
The primary objective. Lower is better.
![Deadline Miss Rate](assets/chart1_deadline_miss_rate.png)

### Normal vs Burst Miss Rate
Performance during high-traffic "burst" phases vs normal traffic.
![Burst Comparison](assets/chart4_burst_comparison.png)

### Average Waiting Time
![Waiting Time](assets/chart6_waiting_time.png)

### Node Utilisation (RL Agent)
How the RL agent distributes CPU load across the 5 heterogeneous nodes over time.
![Node Utilisation](assets/chart5_node_utilisation.png)

### Completion Time
![Completion Time](assets/chart2_completion_time.png)

### Learning Curve
The agent's reward improvement over the 500k training timesteps.
![Learning Curve](assets/chart3_learning_curve.png)

## 📄 License
This project is licensed under the MIT License.
