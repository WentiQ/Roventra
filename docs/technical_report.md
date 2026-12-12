# ROVENTRA + Qraezev: Technical Report on Egocentric Experience-Driven Failure Recovery

**System:** ROVENTRA 2D Autonomous Robotics Simulation & Qraezev Cognitive Engine  
**Stack:** Python 3.13.5, Pygame 2.6.1, NumPy 2.5.5, Matplotlib 3.11.2, pytest 9.2.0  
**Verification Baseline:** 257 automated unit and integration tests passing (`100%`)  

---

## 1. Engineering Motivation & Design Constraint

Standard 2D navigation failures—dead ends, narrow corridors, corner traps, and maze backtracking—are trivial to solve with deterministic classical robotics software. Given a global map or a hard-coded state machine, A\*, D\* Lite, Pledge wall-following, or Bug2 algorithms guarantee escape without learning anything.

**ROVENTRA intentionally withholds deterministic global solvers.**  
This is a deliberate research constraint, not an implementation gap. If a hard-coded geometric solver resolves every trap, the cognitive layer never faces genuine uncertainty and never acquires transferable recovery experience. Instead, the system enforces three rules:

1. **Strict Egocentric Isolation:** Perception, memory, and cognition layers never read global ground-truth coordinates `(x, y, theta)` or global map obstacle arrays from the simulator. Every decision operates exclusively on local range scans and dead-reckoned odometry.
2. **Failure-Only Episodic Consolidation:** Routine open-space traversal and intentional stops are never stored as brain nodes. A node is consolidated only when the robot becomes *genuinely stuck* (unchanged position over consecutive steps or repeated collisions) and subsequently achieves physical escape (≥ 0.35 m displacement from the stuck anchor).
3. **Experience-First Recovery Hierarchy:** When a genuine failure occurs, the robot enters a motionless `THINKING` state, queries its Directed Acyclic Graph (DAG) failure memory, synthesizes a generalized control action via a local ML model, and tests that action first. Pre-programmed recovery is restricted to a minimal last-resort fallback when the brain is empty or its hypothesis fails and no human operator intervenes.

---

## 2. System Architecture & Signal Flow

ROVENTRA is partitioned into five strict architectural layers so cognitive algorithms remain hardware-agnostic and transferable to physical mobile platforms without changing Layer 2–4 code.

```mermaid
flowchart TD
    subgraph L1["Layer 1: 2D Physics & Sensor Simulation (roventra/simulation)"]
        W["World2D & Obstacles\n(Rect / Circle / Solvable Maze)"]
        S["SimulatedRangeSensor\n(360-ray LiDAR, local frame)"]
        P["Collision & Sliding Physics\n(step_robot_with_collision)"]
    end

    subgraph L2["Layer 2: Egocentric Robotics (roventra/robotics)"]
        PER["EgocentricPerception\n(Local Occupancy Grid + Clearances)"]
        OD["OdometryEstimator\n(Dead-Reckoned Local Pose)"]
        PL["LocalExplorationPlanner\n(4m Walked-Path Trail + Dead-End Detection)"]
        CT["MotionController\n(Action -> Clamped v, w)"]
    end

    subgraph L3["Layer 3: Structured Memory (roventra/memory)"]
        TM["TopologicalMap\n(Place Nodes & Transitions)"]
        EM["EpisodicMemory\n(Interaction History)"]
    end

    subgraph L4["Layer 4: Qraezev Cognition (roventra/cognition)"]
        FM["FailureBrainMemory (3D DAG)\nTop-5 + Connected Subgraph\nNumPy Ridge Regression ML"]
        BR["QraezevBrain\n(Curiosity, Imagination, Decision)"]
        PS["Atomic JSON Persistence\n(logs/qraezev_brain.json)"]
    end

    subgraph L5["Layer 5: Agent & Visualization (roventra/agents, demo.py, brain_plot.py)"]
        AG["QraezevAgent State Machine\nEXPLORING -> THINKING -> APPLYING_BRAIN -> FALLBACK"]
        UI["Dual 3D Matplotlib Brain Plot\n(nD->3D PCA + Evenly Spread Cube)"]
    end

    W --> S --> PER --> PL
    OD --> TM
    PER --> TM
    TM --> BR
    EM --> BR
    PL --> AG
    BR --> FM
    FM <--> PS
    PS --> UI
    AG --> CT --> P --> W
```

### Core Implementation Modules

| Layer | Module | Responsibility |
| :--- | :--- | :--- |
| Simulation | [`world.py`](../roventra/simulation/world.py), [`environments.py`](../roventra/simulation/environments.py) | Bounded 2D worlds, corridor mazes, pillar fields, 100-acre procedural terrain, and recursive-backtracking solvable mazes (enforced ≥ 0.50 m clear corridor width). |
| Robotics | [`perception.py`](../roventra/robotics/perception.py), [`planner.py`](../roventra/robotics/planner.py) | Polar-to-egocentric occupancy grid, sector clearances, and arc-length-faded 4.0 m walked-path memory trail to prevent short-horizon backtracking. |
| Cognition | [`failure_memory.py`](../roventra/cognition/failure_memory.py), [`qraezev.py`](../roventra/cognition/qraezev.py) | Memossist-inspired DAG of `FailureSolutionNode` records, Top-5 + connected-subgraph retrieval, similarity-weighted Ridge Regression generalization, and pairwise DAG edge formation. |
| Agent | [`qraezev_agent.py`](../roventra/agents/qraezev_agent.py) | Continuous-position stuck detection, motionless `THINKING` pause (`v = 0, w = 0`), brain execution, human override (`teach_step`), and fallback escape. |
| Persistence & UI | [`persistence.py`](../roventra/cognition/persistence.py), [`brain_plot.py`](../roventra/brain_plot.py) | Windows-safe atomic JSON checkpointing and dual live 3D Matplotlib visualization (`nD -> 3D` PCA projection + evenly spread 3D cube). |

---

## 3. Failure-Driven DAG Learning & ML Generalization

### 3.1 Continuous-Position Failure Deduplication
Early runs revealed that treating in-place rotations or held manual override frames as separate recovery events produced inflated node counts. The state machine in [`qraezev_agent.py`](../roventra/agents/qraezev_agent.py) enforces strict physical escape semantics:

```mermaid
stateDiagram-v2
    [*] --> EXPLORING
    EXPLORING --> THINKING: Genuine stuck (same pos >= 5 ticks\nor 2 consecutive collisions)
    THINKING --> APPLYING_BRAIN: Brain returns ML-generalized\naction (v=0, w=0 during pause)
    THINKING --> FALLBACK_ESCAPE: Brain empty or no match
    APPLYING_BRAIN --> EXPLORING: Physical escape >= 0.35m\n[Save Node + Pairwise DAG Edges]
    APPLYING_BRAIN --> FALLBACK_ESCAPE: Collision or 5 ticks without escape
    FALLBACK_ESCAPE --> EXPLORING: Physical escape >= 0.35m\n[Save Node, no brain edges]
    EXPLORING --> HUMAN_TEACHING: User holds W/A/S/D or Arrows
    THINKING --> HUMAN_TEACHING: User intervenes
    FALLBACK_ESCAPE --> HUMAN_TEACHING: User intervenes
    HUMAN_TEACHING --> EXPLORING: Physical escape >= 0.35m\n[Save 1 Human Node]
```

A single continuous unchanged position therefore maps to **at most one** failure node, regardless of how many ticks the robot spends thinking, rotating, or receiving sustained manual key input.

### 3.2 Top-5 + Connected Subgraph Retrieval & Ridge Regression
When a failure signature $\mathbf{x}_q \in \mathbb{R}^5$ (`front_clearance`, `left_clearance`, `right_clearance`, `min_obstacle_distance`, `obstacle_density`) is captured:

1. **Top-5 Nearest Failure Retrieval:** Compute Euclidean distances between $\mathbf{x}_q$ and all stored failure vectors in `FailureBrainMemory`, selecting the 5 closest failure nodes $S_{\text{top5}}$.
2. **DAG Neighborhood Expansion:** Collect all nodes directly connected to any node in $S_{\text{top5}}$ via existing DAG edges, forming the working training set $S = S_{\text{top5}} \cup N_{\text{DAG}}(S_{\text{top5}})$.
3. **Similarity-Weighted Ridge Regression (NumPy):** Fit a regularized linear model predicting target actuator commands $\mathbf{y} = [v, \omega]^T$ from augmented failure features $\tilde{\mathbf{X}}$ weighted by similarity $w_i = \exp(-\|\mathbf{x}_i - \mathbf{x}_q\|)$:

$$\hat{\boldsymbol{\beta}} = (\tilde{\mathbf{X}}^T \mathbf{W} \tilde{\mathbf{X}} + \lambda \mathbf{I})^{-1} \tilde{\mathbf{X}}^T \mathbf{W} \mathbf{Y}, \qquad \hat{\mathbf{y}}_q = \tilde{\mathbf{x}}_q^T \hat{\boldsymbol{\beta}}$$

4. **Acyclic Pairwise Edge Reinforcement:** If executing $\hat{\mathbf{y}}_q$ physically resolves the failure (≥ 0.35 m displacement without collision), the new node $v_{\text{new}}$ is appended with monotonic `order_index`, and directed edges (`older -> newer`) are created or reinforced across **all unordered pairs** in $S \cup \{v_{\text{new}}\}$ with strength equal to their normalized feature-solution similarity in $[0.05, 1.0]$.

---

## 4. Empirical Analysis of Live Persistent Brain

The persistent brain checkpoint accumulated during interactive exploration sessions ([`logs/qraezev_brain.json`](../logs/qraezev_brain.json), `857.0 KB`) was analyzed directly without modification.

### 4.1 Persistent Brain Telemetry Summary

| Metric | Measured Value | Interpretation |
| :--- | :---: | :--- |
| Total Failure-Solution Nodes | **139** | Consolidated genuine failures across exploration runs |
| Total Directed DAG Edges | **7,381** | Pairwise similarity-weighted co-solution links (`older -> newer`) |
| Brain (ML) Solved Nodes | **115 (82.7%)** | Majority of failures resolved autonomously via DAG generalization |
| Pre-Programmed Fallback Nodes | **24 (17.3%)** | Novel traps where fallback seeded new experience into the DAG |
| Human-Guided Nodes | **0 (0.0%)** | Current checkpoint built fully autonomously |
| Mean DAG Edge Strength | **0.9445** (σ = 0.1472) | High structural similarity among co-solving failure clusters |
| Mean Neuron Degree (Max) | **106.2** (max **121**) | Dense associative recall backbone across recurring geometries |
| Mean Failure Front Clearance | **1.571 m** | Captures both head-on blocks and angled corridor traps |
| Mean Failure Min Clearance | **0.563 m** | Tight proximity to walls/obstacles at stuck trigger |

### 4.2 Learned Recovery Action Distribution

| Action Class | Count | Share |
| :--- | :---: | :---: |
| `turn_right_arc` | 56 | 40.3% |
| `move_forward` | 34 | 24.5% |
| `turn_left_arc` | 30 | 21.6% |
| `turn_right` | 9 | 6.5% |
| `turn_left` | 8 | 5.8% |
| `move_backward` | 2 | 1.4% |

Notably, **61.9%** of generalized solutions are combined arc maneuvers (`turn_right_arc` + `turn_left_arc`), emerging naturally from continuous Ridge Regression blending of linear and angular velocities rather than discrete turn-in-place heuristics.

### 4.3 Dual 3D Brain Visualization & Structural Analytics

![Dual 3D Brain Visualization from Live Persistent Brain](assets/fig1_dual_3d_brain.png)  
*Figure 1: Live dual 3D visualization of the 139-node, 7,381-edge Qraezev brain (`roventra/brain_plot.py`). Left: all n=9 failure and solution parameters projected into 3D via PCA/SVD and normalized into `[-1, +1]^3`. Right: the same associative DAG distributed randomly and evenly across the 3D cube via shifted Halton coordinates. Red markers represent consolidated failure-solution neurons; translucent blue hairlines represent similarity-weighted DAG connections.*

![Persistent Qraezev Brain Telemetry Analytics](assets/fig2_dag_analytics.png)  
*Figure 2: Structural breakdown of the persistent brain checkpoint: (left) 82.7% autonomous ML brain resolution vs. 17.3% fallback seeding; (center) DAG edge strength distribution peaking near 0.945; (right) neuron degree distribution showing a strongly connected core of reusable failure-recovery experiences.*

---

## 5. Controlled Multi-Environment Transfer Benchmark

To evaluate cross-map generalization under controlled conditions, four distinct environments were tested for 150 steps each (`dt = 0.25 s`, `72` LiDAR beams, `thinking_ticks = 4`):

- **Cold Start:** An isolated empty `QraezevBrain()` per environment.
- **Warm Transfer:** A single persistent `QraezevBrain()` carried sequentially across all four environments and then re-evaluated.

### 5.1 Quantitative Benchmark Results

| Environment | Mode | Distance (m) | Places | Collisions | Thinking Ticks | Brain Steps | Fallback Steps | New Failure Nodes | Brain Solved | Fallback Solved | New DAG Edges | Mean Step Latency (ms) | P95 Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Corridor Maze** | Cold | 25.00 | 38 | 0 | 16 | 6 | 2 | 4 | 3 | 1 | 6 | 22.68 | 39.10 |
| **Corridor Maze** | **Warm** | **26.59** | 38 | 0 | **4** | 2 | **0** | **1** | **1** | **0** | 5 | 23.74 | 37.70 |
| **Pillar Field** | Cold | 32.00 | 42 | 0 | 4 | 0 | 2 | 1 | 0 | 1 | 0 | 24.33 | 42.99 |
| **Pillar Field** | **Warm** | 31.10 | 40 | 0 | 4 | **2** | **0** | 1 | **1** | **0** | 6 | 23.95 | 42.08 |
| **Demo Arena** | Cold | 32.75 | 44 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 24.87 | 42.49 |
| **Demo Arena** | **Warm** | **32.90** | 44 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 24.93 | 43.15 |
| **Random Maze (7x5)** | Cold | 18.60 | 34 | 0 | 20 | 8 | 5 | 5 | 4 | 1 | 10 | 21.53 | 37.54 |
| **Random Maze (7x5)** | **Warm** | 17.31 | 34 | 1 | **16** | **15** | 7 | **4** | 2 | 2 | 24 | 22.24 | 38.09 |

### 5.2 Key Experimental Observations

1. **Corridor Maze Failure Reduction (-75%):** Carrying prior experience reduced genuine failure events from `4` (Cold) to `1` (Warm), cut `THINKING` pause overhead from `16` ticks to `4` ticks, eliminated fallback usage (`0` fallback steps), and increased total explored distance from `25.00 m` to `26.59 m`.
2. **Zero-Fallback Transfer in Pillar Field:** On a cold start, the robot required pre-programmed fallback to escape its first obstacle trap. With the warm DAG brain, it resolved the trap immediately via ML generalization (`2` brain steps, `0` fallback steps) and reinforced `6` new DAG edges.
3. **Real-Time Computational Budget:** Across all scenarios, full cycle execution (raycasting, occupancy grid update, topological localization, 4 m trail scoring, Top-5+connected DAG retrieval, and Ridge Regression) averaged **`21.53–24.93 ms/step`** (`p95 <= 43.15 ms`), leaving comfortable headroom inside the interactive `15 FPS` (`66.7 ms`) simulation loop.
4. **Remaining Challenge in Tight Random Mazes:** In the `7x5` generated maze (`2.5 m` sensor range), warm transfer reduced failure triggers (`5 -> 4`) and thinking ticks (`20 -> 16`), but 2 of 4 failures still fell back to pre-programmed recovery after `APPLYING_BRAIN` collided or timed out. This reflects an expected limitation of linear Ridge Regression over 5 scalar clearances when tight asymmetric maze junctions require multi-step sequential maneuvers (e.g., *turn 90° then advance*).

![Cold Start vs Warm Transfer Benchmark](assets/fig3_benchmark_transfer.png)  
*Figure 3: Controlled 150-step benchmark comparing Cold Start vs. Warm Transfer across four environments. Left: total distance explored. Right: experience-driven brain recovery activation alongside mean per-step inference latency (`21.5–24.9 ms`).*

![Autonomous Egocentric Navigation in 7x5 Generated Maze](assets/fig4_maze_trajectory.png)  
*Figure 4: Top-down autonomous trajectory (cyan) and final egocentric LiDAR scan (orange = hit rays, teal = clear rays) inside a procedurally generated `7x5` solvable maze (`seed=101`) using only local sensing and the persistent DAG brain.*

---

## 6. Verification & Software Quality

All five architectural layers are covered by automated regression tests executed via `pytest`:

- **Total Test Suite:** `257 passed` (`0` failures, `0` skipped)
- **Key Regression Guarantees Verified:**
  - Strict egocentric layer boundaries (`roventra/robotics`, `roventra/memory`, `roventra/cognition` never import global simulation state).
  - Motionless `THINKING` pause (`linear_speed == 0.0` and `angular_speed == 0.0` throughout brain consultation).
  - Continuous-position single-failure deduplication (`30` stuck ticks + `15` held in-place keys save `0` nodes until physical escape; escaping saves exactly `1` node).
  - Strictly acyclic pairwise DAG edge formation (`older -> newer`) with bounded similarity weights.
  - Atomic Windows-safe JSON persistence and `nD -> 3D` PCA normalization into `[-1, +1]^3`.

---

## 7. Real-World Applications & Experimental Extensions

Because `FailureBrainMemory` operates on generic $n$-dimensional failure feature vectors and outputs continuous generalized recovery parameters in ~22 ms on CPU, the same architecture extends beyond static 2D corners and mazes to:

1. **AMR Fleet Stuck-State Recovery (Teleoperation Reduction):** Capturing human teleoperator rescues in warehouses, hospitals, and delivery corridors so one rescue teaches the entire fleet to handle similar edge cases autonomously.
2. **GPS-Denied & Unmapped Field Exploration:** Underground mining, disaster rubble search-and-rescue, caves, and agriculture where global maps are absent or continuously changing.
3. **Hardware Degradation & Slippery-Terrain Adaptation:** Detecting command-vs-motion mismatch (wheel drag, ice/mud slip, partial LiDAR dropout) and generalizing compensating motor offsets $(\Delta v, \Delta \omega)$.
4. **Dynamic Crowd / Moving-Obstacle Evasion:** Augmenting failure signatures with closing speeds and bearings of moving agents to generalize yield/sidestep recovery.
5. **Energy-Constrained Survival & Foraging:** Coupling internal state (battery SOC, drain rate) with external local perception for autonomous return-to-charge recovery.
6. **Robotic Arm Manipulation Recovery:** Mapping force/torque spikes and grasp-slip vectors to operator-taught micro-recovery trajectories.
7. **Non-Robotics Self-Healing Systems:** Applying the unchanged Failure-DAG engine to server/cloud incident auto-remediation or smart-microgrid fault control where human-resolved incidents become generalizable recovery nodes.

---

## 8. Known Limitations & Next Engineering Steps

1. **Multi-Step Sequence Generalization:** Currently each `FailureSolutionNode` stores a single generalized `(v, w)` command. Extending solutions to short 2–3 step action primitives (e.g., `[rotate_to_clear, advance]`) will improve brain-only escape rates in tight `7x5` mazes where a single constant velocity command cannot clear an L-turn.
2. **DAG Edge Pruning / Capacity Control:** Pairwise cliques over Top-5 + connected subgraphs grow rapidly (`139` nodes → `7,381` edges). Introducing a minimum edge-strength threshold (e.g., prune edges with `strength < 0.65`) or capped neighbor fan-out (`top-k` strongest edges per node) will keep graph density sparse and retrieval `O(k)` as node counts scale past 1,000.
3. **Richer Egocentric Failure Signatures:** Adding local angular sector profiles (e.g., 8-bin LiDAR clearance histogram + 4 m trail overlap intensity) to `FailureSignature` will give the ML generalizer sharper discrimination between symmetric T-junctions, dead ends, and diagonal corridor blocks.
