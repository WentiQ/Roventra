# ROVENTRA Architecture & Information Boundaries

This document defines the architectural contract for ROVENTRA so all modules remain consistent across Phases 1–7.

---

## 1. Four-Layer Architecture

```text
+---------------------------------------------------------------+
| 1. Simulation Environment (roventra/simulation/)              |
|    2D World, Boundaries, Obstacles, Physics, Ray Sensors, UI  |
+------------------------------+--------------------------------+
                               | Sensor readings + motion delta (with noise)
                               v
+---------------------------------------------------------------+
| 2. Robotics Intelligence (roventra/robotics/)                 |
|    Egocentric Perception, Local Odometry, Motion Control      |
+------------------------------+--------------------------------+
                               | Local observations + odometry estimates
                               v
+---------------------------------------------------------------+
| 3. Hybrid Memory (roventra/memory/)                           |
|    Working | Episodic | Local Spatial | Topological           |
+------------------------------+--------------------------------+
                               | Context, recalled episodes, place matches
                               v
+---------------------------------------------------------------+
| 4. Qraezev Cognition (roventra/cognition/)                    |
|    Curiosity -> Question -> Imagine -> Decide -> Experience -> Evolve
+------------------------------+--------------------------------+
                               | Selected action command
                               v
                  [ Back to Robotics Control ]
```

---

## 2. Simulator vs. Robot Information Boundary

To preserve **egocentric intelligence**, `roventra/simulation/` and the robot's brain (`robotics/`, `memory/`, `cognition/`) follow strict boundaries:

| Data | Layer 1 (`simulation/`) | Layers 2–4 (`robotics/`, `memory/`, `cognition/`) |
| :--- | :--- | :--- |
| True global `(x, y, theta)` pose | Allowed (physics & rendering) | **Forbidden** |
| Complete world obstacle list | Allowed (ray casting & collisions) | **Forbidden** |
| Unobserved/hidden obstacles | Allowed | **Forbidden** |
| Simulated range measurements | Generates from true pose | **Allowed** (primary sensory input) |
| Estimated motion / noisy odometry | Computes physical displacement | **Allowed** (with uncertainty) |
| Collision contact signal (bump/blocked) | Detects physically | **Allowed** (as feedback/outcome) |

---

## 3. Dependency Rules

- `roventra/core/` depends only on Python standard library (shared dataclasses, config, logging).
- `roventra/simulation/` must **never** import `memory/` or `cognition/`.
- `roventra/robotics/`, `roventra/memory/`, and `roventra/cognition/` must **never** import internal world-state classes from `roventra/simulation/`.
- `roventra/agents/` wires the layers together for experiments (Reactive, Memory-Enabled, and Qraezev agents).

---

## 4. Qraezev Cognitive Cycle

Each cognitive step follows six stages:

1. **Perceive:** Receive local sensor observation and odometry estimate.
2. **Question (`Q — Kyun?`):** Curiosity & questioning identify uncertainties and unexplored areas.
3. **Imagine (`RAE`):** Generate candidate actions and predict expected outcomes with confidence.
4. **Act:** Decision engine selects an action and sends it to the robotics controller.
5. **Experience:** Record prediction vs. actual outcome after execution.
6. **Evolve (`EV`):** Update action preferences, prediction estimates, and memory confidence.