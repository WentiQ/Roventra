# Qraezev Brain Evolution Report: V1 Baseline vs. V2 Evolved Brain

**Comparison Scope:** Persistent DAG Brain Checkpoint **V1** (`HEAD:logs/qraezev_brain.json`, `139` nodes) vs. **V2** (post-maze evolution `logs/qraezev_brain.json`, `274` nodes)  
**Benchmark Protocol:** Controlled 5-environment headless evaluation (`150` steps/map, `dt = 0.25 s`, `72` LiDAR beams, `thinking_ticks = 4`, zero global maps)  
**Memory Constraint:** Unbounded DAG consolidation (**selective forgetting intentionally not yet enabled**)  

---

## 1. Executive Summary

Across additional maze exploration sessions, Qraezev consolidated **135 new failure-solution episodes** (`139 -> 274` nodes). Isolating the newly acquired V2 epoch (Nodes `#140–#274`) reveals a clear measurable gain in autonomous recovery competence:

| Key Performance Indicator | V1 Baseline (`#1–#139`) | New V2 Epoch (`#140–#274`) | V2 Cumulative (`#1–#274`) | Delta (V1 → V2) |
| :--- | :---: | :---: | :---: | :---: |
| **Consolidated Failure Nodes** | `139` | `+135` | **`274`** | **+97.1%** (`1.97×`) |
| **Directed DAG Edges** | `7,381` | `+21,539` | **`28,920`** | **+291.8%** (`3.92×`) |
| **Autonomous ML Brain-Solved Rate** | `82.73%` (`115/139`) | **`88.15%` (`119/135`)** | **`85.40%` (`234/274`)** | **+2.67 pp** (epoch **+5.42 pp**) |
| **Fallback Dependency Rate** | `17.27%` (`24/139`) | **`11.11%` (`15/135`)** | **`14.23%` (`39/274`)** | **-3.04 pp** (epoch **-35.7% rel.**) |
| **Human-Guided Nodes** | `0` | `+1` | **`1`** | `+1` |
| **Mean DAG Edge Similarity Strength** | `0.9445` (σ = `0.1472`) | — | **`0.9728`** (σ = `0.1055`) | **+0.0283** (tighter clusters) |
| **Mean Neuron Degree (Max)** | `106.2` (max `121`) | — | **`211.1`** (max `240`) | **+98.8%** |
| **Graph Density** | `76.96%` | — | **`77.32%`** | `+0.36 pp` |
| **Checkpoint File Size** | `857.0 KB` | `+2,289.4 KB` | **`3,146.4 KB`** (`3.07 MB`) | **+267.1%** (`3.67×`) |

**Headline Findings:**
1. **Higher Autonomous Competence:** In the new maze iterations, Qraezev resolved **88.15%** of genuine failures via its own DAG ML generalization (`119/135`), cutting relative fallback dependency by **35.7%** compared to V1 (`17.27% -> 11.11%`).
2. **Stronger Transfer on Tight Mazes:** On the controlled `7x5` generated maze (`seed=101`), loading the V2 brain increased distance explored by **+68.9%** (`10.52 m -> 17.77 m`), cut genuine stuck failures in **half** (`8 -> 4`), and reduced `THINKING` pause overhead by **55.6%** (`36 -> 16` ticks) with `0` collisions.
3. **Quantified Cost of No Selective Forgetting:** Because selective forgetting is not yet implemented, doubling node count (`1.97×`) quadrupled edge count (`3.92×`) and grew checkpoint size `3.67×`. Real-time inference latency remains well inside budget (`17.3–22.3 ms/step` vs. `66.7 ms` at 15 FPS), establishing a clear baseline before pruning/forgetting is introduced.

---

## 2. 3D Associative Brain Structure: V1 vs. V2

![3D Brain Comparison V1 vs V2](assets/evo_fig1_3d_comparison.png)  
*Figure 1: Side-by-side 9D → 3D PCA-normalized rendering of V1 Baseline (`139` nodes, `7,381` edges) vs. V2 Evolved Brain (`274` nodes, `28,920` edges). Red markers are consolidated failure-solution neurons; translucent blue hairlines are similarity-weighted directed DAG connections.*

### Structural Evolution Summary

```mermaid
flowchart LR
    V1["V1 Baseline Brain\n139 Nodes | 7,381 Edges\n82.73% ML-Solved\n857 KB"]
    ITER["Additional Maze Iterations\n+135 Genuine Failures\n119 ML | 1 Human | 15 Fallback\n(88.15% Epoch ML-Solved)"]
    V2["V2 Evolved Brain\n274 Nodes | 28,920 Edges\n85.40% ML-Solved\n3.07 MB (No Forgetting)"]
    NEXT["Next Milestone\nSelective Forgetting &\nEdge Pruning (O(k) Fan-Out)"]

    V1 --> ITER --> V2 --> NEXT
```

---

## 3. Cognitive Growth & Scaling Curves

![Cognitive Evolution Curves](assets/evo_fig2_growth_curves.png)  
*Figure 2: (Left) Cumulative autonomous ML resolution rate across all 274 consolidated failures, rising steadily past the V1 checkpoint (`N=139`) to `85.40%`. (Center) Quadratic DAG edge growth (`7,381 -> 28,920`) without selective forgetting. (Right) Breakdown of failure resolution sources comparing V1 vs. V2.*

### Epoch-by-Epoch Learning Gain

| Learning Phase | Failure Nodes | Brain (ML) Solved | Human Solved | Fallback Solved | Autonomous ML Share |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Epoch 1 (V1: Nodes `#1–#139`)** | `139` | `115` | `0` | `24` | `82.73%` |
| **Epoch 2 (New: Nodes `#140–#274`)** | `135` | **`119`** | `1` | **`15`** | **`88.15%`** |
| **Total (V2: Nodes `#1–#274`)** | `274` | **`234`** | `1` | `39` | **`85.40%`** |

The `+5.42 pp` jump in ML solve rate between Epoch 1 and Epoch 2 confirms positive cumulative transfer: newly encountered maze traps increasingly matched existing failure clusters in the DAG rather than requiring fallback seeding.

---

## 4. Behavioral & Structural Distribution Shifts

![Structural and Behavioral Distribution Shift](assets/evo_fig3_distributions.png)  
*Figure 3: (Left) Learned recovery action proportions remain remarkably stable as the brain doubles in size, dominated by continuous arc maneuvers (`64.2%`). (Center) Neuron degree distribution shifts right from mean `106.2` to `211.1` incident edges. (Right) Edge similarity strength sharpens around `0.973` (std drops from `0.147` to `0.106`).*

### Learned Recovery Action Profile (V1 vs. V2)

| Action Class | V1 Count | V1 Share | V2 Count | V2 Share | Shift |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `turn_right_arc` | `56` | `40.3%` | **`115`** | **`42.0%`** | `+1.7 pp` |
| `move_forward` | `34` | `24.5%` | **`67`** | **`24.5%`** | `0.0 pp` |
| `turn_left_arc` | `30` | `21.6%` | **`61`** | **`22.3%`** | `+0.7 pp` |
| `turn_left` | `8` | `5.8%` | **`17`** | **`6.2%`** | `+0.4 pp` |
| `turn_right` | `9` | `6.5%` | **`12`** | **`4.4%`** | `-2.1 pp` |
| `move_backward` | `2` | `1.4%` | **`2`** | **`0.7%`** | `-0.7 pp` |

**Key Behavioral Insight:** As the brain evolved, pure stop-and-spin or reverse escapes (`turn_right` + `move_backward`) declined from `7.9%` to `5.1%`, while smooth continuous arc escapes (`turn_right_arc` + `turn_left_arc`) rose from **`61.9%` to `64.2%`**. The robot learned smoother, momentum-preserving escapes directly from Ridge Regression blending.

---

## 5. Controlled 5-Environment Benchmark: V1 vs. V2

Both brain snapshots were loaded read-only into fresh `QraezevAgent` instances and evaluated across the exact same 5 environments (`150` steps each, `750` total steps per brain):

| Environment | Brain | Distance (m) | Places | Collisions | Thinking Ticks | Brain Steps | Fallback Steps | Failures | Brain Solved | Fallback Solved | Mean Latency (ms) | P95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Corridor Maze** | V1 | `27.00` | `39` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `18.84` | `33.22` |
| **Corridor Maze** | **V2** | `26.50` | `38` | `0` | `3` | `0` | `0` | `0` | `0` | `0` | `19.62` | `36.72` |
| **Pillar Field** | V1 | `32.81` | `41` | `0` | `4` | `2` | `0` | `1` | `1` | `0` | `19.49` | `34.94` |
| **Pillar Field** | **V2** | `31.25` | **`44`** | `0` | `8` | `5` | `0` | `2` | **`2`** | `0` | `22.32` | `34.95` |
| **Demo Arena** | V1 | `32.75` | `45` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `19.99` | `32.68` |
| **Demo Arena** | **V2** | `32.75` | `43` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `21.71` | `35.46` |
| **Maze (7×5, s=101)** | V1 | `10.52` | `28` | `0` | `36` | `28` | `3` | `8` | `6` | `2` | `16.90` | `30.52` |
| **Maze (7×5, s=101)** | **V2** | **`17.77`** | **`34`** | `0` | **`16`** | `13` | `6` | **`4`** | `3` | **`1`** | `17.33` | **`26.83`** |
| **Maze (8×5, s=202)** | V1 | `19.39` | `36` | `0` | `16` | `13` | `2` | `4` | `3` | `1` | `20.93` | `35.86` |
| **Maze (8×5, s=202)** | **V2** | `19.12` | `36` | `0` | `20` | `17` | `2` | `5` | **`4`** | `1` | **`18.75`** | **`27.82`** |
| **5-Map Aggregate** | **V1** | `122.47` | `189` | `0` | `56` | `43` | `5` | `13` | `10` (`76.9%`) | `3` | `19.23` | `33.44` |
| **5-Map Aggregate** | **V2** | **`127.39`** | **`195`** | **`0`** | **`47`** | `35` | `8` | **`11`** | **`9` (`81.8%`)** | **`2`** | `19.95` | **`32.36`** |

![Controlled 5-Environment Benchmark V1 vs V2](assets/evo_fig4_benchmarks.png)  
*Figure 4: Controlled 5-environment comparison between V1 and V2 brains: (left) exploration distance jumped +68.9% on the 7×5 maze; (center) fallback dependency across maps; (right) mean step latency remains ~17–22 ms/step, far below the 66.7 ms interactive 15 FPS ceiling.*

### Aggregate Benchmark Verdict (`750` Steps Total)
- **Distance Explored:** `122.47 m -> 127.39 m` (**+4.0%**, driven by **+68.9%** on the hard `7×5` maze).
- **Places Discovered:** `189 -> 195` (**+3.2%**).
- **Total Genuine Failures:** `13 -> 11` (**-15.4%** overall, **-50.0%** on `7×5` maze).
- **Benchmark ML Brain-Solved Rate:** `76.9% -> 81.8%` (**+4.9 pp**).
- **Total Fallback-Solved Failures:** `3 -> 2` (**-33.3%**).
- **Safety:** **0 collisions** across all `750` steps on both V1 and V2.

---

## 6. Unbounded Growth Analysis & Why Selective Forgetting Is Next

Because selective forgetting is intentionally not yet active, every brain-solved failure forms a pairwise clique across its Top-5 + connected neighbors. At `77.3%` graph density:

| Scale | Nodes ($N$) | Observed / Projected Edges ($E$) | Estimated JSON Size |
| :--- | :---: | :---: | :---: |
| **V1 (Measured)** | `139` | `7,381` | `0.86 MB` |
| **V2 (Measured)** | `274` | `28,920` | `3.15 MB` |
| **Projected (No Forgetting)** | `500` | `~96,000` | `~10.5 MB` |
| **Projected (No Forgetting)** | `1,000` | `~385,000` | `~42.0 MB` |

**Engineering Conclusion:**
At `N = 274`, CPU inference latency is barely affected (`19.23 ms -> 19.95 ms`, only `+0.72 ms/step`), proving the NumPy Ridge Regression core scales cleanly in the hundreds-of-nodes regime. However, JSON persistence I/O grows quadratically with edge count. Implementing **Selective Forgetting** (e.g., capping per-node fan-out to the top-$k$ strongest edges, decaying unused edges over time, and merging near-duplicate failure signatures) will keep the brain compact, sparse, and fast even after thousands of hours of exploration—while preserving the `+5.4 pp` generalization gains demonstrated here.
