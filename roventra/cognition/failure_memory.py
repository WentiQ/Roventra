"""Failure-to-Solution 3D DAG associative memory with NumPy ML generalization."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from roventra.cognition.generalization import _sector_min
from roventra.core.memory import ActionRecord, OutcomeRecord
from roventra.core.perception import LocalObservation


@dataclass(frozen=True)
class FailureSignature:
    """Egocentric parameters captured when a genuine stuck failure occurs."""

    front_clearance: float
    left_clearance: float
    right_clearance: float
    min_obstacle_distance: float
    failed_action: str

    def to_vector(self) -> np.ndarray:
        """Return numeric 4D feature vector for ML modeling."""
        return np.array(
            [
                self.front_clearance,
                self.left_clearance,
                self.right_clearance,
                self.min_obstacle_distance,
            ],
            dtype=np.float64,
        )


@dataclass(frozen=True)
class SolutionParameters:
    """Parameters of the action that resolved a genuine failure."""

    action_name: str
    linear_speed: float
    angular_speed: float
    source: str  # "human" | "brain" | "preprogrammed"
    clearance_after: float
    progress_score: float


@dataclass(frozen=True)
class FailureEdge:
    """Directed DAG edge from an earlier failure node to a later node with strength."""

    source_id: str
    target_id: str
    strength: float  # in (0.0, 1.0]


@dataclass(frozen=True)
class FailureSolutionNode:
    """One unified brain node storing a genuine failure and its working solution."""

    node_id: str
    order_index: int
    failure: FailureSignature
    solution: SolutionParameters
    timestamp: float
    is_consolidated: bool = False
    merged_count: int = 1


@dataclass(frozen=True)
class ConsolidationEvent:
    """Summary of one brain consolidation pass (merging clusters & rewiring DAG edges)."""

    vanished_node_ids: tuple[str, ...]
    new_meta_node_ids: tuple[str, ...]
    rewired_edges: tuple[tuple[str, str], ...]
    nodes_before: int
    nodes_after: int
    edges_before: int
    edges_after: int


def extract_failure_signature(
    observation: LocalObservation,
    failed_action: str,
) -> FailureSignature:
    """Extract numeric failure parameters from an egocentric LocalObservation."""
    ahead = _sector_min(observation, 0.0, half_width_rad=math.pi / 12.0)
    left = _sector_min(observation, math.pi / 2.0)
    right = _sector_min(observation, -math.pi / 2.0)
    min_dist = (
        observation.min_obstacle_distance
        if observation.min_obstacle_distance is not None
        else ahead
    )
    return FailureSignature(
        front_clearance=ahead,
        left_clearance=left,
        right_clearance=right,
        min_obstacle_distance=min_dist,
        failed_action=failed_action,
    )


def failure_distance(a: FailureSignature, b: FailureSignature) -> float:
    """Euclidean distance between two failure parameter vectors."""
    return float(np.linalg.norm(a.to_vector() - b.to_vector()))


def failure_similarity(a: FailureSignature, b: FailureSignature) -> float:
    """Similarity in (0.0, 1.0] between two FailureSignatures."""
    return 1.0 / (1.0 + failure_distance(a, b))


def solution_similarity(a: SolutionParameters, b: SolutionParameters) -> float:
    """Similarity in (0.0, 1.0] between two SolutionParameters."""
    dist = math.hypot(
        a.linear_speed - b.linear_speed,
        (a.angular_speed - b.angular_speed) * 0.5,
    )
    return 1.0 / (1.0 + dist)


def connection_strength(a: FailureSolutionNode, b: FailureSolutionNode) -> float:
    """Compute similarity-based DAG connection strength in (0.0, 1.0]."""
    f_sim = failure_similarity(a.failure, b.failure)
    s_sim = solution_similarity(a.solution, b.solution)
    return max(0.05, min(1.0, 0.65 * f_sim + 0.35 * s_sim))


def classify_action_name(linear_speed: float, angular_speed: float) -> str:
    """Map continuous (linear_speed, angular_speed) to a semantic action name."""
    if linear_speed > 0.2 and abs(angular_speed) < 0.25:
        return "move_forward"
    if linear_speed > 0.2 and angular_speed >= 0.25:
        return "turn_left_arc"
    if linear_speed > 0.2 and angular_speed <= -0.25:
        return "turn_right_arc"
    if linear_speed < -0.15:
        return "move_backward"
    if angular_speed >= 0.0:
        return "turn_left"
    return "turn_right"


class FailureBrainMemory:
    """3D DAG of solved failure nodes with Top-5 + neighbor expansion + NumPy ML generalizer."""

    def __init__(self) -> None:
        self.nodes: list[FailureSolutionNode] = []
        self.edges: dict[tuple[str, str], FailureEdge] = {}
        self._nodes_by_id: dict[str, FailureSolutionNode] = {}
        self._next_id: int = 1

    def get_node(self, node_id: str) -> FailureSolutionNode | None:
        """Return a FailureSolutionNode by ID."""
        return self._nodes_by_id.get(node_id)

    def all_edges(self) -> tuple[FailureEdge, ...]:
        """Return all directed DAG edges."""
        return tuple(self.edges.values())

    def get_connected_node_ids(self, node_id: str) -> set[str]:
        """Return all node IDs connected (incoming or outgoing) to `node_id` in the DAG."""
        connected: set[str] = set()
        for src, dst in self.edges:
            if src == node_id:
                connected.add(dst)
            elif dst == node_id:
                connected.add(src)
        return connected

    def find_top_k_and_connected(
        self,
        failure: FailureSignature,
        top_k: int = 5,
    ) -> list[FailureSolutionNode]:
        """Find top-k closest failure nodes AND all nodes connected to them in the DAG."""
        if not self.nodes:
            return []

        scored = sorted(
            self.nodes,
            key=lambda n: failure_similarity(failure, n.failure),
            reverse=True,
        )
        top_nodes = scored[:top_k]

        pool_ids: dict[str, FailureSolutionNode] = {n.node_id: n for n in top_nodes}
        for node in top_nodes:
            for neighbor_id in self.get_connected_node_ids(node.node_id):
                neighbor = self._nodes_by_id.get(neighbor_id)
                if neighbor is not None:
                    pool_ids[neighbor_id] = neighbor

        return list(pool_ids.values())

    def generalize_solution_ml(
        self,
        failure: FailureSignature,
        top_k: int = 5,
        step_duration: float = 0.4,
        ridge_alpha: float = 0.25,
    ) -> tuple[ActionRecord, tuple[str, ...]] | None:
        """Fit a similarity-weighted Ridge regression ML model on top-k + connected nodes.

        Uses the failure feature vector as target input to predict generalized (v, w).
        """
        pool = self.find_top_k_and_connected(failure, top_k=top_k)
        if not pool:
            return None

        target_x = failure.to_vector()
        helper_ids = tuple(n.node_id for n in pool)

        if len(pool) == 1:
            sol = pool[0].solution
            action = ActionRecord(
                action_name=sol.action_name,
                linear_speed=sol.linear_speed,
                angular_speed=sol.angular_speed,
                duration=step_duration,
            )
            return action, helper_ids

        # Build feature matrix X (with bias term) and target matrix Y = [linear, angular].
        X_raw = np.vstack([n.failure.to_vector() for n in pool])
        X_aug = np.hstack([X_raw, np.ones((len(pool), 1), dtype=np.float64)])
        Y = np.array(
            [[n.solution.linear_speed, n.solution.angular_speed] for n in pool],
            dtype=np.float64,
        )

        # Kernel weights emphasize closer failures and human-taught solutions.
        weights = np.array(
            [
                failure_similarity(failure, n.failure)
                * (1.5 if n.solution.source == "human" else 1.0)
                for n in pool
            ],
            dtype=np.float64,
        )
        W_diag = np.diag(weights)

        # Weighted Ridge Regression: (X^T W X + alpha * I) beta = X^T W Y
        reg = np.eye(X_aug.shape[1], dtype=np.float64) * ridge_alpha
        reg[-1, -1] = 1e-6  # Do not shrink bias term heavily
        lhs = X_aug.T @ W_diag @ X_aug + reg
        rhs = X_aug.T @ W_diag @ Y
        beta = np.linalg.solve(lhs, rhs)

        target_aug = np.append(target_x, 1.0)
        pred = target_aug @ beta

        pred_linear = float(np.clip(pred[0], -1.0, 1.5))
        pred_angular = float(np.clip(pred[1], -2.5, 2.5))
        if abs(pred_linear) < 0.08 and abs(pred_angular) < 0.15:
            # Ensure non-zero escape motion by nudging toward highest-weight node.
            best = pool[int(np.argmax(weights))]
            pred_linear = best.solution.linear_speed
            pred_angular = best.solution.angular_speed

        action_name = classify_action_name(pred_linear, pred_angular)
        return (
            ActionRecord(
                action_name=action_name,
                linear_speed=pred_linear,
                angular_speed=pred_angular,
                duration=step_duration,
            ),
            helper_ids,
        )

    def _upsert_dag_edge(
        self, node_a: FailureSolutionNode, node_b: FailureSolutionNode
    ) -> FailureEdge | None:
        """Create/strengthen a strictly directed DAG edge (older -> newer) with zero cycles."""
        if node_a.node_id == node_b.node_id:
            return None
        if node_a.order_index < node_b.order_index:
            src, dst = node_a, node_b
        else:
            src, dst = node_b, node_a

        strength = connection_strength(src, dst)
        key = (src.node_id, dst.node_id)
        existing = self.edges.get(key)
        if existing is not None:
            # Reinforce existing connection smoothly up toward 1.0
            strength = min(1.0, max(existing.strength, strength) + 0.05)

        edge = FailureEdge(source_id=src.node_id, target_id=dst.node_id, strength=strength)
        self.edges[key] = edge
        return edge

    def record_solved_failure(
        self,
        failure: FailureSignature,
        solution_action: ActionRecord,
        outcome: OutcomeRecord,
        source: str,
        helper_node_ids: tuple[str, ...] = (),
        timestamp: float = 0.0,
    ) -> FailureSolutionNode:
        """Save a solved failure node; if solved by brain, form all pairwise DAG edges."""
        node = FailureSolutionNode(
            node_id=f"fail-{self._next_id:04d}",
            order_index=self._next_id,
            failure=failure,
            solution=SolutionParameters(
                action_name=solution_action.action_name,
                linear_speed=solution_action.linear_speed,
                angular_speed=solution_action.angular_speed,
                source=source,
                clearance_after=outcome.front_clearance_after,
                progress_score=outcome.progress_score,
            ),
            timestamp=timestamp,
        )
        self._next_id += 1
        self.nodes.append(node)
        self._nodes_by_id[node.node_id] = node

        # Only form pairwise DAG connections when the brain's generalized solution solved it.
        if source == "brain" and helper_node_ids:
            involved: list[FailureSolutionNode] = [node]
            for hid in helper_node_ids:
                helper = self._nodes_by_id.get(hid)
                if helper is not None and helper.node_id != node.node_id:
                    involved.append(helper)

            # Form directed DAG edges (older -> newer) across all possible node pairs.
            for i in range(len(involved)):
                for j in range(i + 1, len(involved)):
                    self._upsert_dag_edge(involved[i], involved[j])

        return node

    def consolidate(
        self,
        edge_limit: int = 10_000,
        max_cluster_size: int = 5,
    ) -> ConsolidationEvent | None:
        """Compress strongly connected neuron clusters into generalized meta-neurons and rewire DAG edges."""
        if len(self.nodes) < 4:
            return None

        nodes_before = len(self.nodes)
        edges_before = len(self.edges)

        # Build undirected weighted adjacency list
        adj: dict[str, list[tuple[str, float]]] = {n.node_id: [] for n in self.nodes}
        for e in self.edges.values():
            if e.source_id in adj and e.target_id in adj:
                adj[e.source_id].append((e.target_id, e.strength))
                adj[e.target_id].append((e.source_id, e.strength))

        # Rank nodes by connectivity degree (highest redundancy first)
        ranked = sorted(self.nodes, key=lambda n: (-len(adj[n.node_id]), n.order_index))
        assigned: set[str] = set()
        clusters: list[list[FailureSolutionNode]] = []
        keep_unmerged: list[FailureSolutionNode] = []

        for seed in ranked:
            if seed.node_id in assigned:
                continue
            # Pick strongest connected neighbors that share high failure+solution similarity
            nbr_candidates = []
            for nb_id, edge_w in adj[seed.node_id]:
                if nb_id in assigned:
                    continue
                nb = self._nodes_by_id.get(nb_id)
                if nb is not None:
                    score = 0.55 * edge_w + 0.45 * connection_strength(seed, nb)
                    nbr_candidates.append((score, nb))
            nbr_candidates.sort(key=lambda item: -item[0])

            if nbr_candidates:
                group = [seed]
                assigned.add(seed.node_id)
                for _, nb in nbr_candidates[: max(1, max_cluster_size - 1)]:
                    group.append(nb)
                    assigned.add(nb.node_id)
                clusters.append(group)
            else:
                assigned.add(seed.node_id)
                keep_unmerged.append(seed)

        if not clusters:
            return None

        old_to_new: dict[str, str] = {}
        vanished_ids: list[str] = []
        new_meta_ids: list[str] = []
        next_nodes: list[FailureSolutionNode] = list(keep_unmerged)
        for u in keep_unmerged:
            old_to_new[u.node_id] = u.node_id

        # Synthesize one generalized Meta-Neuron per cluster
        for group in clusters:
            total_w = sum(max(1, n.merged_count) for n in group)
            avg_front = sum(n.failure.front_clearance * n.merged_count for n in group) / total_w
            avg_left = sum(n.failure.left_clearance * n.merged_count for n in group) / total_w
            avg_right = sum(n.failure.right_clearance * n.merged_count for n in group) / total_w
            avg_min = sum(n.failure.min_obstacle_distance * n.merged_count for n in group) / total_w

            avg_lin = sum(n.solution.linear_speed * n.merged_count for n in group) / total_w
            avg_ang = sum(n.solution.angular_speed * n.merged_count for n in group) / total_w
            avg_clr_after = sum(n.solution.clearance_after * n.merged_count for n in group) / total_w
            avg_prog = sum(n.solution.progress_score * n.merged_count for n in group) / total_w

            # Representative failed_action (most frequent in cluster)
            act_counts: dict[str, int] = {}
            for n in group:
                act_counts[n.failure.failed_action] = act_counts.get(n.failure.failed_action, 0) + n.merged_count
            rep_failed = max(act_counts.items(), key=lambda kv: kv[1])[0]

            meta_id = f"meta-{self._next_id:04d}"
            meta_order = min(n.order_index for n in group)
            self._next_id += 1

            meta_node = FailureSolutionNode(
                node_id=meta_id,
                order_index=meta_order,
                failure=FailureSignature(
                    front_clearance=avg_front,
                    left_clearance=avg_left,
                    right_clearance=avg_right,
                    min_obstacle_distance=avg_min,
                    failed_action=rep_failed,
                ),
                solution=SolutionParameters(
                    action_name=classify_action_name(avg_lin, avg_ang),
                    linear_speed=avg_lin,
                    angular_speed=avg_ang,
                    source="brain",
                    clearance_after=avg_clr_after,
                    progress_score=avg_prog,
                ),
                timestamp=max(n.timestamp for n in group),
                is_consolidated=True,
                merged_count=total_w,
            )
            next_nodes.append(meta_node)
            new_meta_ids.append(meta_id)
            for n in group:
                old_to_new[n.node_id] = meta_id
                vanished_ids.append(n.node_id)

        # Ensure unique strictly increasing order_index values for DAG acyclicity
        next_nodes.sort(key=lambda n: (n.order_index, n.node_id))
        reindexed_nodes: list[FailureSolutionNode] = []
        new_by_id: dict[str, FailureSolutionNode] = {}
        for idx, n in enumerate(next_nodes, start=1):
            fixed = FailureSolutionNode(
                node_id=n.node_id,
                order_index=idx,
                failure=n.failure,
                solution=n.solution,
                timestamp=n.timestamp,
                is_consolidated=n.is_consolidated,
                merged_count=n.merged_count,
            )
            reindexed_nodes.append(fixed)
            new_by_id[fixed.node_id] = fixed

        # Rewire all external edges across newly generalized meta-neurons (strictly acyclic)
        rewired_buckets: dict[tuple[str, str], list[float]] = {}
        for e in self.edges.values():
            mu = old_to_new.get(e.source_id)
            mv = old_to_new.get(e.target_id)
            if not mu or not mv or mu == mv:
                continue
            na, nb = new_by_id[mu], new_by_id[mv]
            src, dst = (na, nb) if na.order_index < nb.order_index else (nb, na)
            rewired_buckets.setdefault((src.node_id, dst.node_id), []).append(e.strength)

        new_edges: dict[tuple[str, str], FailureEdge] = {}
        for (src_id, dst_id), strengths in rewired_buckets.items():
            # Blend historical strength with fresh meta-neuron similarity
            hist_w = float(np.mean(strengths))
            sim_w = connection_strength(new_by_id[src_id], new_by_id[dst_id])
            w = max(0.05, min(1.0, 0.55 * hist_w + 0.45 * sim_w))
            new_edges[(src_id, dst_id)] = FailureEdge(source_id=src_id, target_id=dst_id, strength=w)

        # If edge count still exceeds user-configured edge_limit, keep strongest edges up to edge_limit
        if edge_limit > 0 and len(new_edges) > edge_limit:
            top_edges = sorted(new_edges.values(), key=lambda e: -e.strength)[:edge_limit]
            new_edges = {(e.source_id, e.target_id): e for e in top_edges}

        self.nodes = reindexed_nodes
        self._nodes_by_id = new_by_id
        self.edges = new_edges
        self._next_id = max(self._next_id, len(reindexed_nodes) + 1)

        return ConsolidationEvent(
            vanished_node_ids=tuple(vanished_ids),
            new_meta_node_ids=tuple(new_meta_ids),
            rewired_edges=tuple(new_edges.keys()),
            nodes_before=nodes_before,
            nodes_after=len(self.nodes),
            edges_before=edges_before,
            edges_after=len(self.edges),
        )

    def clear(self) -> None:
        """Clear all stored failure nodes and DAG edges."""
        self.nodes.clear()
        self.edges.clear()
        self._nodes_by_id.clear()
        self._next_id = 1
