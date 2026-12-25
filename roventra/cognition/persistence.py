"""JSON persistence for Qraezev's 3D DAG Failure-Solution Brain across maps."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time

from roventra.cognition.failure_memory import (
    FailureEdge,
    FailureSignature,
    FailureSolutionNode,
    SolutionParameters,
)
from roventra.cognition.generalization import GeneralizedStats, SituationPattern
from roventra.cognition.qraezev import QraezevBrain


def save_brain_state(brain: QraezevBrain, path: Path) -> Path:
    """Save 3D DAG failure nodes and weighted directed edges atomically to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)

    patterns_payload = [
        {
            "pattern": asdict(pattern),
            "actions": {name: asdict(stats) for name, stats in actions_map.items()},
        }
        for pattern, actions_map in brain.generalizer._knowledge.items()
    ]

    failure_nodes_payload = [
        {
            "node_id": node.node_id,
            "order_index": node.order_index,
            "failure": asdict(node.failure),
            "solution": asdict(node.solution),
            "timestamp": node.timestamp,
            "is_consolidated": node.is_consolidated,
            "merged_count": node.merged_count,
        }
        for node in brain.failure_memory.nodes
    ]

    failure_edges_payload = [
        {
            "source_id": edge.source_id,
            "target_id": edge.target_id,
            "strength": edge.strength,
        }
        for edge in brain.failure_memory.all_edges()
    ]

    payload = {
        "action_preferences": brain.evolution.action_preferences,
        "progress_bias": brain.evolution.progress_bias,
        "clearance_bias": brain.evolution.clearance_bias,
        "generalized_patterns": patterns_payload,
        "failure_nodes": failure_nodes_payload,
        "failure_edges": failure_edges_payload,
    }

    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for attempt in range(3):
        try:
            tmp_path.replace(path)
            return path
        except PermissionError:
            if attempt < 2:
                time.sleep(0.01)
    return path


def load_brain_state(brain: QraezevBrain, path: Path) -> bool:
    """Load saved 3D DAG Failure-Solution Brain from JSON; return True if loaded."""
    if not path.exists():
        return False

    data = json.loads(path.read_text(encoding="utf-8"))
    brain.evolution.action_preferences = {
        str(k): float(v) for k, v in data.get("action_preferences", {}).items()
    }
    brain.evolution.progress_bias = {
        str(k): float(v) for k, v in data.get("progress_bias", {}).items()
    }
    brain.evolution.clearance_bias = {
        str(k): float(v) for k, v in data.get("clearance_bias", {}).items()
    }

    brain.generalizer.clear()
    for entry in data.get("generalized_patterns", []):
        p = entry["pattern"]
        pat = SituationPattern(
            front_state=p["front_state"],
            left_state=p["left_state"],
            right_state=p["right_state"],
            clearance_relation=p["clearance_relation"],
        )
        brain.generalizer._knowledge[pat] = {
            name: GeneralizedStats(
                success_weight=float(st["success_weight"]),
                failure_weight=float(st["failure_weight"]),
                total_progress=float(st["total_progress"]),
                count=int(st["count"]),
            )
            for name, st in entry.get("actions", {}).items()
        }

    brain.failure_memory.clear()
    max_num = 0
    for idx, entry in enumerate(data.get("failure_nodes", []), start=1):
        f = entry["failure"]
        s = entry["solution"]
        nid = str(entry["node_id"])
        order_idx = int(entry.get("order_index", idx))
        if nid.startswith("fail-"):
            try:
                max_num = max(max_num, int(nid.split("-")[1]))
            except ValueError:
                pass
        max_num = max(max_num, order_idx)
        node = FailureSolutionNode(
            node_id=nid,
            order_index=order_idx,
            failure=FailureSignature(
                front_clearance=float(f["front_clearance"]),
                left_clearance=float(f["left_clearance"]),
                right_clearance=float(f["right_clearance"]),
                min_obstacle_distance=float(f["min_obstacle_distance"]),
                failed_action=str(f["failed_action"]),
            ),
            solution=SolutionParameters(
                action_name=str(s["action_name"]),
                linear_speed=float(s["linear_speed"]),
                angular_speed=float(s["angular_speed"]),
                source=str(s["source"]),
                clearance_after=float(s["clearance_after"]),
                progress_score=float(s["progress_score"]),
            ),
            timestamp=float(entry.get("timestamp", 0.0)),
            is_consolidated=bool(entry.get("is_consolidated", False)),
            merged_count=int(entry.get("merged_count", 1)),
        )
        brain.failure_memory.nodes.append(node)
        brain.failure_memory._nodes_by_id[nid] = node

    for e in data.get("failure_edges", []):
        src = str(e["source_id"])
        dst = str(e["target_id"])
        strength = float(e.get("strength", 0.5))
        if src in brain.failure_memory._nodes_by_id and dst in brain.failure_memory._nodes_by_id:
            brain.failure_memory.edges[(src, dst)] = FailureEdge(
                source_id=src, target_id=dst, strength=strength
            )

    brain.failure_memory._next_id = max_num + 1
    return True


def archive_brain_snapshot(brain: QraezevBrain, archive_path: Path) -> Path:
    """Append the full pre-consolidation brain state to a JSONL archive before compressing."""
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "archived_at": time.time(),
        "node_count": len(brain.failure_memory.nodes),
        "edge_count": len(brain.failure_memory.edges),
        "failure_nodes": [
            {
                "node_id": n.node_id,
                "order_index": n.order_index,
                "failure": asdict(n.failure),
                "solution": asdict(n.solution),
                "timestamp": n.timestamp,
                "is_consolidated": n.is_consolidated,
                "merged_count": n.merged_count,
            }
            for n in brain.failure_memory.nodes
        ],
        "failure_edges": [
            {"source_id": e.source_id, "target_id": e.target_id, "strength": e.strength}
            for e in brain.failure_memory.all_edges()
        ],
    }
    with archive_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    return archive_path
