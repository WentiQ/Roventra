"""Topological memory graph of encountered places and connections (M3.10-M3.12)."""

from __future__ import annotations

from dataclasses import replace

from roventra.core.memory import PlaceEdge, PlaceNode, validate_confidence
from roventra.core.odometry import OdometryEstimate
from roventra.core.perception import LocalObservation


class TopologicalMemory:
    """Stores encountered places as nodes and observed paths between them as edges."""

    def __init__(self) -> None:
        self._nodes: dict[str, PlaceNode] = {}
        self._edges: dict[tuple[str, str], PlaceEdge] = {}
        self._next_place_index: int = 0

    @property
    def node_count(self) -> int:
        """Return the number of place nodes in topological memory."""
        return len(self._nodes)

    @property
    def edge_count(self) -> int:
        """Return the number of directed place edges in topological memory."""
        return len(self._edges)

    def add_place(
        self,
        observation: LocalObservation,
        estimated_pose: OdometryEstimate,
        timestamp: float,
        confidence: float = 1.0,
    ) -> PlaceNode:
        """Create and store a new PlaceNode for an encountered place."""
        place_id = f"place-{self._next_place_index}"
        self._next_place_index += 1
        node = PlaceNode(
            place_id=place_id,
            representative_observation=observation,
            estimated_pose=estimated_pose,
            created_at=timestamp,
            last_visited_at=timestamp,
            visit_count=1,
            confidence=validate_confidence(confidence),
        )
        self._nodes[place_id] = node
        return node

    def get_place(self, place_id: str) -> PlaceNode | None:
        """Return the PlaceNode with `place_id`, or None if not found."""
        return self._nodes.get(place_id)

    def all_places(self) -> tuple[PlaceNode, ...]:
        """Return all stored PlaceNodes in insertion order."""
        return tuple(self._nodes.values())

    def update_place_visit(
        self,
        place_id: str,
        timestamp: float,
        confidence: float | None = None,
    ) -> PlaceNode:
        """Increment visit count and update last_visited_at for an existing place."""
        node = self._nodes.get(place_id)
        if node is None:
            raise KeyError(f"Unknown place_id: {place_id!r}")

        new_conf = (
            node.confidence if confidence is None else validate_confidence(confidence)
        )
        updated = replace(
            node,
            last_visited_at=max(node.last_visited_at, timestamp),
            visit_count=node.visit_count + 1,
            confidence=new_conf,
        )
        self._nodes[place_id] = updated
        return updated

    def _upsert_directed_edge(
        self,
        source_id: str,
        target_id: str,
        estimated_distance: float,
        timestamp: float,
        confidence: float,
    ) -> PlaceEdge:
        """Insert or update a single directed PlaceEdge."""
        key = (source_id, target_id)
        existing = self._edges.get(key)
        if existing is None:
            edge = PlaceEdge(
                source_id=source_id,
                target_id=target_id,
                estimated_distance=estimated_distance,
                last_traversed_at=timestamp,
                traversal_count=1,
                confidence=confidence,
            )
        else:
            total_count = existing.traversal_count + 1
            blended_distance = (
                existing.estimated_distance * existing.traversal_count
                + estimated_distance
            ) / total_count
            edge = replace(
                existing,
                estimated_distance=blended_distance,
                last_traversed_at=max(existing.last_traversed_at, timestamp),
                traversal_count=total_count,
                confidence=confidence,
            )
        self._edges[key] = edge
        return edge

    def connect_places(
        self,
        source_id: str,
        target_id: str,
        estimated_distance: float,
        timestamp: float,
        confidence: float = 1.0,
        bidirectional: bool = True,
    ) -> tuple[PlaceEdge, ...]:
        """Record an observed connection between two existing places."""
        if source_id not in self._nodes:
            raise KeyError(f"Unknown source_id: {source_id!r}")
        if target_id not in self._nodes:
            raise KeyError(f"Unknown target_id: {target_id!r}")
        if source_id == target_id:
            raise ValueError(f"Cannot connect place {source_id!r} to itself.")

        validated_conf = validate_confidence(confidence)
        created = [
            self._upsert_directed_edge(
                source_id, target_id, estimated_distance, timestamp, validated_conf
            )
        ]
        if bidirectional:
            created.append(
                self._upsert_directed_edge(
                    target_id, source_id, estimated_distance, timestamp, validated_conf
                )
            )
        return tuple(created)

    def get_edge(self, source_id: str, target_id: str) -> PlaceEdge | None:
        """Return the PlaceEdge from source_id to target_id, or None."""
        return self._edges.get((source_id, target_id))

    def get_neighbors(self, place_id: str) -> tuple[str, ...]:
        """Return IDs of places directly reachable from `place_id`."""
        if place_id not in self._nodes:
            raise KeyError(f"Unknown place_id: {place_id!r}")
        return tuple(
            target for (source, target) in self._edges if source == place_id
        )

    def all_edges(self) -> tuple[PlaceEdge, ...]:
        """Return all stored PlaceEdges."""
        return tuple(self._edges.values())

    def clear(self) -> None:
        """Remove all places and edges and reset place ID counter."""
        self._nodes.clear()
        self._edges.clear()
        self._next_place_index = 0