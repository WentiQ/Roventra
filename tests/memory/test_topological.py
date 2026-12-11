"""Unit tests for topological memory graph (M3.10-M3.12)."""

import pytest

from roventra.core.odometry import OdometryEstimate
from roventra.core.perception import LocalObservation
from roventra.memory.topological import TopologicalMemory


def _obs(timestamp: float, clearance: float = 2.0) -> LocalObservation:
    """Create a minimal LocalObservation for topological tests."""
    return LocalObservation(
        timestamp=timestamp,
        resolution_m=0.5,
        grid=((-1, 0, -1), (0, 0, 1), (-1, -1, -1)),
        obstacle_points=((clearance, 0.0),),
        min_obstacle_distance=clearance,
        front_clearance=clearance,
    )


def test_topological_memory_starts_empty() -> None:
    """New TopologicalMemory should have zero nodes and edges."""
    topo = TopologicalMemory()
    assert topo.node_count == 0
    assert topo.edge_count == 0
    assert topo.all_places() == ()
    assert topo.all_edges() == ()


def test_add_place_creates_sequential_nodes() -> None:
    """add_place should assign sequential IDs and store PlaceNodes."""
    topo = TopologicalMemory()
    p0 = topo.add_place(_obs(1.0), OdometryEstimate(x=0.0, y=0.0), timestamp=1.0)
    p1 = topo.add_place(_obs(2.0), OdometryEstimate(x=1.5, y=0.0), timestamp=2.0)

    assert p0.place_id == "place-0"
    assert p1.place_id == "place-1"
    assert topo.node_count == 2
    assert topo.get_place("place-0") == p0
    assert topo.get_place("missing") is None


def test_connect_places_creates_bidirectional_edges_and_neighbors() -> None:
    """connect_places should link two nodes and expose neighbors."""
    topo = TopologicalMemory()
    p0 = topo.add_place(_obs(1.0), OdometryEstimate(0.0, 0.0), timestamp=1.0)
    p1 = topo.add_place(_obs(2.0), OdometryEstimate(2.0, 0.0), timestamp=2.0)

    edges = topo.connect_places(
        p0.place_id, p1.place_id, estimated_distance=2.0, timestamp=2.0
    )

    assert len(edges) == 2
    assert topo.edge_count == 2
    assert topo.get_neighbors("place-0") == ("place-1",)
    assert topo.get_neighbors("place-1") == ("place-0",)
    assert topo.get_edge("place-0", "place-1") is not None


def test_connect_places_updates_existing_edge_traversal_count() -> None:
    """Re-traversing an existing edge should increment traversal_count and blend distance."""
    topo = TopologicalMemory()
    p0 = topo.add_place(_obs(1.0), OdometryEstimate(0.0, 0.0), timestamp=1.0)
    p1 = topo.add_place(_obs(2.0), OdometryEstimate(2.0, 0.0), timestamp=2.0)

    topo.connect_places(p0.place_id, p1.place_id, estimated_distance=2.0, timestamp=2.0)
    topo.connect_places(
        p0.place_id, p1.place_id, estimated_distance=2.4, timestamp=5.0, confidence=0.9
    )

    edge = topo.get_edge("place-0", "place-1")
    assert edge is not None
    assert edge.traversal_count == 2
    assert edge.estimated_distance == pytest.approx(2.2)
    assert edge.last_traversed_at == pytest.approx(5.0)
    assert edge.confidence == pytest.approx(0.9)


def test_connect_places_rejects_unknown_node() -> None:
    """Connecting to a non-existent place should raise KeyError."""
    topo = TopologicalMemory()
    p0 = topo.add_place(_obs(1.0), OdometryEstimate(), timestamp=1.0)
    with pytest.raises(KeyError, match="Unknown"):
        topo.connect_places(p0.place_id, "place-99", estimated_distance=1.0, timestamp=2.0)


def test_connect_places_rejects_self_loop() -> None:
    """Connecting a place to itself should raise ValueError."""
    topo = TopologicalMemory()
    p0 = topo.add_place(_obs(1.0), OdometryEstimate(), timestamp=1.0)
    with pytest.raises(ValueError, match="itself"):
        topo.connect_places(p0.place_id, p0.place_id, estimated_distance=0.0, timestamp=2.0)


def test_update_place_visit_increments_count_and_timestamp() -> None:
    """update_place_visit should increment visit_count and refresh timestamp."""
    topo = TopologicalMemory()
    p0 = topo.add_place(_obs(1.0), OdometryEstimate(), timestamp=1.0)
    updated = topo.update_place_visit(p0.place_id, timestamp=4.0, confidence=0.8)

    assert updated.visit_count == 2
    assert updated.last_visited_at == pytest.approx(4.0)
    assert updated.confidence == pytest.approx(0.8)


def test_topological_memory_clear_resets_graph() -> None:
    """clear() should remove all nodes and edges and reset place IDs."""
    topo = TopologicalMemory()
    p0 = topo.add_place(_obs(1.0), OdometryEstimate(), timestamp=1.0)
    p1 = topo.add_place(_obs(2.0), OdometryEstimate(1.0, 0.0), timestamp=2.0)
    topo.connect_places(p0.place_id, p1.place_id, estimated_distance=1.0, timestamp=2.0)

    topo.clear()
    assert topo.node_count == 0
    assert topo.edge_count == 0
    new_p0 = topo.add_place(_obs(3.0), OdometryEstimate(), timestamp=3.0)
    assert new_p0.place_id == "place-0"