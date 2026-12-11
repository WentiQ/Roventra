"""Interactive 3D neural-style visualizer for Qraezev experiences and relations."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import math
from typing import TYPE_CHECKING

import pygame

from roventra.cognition.generalization import (
    extract_situation_pattern,
    pattern_similarity,
)

if TYPE_CHECKING:
    from roventra.agents.qraezev_agent import QraezevAgent


@dataclass(frozen=True)
class BrainNode3D:
    """A 3D neuron node representing a place, episode, or generalized pattern."""

    node_id: str
    label: str
    kind: str  # "place" | "episode" | "pattern"
    x: float
    y: float
    z: float
    color: tuple[int, int, int]
    radius_scale: float = 1.0
    active: bool = False


@dataclass(frozen=True)
class BrainEdge3D:
    """A 3D synaptic connection between two BrainNode3Ds."""

    source_idx: int
    target_idx: int
    color: tuple[int, int, int]
    weight: float = 1.0


@dataclass
class Camera3D:
    """Orbitable, pannable, zoomable 3D perspective camera."""

    yaw: float = 0.55
    pitch: float = 0.38
    zoom: float = 1.0
    pan_x: float = 0.0
    pan_y: float = 0.0
    camera_distance: float = 3.8

    def rotate(self, d_yaw: float, d_pitch: float) -> None:
        """Orbit camera around the 3D block."""
        self.yaw += d_yaw
        self.pitch = max(-1.45, min(1.45, self.pitch + d_pitch))

    def pan(self, dx: float, dy: float) -> None:
        """Translate the 3D view on screen."""
        self.pan_x += dx
        self.pan_y += dy

    def adjust_zoom(self, factor: float) -> None:
        """Zoom in (>1) or out (<1) within safe bounds."""
        self.zoom = max(0.35, min(4.0, self.zoom * factor))

    def reset(self) -> None:
        """Restore default 3D camera orientation and zoom."""
        self.yaw = 0.55
        self.pitch = 0.38
        self.zoom = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0

    def project(
        self, x: float, y: float, z: float, screen_w: int, screen_h: int
    ) -> tuple[int, int, float]:
        """Project a 3D point in [-1, 1]^3 to (screen_x, screen_y, rotated_z)."""
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)

        # Rotate around Y (yaw)
        x1 = x * cy - z * sy
        z1 = x * sy + z * cy
        y1 = y

        # Rotate around X (pitch)
        y2 = y1 * cp - z1 * sp
        z2 = y1 * sp + z1 * cp
        x2 = x1

        denom = max(0.4, self.camera_distance - z2)
        focal = min(screen_w, screen_h) * 0.58 * self.zoom
        sx = round(screen_w * 0.5 + self.pan_x + (x2 * focal) / denom)
        sy_px = round(screen_h * 0.5 + self.pan_y - (y2 * focal) / denom)
        return (sx, sy_px, z2)


def _param_jitter(seed_str: str, axis: int) -> float:
    """Small deterministic organic offset in [-0.14, +0.14] for natural 3D brain clusters."""
    val = sum((idx + 1) * ord(ch) for idx, ch in enumerate(seed_str)) + axis * 73
    return 0.14 * math.sin(val * 0.67)


def build_brain_graph(
    agent: QraezevAgent, max_episodes: int = 50
) -> tuple[list[BrainNode3D], list[BrainEdge3D]]:
    """Build organic parameter-driven 3D neuron nodes and relational edges."""
    nodes: list[BrainNode3D] = []
    edges: list[BrainEdge3D] = []

    place_index: dict[str, int] = {}
    pattern_index: dict[object, int] = {}

    # 1. Topological Place Neurons positioned by (front_clearance, unknown/obs, confidence)
    places = agent.bridge.memory.topological.all_places()
    active_place = agent.bridge.memory.working.current_place_id
    for place in places:
        obs = place.representative_observation
        x = max(-0.9, min(0.9, (obs.front_clearance - 1.5) / 2.0)) + _param_jitter(place.place_id, 1)
        y = max(-0.9, min(0.9, (place.estimated_pose.position_uncertainty * 2.0) - 0.3)) + _param_jitter(place.place_id, 2)
        z = max(-0.9, min(0.9, (place.confidence - 0.5) * 1.6)) + _param_jitter(place.place_id, 3)
        place_index[place.place_id] = len(nodes)
        nodes.append(
            BrainNode3D(
                node_id=place.place_id,
                label=place.place_id,
                kind="place",
                x=x,
                y=y,
                z=z,
                color=(56, 189, 248),
                radius_scale=1.0 + min(0.8, place.visit_count * 0.1),
                active=(place.place_id == active_place),
            )
        )

    # Topological Place <-> Place edges
    seen_place_pairs: set[tuple[str, str]] = set()
    for edge in agent.bridge.memory.topological.all_edges():
        pair = tuple(sorted((edge.source_id, edge.target_id)))
        if pair in seen_place_pairs:
            continue
        seen_place_pairs.add(pair)  # type: ignore[arg-type]
        if edge.source_id in place_index and edge.target_id in place_index:
            edges.append(
                BrainEdge3D(
                    source_idx=place_index[edge.source_id],
                    target_idx=place_index[edge.target_id],
                    color=(56, 189, 248),
                    weight=1.3,
                )
            )

    # 2. Generalized Situation Neurons positioned by (front_state, side_relation, net_score)
    patterns = list(agent.brain.generalizer._knowledge.keys())
    current_obs = agent.bridge.memory.working.current_observation
    active_pattern = (
        extract_situation_pattern(current_obs) if current_obs is not None else None
    )
    front_map = {"blocked": -0.7, "narrow": 0.0, "open": 0.7}
    rel_map = {"left_clearer": 0.65, "balanced": 0.0, "right_clearer": -0.65}

    for i, pat in enumerate(patterns):
        stats_list = list(agent.brain.generalizer._knowledge[pat].values())
        total_count = sum(st.count for st in stats_list)
        avg_score = sum(st.score for st in stats_list) / max(1, len(stats_list))
        key = f"{pat.front_state}_{pat.left_state}_{pat.right_state}_{pat.clearance_relation}"
        px = front_map.get(pat.front_state, 0.0) + _param_jitter(key, 1)
        py = rel_map.get(pat.clearance_relation, 0.0) + _param_jitter(key, 2)
        pz = max(-0.85, min(0.85, avg_score)) + _param_jitter(key, 3)
        pattern_index[pat] = len(nodes)
        nodes.append(
            BrainNode3D(
                node_id=f"pat-{i}",
                label=f"{pat.front_state}/{pat.clearance_relation}",
                kind="pattern",
                x=px,
                y=py,
                z=pz,
                color=(251, 191, 36),
                radius_scale=1.1 + min(1.0, total_count * 0.12),
                active=(pat == active_pattern),
            )
        )

    # Relational similarity edges between SituationPatterns
    for i in range(len(patterns)):
        for j in range(i + 1, len(patterns)):
            sim = pattern_similarity(patterns[i], patterns[j])
            if sim >= 0.60:
                edges.append(
                    BrainEdge3D(
                        source_idx=pattern_index[patterns[i]],
                        target_idx=pattern_index[patterns[j]],
                        color=(250, 204, 21),
                        weight=sim,
                    )
                )

    # 3. Episodic Experience Neurons positioned by (clearance_after, confidence, progress_score)
    episodes = agent.bridge.memory.episodic.get_recent(limit=max_episodes)
    prev_ep_idx: int | None = None
    for i, ep in enumerate(episodes):
        px = max(-0.9, min(0.9, (ep.outcome.front_clearance_after - 1.5) / 2.0)) + _param_jitter(ep.episode_id, 1)
        py = max(-0.9, min(0.9, (ep.confidence - 0.5) * 1.6)) + _param_jitter(ep.episode_id, 2)
        pz = max(-0.9, min(0.9, ep.outcome.progress_score)) + _param_jitter(ep.episode_id, 3)
        ep_idx = len(nodes)
        succeeded = (not ep.outcome.collided) and (ep.outcome.progress_score > 0.0)
        nodes.append(
            BrainNode3D(
                node_id=ep.episode_id,
                label=ep.action.action_name,
                kind="episode",
                x=px,
                y=py,
                z=pz,
                color=(52, 211, 153) if succeeded else (248, 113, 113),
                radius_scale=0.85,
                active=(i == 0),
            )
        )
        if prev_ep_idx is not None:
            edges.append(
                BrainEdge3D(
                    source_idx=prev_ep_idx,
                    target_idx=ep_idx,
                    color=(99, 102, 241),
                    weight=0.7,
                )
            )
        prev_ep_idx = ep_idx
        if ep.place_id is not None and ep.place_id in place_index:
            edges.append(
                BrainEdge3D(
                    source_idx=ep_idx,
                    target_idx=place_index[ep.place_id],
                    color=(99, 102, 241),
                    weight=0.8,
                )
            )
        ep_pat = extract_situation_pattern(ep.observation)
        if ep_pat in pattern_index:
            edges.append(
                BrainEdge3D(
                    source_idx=ep_idx,
                    target_idx=pattern_index[ep_pat],
                    color=(192, 132, 252),
                    weight=1.0,
                )
            )

    return nodes, edges


def draw_brain_3d(
    surface: pygame.Surface,
    camera: Camera3D,
    nodes: list[BrainNode3D],
    edges: list[BrainEdge3D],
    title: str = "ROVENTRA 3D Experience Brain (Drag=Orbit, RightDrag=Move, Wheel=Zoom, B=Back)",
) -> None:
    """Render the 3D bounding block, synaptic connections, and glowing neuron nodes."""
    w, h = surface.get_size()
    surface.fill((12, 16, 24))

    # Draw 3D wireframe bounding cube [-1, 1]^3
    corners = [
        (x, y, z)
        for x in (-1.0, 1.0)
        for y in (-1.0, 1.0)
        for z in (-1.0, 1.0)
    ]
    projected_corners = [camera.project(x, y, z, w, h) for x, y, z in corners]
    cube_edges = [
        (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
        (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7),
    ]
    for a, b in cube_edges:
        pygame.draw.line(
            surface,
            (51, 65, 85),
            projected_corners[a][:2],
            projected_corners[b][:2],
            width=1,
        )

    # Project all neuron nodes
    projected_nodes = [camera.project(n.x, n.y, n.z, w, h) for n in nodes]

    # Draw synaptic connection lines
    for edge in edges:
        p1 = projected_nodes[edge.source_idx]
        p2 = projected_nodes[edge.target_idx]
        avg_depth = 0.5 * (p1[2] + p2[2])
        depth_factor = max(0.35, min(1.0, (avg_depth + 1.5) / 3.0))
        color = tuple(int(c * depth_factor) for c in edge.color)
        pygame.draw.line(surface, color, p1[:2], p2[:2], width=1)

    # Depth-sort nodes back-to-front (smaller z2 first)
    order = sorted(range(len(nodes)), key=lambda i: projected_nodes[i][2])
    font = pygame.font.Font(None, 18) if pygame.font.get_init() else None

    for idx in order:
        node = nodes[idx]
        sx, sy_px, z_depth = projected_nodes[idx]
        depth_scale = max(0.5, min(1.6, (z_depth + 2.2) / 2.2))
        radius_px = max(3, round(5.5 * node.radius_scale * depth_scale * math.sqrt(camera.zoom)))
        glow_factor = max(0.45, min(1.0, (z_depth + 1.8) / 3.0))
        fill = tuple(min(255, int(c * glow_factor)) for c in node.color)

        if node.active:
            pygame.draw.circle(surface, (255, 255, 255), (sx, sy_px), radius_px + 3, width=2)
        pygame.draw.circle(surface, fill, (sx, sy_px), radius_px)

        if font is not None and (node.kind == "pattern" or node.active):
            lbl = font.render(node.label, True, (226, 232, 240))
            surface.blit(lbl, (sx + radius_px + 4, sy_px - 6))

    if pygame.font.get_init():
        hud_font = pygame.font.Font(None, 22)
        surface.blit(hud_font.render(title, True, (226, 232, 240)), (12, 12))
        stats = (
            f"Neurons: {len(nodes)} | Connections: {len(edges)} | "
            f"Zoom: {camera.zoom:.2f}x | Cyan=Place, Green/Red=Episode, Gold=Pattern"
        )
        surface.blit(hud_font.render(stats, True, (148, 163, 184)), (12, 34))
