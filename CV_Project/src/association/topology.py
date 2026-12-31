"""Camera topology graph, spatio-temporal feasibility rules, and soft temporal priors."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.data_manager.schemas import Tracklet


@dataclass
class TopologyEdge:
    src_cam: str
    dst_cam: str
    overlap: bool = False
    t_min_sec: float = 0.0
    t_max_sec: float = 60.0
    bidirectional: bool = True
    min_overlap_sec: float | None = None
    sync_tolerance_sec: float | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "from": self.src_cam,
            "to": self.dst_cam,
            "overlap": self.overlap,
            "t_min_sec": self.t_min_sec,
            "t_max_sec": self.t_max_sec,
            "bidirectional": self.bidirectional,
        }
        if self.min_overlap_sec is not None:
            payload["min_overlap_sec"] = self.min_overlap_sec
        if self.sync_tolerance_sec is not None:
            payload["sync_tolerance_sec"] = self.sync_tolerance_sec
        return payload


class CameraTopology:
    """Evaluates whether two cross-camera tracklets satisfy topology & time-window rules."""

    def __init__(
        self,
        edges: list[TopologyEdge] | None = None,
        default_time_window_sec: tuple[float, float] = (0.0, 60.0),
        use_topology: bool = True,
        min_overlap_sec: float = 0.0,
        sync_tolerance_sec: float = 0.5,
        temporal_priors: dict[Any, dict[str, Any]] | None = None,
    ) -> None:
        self.edges = list(edges or [])
        self.default_time_window_sec = (
            float(default_time_window_sec[0]),
            float(default_time_window_sec[1]),
        )
        self.use_topology = bool(use_topology)
        self.min_overlap_sec = float(min_overlap_sec)
        self.sync_tolerance_sec = max(0.0, float(sync_tolerance_sec))
        self.temporal_priors: dict[tuple[str, str], dict[str, Any]] = self._normalize_temporal_priors(temporal_priors)

        self._directed_map: dict[tuple[str, str], TopologyEdge] = {}
        for edge in self.edges:
            self._directed_map[(edge.src_cam, edge.dst_cam)] = edge
            if edge.bidirectional and (edge.dst_cam, edge.src_cam) not in self._directed_map:
                self._directed_map[(edge.dst_cam, edge.src_cam)] = TopologyEdge(
                    src_cam=edge.dst_cam,
                    dst_cam=edge.src_cam,
                    overlap=edge.overlap,
                    t_min_sec=edge.t_min_sec,
                    t_max_sec=edge.t_max_sec,
                    bidirectional=True,
                    min_overlap_sec=edge.min_overlap_sec,
                    sync_tolerance_sec=edge.sync_tolerance_sec,
                )

    @staticmethod
    def _normalize_temporal_priors(
        raw_priors: dict[Any, dict[str, Any]] | None,
    ) -> dict[tuple[str, str], dict[str, Any]]:
        if not raw_priors:
            return {}
        normalized: dict[tuple[str, str], dict[str, Any]] = {}
        for k, val in raw_priors.items():
            if not isinstance(val, dict):
                continue
            if isinstance(k, (tuple, list)) and len(k) == 2:
                edge_key = (str(k[0]), str(k[1]))
            elif isinstance(k, str):
                if "->" in k:
                    src, dst = k.split("->", 1)
                    edge_key = (src.strip(), dst.strip())
                elif "|" in k:
                    src, dst = k.split("|", 1)
                    edge_key = (src.strip(), dst.strip())
                elif "," in k:
                    src, dst = k.split(",", 1)
                    edge_key = (src.strip(), dst.strip())
                else:
                    continue
            else:
                continue
            normalized[edge_key] = {
                "mu": float(val.get("mu", 0.0)),
                "sigma": max(1e-6, float(val.get("sigma", 2.0))),
                "n": int(val.get("n", 0)),
                "prior_fallback": bool(val.get("prior_fallback", False)),
            }
        return normalized

    def has_direct_edge(self, cam_a: str, cam_b: str) -> bool:
        """Return True if a direct topology edge exists between ``cam_a`` and ``cam_b``."""
        return (cam_a, cam_b) in self._directed_map or (cam_b, cam_a) in self._directed_map

    def camera_pairs(self, available_cameras: list[str] | None = None) -> list[tuple[str, str]]:
        """Return unique unordered camera pairs eligible for association."""
        if not self.use_topology:
            cams = sorted(set(available_cameras or []))
            return [(cams[i], cams[j]) for i in range(len(cams)) for j in range(i + 1, len(cams))]

        seen: set[tuple[str, str]] = set()
        pairs: list[tuple[str, str]] = []
        avail = set(available_cameras) if available_cameras is not None else None
        for edge in self.edges:
            if avail is not None and (edge.src_cam not in avail or edge.dst_cam not in avail):
                continue
            key = (min(edge.src_cam, edge.dst_cam), max(edge.src_cam, edge.dst_cam))
            if key not in seen:
                seen.add(key)
                pairs.append(key)
        return pairs

    @staticmethod
    def _interval_overlap_and_gap(t1: Tracklet, t2: Tracklet) -> tuple[float, float]:
        """Return ``(overlap_sec, gap_sec)``.

        ``overlap_sec >= 0`` indicates overlapping intervals; ``overlap_sec < 0``
        indicates disjoint intervals separated by ``gap_sec = -overlap_sec``.
        """
        overlap_sec = float(min(t1.end_time_sec, t2.end_time_sec) - max(t1.start_time_sec, t2.start_time_sec))
        gap_sec = max(0.0, -overlap_sec)
        return overlap_sec, gap_sec

    def _edge_bounds(self, edge: TopologyEdge) -> tuple[float, float]:
        if not edge.overlap:
            return float(edge.t_min_sec), float(edge.t_max_sec)
        edge_sync_tol = self.sync_tolerance_sec if edge.sync_tolerance_sec is None else max(0.0, float(edge.sync_tolerance_sec))
        max_gap = min(edge_sync_tol, float(edge.t_max_sec)) if edge.t_max_sec >= 0.0 else edge_sync_tol
        lo = float(edge.t_min_sec) if edge.t_min_sec > 0.0 else -max_gap
        hi = float(edge.t_max_sec) if edge.t_max_sec >= 0.0 else max_gap
        return lo, hi

    def _check_overlapping(self, src: Tracklet, dst: Tracklet, edge: TopologyEdge) -> tuple[bool, float, bool, str]:
        overlap_sec, gap_sec = self._interval_overlap_and_gap(src, dst)
        edge_min_ov = self.min_overlap_sec if edge.min_overlap_sec is None else float(edge.min_overlap_sec)
        edge_sync_tol = self.sync_tolerance_sec if edge.sync_tolerance_sec is None else max(0.0, float(edge.sync_tolerance_sec))

        req_overlap = max(edge_min_ov, float(edge.t_min_sec)) if edge.t_min_sec > 0.0 else edge_min_ov
        max_gap = min(edge_sync_tol, float(edge.t_max_sec)) if edge.t_max_sec >= 0.0 else edge_sync_tol

        if req_overlap > 0.0:
            feasible = overlap_sec >= req_overlap
        else:
            feasible = overlap_sec >= -max_gap

        return feasible, float(gap_sec), True, f"{src.camera_id}<->{dst.camera_id}"

    @staticmethod
    def _check_non_overlapping(src: Tracklet, dst: Tracklet, edge: TopologyEdge) -> tuple[bool, float, bool, str]:
        dt = float(dst.start_time_sec - src.end_time_sec)
        feasible = bool(edge.t_min_sec <= dt <= edge.t_max_sec)
        return feasible, dt, False, f"{src.camera_id}->{dst.camera_id}"

    def _check_directed(self, src: Tracklet, dst: Tracklet, edge: TopologyEdge) -> tuple[bool, float, bool, str]:
        if edge.overlap:
            return self._check_overlapping(src, dst, edge)
        return self._check_non_overlapping(src, dst, edge)

    def evaluate_pair(self, t_a: Tracklet, t_b: Tracklet) -> tuple[bool, float, bool, str]:
        """Evaluate ``(t_a, t_b)`` -> ``(feasible, dt_sec, overlap, direction_str)``.

        When feasible in the reverse direction (``t_b -> t_a``), ``direction_str`` indicates
        the chronological direction ``t_b.camera_id->t_a.camera_id`` and ``dt_sec >= 0``.
        """
        if t_a.camera_id == t_b.camera_id:
            return False, 0.0, False, "same_camera"

        if not self.use_topology:
            overlap_sec, gap_sec = self._interval_overlap_and_gap(t_a, t_b)
            t_min, t_max = self.default_time_window_sec
            if overlap_sec >= 0.0:
                return True, 0.0, True, f"{t_a.camera_id}<->{t_b.camera_id}"
            if t_a.end_time_sec <= t_b.start_time_sec:
                dt = float(t_b.start_time_sec - t_a.end_time_sec)
                return (t_min <= dt <= t_max), dt, False, f"{t_a.camera_id}->{t_b.camera_id}"
            dt = float(t_a.start_time_sec - t_b.end_time_sec)
            return (t_min <= dt <= t_max), dt, False, f"{t_b.camera_id}->{t_a.camera_id}"

        fwd = self._directed_map.get((t_a.camera_id, t_b.camera_id))
        rev = self._directed_map.get((t_b.camera_id, t_a.camera_id))
        if fwd is None and rev is None:
            return False, 0.0, False, "no_edge"

        candidates: list[tuple[bool, float, bool, str]] = []
        rejected: list[tuple[bool, float, bool, str]] = []
        if fwd is not None:
            res = self._check_directed(t_a, t_b, fwd)
            (candidates if res[0] else rejected).append(res)
        if rev is not None and not (fwd is not None and fwd.overlap and rev.overlap):
            res = self._check_directed(t_b, t_a, rev)
            (candidates if res[0] else rejected).append(res)

        if not candidates:
            assert rejected
            return rejected[0]

        # Prefer non-negative dt/gap with smallest magnitude among feasible directions
        candidates.sort(key=lambda item: (0 if item[1] >= 0.0 else 1, abs(item[1])))
        return candidates[0]

    def fit_temporal_priors(
        self,
        transitions: dict[tuple[str, str], Iterable[float]] | Iterable[tuple[str, str, float] | dict[str, Any]],
        sigma_min: float = 2.0,
        min_samples: int = 3,
    ) -> dict[tuple[str, str], dict[str, Any]]:
        """Fit per-directed-edge Gaussian temporal priors ``(mu_ij, sigma_ij, prior_fallback)`` on Val transitions."""
        sigma_floor = max(1e-3, float(sigma_min))
        min_n = max(1, int(min_samples))

        grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
        if isinstance(transitions, dict):
            for edge_key, vals in transitions.items():
                src_cam, dst_cam = str(edge_key[0]), str(edge_key[1])
                for val in vals:
                    fval = float(val)
                    if math.isfinite(fval):
                        grouped[(src_cam, dst_cam)].append(fval)
        else:
            for item in transitions:
                if isinstance(item, dict):
                    src_cam = str(item.get("src_cam") or item.get("from") or "")
                    dst_cam = str(item.get("dst_cam") or item.get("to") or "")
                    dt_raw = item.get("dt_sec", item.get("dt"))
                else:
                    src_cam, dst_cam, dt_raw = str(item[0]), str(item[1]), item[2]
                if not src_cam or not dst_cam or dt_raw is None:
                    continue
                fval = float(dt_raw)
                if math.isfinite(fval):
                    grouped[(src_cam, dst_cam)].append(fval)

        priors: dict[tuple[str, str], dict[str, Any]] = {}
        all_keys = sorted(set(grouped.keys()) | set(self._directed_map.keys()))
        for edge_key in all_keys:
            raw_dts = grouped.get(edge_key, [])
            edge = self._directed_map.get(edge_key)
            if edge is not None:
                if edge.overlap:
                    valid_dts = [d for d in raw_dts if 0.0 <= d <= edge.t_max_sec]
                else:
                    valid_dts = [d for d in raw_dts if edge.t_min_sec <= d <= edge.t_max_sec]
            else:
                valid_dts = list(raw_dts)

            if len(valid_dts) < min_n:
                priors[edge_key] = {
                    "mu": 0.0,
                    "sigma": sigma_floor,
                    "n": len(valid_dts),
                    "prior_fallback": True,
                }
            else:
                arr = np.asarray(valid_dts, dtype=np.float64)
                mu = float(np.mean(arr))
                sigma = float(max(float(np.std(arr)), sigma_floor))
                priors[edge_key] = {
                    "mu": mu,
                    "sigma": sigma,
                    "n": len(valid_dts),
                    "prior_fallback": False,
                }

        self.temporal_priors = priors
        return {k: dict(v) for k, v in priors.items()}

    def compute_temporal_prior(self, src_cam: str, dst_cam: str, dt_sec: float) -> float:
        """Evaluate ``P(dt) = exp(-(dt - mu)^2 / (2 * sigma^2))`` in ``(0, 1]`` (``1.0`` on fallback)."""
        entry = self.temporal_priors.get((src_cam, dst_cam))
        if entry is None or entry.get("prior_fallback", True):
            return 1.0
        mu = float(entry["mu"])
        sigma = max(1e-6, float(entry["sigma"]))
        diff = float(dt_sec) - mu
        return float(math.exp(-(diff * diff) / (2.0 * sigma * sigma)))

    def compute_shortest_path_bounds(self, cam_a: str, cam_b: str) -> tuple[float, float] | None:
        """Compute transitive time-window bounds ``[T_min^path, T_max^path]`` along shortest hop path(s)."""
        if cam_a == cam_b:
            return (0.0, 0.0)
        if not self.use_topology:
            return self.default_time_window_sec

        adj: dict[str, list[tuple[str, TopologyEdge]]] = defaultdict(list)
        for (u, v), edge in sorted(self._directed_map.items()):
            adj[u].append((v, edge))

        if cam_a not in adj:
            return None

        # BFS over minimum-hop paths from cam_a to cam_b
        queue: deque[tuple[str, int, float, float, frozenset[str]]] = deque(
            [(cam_a, 0, 0.0, 0.0, frozenset({cam_a}))]
        )
        best_hops: dict[str, int] = {cam_a: 0}
        target_hops: int | None = None
        target_bounds: list[tuple[float, float]] = []

        while queue:
            curr, hops, lo_sum, hi_sum, visited = queue.popleft()
            if target_hops is not None and hops >= target_hops:
                continue
            for nxt, edge in adj.get(curr, []):
                if nxt in visited:
                    continue
                e_lo, e_hi = self._edge_bounds(edge)
                new_lo = lo_sum + e_lo
                new_hi = hi_sum + e_hi
                next_hops = hops + 1
                if nxt == cam_b:
                    if target_hops is None or next_hops < target_hops:
                        target_hops = next_hops
                        target_bounds = [(new_lo, new_hi)]
                    elif next_hops == target_hops:
                        target_bounds.append((new_lo, new_hi))
                    continue

                prev_best = best_hops.get(nxt)
                if prev_best is None or next_hops <= prev_best:
                    best_hops[nxt] = next_hops
                    queue.append((nxt, next_hops, new_lo, new_hi, visited | {nxt}))

        if not target_bounds:
            return None
        return (min(b[0] for b in target_bounds), max(b[1] for b in target_bounds))
