"""Cross-camera tracklet association via cosine similarity, spatio-temporal rules, and Hungarian matching."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment

from src.association.geometry_cost import GeometryCostEvaluator
from src.association.stitching import build_stitching_provenance
from src.association.topology import CameraTopology
from src.data_manager.schemas import CameraStreamSpec, CrossCameraLink, GlobalIdentity, Tracklet
from src.data_manager.video_loader import FrameSource
from src.privacy.anonymizer import AnonymousIdManager
from src.tracking.annotations import FrameAnnotator

INFEASIBLE_COST = 1e6
VALID_ASSIGNMENT_MODES: frozenset[str] = frozenset({"pre_gated_dummy", "legacy_forced"})


def _color_for_anon_id(anon_id: str) -> tuple[int, int, int]:
    palette = [
        (59, 130, 246),
        (16, 185, 129),
        (245, 158, 11),
        (239, 68, 68),
        (168, 85, 247),
        (6, 182, 212),
        (249, 115, 22),
        (132, 204, 22),
        (99, 102, 241),
        (236, 72, 153),
    ]
    h = sum(ord(ch) for ch in anon_id)
    r, g, b = palette[h % len(palette)]
    return (b, g, r)  # BGR for OpenCV


class _UnionFind:
    def __init__(self, tracklets: list[Tracklet]) -> None:
        self.parent = {t.tracklet_key: t.tracklet_key for t in tracklets}
        self.cams = {t.tracklet_key: {t.camera_id} for t in tracklets}
        self.members = {t.tracklet_key: [t.tracklet_key] for t in tracklets}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union_if_no_cam_conflict(self, a: str, b: str) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.cams[ra] & self.cams[rb]:
            return False
        self.parent[rb] = ra
        self.cams[ra] |= self.cams[rb]
        self.members[ra].extend(self.members[rb])
        del self.members[rb]
        return True

    def union_roots(self, ra: str, rb: str) -> None:
        self.parent[rb] = ra
        self.cams[ra] |= self.cams[rb]
        self.members[ra].extend(self.members[rb])
        del self.members[rb]


class CrossCameraAssociator:
    """Associates single-camera tracklets into global anonymous identities."""

    def __init__(
        self,
        topology: CameraTopology,
        similarity_threshold: float = 0.65,
        use_hungarian: bool = True,
        assignment_mode: str = "pre_gated_dummy",
        temporal_prior_weight: float = 0.0,
        transitive_consistency_check: bool = True,
        geometry_evaluator: GeometryCostEvaluator | None = None,
    ) -> None:
        if assignment_mode not in VALID_ASSIGNMENT_MODES:
            raise ValueError(
                f"Invalid assignment_mode '{assignment_mode}'; expected one of {sorted(VALID_ASSIGNMENT_MODES)}"
            )
        self.topology = topology
        self.similarity_threshold = float(similarity_threshold)
        self.use_hungarian = bool(use_hungarian)
        self.assignment_mode = str(assignment_mode)
        self.temporal_prior_weight = max(0.0, float(temporal_prior_weight))
        self.transitive_consistency_check = bool(transitive_consistency_check)
        self.geometry_evaluator = geometry_evaluator

    def _pair_temporal_prior(self, src_t: Tracklet, dst_t: Tracklet, dt_sec: float, overlap: bool) -> float:
        prior = self.topology.compute_temporal_prior(src_t.camera_id, dst_t.camera_id, dt_sec)
        if overlap and (src_t.camera_id, dst_t.camera_id) not in self.topology.temporal_priors:
            prior = self.topology.compute_temporal_prior(dst_t.camera_id, src_t.camera_id, dt_sec)
        return prior

    def _is_pair_transitively_consistent(self, ta: Tracklet, tb: Tracklet) -> bool:
        if ta.camera_id == tb.camera_id:
            # Same-camera tracklets must not overlap and distinct un-stitched tracks cannot merge transitively
            return False

        if not self.topology.use_topology or self.topology.has_direct_edge(ta.camera_id, tb.camera_id):
            feasible, _, _, _ = self.topology.evaluate_pair(ta, tb)
            return bool(feasible)

        # Indirect camera pair without a direct edge: verify shortest-path transitive bounds
        bounds_ab = self.topology.compute_shortest_path_bounds(ta.camera_id, tb.camera_id)
        bounds_ba = self.topology.compute_shortest_path_bounds(tb.camera_id, ta.camera_id)
        dt_ab = float(tb.start_time_sec - ta.end_time_sec)
        dt_ba = float(ta.start_time_sec - tb.end_time_sec)

        ok_ab = bounds_ab is not None and (bounds_ab[0] <= dt_ab <= bounds_ab[1])
        ok_ba = bounds_ba is not None and (bounds_ba[0] <= dt_ba <= bounds_ba[1])
        return bool(ok_ab or ok_ba)

    def _can_merge_components(
        self,
        uf: _UnionFind,
        ra: str,
        rb: str,
        key_to_trk: dict[str, Tracklet],
    ) -> bool:
        if ra == rb:
            return False
        if uf.cams[ra] & uf.cams[rb]:
            return False
        if not self.transitive_consistency_check:
            return True
        for ka in uf.members[ra]:
            ta = key_to_trk[ka]
            for kb in uf.members[rb]:
                tb = key_to_trk[kb]
                if not self._is_pair_transitively_consistent(ta, tb):
                    return False
        return True

    def associate(
        self,
        tracklets: list[Tracklet],
        id_manager: AnonymousIdManager | None = None,
    ) -> dict[str, Any]:
        if id_manager is None:
            id_manager = AnonymousIdManager(prefix="Anon-", pad_width=3)

        valid_trks = [t for t in tracklets if t.embedding is not None]
        no_emb_trks = [t for t in tracklets if t.embedding is None]
        rejected_candidates: list[dict[str, Any]] = []
        candidate_audit: list[dict[str, Any]] = []
        assignment_audit: list[dict[str, Any]] = []

        if not tracklets:
            return {
                "identities": [],
                "links": [],
                "rejected_candidates": [],
                "candidate_audit": [],
                "assignment_audit": [],
                "tracklet_to_anon": {},
                "similarity_matrix": np.empty((0, 0), dtype=np.float32),
                "tracklet_keys": [],
            }

        if valid_trks:
            keys = [t.tracklet_key for t in valid_trks]
            key_to_idx = {k: i for i, k in enumerate(keys)}
            key_to_trk = {t.tracklet_key: t for t in valid_trks}

            embs = np.stack([t.embedding for t in valid_trks], axis=0).astype(np.float32)
            norms = np.linalg.norm(embs, axis=1, keepdims=True)
            norms = np.clip(norms, 1e-12, None)
            embs = embs / norms
            sim_matrix = np.clip(embs @ embs.T, -1.0, 1.0)
        else:
            keys = []
            key_to_idx = {}
            key_to_trk = {}
            sim_matrix = np.empty((0, 0), dtype=np.float32)

        by_cam: dict[str, list[Tracklet]] = defaultdict(list)
        for t in valid_trks:
            by_cam[t.camera_id].append(t)

        cam_pairs = self.topology.camera_pairs(available_cameras=list(by_cam.keys())) if valid_trks else []
        candidate_links: list[CrossCameraLink] = []
        lambda_t = self.temporal_prior_weight

        for cam_u, cam_v in cam_pairs:
            list_u = by_cam.get(cam_u, [])
            list_v = by_cam.get(cam_v, [])
            n_u, n_v = len(list_u), len(list_v)
            if n_u == 0 or n_v == 0:
                continue

            if self.assignment_mode == "legacy_forced":
                cost = np.full((n_u, n_v), INFEASIBLE_COST, dtype=np.float64)
                meta: dict[tuple[int, int], tuple[float, float, bool, str, float, float]] = {}
                for i, tu in enumerate(list_u):
                    iu = key_to_idx[tu.tracklet_key]
                    for j, tv in enumerate(list_v):
                        iv = key_to_idx[tv.tracklet_key]
                        sim = float(sim_matrix[iu, iv])
                        feasible, dt_sec, overlap, direction = self.topology.evaluate_pair(tu, tv)
                        if not feasible:
                            rejected_candidates.append(
                                {
                                    "src_key": tu.tracklet_key,
                                    "dst_key": tv.tracklet_key,
                                    "cosine_sim": round(sim, 5),
                                    "dt_sec": round(float(dt_sec), 4),
                                    "reason": "topology_infeasible",
                                }
                            )
                            continue
                        src_t, dst_t = (tv, tu) if direction == f"{tv.camera_id}->{tu.camera_id}" else (tu, tv)
                        prior = self._pair_temporal_prior(src_t, dst_t, dt_sec, overlap)
                        j_cost = (1.0 - sim) + lambda_t * (1.0 - prior)
                        cost[i, j] = j_cost
                        meta[(i, j)] = (sim, dt_sec, overlap, direction, prior, j_cost)

                if self.use_hungarian:
                    row_ind, col_ind = linear_sum_assignment(cost)
                    chosen_pairs = list(zip(row_ind.tolist(), col_ind.tolist()))
                else:
                    scored = [(-info[5], info[0], r, c) for (r, c), info in meta.items()]
                    scored.sort(reverse=True)
                    used_r: set[int] = set()
                    used_c: set[int] = set()
                    chosen_pairs = []
                    for _, _, r, c in scored:
                        if r not in used_r and c not in used_c:
                            used_r.add(r)
                            used_c.add(c)
                            chosen_pairs.append((r, c))

                chosen_set = set(chosen_pairs)
                for (r, c), info in meta.items():
                    sim, dt_sec, overlap, direction, prior, j_cost = info
                    tu, tv = list_u[r], list_v[c]
                    if (r, c) not in chosen_set:
                        if sim < self.similarity_threshold:
                            rejected_candidates.append(
                                {
                                    "src_key": tu.tracklet_key,
                                    "dst_key": tv.tracklet_key,
                                    "cosine_sim": round(sim, 5),
                                    "dt_sec": round(float(dt_sec), 4),
                                    "reason": "below_sim_threshold",
                                }
                            )
                        else:
                            rejected_candidates.append(
                                {
                                    "src_key": tu.tracklet_key,
                                    "dst_key": tv.tracklet_key,
                                    "cosine_sim": round(sim, 5),
                                    "dt_sec": round(float(dt_sec), 4),
                                    "reason": "hungarian_unassigned",
                                }
                            )
                        continue
                    if sim < self.similarity_threshold:
                        rejected_candidates.append(
                            {
                                "src_key": tu.tracklet_key,
                                "dst_key": tv.tracklet_key,
                                "cosine_sim": round(sim, 5),
                                "dt_sec": round(float(dt_sec), 4),
                                "reason": "below_sim_threshold",
                            }
                        )
                        continue
                    src_t, dst_t = (tv, tu) if direction == f"{tv.camera_id}->{tu.camera_id}" else (tu, tv)
                    candidate_links.append(
                        CrossCameraLink(
                            src_key=src_t.tracklet_key,
                            dst_key=dst_t.tracklet_key,
                            src_cam=src_t.camera_id,
                            dst_cam=dst_t.camera_id,
                            src_track_id=src_t.local_track_id,
                            dst_track_id=dst_t.local_track_id,
                            cosine_sim=sim,
                            dt_sec=dt_sec,
                            overlap=overlap,
                            direction=direction,
                            temporal_prior=prior,
                            joint_cost=j_cost,
                        )
                    )
            else:
                # Pre-gated Augmented Hungarian with dummy unmatched nodes
                unmatched_penalty = 0.5 * ((1.0 - self.similarity_threshold) + lambda_t)
                dim = n_u + n_v
                aug_cost = np.full((dim, dim), INFEASIBLE_COST, dtype=np.float64)
                for i in range(n_u):
                    aug_cost[i, n_v + i] = unmatched_penalty
                for j in range(n_v):
                    aug_cost[n_u + j, j] = unmatched_penalty
                aug_cost[n_u:, n_v:] = 0.0

                eligible_meta: dict[tuple[int, int], tuple[float, float, bool, str, float, float]] = {}
                for i, tu in enumerate(list_u):
                    iu = key_to_idx[tu.tracklet_key]
                    for j, tv in enumerate(list_v):
                        iv = key_to_idx[tv.tracklet_key]
                        sim = float(sim_matrix[iu, iv])
                        feasible, dt_sec, overlap, direction = self.topology.evaluate_pair(tu, tv)
                        if not feasible:
                            rejected_candidates.append(
                                {
                                    "src_key": tu.tracklet_key,
                                    "dst_key": tv.tracklet_key,
                                    "cosine_sim": round(sim, 5),
                                    "dt_sec": round(float(dt_sec), 4),
                                    "reason": "topology_infeasible",
                                }
                            )
                            continue
                        if sim < self.similarity_threshold:
                            rejected_candidates.append(
                                {
                                    "src_key": tu.tracklet_key,
                                    "dst_key": tv.tracklet_key,
                                    "cosine_sim": round(sim, 5),
                                    "dt_sec": round(float(dt_sec), 4),
                                    "reason": "below_sim_threshold",
                                }
                            )
                            continue

                        src_t, dst_t = (tv, tu) if direction == f"{tv.camera_id}->{tu.camera_id}" else (tu, tv)
                        prior = self._pair_temporal_prior(src_t, dst_t, dt_sec, overlap)
                        app_cost = 1.0 - sim
                        temp_cost = lambda_t * (1.0 - prior)
                        a0_cost = app_cost + temp_cost

                        geo_eval_dict: dict[str, Any] = {
                            "geo_mode": "none",
                            "geo_status": "disabled_a0",
                            "geo_hard_reject": False,
                            "geo_reject_reason": None,
                            "geo_fallback_to_a0": False,
                            "geo_cost": 0.0,
                        }
                        geo_cost = 0.0
                        if self.geometry_evaluator is not None:
                            geo_eval = self.geometry_evaluator.evaluate_pair(src_t, dst_t, overlap=overlap)
                            geo_eval_dict = geo_eval.to_dict()
                            if geo_eval.hard_reject:
                                rej_reason = geo_eval.reject_reason or "geometry_hard_reject"
                                rejected_candidates.append(
                                    {
                                        "src_key": tu.tracklet_key,
                                        "dst_key": tv.tracklet_key,
                                        "cosine_sim": round(sim, 5),
                                        "dt_sec": round(float(dt_sec), 4),
                                        "reason": rej_reason,
                                    }
                                )
                                candidate_audit.append(
                                    {
                                        "cam_pair": f"{cam_u}<->{cam_v}",
                                        "src_key": src_t.tracklet_key,
                                        "dst_key": dst_t.tracklet_key,
                                        "direction": direction,
                                        "overlap": bool(overlap),
                                        "dt_sec": round(float(dt_sec), 4),
                                        "cosine_sim": round(sim, 5),
                                        "app_cost": round(app_cost, 6),
                                        "temporal_prior": round(prior, 5),
                                        "temp_cost": round(temp_cost, 6),
                                        "a0_cost": round(a0_cost, 6),
                                        "final_cost": None,
                                        "unmatched_penalty": round(unmatched_penalty, 6),
                                        "dummy_pair_threshold": round(2.0 * unmatched_penalty, 6),
                                        **geo_eval_dict,
                                        "eligible_for_hungarian": False,
                                        "assigned": False,
                                        "assignment_outcome": "hard_rejected_geometry",
                                    }
                                )
                                continue
                            geo_cost = float(geo_eval.geo_cost)

                        j_cost = a0_cost + geo_cost
                        aug_cost[i, j] = j_cost
                        eligible_meta[(i, j)] = (sim, dt_sec, overlap, direction, prior, j_cost)
                        audit_row = {
                            "cam_pair": f"{cam_u}<->{cam_v}",
                            "src_key": src_t.tracklet_key,
                            "dst_key": dst_t.tracklet_key,
                            "direction": direction,
                            "overlap": bool(overlap),
                            "dt_sec": round(float(dt_sec), 4),
                            "cosine_sim": round(sim, 5),
                            "app_cost": round(app_cost, 6),
                            "temporal_prior": round(prior, 5),
                            "temp_cost": round(temp_cost, 6),
                            "a0_cost": round(a0_cost, 6),
                            "final_cost": round(j_cost, 6),
                            "unmatched_penalty": round(unmatched_penalty, 6),
                            "dummy_pair_threshold": round(2.0 * unmatched_penalty, 6),
                            **geo_eval_dict,
                            "eligible_for_hungarian": True,
                            "assigned": False,
                            "assignment_outcome": "pending",
                        }
                        candidate_audit.append(audit_row)

                if not eligible_meta:
                    assignment_audit.append(
                        {
                            "cam_pair": f"{cam_u}<->{cam_v}",
                            "n_u": n_u,
                            "n_v": n_v,
                            "unmatched_penalty": round(unmatched_penalty, 6),
                            "dummy_pair_threshold": round(2.0 * unmatched_penalty, 6),
                            "row_keys": [t.tracklet_key for t in list_u],
                            "col_keys": [t.tracklet_key for t in list_v],
                            "eligible_edge_count": 0,
                            "chosen_pairs": [],
                            "unmatched_rows": [t.tracklet_key for t in list_u],
                            "unmatched_cols": [t.tracklet_key for t in list_v],
                        }
                    )
                    continue

                if self.use_hungarian:
                    row_ind, col_ind = linear_sum_assignment(aug_cost)
                    chosen_pairs = [
                        (r, c)
                        for r, c in zip(row_ind.tolist(), col_ind.tolist())
                        if r < n_u and c < n_v and (r, c) in eligible_meta
                    ]
                else:
                    scored = [
                        (info[5], -info[0], list_u[r].tracklet_key, list_v[c].tracklet_key, r, c)
                        for (r, c), info in eligible_meta.items()
                    ]
                    scored.sort()
                    used_r = set()
                    used_c = set()
                    chosen_pairs = []
                    for _, _, _, _, r, c in scored:
                        if r not in used_r and c not in used_c:
                            used_r.add(r)
                            used_c.add(c)
                            chosen_pairs.append((r, c))

                chosen_set = set(chosen_pairs)
                chosen_rows = {r for r, _ in chosen_pairs}
                chosen_cols = {c for _, c in chosen_pairs}
                assignment_audit.append(
                    {
                        "cam_pair": f"{cam_u}<->{cam_v}",
                        "n_u": n_u,
                        "n_v": n_v,
                        "unmatched_penalty": round(unmatched_penalty, 6),
                        "dummy_pair_threshold": round(2.0 * unmatched_penalty, 6),
                        "row_keys": [t.tracklet_key for t in list_u],
                        "col_keys": [t.tracklet_key for t in list_v],
                        "eligible_edge_count": len(eligible_meta),
                        "chosen_pairs": [
                            {
                                "src_key": list_u[r].tracklet_key,
                                "dst_key": list_v[c].tracklet_key,
                                "final_cost": round(float(eligible_meta[(r, c)][5]), 6),
                            }
                            for r, c in sorted(chosen_pairs)
                        ],
                        "unmatched_rows": [list_u[r].tracklet_key for r in range(n_u) if r not in chosen_rows],
                        "unmatched_cols": [list_v[c].tracklet_key for c in range(n_v) if c not in chosen_cols],
                    }
                )
                audit_lookup = {
                    (ar["src_key"], ar["dst_key"]): ar
                    for ar in candidate_audit
                    if ar["eligible_for_hungarian"] and ar["cam_pair"] == f"{cam_u}<->{cam_v}"
                }
                for (r, c), info in eligible_meta.items():
                    sim, dt_sec, overlap, direction, prior, j_cost = info
                    tu, tv = list_u[r], list_v[c]
                    src_t, dst_t = (tv, tu) if direction == f"{tv.camera_id}->{tu.camera_id}" else (tu, tv)
                    ar = audit_lookup.get((src_t.tracklet_key, dst_t.tracklet_key))
                    if (r, c) not in chosen_set:
                        rejected_candidates.append(
                            {
                                "src_key": tu.tracklet_key,
                                "dst_key": tv.tracklet_key,
                                "cosine_sim": round(sim, 5),
                                "dt_sec": round(float(dt_sec), 4),
                                "reason": "hungarian_unassigned",
                            }
                        )
                        if ar is not None:
                            if j_cost > 2.0 * unmatched_penalty + 1e-12:
                                ar["assignment_outcome"] = "dummy_rejected_above_boundary"
                            elif r in chosen_rows or c in chosen_cols:
                                ar["assignment_outcome"] = "lost_competition"
                            else:
                                ar["assignment_outcome"] = "hungarian_unassigned_other"
                        continue
                    if ar is not None:
                        ar["assigned"] = True
                        ar["assignment_outcome"] = "assigned"
                    candidate_links.append(
                        CrossCameraLink(
                            src_key=src_t.tracklet_key,
                            dst_key=dst_t.tracklet_key,
                            src_cam=src_t.camera_id,
                            dst_cam=dst_t.camera_id,
                            src_track_id=src_t.local_track_id,
                            dst_track_id=dst_t.local_track_id,
                            cosine_sim=sim,
                            dt_sec=dt_sec,
                            overlap=overlap,
                            direction=direction,
                            temporal_prior=prior,
                            joint_cost=j_cost,
                        )
                    )

        # Merge cross-camera links lowest joint_cost / highest similarity first with consistency checks
        candidate_links.sort(
            key=lambda lnk: (
                lnk.joint_cost if lnk.joint_cost is not None else (1.0 - lnk.cosine_sim),
                -lnk.cosine_sim,
                lnk.src_key,
                lnk.dst_key,
            )
        )
        uf = _UnionFind(valid_trks)
        accepted_links: list[CrossCameraLink] = []
        for lnk in candidate_links:
            ra = uf.find(lnk.src_key)
            rb = uf.find(lnk.dst_key)
            if self._can_merge_components(uf, ra, rb, key_to_trk):
                uf.union_roots(ra, rb)
                accepted_links.append(lnk)
            else:
                rejected_candidates.append(
                    {
                        "src_key": lnk.src_key,
                        "dst_key": lnk.dst_key,
                        "cosine_sim": round(float(lnk.cosine_sim), 5),
                        "dt_sec": round(float(lnk.dt_sec), 4),
                        "reason": "global_conflict",
                    }
                )
                for ar in candidate_audit:
                    if ar["assigned"] and ar["src_key"] == lnk.src_key and ar["dst_key"] == lnk.dst_key:
                        ar["assigned"] = False
                        ar["assignment_outcome"] = "global_conflict"

        groups: dict[str, list[str]] = defaultdict(list)
        for t in valid_trks:
            groups[uf.find(t.tracklet_key)].append(t.tracklet_key)

        group_links: dict[str, list[CrossCameraLink]] = defaultdict(list)
        for lnk in accepted_links:
            group_links[uf.find(lnk.src_key)].append(lnk)

        all_key_to_trk: dict[str, Tracklet] = {t.tracklet_key: t for t in tracklets}
        raw_groups: list[tuple[list[str], list[CrossCameraLink], bool]] = []
        for root_key, member_keys in groups.items():
            raw_groups.append((member_keys, group_links.get(root_key, []), True))
        for t in no_emb_trks:
            raw_groups.append(([t.tracklet_key], [], False))

        raw_groups.sort(
            key=lambda item: (
                min(all_key_to_trk[k].start_time_sec for k in item[0]),
                sorted(item[0])[0],
            )
        )

        identities: list[GlobalIdentity] = []
        tracklet_to_anon: dict[str, str] = {}
        for member_keys, glinks, has_emb in raw_groups:
            member_keys_sorted = sorted(member_keys, key=lambda k: (all_key_to_trk[k].start_time_sec, k))
            cams = sorted({all_key_to_trk[k].camera_id for k in member_keys_sorted})
            if not has_emb:
                match_status = "no_embedding_unmatched"
            elif len(cams) > 1:
                match_status = "matched_cross_camera"
            else:
                match_status = "single_camera_unmatched"

            anon_id = id_manager.next_id(seed=member_keys_sorted[0], match_status=match_status)
            first_seen = min(all_key_to_trk[k].start_time_sec for k in member_keys_sorted)
            last_seen = max(all_key_to_trk[k].end_time_sec for k in member_keys_sorted)
            gid = GlobalIdentity(
                anon_id=anon_id,
                tracklet_keys=member_keys_sorted,
                cameras=cams,
                links=glinks,
                first_seen_sec=first_seen,
                last_seen_sec=last_seen,
                match_status=match_status,
            )
            identities.append(gid)
            for mk in member_keys_sorted:
                tracklet_to_anon[mk] = anon_id

        return {
            "identities": identities,
            "links": accepted_links,
            "rejected_candidates": rejected_candidates,
            "candidate_audit": candidate_audit,
            "assignment_audit": assignment_audit,
            "tracklet_to_anon": tracklet_to_anon,
            "similarity_matrix": sim_matrix,
            "tracklet_keys": keys,
        }


def _load_crop_image(path: str | None, size_wh: tuple[int, int] = (128, 256)) -> Image.Image:
    w, h = size_wh
    if path and Path(path).exists():
        try:
            with Image.open(path) as im:
                rgb = im.convert("RGB")
                return rgb.resize((w, h), Image.Resampling.BILINEAR)
        except Exception:
            pass
    placeholder = Image.new("RGB", (w, h), (35, 42, 54))
    draw = ImageDraw.Draw(placeholder)
    draw.rectangle((4, 4, w - 5, h - 5), outline=(71, 85, 105), width=1)
    draw.text((14, h // 2 - 14), "Privacy Mode", fill=(180, 190, 205))
    draw.text((22, h // 2 + 4), "(No Crop)", fill=(148, 163, 184))
    return placeholder


def render_match_contact_sheet(
    identities: list[GlobalIdentity],
    links: list[CrossCameraLink],
    tracklets_by_key: dict[str, Tracklet],
    out_path: str | Path,
) -> Path:
    """Render a side-by-side PNG gallery of cross-camera matched anonymous IDs."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()

    key_to_anon = {k: gid.anon_id for gid in identities for k in gid.tracklet_keys}
    crop_w, crop_h = 128, 256
    pad = 24

    if not links:
        canvas = Image.new("RGB", (640, 160), (20, 24, 33))
        draw = ImageDraw.Draw(canvas)
        draw.text((28, 68), "No cross-camera matches above threshold.", fill=(220, 226, 235), font=font)
        canvas.save(dest)
        return dest

    row_h = crop_h + 76
    canvas_w = max(720, crop_w * 2 + 260)
    canvas_h = 56 + len(links) * row_h + pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 22, 30))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (pad, 20),
        f"Cross-Camera Re-ID Matches (Total Links: {len(links)})",
        fill=(241, 245, 249),
        font=font,
    )

    for idx, lnk in enumerate(links):
        y0 = 56 + idx * row_h
        card_box = (pad, y0, canvas_w - pad, y0 + row_h - 14)
        draw.rounded_rectangle(card_box, radius=10, fill=(30, 36, 48), outline=(59, 69, 89), width=1)

        src_trk = tracklets_by_key.get(lnk.src_key)
        dst_trk = tracklets_by_key.get(lnk.dst_key)
        im_src = _load_crop_image(src_trk.best_crop_path if src_trk else None, (crop_w, crop_h))
        im_dst = _load_crop_image(dst_trk.best_crop_path if dst_trk else None, (crop_w, crop_h))

        x_src = pad + 20
        x_dst = canvas_w - pad - 20 - crop_w
        y_img = y0 + 28
        canvas.paste(im_src, (x_src, y_img))
        canvas.paste(im_dst, (x_dst, y_img))

        if lnk.src_key not in key_to_anon:
            raise KeyError(f"Missing anonymous ID mapping for '{lnk.src_key}' in match contact sheet")
        anon_id = key_to_anon[lnk.src_key]
        mid_x = (x_src + crop_w + x_dst) // 2
        draw.text((x_src, y0 + 8), f"{lnk.src_cam} ({anon_id})", fill=(148, 163, 184), font=font)
        draw.text((x_dst, y0 + 8), f"{lnk.dst_cam} ({anon_id})", fill=(148, 163, 184), font=font)
        draw.text((mid_x - 36, y0 + 70), f"{anon_id}", fill=(52, 211, 153), font=font)
        draw.text((mid_x - 52, y0 + 106), f"cos = {lnk.cosine_sim:.3f}", fill=(248, 250, 252), font=font)
        draw.text((mid_x - 48, y0 + 132), f"dt  = {lnk.dt_sec:.2f}s", fill=(186, 230, 253), font=font)
        draw.text((mid_x - 54, y0 + 158), f"{lnk.direction}", fill=(203, 213, 225), font=font)
        draw.line((x_src + crop_w + 18, y_img + crop_h // 2, x_dst - 18, y_img + crop_h // 2), fill=(96, 165, 250), width=3)

    canvas.save(dest)
    return dest


def export_association_results(
    assoc_result: dict[str, Any],
    tracklets: list[Tracklet],
    out_dir: str | Path,
    raw_to_stitched: dict[str, str] | None = None,
) -> dict[str, str]:
    """Save JSON, CSV, NPZ embeddings, and side-by-side match verification gallery PNG."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    identities: list[GlobalIdentity] = assoc_result["identities"]
    links: list[CrossCameraLink] = assoc_result["links"]
    rejected_candidates: list[dict[str, Any]] = list(assoc_result.get("rejected_candidates") or [])
    tracklet_to_anon: dict[str, str] = assoc_result["tracklet_to_anon"]
    tracklets_by_key = {t.tracklet_key: t for t in tracklets}

    eff_raw_to_stitched = (
        raw_to_stitched if raw_to_stitched is not None else assoc_result.get("raw_to_stitched")
    )
    r2s_map, stitched_member_keys = build_stitching_provenance(eff_raw_to_stitched, tracklets)

    json_path = out_path / "global_identities.json"
    csv_path = out_path / "cross_camera_matches.csv"
    npz_path = out_path / "tracklet_embeddings.npz"
    png_path = out_path / "cross_camera_matches.png"

    payload = {
        "total_tracklets": len(tracklets),
        "embedded_tracklets": len(assoc_result["tracklet_keys"]),
        "total_identities": len(identities),
        "cross_camera_identities": sum(1 for gid in identities if len(gid.cameras) > 1),
        "total_links": len(links),
        "tracklet_to_anon": tracklet_to_anon,
        "raw_to_stitched": r2s_map,
        "stitched_member_keys": stitched_member_keys,
        "identities": [gid.to_dict() for gid in identities],
        "links": [lnk.to_dict() for lnk in links],
        "rejected_candidates": rejected_candidates,
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "anon_id",
                "src_key",
                "dst_key",
                "src_cam",
                "dst_cam",
                "cosine_sim",
                "dt_sec",
                "overlap",
                "direction",
                "temporal_prior",
                "joint_cost",
            ]
        )
        for lnk in links:
            if lnk.src_key not in tracklet_to_anon:
                raise KeyError(f"Missing anonymous ID mapping for '{lnk.src_key}' in tracklet_to_anon")
            w.writerow(
                [
                    tracklet_to_anon[lnk.src_key],
                    lnk.src_key,
                    lnk.dst_key,
                    lnk.src_cam,
                    lnk.dst_cam,
                    f"{lnk.cosine_sim:.5f}",
                    f"{lnk.dt_sec:.4f}",
                    lnk.overlap,
                    lnk.direction,
                    f"{lnk.temporal_prior:.5f}",
                    f"{lnk.joint_cost:.5f}" if lnk.joint_cost is not None else "",
                ]
            )

    emb_keys = assoc_result["tracklet_keys"]
    if emb_keys:
        emb_mat = np.stack([tracklets_by_key[k].embedding for k in emb_keys], axis=0).astype(np.float32)
        np.savez_compressed(
            npz_path,
            tracklet_keys=np.asarray(emb_keys),
            embeddings=emb_mat,
            similarity_matrix=assoc_result["similarity_matrix"].astype(np.float32),
        )
    else:
        np.savez_compressed(
            npz_path,
            tracklet_keys=np.asarray([], dtype=str),
            embeddings=np.empty((0, 512), dtype=np.float32),
            similarity_matrix=np.empty((0, 0), dtype=np.float32),
        )

    render_match_contact_sheet(identities, links, tracklets_by_key, png_path)
    return {
        "global_identities_json": str(json_path),
        "cross_camera_matches_csv": str(csv_path),
        "tracklet_embeddings_npz": str(npz_path),
        "cross_camera_matches_png": str(png_path),
    }


def render_global_annotated_videos(
    specs: list[CameraStreamSpec],
    tracklets: list[Tracklet],
    tracklet_to_anon: dict[str, str],
    out_dir: str | Path,
    blur_head: bool = False,
    blur_kernel_size: int = 25,
    trail_length: int | None = None,
    use_real_timestamps: bool = True,
    t0_sec: float | None = None,
) -> dict[str, str]:
    """Render MP4 videos labeled with globally consistent anonymous IDs."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rendered: dict[str, str] = {}

    by_cam_frame: dict[str, dict[int, list[tuple[str, tuple[float, float, float, float], float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for t in tracklets:
        if t.tracklet_key not in tracklet_to_anon:
            raise KeyError(
                f"Tracklet '{t.tracklet_key}' missing from tracklet_to_anon; refusing to leak local track ID"
            )
        anon_id = tracklet_to_anon[t.tracklet_key]
        for obs in t.observations:
            by_cam_frame[t.camera_id][obs.frame_idx].append((anon_id, obs.bbox_xyxy, obs.conf))

    for spec in specs:
        video_out = out_path / f"global_{spec.camera_id}.mp4"
        painter = FrameAnnotator(
            spec.camera_id, _color_for_anon_id, global_ids=True, blur_head=blur_head,
            blur_kernel_size=blur_kernel_size, trail_length=trail_length,
        )

        with FrameSource.from_spec(
            spec,
            use_real_timestamps=use_real_timestamps,
            t0_sec=t0_sec,
        ) as src:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(video_out), fourcc, src.fps, (src.width, src.height))
            if not writer.isOpened():
                writer.release()
                raise RuntimeError(f"Failed to open output video writer: {video_out}")
            try:
                frame_map = by_cam_frame.get(spec.camera_id, {})
                for frame_idx, ts_sec, frame in src.iter_frames(max_frames=spec.max_frames):
                    items = frame_map.get(frame_idx, [])
                    writer.write(painter.render(frame, frame_idx, ts_sec, items))
            finally:
                writer.release()

        rendered[spec.camera_id] = str(video_out)
    return rendered
