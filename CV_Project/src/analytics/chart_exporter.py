"""High-DPI static presentation chart exporter for campus trajectory analytics."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_BOOTSTRAP_ROOT = Path(__file__).resolve().parents[2]
if str(_BOOTSTRAP_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOOTSTRAP_ROOT))

from src.utils.env_setup import configure_f_drive_env  # noqa: E402
from src.utils.paths import resolve_project_root  # noqa: E402

PROJECT_ROOT = resolve_project_root()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
configure_f_drive_env(PROJECT_ROOT)

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.cm as mpl_cm  # noqa: E402
import matplotlib.colors as mpl_colors  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mpl_ticker  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BG_DARK = "#0f172a"
CARD_DARK = "#1e293b"
TEXT_LIGHT = "#f1f5f9"
TEXT_MUTED = "#94a3b8"
GRID_COLOR = "#334155"


def _hex_to_rgb(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


def _save_fig(fig: plt.Figure, dest: Path) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(dest), dpi=160, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return str(dest)


def export_heatmap_png(
    bg_bgr: np.ndarray,
    density_grid: np.ndarray,
    camera_id: str,
    camera_label: str,
    total_points: int,
    out_path: Path,
) -> str:
    """Export camera background blended with Gaussian spatial foot-point heatmap."""
    h, w = bg_bgr.shape[:2]
    bg_rgb = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2RGB)
    heat_u8 = np.clip(density_grid * 255.0, 0, 255).astype(np.uint8)
    heat_resized = cv2.resize(heat_u8, (w, h), interpolation=cv2.INTER_CUBIC)
    heat_color_bgr = cv2.applyColorMap(heat_resized, cv2.COLORMAP_INFERNO)
    heat_color_rgb = cv2.cvtColor(heat_color_bgr, cv2.COLOR_BGR2RGB)

    norm_resized = cv2.resize(density_grid.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    norm_resized = np.clip(norm_resized, 0.0, 1.0)
    # Soft transparency mask so zero-density areas keep crisp campus background
    alpha = np.where(norm_resized > 0.03, np.clip(norm_resized * 0.78 + 0.12, 0.0, 0.78), 0.0)
    blended = (bg_rgb.astype(np.float32) * (1.0 - alpha[:, :, None]) + heat_color_rgb.astype(np.float32) * alpha[:, :, None])
    blended = np.clip(blended, 0, 255).astype(np.uint8)

    fig, ax = plt.subplots(figsize=(10.5, 6.2), facecolor=BG_DARK)
    ax.set_facecolor(BG_DARK)
    ax.imshow(blended)
    sm = mpl_cm.ScalarMappable(
        norm=mpl_colors.Normalize(vmin=0.0, vmax=1.0),
        cmap="inferno",
    )
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.032, pad=0.025)
    cbar.set_label("归一化活动密度", color=TEXT_LIGHT, fontsize=10)
    cbar.ax.yaxis.set_tick_params(color=TEXT_MUTED, labelcolor=TEXT_MUTED)
    cbar.outline.set_edgecolor(GRID_COLOR)

    ax.set_title(
        f"空间活动热力图 - {camera_label} ({camera_id}) | 足点样本数: {total_points}",
        color=TEXT_LIGHT,
        fontsize=12.5,
        pad=12,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_COLOR)
    return _save_fig(fig, out_path)


def export_trajectory_map_png(
    bg_bgr: np.ndarray,
    cam_trajectories: list[dict[str, Any]],
    rois: list[dict[str, Any]],
    camera_id: str,
    camera_label: str,
    out_path: Path,
) -> str:
    """Export camera background overlaid with color-coded anonymous trajectories & ROIs."""
    bg_rgb = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(figsize=(10.5, 6.2), facecolor=BG_DARK)
    ax.set_facecolor(BG_DARK)
    ax.imshow(bg_rgb)

    for roi in rois:
        poly = roi.get("polygon") or []
        if len(poly) >= 3:
            pts = np.asarray(poly, dtype=np.float32)
            patch = mpatches.Polygon(
                pts,
                closed=True,
                fill=True,
                facecolor=(0.22, 0.74, 0.97, 0.08),
                edgecolor="#38bdf8",
                linestyle="--",
                linewidth=1.8,
                label=f"ROI: {roi.get('name', 'zone')}",
            )
            ax.add_patch(patch)
            cx, cy = pts.mean(axis=0)
            ax.text(
                cx,
                pts[:, 1].min() + 22,
                str(roi.get("name", "zone")),
                color="#bae6fd",
                fontsize=9,
                ha="center",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#0f172a", edgecolor="#38bdf8", alpha=0.75),
            )

    dense_mode = len(cam_trajectories) > 12
    cross_trjs = [t for t in cam_trajectories if t.get("is_cross_camera")]
    single_trjs = [t for t in cam_trajectories if not t.get("is_cross_camera")]
    single_legend_added = False
    cross_legend_count = 0
    cross_tag_count = 0

    for trj in single_trjs:
        pts = trj.get("points") or []
        if len(pts) < 2:
            continue
        xs = [p[2] for p in pts]
        ys = [p[3] for p in pts]
        color = trj.get("color", "#64748b")
        if dense_mode:
            lbl = f"单摄轨迹 (共 {len(single_trjs)} 条)" if not single_legend_added else None
            single_legend_added = True
            ax.plot(xs, ys, color=color, linewidth=1.4, alpha=0.36, label=lbl, zorder=2)
            ax.scatter(xs[0], ys[0], color="#22c55e", s=22, alpha=0.45, zorder=3)
            ax.scatter(xs[-1], ys[-1], color="#ef4444", s=24, marker="s", alpha=0.45, zorder=3)
        else:
            ax.plot(xs, ys, color=color, linewidth=2.6, alpha=0.92, label=f"{trj['anon_id']} (单摄)", zorder=3)
            ax.scatter(xs[0], ys[0], color="#22c55e", edgecolor="#0f172a", s=56, zorder=5)
            ax.scatter(xs[-1], ys[-1], color="#ef4444", edgecolor="#0f172a", s=62, marker="s", zorder=5)
            ax.text(
                xs[0] + 6,
                ys[0] - 8,
                f"S:{trj['anon_id']}",
                color="#f8fafc",
                fontsize=8.0,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", facecolor=color, edgecolor="none", alpha=0.82),
                zorder=6,
            )

    for trj in cross_trjs:
        pts = trj.get("points") or []
        if len(pts) < 2:
            continue
        xs = [p[2] for p in pts]
        ys = [p[3] for p in pts]
        color = trj.get("color", "#38bdf8")
        lbl = f"{trj['anon_id']} (跨镜)" if (not dense_mode or cross_legend_count < 14) else None
        if lbl is not None:
            cross_legend_count += 1
        ax.plot(xs, ys, color=color, linewidth=2.9, alpha=0.96, label=lbl, zorder=4)
        ax.scatter(xs[0], ys[0], color="#22c55e", edgecolor="#0f172a", s=60, zorder=6)
        ax.scatter(xs[-1], ys[-1], color="#ef4444", edgecolor="#0f172a", s=64, marker="s", zorder=6)
        if not dense_mode or cross_tag_count < 16:
            cross_tag_count += 1
            ax.text(
                xs[0] + 6,
                ys[0] - 8,
                f"{trj['anon_id']}",
                color="#f8fafc",
                fontsize=7.8,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.16", facecolor=color, edgecolor="#0f172a", linewidth=0.5, alpha=0.88),
                zorder=7,
            )

    subtitle_extra = f" | 共 {len(cam_trajectories)} 条 (跨镜 {len(cross_trjs)} 条高亮)" if dense_mode else ""
    ax.set_title(
        f"匿名行人轨迹叠加图 - {camera_label} ({camera_id}){subtitle_extra} | 绿圆=起点 红方=终点",
        color=TEXT_LIGHT,
        fontsize=11.8,
        pad=12,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_COLOR)

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        if dense_mode:
            leg = ax.legend(
                handles,
                labels,
                loc="upper left",
                bbox_to_anchor=(1.01, 1.0),
                fontsize=8.3,
                facecolor="#0f172a",
                edgecolor=GRID_COLOR,
                framealpha=0.92,
                borderaxespad=0.0,
            )
        else:
            leg = ax.legend(
                handles,
                labels,
                loc="upper right",
                fontsize=8.5,
                facecolor="#0f172a",
                edgecolor=GRID_COLOR,
                framealpha=0.88,
            )
        for text in leg.get_texts():
            text.set_color(TEXT_LIGHT)

    return _save_fig(fig, out_path)


def export_region_flow_chart_png(
    occupancy_series: dict[str, Any],
    region_stats: list[dict[str, Any]],
    out_path: Path,
) -> str:
    """Export 2-panel occupancy time-series and ROI visitor/peak bar chart."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), facecolor=BG_DARK)
    fig.subplots_adjust(wspace=0.25)
    timestamps = occupancy_series.get("timestamps_sec") or []
    cam_series = occupancy_series.get("cameras") or {}
    colors = ["#38bdf8", "#34d399", "#fbbf24", "#f87171", "#a78bfa", "#fb923c"]

    ax1.set_facecolor(CARD_DARK)
    for idx, (cam_id, counts) in enumerate(sorted(cam_series.items())):
        c = colors[idx % len(colors)]
        n = min(len(timestamps), len(counts))
        ax1.plot(timestamps[:n], counts[:n], label=cam_id, color=c, linewidth=2.2)
        ax1.fill_between(timestamps[:n], counts[:n], alpha=0.14, color=c)

    ax1.set_title("各机位实时人数变化趋势", color=TEXT_LIGHT, fontsize=12, pad=10)
    ax1.set_xlabel("时间 (秒)", color=TEXT_MUTED, fontsize=10)
    ax1.set_ylabel("在场人数 (人)", color=TEXT_MUTED, fontsize=10)
    ax1.tick_params(colors=TEXT_MUTED)
    ax1.grid(color=GRID_COLOR, linestyle="--", alpha=0.45)
    ax1.yaxis.set_major_locator(mpl_ticker.MaxNLocator(integer=True))
    ax1.set_ylim(bottom=0, top=max(2, int(max((max(v, default=0) for v in cam_series.values()), default=1)) + 0.5))
    for spine in ax1.spines.values():
        spine.set_edgecolor(GRID_COLOR)
    if cam_series:
        leg = ax1.legend(facecolor=BG_DARK, edgecolor=GRID_COLOR, fontsize=9)
        for text in leg.get_texts():
            text.set_color(TEXT_LIGHT)

    ax2.set_facecolor(CARD_DARK)
    if region_stats:
        labels = [f"{r['camera_id']}\n{r['roi_name']}" for r in region_stats]
        visitors = [int(r["unique_visitors"]) for r in region_stats]
        peaks = [int(r["peak_occupancy"]) for r in region_stats]
        x = np.arange(len(labels))
        width = 0.36
        b1 = ax2.bar(x - width / 2, visitors, width, label="累计访问人数", color="#60a5fa", edgecolor="none")
        b2 = ax2.bar(x + width / 2, peaks, width, label="峰值并发人数", color="#34d399", edgecolor="none")
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{int(h)}", ha="center", va="bottom", color=TEXT_LIGHT, fontsize=8.8)
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, color=TEXT_LIGHT, fontsize=8.8)
        ax2.set_ylim(0, max(max(visitors + peaks, default=1) + 1.2, 2.0))
        leg2 = ax2.legend(facecolor=BG_DARK, edgecolor=GRID_COLOR, fontsize=9)
        for text in leg2.get_texts():
            text.set_color(TEXT_LIGHT)
    else:
        ax2.text(0.5, 0.5, "暂无区域统计数据", color=TEXT_MUTED, ha="center", va="center", transform=ax2.transAxes)

    ax2.set_title("区域流量与峰值并发统计", color=TEXT_LIGHT, fontsize=12, pad=10)
    ax2.set_ylabel("人数 (人)", color=TEXT_MUTED, fontsize=10)
    ax2.yaxis.set_major_locator(mpl_ticker.MaxNLocator(integer=True))
    ax2.tick_params(axis="y", colors=TEXT_MUTED)
    ax2.grid(axis="y", color=GRID_COLOR, linestyle="--", alpha=0.45)
    for spine in ax2.spines.values():
        spine.set_edgecolor(GRID_COLOR)

    fig.suptitle("校园区域流量与人数统计图", color=TEXT_LIGHT, fontsize=13.5, y=1.02)
    return _save_fig(fig, out_path)


def export_topology_flow_map_png(
    topology_graph: dict[str, Any],
    out_path: Path,
) -> str:
    """Export campus camera topology diagram with directed cross-camera flow edges."""
    nodes = topology_graph.get("nodes") or []
    edges = topology_graph.get("edges") or []

    fig, ax = plt.subplots(figsize=(10.5, 5.2), facecolor=BG_DARK)
    ax.set_facecolor(BG_DARK)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.5)
    ax.axis("off")

    if not nodes:
        ax.text(5, 2.75, "暂无摄像头拓扑节点", color=TEXT_MUTED, ha="center", va="center", fontsize=12)
        return _save_fig(fig, out_path)

    n = len(nodes)
    coords: dict[str, tuple[float, float]] = {}
    if n == 1:
        coords[nodes[0]["id"]] = (5.0, 2.75)
    elif n == 2:
        coords[nodes[0]["id"]] = (2.4, 2.75)
        coords[nodes[1]["id"]] = (7.6, 2.75)
    else:
        for i, node in enumerate(nodes):
            ang = np.pi - 2 * np.pi * i / n
            coords[node["id"]] = (5.0 + 3.1 * np.cos(ang), 2.75 + 1.65 * np.sin(ang))

    box_hw, box_hh = 1.24, 0.72
    for edge in edges:
        src, dst = edge["from"], edge["to"]
        if src not in coords or dst not in coords:
            continue
        x1, y1 = coords[src]
        x2, y2 = coords[dst]
        dx, dy = x2 - x1, y2 - y1
        dist = max(1e-6, float(np.hypot(dx, dy)))
        ux, uy = dx / dist, dy / dist
        # Stop neatly outside each rounded rectangle border so arrow tips stay crisp
        sx = x1 + ux * (box_hw + 0.14) if abs(ux) > abs(uy) else x1 + ux * (box_hh + 0.14)
        sy = y1 + uy * (box_hh + 0.14)
        ex = x2 - ux * (box_hw + 0.16) if abs(ux) > abs(uy) else x2 - ux * (box_hh + 0.16)
        ey = y2 - uy * (box_hh + 0.16)

        cnt = int(edge.get("matched_count", 0))
        lw = 2.2 + min(4.5, cnt * 1.0)
        color = "#34d399" if cnt > 0 else "#64748b"
        style = "<->" if edge.get("overlap") else "-|>"
        ax.annotate(
            "",
            xy=(ex, ey),
            xytext=(sx, sy),
            arrowprops=dict(
                arrowstyle=style,
                color=color,
                lw=lw,
                mutation_scale=20,
                shrinkA=0,
                shrinkB=0,
            ),
            zorder=4,
        )
        mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0 + (0.68 if not edge.get("overlap") else 0.50)
        mode_tag = "重叠视野" if edge.get("overlap") else f"时间窗 [{edge['t_min_sec']}s, {edge['t_max_sec']}s]"
        detail = f"跨镜匹配: {cnt} 人\n{mode_tag}"
        if cnt > 0:
            detail += f"\n平均耗时 {edge['avg_dt_sec']:.2f}s | 均值cos {edge['avg_cosine_sim']:.3f}"
        ax.text(
            mx,
            my,
            detail,
            ha="center",
            va="center",
            color=TEXT_LIGHT,
            fontsize=8.6,
            bbox=dict(boxstyle="round,pad=0.38", facecolor="#1e293b", edgecolor=color, linewidth=1.3),
            zorder=5,
        )

    for node in nodes:
        x, y = coords[node["id"]]
        box = mpatches.FancyBboxPatch(
            (x - box_hw, y - box_hh),
            box_hw * 2,
            box_hh * 2,
            boxstyle="round,pad=0.06,rounding_size=0.18",
            facecolor="#1e293b",
            edgecolor="#38bdf8",
            linewidth=2.2,
            zorder=3,
        )
        ax.add_patch(box)
        ax.text(x, y + 0.30, str(node["id"]), color="#38bdf8", fontsize=11.5, fontweight="bold", ha="center", va="center", zorder=5)
        ax.text(x, y + 0.02, str(node.get("label", ""))[:30], color=TEXT_MUTED, fontsize=8.3, ha="center", va="center", zorder=5)
        ax.text(
            x,
            y - 0.34,
            f"独立匿名: {node['unique_visitors']} 人 | 峰值: {node['peak_occupancy']}",
            color=TEXT_LIGHT,
            fontsize=8.8,
            ha="center",
            va="center",
            zorder=5,
        )

    ax.set_title("校园摄像头拓扑与跨镜流向统计图", color=TEXT_LIGHT, fontsize=13.5, pad=10)
    return _save_fig(fig, out_path)


def export_all_charts(
    analytics_dir: Path,
    camera_backgrounds: dict[str, np.ndarray],
    camera_labels: dict[str, str],
    camera_rois: dict[str, list[dict[str, Any]]],
    heatmaps: dict[str, tuple[np.ndarray, int]],
    trajectories_by_cam: dict[str, list[dict[str, Any]]],
    occupancy_series: dict[str, Any],
    region_stats: list[dict[str, Any]],
    topology_graph: dict[str, Any],
) -> dict[str, Any]:
    """Generate all static PNG charts under ``analytics_dir`` and return relative paths."""
    heat_files: dict[str, str] = {}
    traj_files: dict[str, str] = {}
    for cam_id, bg in camera_backgrounds.items():
        label = camera_labels.get(cam_id, cam_id)
        if cam_id in heatmaps:
            grid, total_pts = heatmaps[cam_id]
            p = analytics_dir / f"heatmap_{cam_id}.png"
            export_heatmap_png(bg, grid, cam_id, label, total_pts, p)
            heat_files[cam_id] = f"analytics/{p.name}"
        tp = analytics_dir / f"trajectory_map_{cam_id}.png"
        export_trajectory_map_png(
            bg,
            trajectories_by_cam.get(cam_id, []),
            camera_rois.get(cam_id, []),
            cam_id,
            label,
            tp,
        )
        traj_files[cam_id] = f"analytics/{tp.name}"

    flow_path = analytics_dir / "region_flow_chart.png"
    export_region_flow_chart_png(occupancy_series, region_stats, flow_path)

    topo_path = analytics_dir / "topology_flow_map.png"
    export_topology_flow_map_png(topology_graph, topo_path)

    return {
        "heatmaps": heat_files,
        "trajectory_maps": traj_files,
        "region_flow_chart": f"analytics/{flow_path.name}",
        "topology_flow_map": f"analytics/{topo_path.name}",
    }
