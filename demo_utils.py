from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch
from e3nn import o3


BASE_IRREPS = o3.Irreps("1x0e + 1x1o + 1x2e")
BLOCK_INFO = [
    {"label": "0e", "l": 0, "parity": "even", "dim": 1, "slice": slice(0, 1), "intuition": "scalar / isotropic part"},
    {"label": "1o", "l": 1, "parity": "odd", "dim": 3, "slice": slice(1, 4), "intuition": "vector / dipole-like part"},
    {"label": "2e", "l": 2, "parity": "even", "dim": 5, "slice": slice(4, 9), "intuition": "quadrupole-like anisotropy"},
]


@dataclass
class EquivarianceReport:
    original: torch.Tensor
    from_rotated_geometry: torch.Tensor
    rotated_original: torch.Tensor
    per_block_max_error: dict[str, float]
    global_max_error: float


def irreps_summary() -> list[dict[str, object]]:
    return [dict(item) for item in BLOCK_INFO]


def _ensure_tensor(x: torch.Tensor | np.ndarray | list[float]) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(dtype=torch.float64)
    return torch.tensor(x, dtype=torch.float64)


def sample_feature(seed: int = 0, scale: float = 1.0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    blocks = []
    for info in BLOCK_INFO:
        block = torch.randn(info["dim"], generator=g, dtype=torch.float64)
        block = scale * block / block.norm().clamp_min(1e-8)
        blocks.append(block)
    return torch.cat(blocks)


def split_feature(feature: torch.Tensor | np.ndarray | list[float]) -> dict[str, torch.Tensor]:
    feature = _ensure_tensor(feature).flatten()
    return {info["label"]: feature[info["slice"]] for info in BLOCK_INFO}


def compose_feature(blocks: dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([_ensure_tensor(blocks[info["label"]]).flatten() for info in BLOCK_INFO])


def rotation_from_angles(alpha: float, beta: float, gamma: float) -> torch.Tensor:
    angles = [torch.tensor(v, dtype=torch.float64) for v in (alpha, beta, gamma)]
    return o3.angles_to_matrix(*angles)


def rotate_feature(feature: torch.Tensor | np.ndarray | list[float], alpha: float, beta: float, gamma: float) -> torch.Tensor:
    feature = _ensure_tensor(feature).flatten()
    out = []
    angle_tensors = [torch.tensor(v, dtype=torch.float64) for v in (alpha, beta, gamma)]
    for info in BLOCK_INFO:
        ir = o3.Irrep(info["l"], (-1) ** info["l"])
        D = ir.D_from_angles(*angle_tensors)
        block = feature[info["slice"]]
        out.append(D @ block)
    return torch.cat(out)


def make_sphere_grid(n_theta: int = 45, n_phi: int = 90):
    theta = torch.linspace(1e-3, math.pi - 1e-3, n_theta, dtype=torch.float64)
    phi = torch.linspace(0.0, 2.0 * math.pi, n_phi, dtype=torch.float64)
    theta_grid, phi_grid = torch.meshgrid(theta, phi, indexing="ij")
    xyz = torch.stack(
        [
            torch.sin(theta_grid) * torch.cos(phi_grid),
            torch.sin(theta_grid) * torch.sin(phi_grid),
            torch.cos(theta_grid),
        ],
        dim=-1,
    )
    return xyz, theta_grid, phi_grid


def spherical_field(block: torch.Tensor | np.ndarray | list[float], l: int, xyz: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    block = _ensure_tensor(block).flatten()
    if xyz is None:
        xyz, _, _ = make_sphere_grid()
    flat_xyz = xyz.reshape(-1, 3)
    Y = o3.spherical_harmonics(l, flat_xyz, normalize=True, normalization="component")
    field = (Y @ block).reshape(xyz.shape[:-1])
    return field, xyz


def surface_from_block(block: torch.Tensor | np.ndarray | list[float], l: int, radius_scale: float = 0.65):
    field, xyz = spherical_field(block, l)
    max_abs = field.abs().max().item()
    if max_abs < 1e-12:
        field_norm = torch.zeros_like(field)
    else:
        field_norm = field / max_abs
    radius = torch.clamp(1.0 + radius_scale * field_norm, min=0.15)
    x = radius * xyz[..., 0]
    y = radius * xyz[..., 1]
    z = radius * xyz[..., 2]
    return x.numpy(), y.numpy(), z.numpy(), field.numpy()


def feature_surface_figure(feature: torch.Tensor, rotated_feature: torch.Tensor | None = None, title: str = "Irrep blocks as spherical fields") -> go.Figure:
    feature = _ensure_tensor(feature)
    rotated_feature = feature if rotated_feature is None else _ensure_tensor(rotated_feature)
    feat_blocks = split_feature(feature)
    rot_blocks = split_feature(rotated_feature)

    fig = make_subplots(
        rows=2,
        cols=3,
        specs=[[{"type": "surface"}] * 3, [{"type": "surface"}] * 3],
        subplot_titles=[
            "original 0e", "original 1o", "original 2e",
            "rotated 0e", "rotated 1o", "rotated 2e",
        ],
        horizontal_spacing=0.03,
        vertical_spacing=0.08,
    )

    for col, info in enumerate(BLOCK_INFO, start=1):
        for row, blocks in [(1, feat_blocks), (2, rot_blocks)]:
            x, y, z, field = surface_from_block(blocks[info["label"]], l=info["l"])
            fig.add_trace(
                go.Surface(
                    x=x,
                    y=y,
                    z=z,
                    surfacecolor=field,
                    colorscale="RdBu",
                    cmin=-np.max(np.abs(field)),
                    cmax=np.max(np.abs(field)),
                    showscale=False,
                    hovertemplate=f"{info['label']}<br>x=%{{x:.2f}}<br>y=%{{y:.2f}}<br>z=%{{z:.2f}}<br>value=%{{surfacecolor:.2f}}<extra></extra>",
                ),
                row=row,
                col=col,
            )
            scene_name = f"scene{(row - 1) * 3 + col if (row - 1) * 3 + col > 1 else ''}"
            fig.update_layout(
                **{
                    scene_name: dict(
                        xaxis=dict(visible=False),
                        yaxis=dict(visible=False),
                        zaxis=dict(visible=False),
                        aspectmode="cube",
                        camera=dict(eye=dict(x=1.5, y=1.5, z=1.1)),
                    )
                }
            )

    fig.update_layout(height=820, title=title, margin=dict(l=0, r=0, t=40, b=0))
    return fig


def component_bar_figure(feature: torch.Tensor, rotated_feature: torch.Tensor | None = None, title: str = "Component mixing inside each l block") -> go.Figure:
    feature = _ensure_tensor(feature)
    rotated_feature = feature if rotated_feature is None else _ensure_tensor(rotated_feature)
    feat_blocks = split_feature(feature)
    rot_blocks = split_feature(rotated_feature)
    fig = make_subplots(rows=1, cols=3, subplot_titles=[f"{info['label']} ({info['intuition']})" for info in BLOCK_INFO])
    for col, info in enumerate(BLOCK_INFO, start=1):
        labels = [f"m{i}" for i in range(-(info['dim']//2), info['dim']//2 + 1)] if info['l'] > 0 else ["value"]
        fig.add_trace(go.Bar(x=labels, y=feat_blocks[info['label']].numpy(), name="original", marker_color="#1f77b4", showlegend=(col == 1)), row=1, col=col)
        fig.add_trace(go.Bar(x=labels, y=rot_blocks[info['label']].numpy(), name="rotated", marker_color="#d62728", showlegend=(col == 1)), row=1, col=col)
    fig.update_layout(barmode="group", height=350, title=title, margin=dict(l=20, r=20, t=40, b=20))
    return fig


def make_neighbor_geometry(seed: int = 0, n_neighbors: int = 6, radial_scale: float = 1.0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    directions = torch.randn(n_neighbors, 3, generator=g, dtype=torch.float64)
    directions = directions / directions.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    radii = radial_scale * (1.0 + 0.9 * torch.rand(n_neighbors, generator=g, dtype=torch.float64))
    return directions * radii[:, None]


def radial_weights(positions: torch.Tensor) -> torch.Tensor:
    r = positions.norm(dim=-1)
    return torch.exp(-((r - 1.35) ** 2) / 0.22)


def compute_geometric_feature(positions: torch.Tensor) -> torch.Tensor:
    positions = _ensure_tensor(positions)
    directions = positions / positions.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    weights = radial_weights(positions)
    scalar = weights.sum().reshape(1)
    vector = (weights[:, None] * o3.spherical_harmonics(1, directions, normalize=True, normalization="component")).sum(dim=0)
    quad = (weights[:, None] * o3.spherical_harmonics(2, directions, normalize=True, normalization="component")).sum(dim=0)
    return torch.cat([scalar, vector, quad])


def rotate_positions(positions: torch.Tensor, alpha: float, beta: float, gamma: float) -> torch.Tensor:
    positions = _ensure_tensor(positions)
    R = rotation_from_angles(alpha, beta, gamma)
    return positions @ R.T


def equivariance_report(positions: torch.Tensor, alpha: float, beta: float, gamma: float) -> EquivarianceReport:
    original = compute_geometric_feature(positions)
    rotated_positions = rotate_positions(positions, alpha, beta, gamma)
    from_rotated_geometry = compute_geometric_feature(rotated_positions)
    rotated_original = rotate_feature(original, alpha, beta, gamma)
    errors = {}
    for info in BLOCK_INFO:
        label = info["label"]
        s = info["slice"]
        errors[label] = float((from_rotated_geometry[s] - rotated_original[s]).abs().max().item())
    global_max = float((from_rotated_geometry - rotated_original).abs().max().item())
    return EquivarianceReport(
        original=original,
        from_rotated_geometry=from_rotated_geometry,
        rotated_original=rotated_original,
        per_block_max_error=errors,
        global_max_error=global_max,
    )


def geometry_figure(positions: torch.Tensor, rotated_positions: torch.Tensor | None = None, title: str = "Toy local atomic environment") -> go.Figure:
    positions = _ensure_tensor(positions)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter3d(
            x=[0.0], y=[0.0], z=[0.0],
            mode="markers",
            marker=dict(size=9, color="black"),
            name="central atom",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=positions[:, 0].numpy(),
            y=positions[:, 1].numpy(),
            z=positions[:, 2].numpy(),
            mode="markers+text",
            text=[f"n{i}" for i in range(len(positions))],
            textposition="top center",
            marker=dict(size=6, color="#1f77b4"),
            name="original neighbors",
        )
    )
    if rotated_positions is not None:
        rotated_positions = _ensure_tensor(rotated_positions)
        fig.add_trace(
            go.Scatter3d(
                x=rotated_positions[:, 0].numpy(),
                y=rotated_positions[:, 1].numpy(),
                z=rotated_positions[:, 2].numpy(),
                mode="markers",
                marker=dict(size=5, color="#d62728", symbol="diamond"),
                name="rotated neighbors",
            )
        )
    fig.update_layout(
        title=title,
        height=500,
        margin=dict(l=0, r=0, t=40, b=0),
        scene=dict(aspectmode="cube", xaxis_title="x", yaxis_title="y", zaxis_title="z"),
    )
    return fig


def pretty_error_lines(report: EquivarianceReport) -> list[str]:
    lines = ["max |feature(rotated geometry) - D(R) feature(original)|"]
    for label, value in report.per_block_max_error.items():
        lines.append(f"  {label}: {value:.3e}")
    lines.append(f"  global: {report.global_max_error:.3e}")
    return lines

