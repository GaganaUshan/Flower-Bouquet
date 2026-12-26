"""Procedural 3D triangle meshes and 110k+ luminous particle buffers for GPU rendering."""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import math
import numpy as np

from config import PHASE_0_END, PHASE_1_END, PHASE_2_END, PHASE_3_END


# ---------------------------------------------------------------------------
# Easing & Camera Math
# ---------------------------------------------------------------------------
def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else (hi if x > hi else x)


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def smootherstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def perspective_matrix(fov_y_rad: float, aspect: float, near: float = 0.1, far: float = 60.0) -> np.ndarray:
    f = 1.0 / math.tan(fov_y_rad * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / max(1e-5, aspect)
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def look_at_matrix(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = target - eye
    f = f / (np.linalg.norm(f) + 1e-8)
    s = np.cross(f, up)
    s = s / (np.linalg.norm(s) + 1e-8)
    u = np.cross(s, f)

    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -float(np.dot(s, eye))
    m[1, 3] = -float(np.dot(u, eye))
    m[2, 3] = float(np.dot(f, eye))
    return m


def rotation_matrix_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    return (Rz @ Ry @ Rx).astype(np.float32)


def get_camera_state(t: float) -> Tuple[np.ndarray, np.ndarray, float]:
    """Deterministic camera choreography across all 5 phases."""
    pull = smootherstep(PHASE_0_END, PHASE_1_END + 0.06, t)
    settle = smoothstep(PHASE_2_END, PHASE_3_END, t)

    drift_w = smoothstep(PHASE_1_END, PHASE_3_END, t)
    ang = 2.0 * math.pi * t
    cam_x = drift_w * 0.48 * math.sin(ang * 2.0)
    cam_y = (0.76 * (1.0 - pull) + (-0.10) * pull) + drift_w * 0.10 * math.cos(ang * 2.0)
    cam_z = 2.35 * (1.0 - pull) + 6.05 * pull + 0.12 * settle

    look_x = 0.0
    look_y = 0.72 * (1.0 - pull) + (-0.28) * pull
    look_z = 0.18 * (1.0 - pull)

    fov_deg = 42.0 * (1.0 - pull) + 46.0 * pull
    return (
        np.array([cam_x, cam_y, cam_z], dtype=np.float32),
        np.array([look_x, look_y, look_z], dtype=np.float32),
        math.radians(fov_deg),
    )


# ---------------------------------------------------------------------------
# Bouquet Rose Specifications (12 Roses: 1 Hero + 6 Secondary Flanks + 5 Crown)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RoseSpec:
    name: str
    pos: Tuple[float, float, float]
    rot: Tuple[float, float, float]
    scale: float
    delay: float
    duration: float
    color_shift: float
    sway_phase: float
    sway_amp: float
    is_hero: bool = False
    is_bud: bool = False


def build_rose_specs() -> List[RoseSpec]:
    return [
        # Phase 0: Hero rose (tilted gently toward camera so spiral petals read lushly)
        RoseSpec("hero", (0.0, 0.74, 0.36), (0.62, 0.0, 0.0), 0.74, 0.0, 0.14, 0.08, 0.0, 0.022, is_hero=True),
        # Phase 2 (4.0s-8.0s): Secondary flank roses & buds with staggered 0.6s-1.2s offsets
        RoseSpec("flank_l1", (-0.80, 0.56, 0.24), (0.30, -0.36, 0.26), 0.58, 0.265, 0.13, -0.05, 1.1, 0.026),
        RoseSpec("flank_r1", (0.82, 0.58, 0.22), (0.30, 0.36, -0.26), 0.58, 0.310, 0.13, 0.04, 2.4, 0.026),
        RoseSpec("flank_l2", (-1.26, 0.22, -0.06), (0.24, -0.54, 0.42), 0.50, 0.365, 0.12, -0.09, 3.7, 0.030),
        RoseSpec("flank_r2", (1.24, 0.20, -0.08), (0.24, 0.52, -0.40), 0.50, 0.415, 0.12, -0.03, 4.6, 0.030),
        RoseSpec("bud_l", (-0.56, 0.08, 0.56), (0.50, -0.24, 0.18), 0.44, 0.455, 0.11, 0.09, 5.2, 0.024, is_bud=True),
        RoseSpec("bud_r", (0.58, 0.06, 0.54), (0.48, 0.26, -0.18), 0.44, 0.495, 0.11, -0.06, 0.8, 0.024, is_bud=True),
        # Phase 3 (8.0s-12.0s): Upper & rear crown roses completing dome silhouette
        RoseSpec("crown_c", (0.02, 1.42, -0.16), (0.16, 0.04, 0.0), 0.62, 0.535, 0.14, 0.06, 1.8, 0.028),
        RoseSpec("crown_l", (-0.70, 1.22, -0.26), (0.18, -0.34, 0.22), 0.56, 0.585, 0.13, -0.06, 2.9, 0.030),
        RoseSpec("crown_r", (0.74, 1.20, -0.24), (0.18, 0.32, -0.20), 0.56, 0.630, 0.13, 0.02, 4.1, 0.030),
        RoseSpec("rear_l", (-1.16, 0.82, -0.46), (0.12, -0.48, 0.34), 0.48, 0.675, 0.12, -0.11, 5.5, 0.032),
        RoseSpec("rear_r", (1.16, 0.80, -0.44), (0.12, 0.46, -0.32), 0.48, 0.710, 0.12, -0.08, 0.4, 0.032),
    ]


# ---------------------------------------------------------------------------
# 1. Parametric Rose Petal Triangle Mesh (GPU-Animated in Vertex Shader)
# ---------------------------------------------------------------------------
def build_rose_petal_mesh(n_petals: int = 34, nu: int = 9, nv: int = 11) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build a smooth subdivided 3D petal mesh for one unit rose.
    Vertex layout (5 floats): (u in [-1,1], v in [0,1], ring in [0,1], spiral_angle, petal_seed)
    The vertex shader evaluates exact 3D cupped petal position + analytical normal at any bloomProgress!
    """
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    verts_list = []
    idx_list = []
    v_offset = 0

    us = np.linspace(-1.0, 1.0, nu, dtype=np.float32)
    vs = np.linspace(0.0, 1.0, nv, dtype=np.float32)
    uu, vv = np.meshgrid(us, vs)  # (nv, nu)

    for p in range(n_petals):
        ring = p / max(1, n_petals - 1)
        angle = p * golden_angle
        p_seed = ((p * 0.6180339887) % 1.0)

        v_block = np.stack([
            uu.ravel(),
            vv.ravel(),
            np.full(nu * nv, ring, dtype=np.float32),
            np.full(nu * nv, angle, dtype=np.float32),
            np.full(nu * nv, p_seed, dtype=np.float32),
        ], axis=-1)
        verts_list.append(v_block)

        # Triangle indices for (nv, nu) grid
        for r in range(nv - 1):
            for c in range(nu - 1):
                i0 = v_offset + r * nu + c
                i1 = i0 + 1
                i2 = i0 + nu
                i3 = i2 + 1
                idx_list.append((i0, i2, i1))
                idx_list.append((i1, i2, i3))

        v_offset += nu * nv

    vertices = np.concatenate(verts_list, axis=0).astype(np.float32)
    indices = np.array(idx_list, dtype=np.uint32).ravel()
    return vertices, indices


# ---------------------------------------------------------------------------
# 2. Generic Triangle Mesh Helper (pos3, norm3, uv2, meta2)
# ---------------------------------------------------------------------------
def _grid_to_triangles(
    pts: np.ndarray,
    uvs: np.ndarray,
    meta: np.ndarray,
    wrap_u: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert a (nv, nu, 3) grid into vertex buffer (pos3, norm3, uv2, meta2) and triangle indices."""
    nv, nu, _ = pts.shape
    # Compute smooth finite-difference normals
    dp_dv = np.zeros_like(pts)
    dp_dv[1:-1] = pts[2:] - pts[:-2]
    dp_dv[0] = pts[1] - pts[0]
    dp_dv[-1] = pts[-1] - pts[-2]

    dp_du = np.zeros_like(pts)
    if wrap_u:
        dp_du = np.roll(pts, -1, axis=1) - np.roll(pts, 1, axis=1)
    else:
        dp_du[:, 1:-1] = pts[:, 2:] - pts[:, :-2]
        dp_du[:, 0] = pts[:, 1] - pts[:, 0]
        dp_du[:, -1] = pts[:, -1] - pts[:, -2]

    norms = np.cross(dp_du, dp_dv)
    nlen = np.linalg.norm(norms, axis=-1, keepdims=True)
    norms = norms / np.maximum(nlen, 1e-6)

    verts = np.concatenate(
        [pts.reshape(-1, 3), norms.reshape(-1, 3), uvs.reshape(-1, 2), meta.reshape(-1, 2)],
        axis=-1,
    ).astype(np.float32)

    idx = []
    for r in range(nv - 1):
        for c in range(nu - 1):
            i0 = r * nu + c
            i1 = i0 + 1
            i2 = i0 + nu
            i3 = i2 + 1
            idx.append((i0, i2, i1))
            idx.append((i1, i2, i3))
    return verts, np.array(idx, dtype=np.uint32).ravel()


def _merge_meshes(meshes: List[Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
    v_all, i_all = [], []
    offset = 0
    for v, idx in meshes:
        if v.shape[0] == 0:
            continue
        v_all.append(v)
        i_all.append(idx + offset)
        offset += v.shape[0]
    if not v_all:
        return np.zeros((0, 10), dtype=np.float32), np.zeros((0,), dtype=np.uint32)
    return np.concatenate(v_all, axis=0), np.concatenate(i_all, axis=0)


# ---------------------------------------------------------------------------
# 3. Stems & Translucent Foliage Leaves Mesh
# ---------------------------------------------------------------------------
def build_stems_mesh(roses: List[RoseSpec]) -> Tuple[np.ndarray, np.ndarray]:
    """Smooth 3D tubular Bezier stems. meta = (grow_delay, v_progress)."""
    waist = np.array([0.0, -1.26, -0.08], dtype=np.float32)
    meshes = []
    ns = 20
    nt = 8
    radius = 0.026

    for spec in roses:
        p0 = np.array(spec.pos, dtype=np.float32)
        p0[1] -= 0.16 * spec.scale
        p2 = np.array([-spec.pos[0] * 0.16, -2.42, -0.10 - spec.pos[2] * 0.10], dtype=np.float32)

        ss = np.linspace(0.0, 1.0, ns, dtype=np.float32)
        inv = 1.0 - ss
        spine = (inv[:, None] ** 2) * p0 + (2.0 * inv[:, None] * ss[:, None]) * waist + (ss[:, None] ** 2) * p2

        # Compute tangent frame along Bezier
        tang = np.zeros_like(spine)
        tang[1:-1] = spine[2:] - spine[:-2]
        tang[0] = spine[1] - spine[0]
        tang[-1] = spine[-1] - spine[-2]
        tang /= np.maximum(np.linalg.norm(tang, axis=-1, keepdims=True), 1e-6)

        ref = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        b1 = np.cross(tang, ref)
        b1 /= np.maximum(np.linalg.norm(b1, axis=-1, keepdims=True), 1e-6)
        b2 = np.cross(tang, b1)

        angles = np.linspace(0.0, 2.0 * math.pi, nt, dtype=np.float32)
        pts = np.zeros((ns, nt, 3), dtype=np.float32)
        uvs = np.zeros((ns, nt, 2), dtype=np.float32)
        meta = np.zeros((ns, nt, 2), dtype=np.float32)

        delay = PHASE_0_END + 0.01 if spec.is_hero else max(PHASE_0_END + 0.02, spec.delay - 0.04)
        for i in range(ns):
            r_cur = radius * (1.0 - 0.25 * ss[i])
            for j, ang in enumerate(angles):
                pts[i, j] = spine[i] + r_cur * (math.cos(ang) * b1[i] + math.sin(ang) * b2[i])
                uvs[i, j] = (j / (nt - 1), ss[i])
                meta[i, j] = (delay, ss[i])

        meshes.append(_grid_to_triangles(pts, uvs, meta, wrap_u=True))

    return _merge_meshes(meshes)


def build_leaves_mesh() -> Tuple[np.ndarray, np.ndarray]:
    """18 curved, translucent pointed foliage leaves fanning out around the bouquet in Phase 1."""
    meshes = []
    nu, nv = 7, 11
    us = np.linspace(-1.0, 1.0, nu, dtype=np.float32)
    vs = np.linspace(0.0, 1.0, nv, dtype=np.float32)
    uu, vv = np.meshgrid(us, vs)

    angles = np.linspace(-2.65, 2.65, 18)
    for i, ang in enumerate(angles):
        r_base = 0.72 + 0.34 * ((i % 3) * 0.5)
        y_base = -0.18 + 0.52 * math.cos(ang * 0.55)
        z_base = -0.22 - 0.38 * abs(math.sin(ang * 0.5))

        length = 0.88 + 0.26 * (((i * 7) % 3) * 0.5)
        width = 0.28 + 0.06 * (i % 2)
        delay = PHASE_0_END + 0.01 + (i / len(angles)) * 0.14

        # Pointed botanical leaf silhouette (clamp sin >= 0 to avoid NaN at vv=1.0)
        leaf_profile = (np.maximum(0.0, np.sin(vv * math.pi)) ** 0.85) * (1.0 - 0.25 * vv)
        lx = uu * leaf_profile * width
        ly = vv * length
        # Natural midrib fold + graceful outward arch
        lz = -0.22 * (vv ** 2) * length + 0.06 * np.abs(uu) * leaf_profile

        local = np.stack([lx, ly, lz], axis=-1)
        R = rotation_matrix_xyz(-0.42 - 0.22 * (i % 2), ang * 0.88, math.sin(ang) * 0.42)
        world = (local @ R.T) + np.array([math.sin(ang) * r_base, y_base, z_base], dtype=np.float32)

        uvs = np.stack([(uu + 1.0) * 0.5, vv], axis=-1)
        meta = np.stack([np.full_like(uu, delay), vv], axis=-1)
        meshes.append(_grid_to_triangles(world, uvs, meta, wrap_u=False))

    return _merge_meshes(meshes)


# ---------------------------------------------------------------------------
# 4. Frosted Translucent V-Cone Wrap Mesh
# ---------------------------------------------------------------------------
def build_cone_wrap_mesh() -> Tuple[np.ndarray, np.ndarray]:
    """Pleated translucent V-cone bouquet wrap extruding upward in Phase 1."""
    nh, nt = 32, 72
    hs = np.linspace(0.0, 1.0, nh, dtype=np.float32)
    ts = np.linspace(0.0, 2.0 * math.pi, nt, dtype=np.float32)
    tt, hh = np.meshgrid(ts, hs)  # (nh, nt)

    pleat = 0.065 * np.sin(tt * 9.0) * (hh ** 1.15)
    back_flare = np.clip(-np.cos(tt), 0.0, 1.0) * 0.68 * (hh ** 1.35)
    front_dip = np.clip(np.cos(tt), 0.0, 1.0) * 0.24 * (hh ** 1.25)

    radius = 0.15 + 1.34 * (hh ** 1.06) + pleat
    y = -2.52 + 2.74 * hh + back_flare - front_dip
    x = radius * np.sin(tt)
    z = radius * np.cos(tt) * 0.82 - 0.12

    pts = np.stack([x, y, z], axis=-1)
    uvs = np.stack([tt / (2.0 * math.pi), hh], axis=-1)
    meta = np.stack([hh, np.where(hh > 0.94, 1.0, 0.0).astype(np.float32)], axis=-1)
    return _grid_to_triangles(pts, uvs, meta, wrap_u=True)


# ---------------------------------------------------------------------------
# 5. Satin Ribbon Waistband + 3D Double-Loop Bow + Flowing Tails
# ---------------------------------------------------------------------------
def build_ribbon_bow_mesh() -> Tuple[np.ndarray, np.ndarray]:
    """Smooth 3D satin ribbon waistband, figure-eight bow loops, knot, and flowing tails."""
    meshes = []

    # Waistband around cone neck
    nt, nv = 64, 5
    ts = np.linspace(0.0, 2.0 * math.pi, nt, dtype=np.float32)
    vs = np.linspace(-0.10, 0.10, nv, dtype=np.float32)
    tt, vv = np.meshgrid(ts, vs)  # (nv, nt)
    r = 0.75 + 0.03 * np.abs(vv)
    pts = np.stack([r * np.sin(tt), -1.26 + vv, r * np.cos(tt) * 0.85 - 0.08], axis=-1)
    uvs = np.stack([tt / (2.0 * math.pi), (vv + 0.10) / 0.20], axis=-1)
    # meta.x = 0.0 (waistband), meta.y = shimmer coordinate
    meta = np.stack([np.zeros_like(tt), tt / (2.0 * math.pi)], axis=-1)
    meshes.append(_grid_to_triangles(pts, uvs, meta, wrap_u=True))

    # Left & Right Bow Loops
    ns, nw = 48, 5
    ss = np.linspace(0.0, 2.0 * math.pi, ns, dtype=np.float32)
    ws = np.linspace(-0.085, 0.085, nw, dtype=np.float32)
    s_grid, w_grid = np.meshgrid(ss, ws)  # (nw, ns)
    for side in (-1.0, 1.0):
        sin_half = np.maximum(0.0, np.sin(s_grid * 0.5))
        lx = side * (0.04 + 0.62 * (sin_half ** 1.15))
        ly = -1.26 + 0.28 * np.sin(s_grid) + w_grid
        lz = 0.60 + 0.18 * sin_half - 0.09 * np.cos(s_grid)
        pts = np.stack([lx, ly, lz], axis=-1)
        u_coord = s_grid / (2.0 * math.pi)
        uvs = np.stack([u_coord, (w_grid + 0.085) / 0.17], axis=-1)
        meta = np.stack([np.ones_like(s_grid), u_coord], axis=-1)
        meshes.append(_grid_to_triangles(pts, uvs, meta, wrap_u=False))

    # Two Flowing Ribbon Tails
    ns, nw = 30, 5
    ss = np.linspace(0.0, 1.0, ns, dtype=np.float32)
    ws = np.linspace(-0.06, 0.06, nw, dtype=np.float32)
    s_grid, w_grid = np.meshgrid(ss, ws)
    for side in (-1.0, 1.0):
        tx = side * (0.06 + 0.36 * s_grid + 0.08 * np.sin(s_grid * 5.2)) + w_grid
        ty = -1.28 - 0.98 * s_grid
        tz = 0.60 + 0.10 * np.sin(s_grid * 3.4) - 0.05 * s_grid
        pts = np.stack([tx, ty, tz], axis=-1)
        uvs = np.stack([s_grid, (w_grid + 0.06) / 0.12], axis=-1)
        meta = np.stack([np.ones_like(s_grid), s_grid], axis=-1)
        meshes.append(_grid_to_triangles(pts, uvs, meta, wrap_u=False))

    return _merge_meshes(meshes)


# ---------------------------------------------------------------------------
# 6. 3D Gift Tag Card + String (Textured Quad)
# ---------------------------------------------------------------------------
def build_tag_card_mesh() -> Tuple[np.ndarray, np.ndarray]:
    """Local-space gift tag quad + string hanging from (0, 0, 0)."""
    # Card dimensions
    w, h = 0.86, 0.34
    y_top, y_bot = -0.34, -0.34 - h

    # Vertex format: pos3, uv2 (card UV in [0,1]; string uses uv=(-1,-1))
    verts = np.array([
        # String (thin vertical ribbon)
        [-0.008, 0.0,   0.0, -1.0, -1.0],
        [ 0.008, 0.0,   0.0, -1.0, -1.0],
        [-0.008, y_top, 0.0, -1.0, -1.0],
        [ 0.008, y_top, 0.0, -1.0, -1.0],
        # Tag card quad
        [-w * 0.5, y_top, 0.0, 0.0, 0.0],
        [ w * 0.5, y_top, 0.0, 1.0, 0.0],
        [-w * 0.5, y_bot, 0.0, 0.0, 1.0],
        [ w * 0.5, y_bot, 0.0, 1.0, 1.0],
    ], dtype=np.float32)

    indices = np.array([
        0, 2, 1,  1, 2, 3,
        4, 6, 5,  5, 6, 7,
    ], dtype=np.uint32)
    return verts, indices


# ---------------------------------------------------------------------------
# 7. 110,000+ Luminous Particle Grains (GPU Point Sprites)
# ---------------------------------------------------------------------------
def build_luminous_particles(roses: List[RoseSpec], seed: int = 20260420) -> np.ndarray:
    """
    Build a rich GPU particle buffer of ~110,000 luminous light grains:
      - Kind 0 (72,000): Rose petal shimmer & inner core light grains bound to each rose's bloom
      - Kind 1 (24,000): Frosted cone & ribbon edge sparkle grains
      - Kind 2 (10,000): Orbiting & wind-drifting glowing petal embers (seamless Phase 4 loop)
      - Kind 3 ( 4,000): Deep-space ambient bokeh dust motes / subtle stars

    Per-particle layout (12 floats):
      pos(3), aux(3), params(4) = (kind, delay, duration, phase), extra(2) = (size, color_mix)
    """
    rng = np.random.default_rng(seed)
    chunks = []

    # --- Kind 0: 72,000 Rose Light Grains (6,000 per rose) ---
    per_rose = 6000
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    for spec in roses:
        ring = rng.uniform(0.0, 1.0, per_rose).astype(np.float32) ** 0.85
        petal_idx = rng.integers(0, 34, per_rose)
        ang = (petal_idx * golden_angle + rng.uniform(-0.22, 0.22, per_rose)).astype(np.float32)
        v = rng.uniform(0.08, 1.0, per_rose).astype(np.float32)

        bud_f = 0.62 if spec.is_bud else 1.0
        r = (0.06 + 0.58 * (ring ** 0.9) * (0.35 + 0.65 * v)) * bud_f * spec.scale
        y = (0.12 + 0.54 * v * (0.75 + 0.35 * (1.0 - ring)) - 0.16 * ring) * spec.scale
        lx = r * np.cos(ang)
        lz = r * np.sin(ang)

        R = rotation_matrix_xyz(*spec.rot)
        local = np.stack([lx, y, lz], axis=-1)
        world = (local @ R.T) + np.array(spec.pos, dtype=np.float32)

        # Outward drift direction for gentle bloom sparkle
        aux = (local / np.maximum(np.linalg.norm(local, axis=-1, keepdims=True), 1e-4)) @ R.T
        kind = np.zeros(per_rose, dtype=np.float32)
        delay = np.full(per_rose, spec.delay, dtype=np.float32) + ring * spec.duration * 0.35
        dur = np.full(per_rose, spec.duration, dtype=np.float32)
        phase = rng.uniform(0.0, 2.0 * math.pi, per_rose).astype(np.float32)
        size = rng.uniform(1.6, 4.4, per_rose).astype(np.float32) * (1.25 - 0.45 * ring)
        color_mix = np.clip(1.0 - ring * 1.15 + 0.35 * v, 0.0, 1.0).astype(np.float32)

        chunks.append(np.column_stack([world, aux, kind, delay, dur, phase, size, color_mix]))

    # --- Kind 1: 24,000 Cone & Ribbon Shimmer Grains ---
    n_wrap = 24000
    h = rng.uniform(0.02, 1.0, n_wrap).astype(np.float32)
    theta = rng.uniform(0.0, 2.0 * math.pi, n_wrap).astype(np.float32)
    pleat = 0.065 * np.sin(theta * 9.0) * (h ** 1.15)
    back_flare = np.clip(-np.cos(theta), 0.0, 1.0) * 0.68 * (h ** 1.35)
    front_dip = np.clip(np.cos(theta), 0.0, 1.0) * 0.24 * (h ** 1.25)
    rad = 0.16 + 1.34 * (h ** 1.06) + pleat
    wx = rad * np.sin(theta)
    wy = -2.52 + 2.74 * h + back_flare - front_dip
    wz = rad * np.cos(theta) * 0.82 - 0.12
    pos = np.stack([wx, wy, wz], axis=-1)
    aux = np.stack([np.sin(theta), np.full(n_wrap, 0.2, dtype=np.float32), np.cos(theta)], axis=-1)
    kind = np.ones(n_wrap, dtype=np.float32)
    delay = (PHASE_0_END + 0.02 + h * (PHASE_1_END - PHASE_0_END)).astype(np.float32)
    dur = np.full(n_wrap, 0.08, dtype=np.float32)
    phase = rng.uniform(0.0, 2.0 * math.pi, n_wrap).astype(np.float32)
    size = rng.uniform(1.2, 3.2, n_wrap).astype(np.float32) * np.where(h > 0.92, 1.45, 1.0)
    color_mix = np.where(h > 0.92, 0.95, 0.35 + 0.35 * h).astype(np.float32)
    chunks.append(np.column_stack([pos, aux, kind, delay, dur, phase, size, color_mix]))

    # --- Kind 2: 10,000 Orbiting / Drifting Petal Embers ---
    n_drift = 10000
    a0 = rng.uniform(0.0, 2.0 * math.pi, n_drift).astype(np.float32)
    rad = rng.uniform(1.35, 3.10, n_drift).astype(np.float32)
    y0 = rng.uniform(-2.1, 2.4, n_drift).astype(np.float32)
    pos = np.stack([a0, rad, y0], axis=-1)  # Orbital cylindrical params decoded in vertex shader
    cycles = rng.choice([-2.0, -1.0, 1.0, 2.0], n_drift).astype(np.float32)
    wind_amp = rng.uniform(0.18, 0.65, n_drift).astype(np.float32)
    bob_amp = rng.uniform(0.12, 0.42, n_drift).astype(np.float32)
    aux = np.stack([cycles, wind_amp, bob_amp], axis=-1)
    kind = np.full(n_drift, 2.0, dtype=np.float32)
    delay = rng.uniform(PHASE_0_END, PHASE_2_END, n_drift).astype(np.float32)
    dur = np.full(n_drift, 0.12, dtype=np.float32)
    phase = rng.uniform(0.0, 2.0 * math.pi, n_drift).astype(np.float32)
    size = rng.uniform(1.8, 5.2, n_drift).astype(np.float32)
    color_mix = rng.uniform(0.2, 1.0, n_drift).astype(np.float32)
    chunks.append(np.column_stack([pos, aux, kind, delay, dur, phase, size, color_mix]))

    # --- Kind 3: 4,000 Ambient Dust Motes / Bokeh Stars ---
    n_dust = 4000
    pos = np.stack([
        rng.uniform(-4.5, 4.5, n_dust),
        rng.uniform(-4.2, 4.2, n_dust),
        rng.uniform(-5.5, 2.8, n_dust),
    ], axis=-1).astype(np.float32)
    aux = np.stack([
        rng.uniform(0.08, 0.30, n_dust),
        rng.integers(1, 3, n_dust).astype(np.float32),
        rng.uniform(0.0, 2.0 * math.pi, n_dust),
    ], axis=-1).astype(np.float32)
    kind = np.full(n_dust, 3.0, dtype=np.float32)
    delay = np.zeros(n_dust, dtype=np.float32)
    dur = np.full(n_dust, 0.05, dtype=np.float32)
    phase = rng.uniform(0.0, 2.0 * math.pi, n_dust).astype(np.float32)
    size = rng.uniform(1.4, 5.5, n_dust).astype(np.float32)
    color_mix = rng.uniform(0.1, 1.0, n_dust).astype(np.float32)
    chunks.append(np.column_stack([pos, aux, kind, delay, dur, phase, size, color_mix]))

    return np.concatenate(chunks, axis=0).astype(np.float32)
