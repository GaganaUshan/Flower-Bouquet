"""Procedural 3D point-cloud geometry and deterministic timeline choreography for the bouquet."""

from dataclasses import dataclass
from typing import Dict, List, Tuple
import math
import numpy as np

from config import Theme, PHASE_0_END, PHASE_1_END, PHASE_2_END, PHASE_3_END


# ---------------------------------------------------------------------------
# Easing & Math Helpers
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


def lerp_rgb(c0: Tuple[int, int, int], c1: Tuple[int, int, int], t: np.ndarray) -> np.ndarray:
    t_clamped = np.clip(t, 0.0, 1.0)[..., None]
    a = np.array(c0, dtype=np.float32)
    b = np.array(c1, dtype=np.float32)
    return a + (b - a) * t_clamped


def rotation_matrix_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    return (Rz @ Ry @ Rx).astype(np.float32)


# ---------------------------------------------------------------------------
# Point Cloud Container
# ---------------------------------------------------------------------------
@dataclass
class PointCloud:
    positions: np.ndarray   # (N, 3) float32
    colors: np.ndarray      # (N, 3) float32 in [0, 255]
    luminance: np.ndarray   # (N,) float32 in [0, 1]
    glow: np.ndarray        # (N,) float32 in [0, 1]
    char_override: np.ndarray  # (N,) int32, -1 means use luminance ramp, else ASCII ord


def concat_clouds(clouds: List[PointCloud]) -> PointCloud:
    valid = [c for c in clouds if c.positions.shape[0] > 0]
    if not valid:
        return PointCloud(
            positions=np.zeros((0, 3), dtype=np.float32),
            colors=np.zeros((0, 3), dtype=np.float32),
            luminance=np.zeros((0,), dtype=np.float32),
            glow=np.zeros((0,), dtype=np.float32),
            char_override=np.zeros((0,), dtype=np.int32),
        )
    return PointCloud(
        positions=np.concatenate([c.positions for c in valid], axis=0),
        colors=np.concatenate([c.colors for c in valid], axis=0),
        luminance=np.concatenate([c.luminance for c in valid], axis=0),
        glow=np.concatenate([c.glow for c in valid], axis=0),
        char_override=np.concatenate([c.char_override for c in valid], axis=0),
    )


# ---------------------------------------------------------------------------
# Rose Specification & Precomputed Parametric Templates
# ---------------------------------------------------------------------------
@dataclass
class RoseSpec:
    name: str
    pos: Tuple[float, float, float]       # Final bouquet position (x, y, z)
    rot: Tuple[float, float, float]       # Orientation (rx, ry, rz) in radians
    scale: float
    delay: float                          # Normalized t when bloom begins
    duration: float                       # Normalized t span to reach full bloom
    color_shift: float                    # Subtle hue/luminance shift [-0.15, 0.15]
    sway_phase: float
    sway_amp: float
    is_hero: bool = False
    is_bud: bool = False


class BouquetScene:
    """Deterministic procedural 3D bouquet scene with phase-driven animation."""

    def __init__(self, theme: Theme, tag_text: str, seed: int = 20260420) -> None:
        self.theme = theme
        self.tag_text = tag_text
        self.rng = np.random.default_rng(seed)

        # Precompute reusable unit templates for high-speed per-frame evaluation
        self._rose_template = self._build_rose_template(n_petals=28, pts_per_petal=34)
        self._bud_template = self._build_rose_template(n_petals=14, pts_per_petal=24)
        self._roses: List[RoseSpec] = self._build_rose_specs()
        self._leaves = self._build_leaf_specs()
        self._dust = self._build_ambient_dust(count=150)
        self._drifting_petals = self._build_drifting_petals(count=46)
        self._cone_template = self._build_cone_template()
        self._ribbon_waist = self._build_ribbon_waist_template()
        self._bow_loops = self._build_bow_template()
        self._tag_template = self._build_tag_template(tag_text)

    # -----------------------------------------------------------------------
    # Template Builders (Called Once)
    # -----------------------------------------------------------------------
    def _build_rose_template(self, n_petals: int, pts_per_petal: int) -> Dict[str, np.ndarray]:
        """Parametric Fibonacci-spiral rose petal cloud with per-petal unfurl metadata."""
        golden_angle = math.pi * (3.0 - math.sqrt(5.0))
        u_list, v_list, p_idx_list, angle_list, ring_list = [], [], [], [], []

        for p in range(n_petals):
            ring = p / max(1, n_petals - 1)  # 0 = inner cup, 1 = outer rim
            theta = p * golden_angle
            # Parametric grid on each cupped petal (u along width [-1,1], v along length [0,1])
            nu = 6
            nv = max(4, pts_per_petal // nu)
            us = np.linspace(-1.0, 1.0, nu, dtype=np.float32)
            vs = np.linspace(0.12, 1.0, nv, dtype=np.float32)
            uu, vv = np.meshgrid(us, vs)
            u_flat = uu.ravel()
            v_flat = vv.ravel()
            # Shape petal into rounded heart/teardrop outline
            width_profile = np.sin(v_flat * math.pi * 0.88) * (0.7 + 0.3 * v_flat)
            keep = np.abs(u_flat) <= np.maximum(0.28, width_profile)
            u_flat = u_flat[keep]
            v_flat = v_flat[keep]

            u_list.append(u_flat)
            v_list.append(v_flat)
            p_idx_list.append(np.full_like(u_flat, p, dtype=np.float32))
            angle_list.append(np.full_like(u_flat, theta, dtype=np.float32))
            ring_list.append(np.full_like(u_flat, ring, dtype=np.float32))

        return {
            "u": np.concatenate(u_list),
            "v": np.concatenate(v_list),
            "angle": np.concatenate(angle_list),
            "ring": np.concatenate(ring_list),
        }

    def _build_rose_specs(self) -> List[RoseSpec]:
        """Define hero rose, 6 secondary flank roses/buds, and 5 upper/rear crown roses."""
        specs: List[RoseSpec] = [
            # Phase 0: Hero rose
            RoseSpec(
                name="hero",
                pos=(0.0, 0.72, 0.34),
                rot=(0.30, 0.0, 0.0),
                scale=0.66,
                delay=0.0,
                duration=0.14,
                color_shift=0.06,
                sway_phase=0.0,
                sway_amp=0.018,
                is_hero=True,
            ),
            # Phase 2 (4.0s-8.0s -> t in [0.267, 0.533]): Secondary flank roses & buds
            # Staggered with 0.6s-1.2s (0.04-0.08) phase offsets
            RoseSpec(
                name="flank_l1",
                pos=(-0.78, 0.56, 0.22),
                rot=(0.24, -0.34, 0.26),
                scale=0.54,
                delay=0.265,
                duration=0.13,
                color_shift=-0.04,
                sway_phase=1.1,
                sway_amp=0.024,
            ),
            RoseSpec(
                name="flank_r1",
                pos=(0.80, 0.58, 0.20),
                rot=(0.24, 0.36, -0.25),
                scale=0.55,
                delay=0.310,
                duration=0.13,
                color_shift=0.03,
                sway_phase=2.4,
                sway_amp=0.024,
            ),
            RoseSpec(
                name="flank_l2",
                pos=(-1.22, 0.22, -0.05),
                rot=(0.18, -0.52, 0.42),
                scale=0.46,
                delay=0.365,
                duration=0.12,
                color_shift=-0.08,
                sway_phase=3.7,
                sway_amp=0.028,
            ),
            RoseSpec(
                name="flank_r2",
                pos=(1.20, 0.20, -0.08),
                rot=(0.20, 0.50, -0.40),
                scale=0.46,
                delay=0.415,
                duration=0.12,
                color_shift=-0.02,
                sway_phase=4.6,
                sway_amp=0.028,
            ),
            RoseSpec(
                name="bud_l",
                pos=(-0.56, 0.08, 0.52),
                rot=(0.45, -0.22, 0.16),
                scale=0.40,
                delay=0.455,
                duration=0.11,
                color_shift=0.08,
                sway_phase=5.2,
                sway_amp=0.022,
                is_bud=True,
            ),
            RoseSpec(
                name="bud_r",
                pos=(0.58, 0.06, 0.50),
                rot=(0.44, 0.24, -0.18),
                scale=0.40,
                delay=0.495,
                duration=0.11,
                color_shift=-0.06,
                sway_phase=0.8,
                sway_amp=0.022,
                is_bud=True,
            ),
            # Phase 3 (8.0s-12.0s -> t in [0.533, 0.80]): Upper & rear crown roses
            RoseSpec(
                name="crown_center",
                pos=(0.02, 1.38, -0.16),
                rot=(0.12, 0.04, 0.0),
                scale=0.58,
                delay=0.535,
                duration=0.14,
                color_shift=0.05,
                sway_phase=1.8,
                sway_amp=0.026,
            ),
            RoseSpec(
                name="crown_l",
                pos=(-0.68, 1.18, -0.26),
                rot=(0.14, -0.32, 0.22),
                scale=0.52,
                delay=0.585,
                duration=0.13,
                color_shift=-0.05,
                sway_phase=2.9,
                sway_amp=0.028,
            ),
            RoseSpec(
                name="crown_r",
                pos=(0.72, 1.16, -0.24),
                rot=(0.14, 0.30, -0.20),
                scale=0.52,
                delay=0.630,
                duration=0.13,
                color_shift=0.02,
                sway_phase=4.1,
                sway_amp=0.028,
            ),
            RoseSpec(
                name="rear_l",
                pos=(-1.12, 0.80, -0.45),
                rot=(0.08, -0.46, 0.34),
                scale=0.45,
                delay=0.675,
                duration=0.12,
                color_shift=-0.10,
                sway_phase=5.5,
                sway_amp=0.030,
            ),
            RoseSpec(
                name="rear_r",
                pos=(1.12, 0.78, -0.44),
                rot=(0.08, 0.44, -0.32),
                scale=0.45,
                delay=0.710,
                duration=0.12,
                color_shift=-0.07,
                sway_phase=0.4,
                sway_amp=0.030,
            ),
        ]
        return specs

    def _build_leaf_specs(self) -> List[Dict[str, float]]:
        """Staggered foliage leaf clusters around the bouquet perimeter."""
        leaves = []
        angles = np.linspace(-2.5, 2.5, 16)
        for i, ang in enumerate(angles):
            r_base = 0.75 + 0.35 * (i % 3) * 0.5
            y_base = -0.15 + 0.55 * math.cos(ang * 0.55)
            z_base = -0.25 - 0.35 * abs(math.sin(ang * 0.5))
            leaves.append({
                "x": math.sin(ang) * r_base,
                "y": y_base,
                "z": z_base,
                "yaw": ang * 0.85,
                "pitch": -0.35 - 0.25 * (i % 2),
                "roll": math.sin(ang) * 0.45,
                "length": 0.72 + 0.22 * ((i * 7) % 3) * 0.5,
                "width": 0.24 + 0.06 * (i % 2),
                "delay": PHASE_0_END + 0.01 + (i / len(angles)) * 0.14,
                "phase": float(i * 0.65),
            })
        return leaves

    def _build_cone_template(self) -> Dict[str, np.ndarray]:
        """V-cone paper/mesh wrap extruding around the stems."""
        # Parametric cone from bottom apex (y=-2.55) up to flared collar (y=0.35)
        nh = 34
        nt = 46
        hs = np.linspace(0.0, 1.0, nh, dtype=np.float32)
        ts = np.linspace(0.0, 2.0 * math.pi, nt, endpoint=False, dtype=np.float32)
        hh, tt = np.meshgrid(hs, ts)
        h_flat = hh.ravel()
        t_flat = tt.ravel()

        # Subtle crinkled paper pleats and higher back collar
        pleat = 0.045 * np.sin(t_flat * 7.0) * h_flat
        back_flare = np.clip(-np.cos(t_flat), 0.0, 1.0) * 0.58 * (h_flat ** 1.4)
        front_dip = np.clip(np.cos(t_flat), 0.0, 1.0) * 0.22 * (h_flat ** 1.3)

        radius = 0.16 + 1.28 * (h_flat ** 1.08) + pleat
        y = -2.48 + 2.65 * h_flat + back_flare - front_dip
        x = radius * np.sin(t_flat)
        z = radius * np.cos(t_flat) * 0.82 - 0.12

        # Keep a crisp woven/mesh look by keeping diagonal grid lines + top rim
        rim = h_flat > 0.94
        mesh = ((np.round(h_flat * 33).astype(int) + np.round(t_flat * 7.3).astype(int)) % 2 == 0)
        keep = rim | mesh
        return {
            "x": x[keep],
            "y": y[keep],
            "z": z[keep],
            "h": h_flat[keep],
            "theta": t_flat[keep],
            "is_rim": rim[keep],
        }

    def _build_ribbon_waist_template(self) -> Dict[str, np.ndarray]:
        """Waistband ribbon wrapping around the V-cone neck."""
        nt = 64
        nv = 5
        ts = np.linspace(0.0, 2.0 * math.pi, nt, endpoint=False, dtype=np.float32)
        vs = np.linspace(-0.09, 0.09, nv, dtype=np.float32)
        tt, vv = np.meshgrid(ts, vs)
        t_flat = tt.ravel()
        v_flat = vv.ravel()
        y_center = -1.25
        r = 0.72 + 0.04 * np.abs(v_flat)
        x = r * np.sin(t_flat)
        z = r * np.cos(t_flat) * 0.85 - 0.08
        y = y_center + v_flat
        return {"x": x, "y": y, "z": z, "t": t_flat / (2.0 * math.pi)}

    def _build_bow_template(self) -> Dict[str, np.ndarray]:
        """Double-loop ribbon bow + two flowing tails at the front of the waist."""
        xs, ys, zs, us = [], [], [], []

        # Left and right figure-eight loops
        for side in (-1.0, 1.0):
            s_vals = np.linspace(0.0, 2.0 * math.pi, 52, dtype=np.float32)
            w_vals = np.linspace(-0.06, 0.06, 4, dtype=np.float32)
            ss, ww = np.meshgrid(s_vals, w_vals)
            s = ss.ravel()
            w = ww.ravel()
            lx = side * (0.06 + 0.56 * np.maximum(0.0, np.sin(s * 0.5)) ** 1.25)
            ly = -1.24 + 0.24 * np.sin(s) + w
            lz = 0.58 + 0.16 * np.sin(s * 0.5) - 0.08 * np.cos(s)
            xs.append(lx)
            ys.append(ly)
            zs.append(lz)
            us.append(np.linspace(0.0, 1.0, lx.size, dtype=np.float32))

        # Two trailing ribbon tails
        for side in (-1.0, 1.0):
            s_vals = np.linspace(0.0, 1.0, 32, dtype=np.float32)
            w_vals = np.linspace(-0.045, 0.045, 3, dtype=np.float32)
            ss, ww = np.meshgrid(s_vals, w_vals)
            s = ss.ravel()
            w = ww.ravel()
            tx = side * (0.06 + 0.34 * s + 0.07 * np.sin(s * 5.0)) + w
            ty = -1.26 - 0.92 * s
            tz = 0.58 + 0.08 * np.sin(s * 3.2) - 0.06 * s
            xs.append(tx)
            ys.append(ty)
            zs.append(tz)
            us.append(s)

        # Center knot
        ku = np.linspace(-0.10, 0.10, 5, dtype=np.float32)
        kv = np.linspace(-0.09, 0.09, 5, dtype=np.float32)
        kuu, kvv = np.meshgrid(ku, kv)
        xs.append(kuu.ravel())
        ys.append(-1.24 + kvv.ravel())
        zs.append(np.full(kuu.size, 0.66, dtype=np.float32))
        us.append(np.full(kuu.size, 0.5, dtype=np.float32))

        return {
            "x": np.concatenate(xs),
            "y": np.concatenate(ys),
            "z": np.concatenate(zs),
            "u": np.concatenate(us),
        }

    def _build_tag_template(self, text: str) -> Dict[str, np.ndarray]:
        """Gift tag card with border and explicit ASCII text points."""
        label = text.strip() or "for you"
        card_w = max(0.76, 0.105 * len(label) + 0.24)
        card_h = 0.34

        xs, ys, zs, is_border, chars = [], [], [], [], []

        # String from knot (0, 0, 0) down to tag top (0, -0.34, 0)
        for s in np.linspace(0.0, 0.34, 9, dtype=np.float32):
            xs.append(0.0)
            ys.append(-float(s))
            zs.append(0.0)
            is_border.append(1)
            chars.append(ord("|"))

        # Card interior & border
        nx = max(14, len(label) + 4)
        ny = 5
        for iy, y_local in enumerate(np.linspace(-0.36, -0.36 - card_h, ny)):
            for ix, x_local in enumerate(np.linspace(-card_w * 0.5, card_w * 0.5, nx)):
                border = (ix == 0 or ix == nx - 1 or iy == 0 or iy == ny - 1)
                if border:
                    xs.append(float(x_local))
                    ys.append(float(y_local))
                    zs.append(0.0)
                    is_border.append(1)
                    if (ix == 0 or ix == nx - 1) and (iy == 0 or iy == ny - 1):
                        chars.append(ord("+"))
                    elif iy == 0 or iy == ny - 1:
                        chars.append(ord("-"))
                    else:
                        chars.append(ord("|"))
                else:
                    # Subtle dark card fill so background doesn't bleed through text
                    xs.append(float(x_local))
                    ys.append(float(y_local))
                    zs.append(-0.01)
                    is_border.append(0)
                    chars.append(ord("."))

        # Centered label characters in front of card
        text_y = -0.36 - card_h * 0.5
        step_x = min(0.092, (card_w - 0.16) / max(1, len(label)))
        start_x = -0.5 * (len(label) - 1) * step_x
        for idx, ch in enumerate(label):
            if ch == " ":
                continue
            xs.append(start_x + idx * step_x)
            ys.append(text_y)
            zs.append(0.025)
            is_border.append(2)
            chars.append(ord(ch))

        return {
            "x": np.array(xs, dtype=np.float32),
            "y": np.array(ys, dtype=np.float32),
            "z": np.array(zs, dtype=np.float32),
            "kind": np.array(is_border, dtype=np.int32),
            "chars": np.array(chars, dtype=np.int32),
        }

    def _build_ambient_dust(self, count: int) -> Dict[str, np.ndarray]:
        return {
            "x": self.rng.uniform(-2.6, 2.6, count).astype(np.float32),
            "y": self.rng.uniform(-2.6, 2.5, count).astype(np.float32),
            "z": self.rng.uniform(-2.0, 2.0, count).astype(np.float32),
            "phase": self.rng.uniform(0.0, 2.0 * math.pi, count).astype(np.float32),
            "speed": self.rng.integers(1, 3, count).astype(np.float32),  # Integer cycles for seamless loop
            "radius": self.rng.uniform(0.08, 0.25, count).astype(np.float32),
        }

    def _build_drifting_petals(self, count: int) -> Dict[str, np.ndarray]:
        """Orbiting and drifting petals with integer harmonic cycles so Phase 4 loops cleanly."""
        return {
            "angle0": self.rng.uniform(0.0, 2.0 * math.pi, count).astype(np.float32),
            "radius": self.rng.uniform(1.45, 2.55, count).astype(np.float32),
            "y0": self.rng.uniform(-1.6, 1.9, count).astype(np.float32),
            "orbit_cycles": self.rng.choice([-1.0, 1.0, 2.0], count).astype(np.float32),
            "bob_phase": self.rng.uniform(0.0, 2.0 * math.pi, count).astype(np.float32),
            "wind_amp": self.rng.uniform(0.20, 0.55, count).astype(np.float32),
            "delay": self.rng.uniform(PHASE_0_END, PHASE_1_END + 0.12, count).astype(np.float32),
        }

    # -----------------------------------------------------------------------
    # Camera Choreography
    # -----------------------------------------------------------------------
    def get_camera(self, t: float) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Return (camera_pos, look_at, fov_scale) for normalized time t in [0, 1].
        Phase 0: Tight framing on hero rose.
        Phase 1: Smooth pull-back to reveal cone & full silhouette.
        Phase 2-3: Gentle framing adjustment and slow parallax drift.
        Phase 4: Seamless breathing parallax hold.
        """
        pull = smootherstep(PHASE_0_END, PHASE_1_END + 0.05, t)
        settle = smoothstep(PHASE_2_END, PHASE_3_END, t)

        # Parallax drift (integer harmonic over full loop / phase 4 calm sway)
        drift_weight = smoothstep(PHASE_1_END, PHASE_3_END, t)
        angle = 2.0 * math.pi * t
        cam_x = drift_weight * 0.36 * math.sin(angle * 2.0)
        cam_y = (0.72 * (1.0 - pull) + (-0.18) * pull) + drift_weight * 0.08 * math.cos(angle * 2.0)
        cam_z = 2.55 * (1.0 - pull) + 5.75 * pull + 0.15 * settle

        look_x = 0.0
        look_y = 0.72 * (1.0 - pull) + (-0.28) * pull
        look_z = 0.15 * (1.0 - pull)

        fov = 1.08 * (1.0 - pull) + 1.02 * pull
        return (
            np.array([cam_x, cam_y, cam_z], dtype=np.float32),
            np.array([look_x, look_y, look_z], dtype=np.float32),
            fov,
        )

    # -----------------------------------------------------------------------
    # Element Generators (Per-Frame)
    # -----------------------------------------------------------------------
    def _eval_rose(self, spec: RoseSpec, t: float, breath: float) -> PointCloud:
        bloom = smoothstep(spec.delay, spec.delay + spec.duration, t)
        if bloom <= 0.002:
            return concat_clouds([])

        tpl = self._bud_template if spec.is_bud else self._rose_template
        u = tpl["u"]
        v = tpl["v"]
        angle = tpl["angle"]
        ring = tpl["ring"]

        # Hero rose starts as a tight spiral core in Phase 0, expanding petal-by-petal
        # Outer rings unfurl slightly after inner rings
        ring_progress = np.clip((bloom * 1.38) - ring * 0.42, 0.0, 1.0)
        ring_progress = ring_progress * ring_progress * (3.0 - 2.0 * ring_progress)

        visible = ring_progress > 0.02
        if not np.any(visible):
            return concat_clouds([])

        u = u[visible]
        v = v[visible]
        angle = angle[visible]
        ring = ring[visible]
        rp = ring_progress[visible]

        # Radial expansion and petal cup curl
        bud_factor = 0.62 if spec.is_bud else 1.0
        open_angle = (0.22 + 0.92 * ring * rp * bud_factor)  # tilt outward from stem axis
        r_base = (0.07 + 0.44 * (ring ** 0.85)) * (0.35 + 0.65 * rp)
        petal_len = (0.22 + 0.46 * ring) * (0.30 + 0.70 * rp)
        petal_w = (0.14 + 0.24 * ring) * (0.45 + 0.55 * rp)

        # Local petal coordinates before rotating by spiral angle
        curl = 0.24 * (v ** 2) * (0.4 + 0.6 * rp) * np.cos(u * 1.2)
        px = u * petal_w
        py = v * petal_len * math.sin(1.15) - curl * 0.25
        pz = r_base + v * petal_len * open_angle - 0.14 * (u ** 2) * (1.0 - 0.4 * ring)

        # Rotate each petal around local Y axis by Fibonacci angle
        ca = np.cos(angle)
        sa = np.sin(angle)
        lx = px * ca + pz * sa
        lz = -px * sa + pz * ca
        ly = py - 0.18 * ring * rp

        # Scale & breathing
        local_scale = spec.scale * (0.28 + 0.72 * bloom) * breath
        pts = np.stack([lx, ly, lz], axis=-1) * local_scale

        # Subtle micro-sway in Phase 3 & 4
        sway_w = smoothstep(PHASE_2_END, PHASE_3_END, t)
        sway_x = sway_w * spec.sway_amp * math.sin(2.0 * math.pi * t * 2.0 + spec.sway_phase)
        sway_z = sway_w * spec.sway_amp * math.cos(2.0 * math.pi * t * 2.0 + spec.sway_phase)

        # Hero rose eases slightly back/up in Phase 1
        pos = np.array(spec.pos, dtype=np.float32)
        if spec.is_hero:
            p1 = smootherstep(PHASE_0_END, PHASE_1_END, t)
            pos = np.array([0.0, 0.72 * (1.0 - p1) + 0.68 * p1, 0.55 * (1.0 - p1) + 0.34 * p1], dtype=np.float32)

        R = rotation_matrix_xyz(spec.rot[0] + sway_x, spec.rot[1], spec.rot[2] + sway_z)
        world_pts = (pts @ R.T) + pos

        # Shading: bright inner core + lit outer petal rim + subtle directional key light
        rim_highlight = np.clip((v - 0.55) / 0.45, 0.0, 1.0) * 0.55
        core_glow = np.clip(1.0 - ring * 2.4, 0.0, 1.0) * (0.7 + 0.3 * math.sin(2.0 * math.pi * t * 3.0 + spec.sway_phase))
        # Soft glow pulse when newly opened (Phase 2/3)
        pulse_t = clamp((t - (spec.delay + spec.duration * 0.6)) / 0.12, 0.0, 1.0)
        open_pulse = math.sin(pulse_t * math.pi) * 0.45 if (0.0 < pulse_t < 1.0) else 0.0

        shade = np.clip(0.28 + 0.42 * v + 0.25 * (1.0 - ring) + rim_highlight + spec.color_shift, 0.08, 1.0)
        # Map shade through 3-stop rose gradient
        c_low = lerp_rgb(self.theme.rose_dark, self.theme.rose_mid, np.clip(shade * 1.6, 0.0, 1.0))
        c_mid = lerp_rgb(self.theme.rose_mid, self.theme.rose_bright, np.clip((shade - 0.45) * 1.8, 0.0, 1.0))
        colors = np.where((shade < 0.55)[..., None], c_low, c_mid)
        colors = lerp_rgb((0, 0, 0), self.theme.rose_core, core_glow * 0.55) + colors * (1.0 - core_glow[..., None] * 0.55)

        glow = np.clip(core_glow * 0.85 + rim_highlight * 0.35 + open_pulse * (1.0 - ring), 0.0, 1.0)
        lum = np.clip(shade * (0.55 + 0.45 * bloom) + open_pulse * 0.2, 0.05, 1.0)

        return PointCloud(
            positions=world_pts.astype(np.float32),
            colors=np.clip(colors, 0.0, 255.0).astype(np.float32),
            luminance=lum.astype(np.float32),
            glow=glow.astype(np.float32),
            char_override=np.full(world_pts.shape[0], -1, dtype=np.int32),
        )

    def _eval_stems(self, t: float) -> PointCloud:
        """Stems grow from focal roses down through the cone waist."""
        xs, ys, zs, lums = [], [], [], []
        waist = np.array([0.0, -1.25, -0.08], dtype=np.float32)

        for spec in self._roses:
            if spec.is_hero:
                # Faint in Phase 0, anchors solidly in Phase 1
                stem_prog = 0.25 * smoothstep(0.02, PHASE_0_END, t) + 0.75 * smoothstep(PHASE_0_END, PHASE_1_END, t)
                alpha_mult = 0.35 + 0.65 * smoothstep(PHASE_0_END, PHASE_1_END, t)
            else:
                stem_prog = smoothstep(spec.delay - 0.05, spec.delay + 0.06, t)
                alpha_mult = stem_prog

            if stem_prog <= 0.02:
                continue

            p0 = np.array(spec.pos, dtype=np.float32)
            p0[1] -= 0.14 * spec.scale
            # Extend below the waist to the bottom of the wrap
            p2 = np.array([-spec.pos[0] * 0.18, -2.35, -0.10 - spec.pos[2] * 0.12], dtype=np.float32)

            n_pts = 26
            ss = np.linspace(0.0, stem_prog, n_pts, dtype=np.float32)
            # Quadratic Bezier through waist
            inv = 1.0 - ss
            pts = (inv[:, None] ** 2) * p0 + (2.0 * inv[:, None] * ss[:, None]) * waist + (ss[:, None] ** 2) * p2

            xs.append(pts[:, 0])
            ys.append(pts[:, 1])
            zs.append(pts[:, 2])
            lums.append(np.full(n_pts, 0.45 * alpha_mult, dtype=np.float32))

        if not xs:
            return concat_clouds([])

        positions = np.stack([np.concatenate(xs), np.concatenate(ys), np.concatenate(zs)], axis=-1)
        lum = np.concatenate(lums)
        colors = lerp_rgb(self.theme.stem_dark, self.theme.stem_light, lum)
        return PointCloud(
            positions=positions.astype(np.float32),
            colors=colors.astype(np.float32),
            luminance=lum.astype(np.float32),
            glow=np.zeros_like(lum, dtype=np.float32),
            char_override=np.full(positions.shape[0], -1, dtype=np.int32),
        )

    def _eval_leaves(self, t: float, breath: float) -> PointCloud:
        """Dark foliage/leaf clusters fanning out in staggered arcs during Phase 1."""
        pos_list, lum_list = [], []
        nu, nv = 5, 10
        us = np.linspace(-1.0, 1.0, nu, dtype=np.float32)
        vs = np.linspace(0.05, 1.0, nv, dtype=np.float32)
        uu, vv = np.meshgrid(us, vs)
        u_base = uu.ravel()
        v_base = vv.ravel()
        profile = np.sin(v_base * math.pi)
        keep = np.abs(u_base) <= np.maximum(0.18, profile)
        u_base = u_base[keep]
        v_base = v_base[keep]

        sway_w = smoothstep(PHASE_2_END, PHASE_3_END, t)
        for leaf in self._leaves:
            prog = smoothstep(leaf["delay"], leaf["delay"] + 0.10, t)
            if prog <= 0.02:
                continue
            length = leaf["length"] * prog * breath
            width = leaf["width"] * prog * breath

            lx = u_base * width
            ly = v_base * length
            lz = -0.12 * (v_base ** 2) * length + 0.05 * (u_base ** 2)
            pts = np.stack([lx, ly, lz], axis=-1)

            sway = sway_w * 0.04 * math.sin(2.0 * math.pi * t * 2.0 + leaf["phase"])
            R = rotation_matrix_xyz(leaf["pitch"] + sway, leaf["yaw"], leaf["roll"])
            world_pts = (pts @ R.T) + np.array([leaf["x"], leaf["y"], leaf["z"]], dtype=np.float32)
            pos_list.append(world_pts)
            # Midrib + tip shading
            l_shade = np.clip(0.24 + 0.35 * (1.0 - np.abs(u_base)) + 0.20 * v_base, 0.12, 0.78) * prog
            lum_list.append(l_shade)

        if not pos_list:
            return concat_clouds([])

        positions = np.concatenate(pos_list, axis=0)
        lum = np.concatenate(lum_list, axis=0)
        colors = lerp_rgb(self.theme.leaf_dark, self.theme.leaf_light, lum)
        return PointCloud(
            positions=positions.astype(np.float32),
            colors=colors.astype(np.float32),
            luminance=lum.astype(np.float32),
            glow=np.zeros_like(lum, dtype=np.float32),
            char_override=np.full(positions.shape[0], -1, dtype=np.int32),
        )

    def _eval_cone_wrap(self, t: float) -> PointCloud:
        """V-cone paper/mesh wrap extruding upward from apex during Phase 1."""
        prog = smootherstep(PHASE_0_END + 0.02, PHASE_1_END + 0.02, t)
        if prog <= 0.01:
            return concat_clouds([])

        h = self._cone_template["h"]
        keep = h <= prog
        if not np.any(keep):
            return concat_clouds([])

        x = self._cone_template["x"][keep]
        y = self._cone_template["y"][keep]
        z = self._cone_template["z"][keep]
        theta = self._cone_template["theta"][keep]
        is_rim = self._cone_template["is_rim"][keep]

        # Subtle directional shading across the cone folds
        facing = 0.5 + 0.5 * np.cos(theta - 0.35)
        shade = np.clip(0.20 + 0.45 * facing + 0.35 * is_rim.astype(np.float32), 0.12, 0.95)
        colors = lerp_rgb(self.theme.wrap_dark, self.theme.wrap_light, shade)
        colors = np.where(is_rim[..., None], np.array(self.theme.wrap_edge, dtype=np.float32), colors)

        lum = np.clip(shade * (0.45 + 0.55 * prog), 0.10, 0.92)
        glow = np.where(is_rim, 0.32, 0.0).astype(np.float32)

        return PointCloud(
            positions=np.stack([x, y, z], axis=-1).astype(np.float32),
            colors=colors.astype(np.float32),
            luminance=lum.astype(np.float32),
            glow=glow,
            char_override=np.full(x.shape[0], -1, dtype=np.int32),
        )

    def _eval_ribbon_and_bow(self, t: float) -> PointCloud:
        """Ribbon waist and bow materialize in Phase 3; shimmer sweeps across in Phase 4."""
        waist_prog = smootherstep(PHASE_2_END + 0.04, PHASE_2_END + 0.16, t)
        bow_prog = smootherstep(PHASE_2_END + 0.10, PHASE_3_END - 0.02, t)
        if waist_prog <= 0.01:
            return concat_clouds([])

        clouds = []

        # Shimmer wave in Phase 4 (12.0s-15.0s -> t in [0.8, 1.0])
        shimmer_active = smoothstep(PHASE_3_END - 0.02, PHASE_3_END + 0.02, t)
        shimmer_pos = ((t - PHASE_3_END) / max(1e-4, 1.0 - PHASE_3_END)) * 2.0  # sweeps twice

        # Waistband
        wt = self._ribbon_waist["t"]
        w_keep = wt <= waist_prog
        if np.any(w_keep):
            wx = self._ribbon_waist["x"][w_keep]
            wy = self._ribbon_waist["y"][w_keep]
            wz = self._ribbon_waist["z"][w_keep]
            # Tighten smoothly as bow forms
            tighten = 1.06 - 0.06 * bow_prog
            pts = np.stack([wx * tighten, wy, wz * tighten], axis=-1)
            shim = shimmer_active * np.exp(-((wt[w_keep] - (shimmer_pos % 1.0)) / 0.12) ** 2)
            shade = np.clip(0.55 + 0.35 * shim, 0.25, 1.0)
            colors = lerp_rgb(self.theme.ribbon_dark, self.theme.ribbon_bright, shade)
            clouds.append(PointCloud(
                positions=pts.astype(np.float32),
                colors=colors.astype(np.float32),
                luminance=shade.astype(np.float32),
                glow=np.clip(0.28 + 0.65 * shim, 0.0, 1.0).astype(np.float32),
                char_override=np.full(pts.shape[0], -1, dtype=np.int32),
            ))

        # Bow loops & tails
        if bow_prog > 0.01:
            bx = self._bow_loops["x"]
            by = self._bow_loops["y"]
            bz = self._bow_loops["z"]
            bu = self._bow_loops["u"]

            # Scale loops out from center knot (0, -1.24, 0.62)
            center = np.array([0.0, -1.24, 0.62], dtype=np.float32)
            raw = np.stack([bx, by, bz], axis=-1)
            pts = center + (raw - center) * (0.20 + 0.80 * bow_prog)

            shim = shimmer_active * np.exp(-((bu - (shimmer_pos % 1.0)) / 0.14) ** 2)
            shade = np.clip(0.62 + 0.38 * shim, 0.35, 1.0)
            colors = lerp_rgb(self.theme.ribbon_mid, self.theme.ribbon_bright, shade)
            clouds.append(PointCloud(
                positions=pts.astype(np.float32),
                colors=colors.astype(np.float32),
                luminance=shade.astype(np.float32),
                glow=np.clip(0.38 + 0.62 * shim, 0.0, 1.0).astype(np.float32),
                char_override=np.full(pts.shape[0], -1, dtype=np.int32),
            ))

        return concat_clouds(clouds)

    def _eval_tag(self, t: float) -> PointCloud:
        """Gift tag swings on a damped pendulum arc in Phase 3 & settles gently in Phase 4."""
        tag_start = PHASE_2_END + 0.12
        prog = smoothstep(tag_start, tag_start + 0.08, t)
        if prog <= 0.01:
            return concat_clouds([])

        dt = max(0.0, t - tag_start)
        # Damped pendulum oscillation settling into subtle breath sway
        pendulum = 0.52 * math.exp(-5.8 * dt) * math.cos(24.0 * dt) + 0.04 * math.sin(2.0 * math.pi * t * 2.0)

        # Anchor tag cleanly to the right-front of the bow knot so ribbon tails never occlude the label
        anchor = np.array([0.48, -1.30, 0.92], dtype=np.float32)
        local = np.stack([self._tag_template["x"], self._tag_template["y"], self._tag_template["z"]], axis=-1) * prog
        R = rotation_matrix_xyz(0.06, -0.10, pendulum)
        pts = (local @ R.T) + anchor

        kind = self._tag_template["kind"]
        colors = np.zeros((pts.shape[0], 3), dtype=np.float32)
        lum = np.zeros(pts.shape[0], dtype=np.float32)
        glow = np.zeros(pts.shape[0], dtype=np.float32)

        colors[kind == 0] = np.array(self.theme.tag_bg, dtype=np.float32)
        lum[kind == 0] = 0.22 * prog

        colors[kind == 1] = np.array(self.theme.tag_border, dtype=np.float32)
        lum[kind == 1] = 0.85 * prog
        glow[kind == 1] = 0.35 * prog

        colors[kind == 2] = np.array(self.theme.tag_text, dtype=np.float32)
        lum[kind == 2] = 1.0 * prog
        glow[kind == 2] = 0.65 * prog

        return PointCloud(
            positions=pts.astype(np.float32),
            colors=colors,
            luminance=lum,
            glow=glow,
            char_override=self._tag_template["chars"],
        )

    def _eval_ambient_dust(self, t: float) -> PointCloud:
        """Slow ambient dust motes present from Phase 0 onward, looping cleanly."""
        d = self._dust
        ang = 2.0 * math.pi * t * d["speed"] + d["phase"]
        x = d["x"] + d["radius"] * np.cos(ang)
        y = d["y"] + d["radius"] * 0.65 * np.sin(ang)
        z = d["z"] + d["radius"] * 0.5 * np.sin(ang * 0.5)

        twinkle = 0.20 + 0.38 * (0.5 + 0.5 * np.sin(2.0 * math.pi * t * 3.0 + d["phase"]))
        colors = np.tile(np.array(self.theme.dust_color, dtype=np.float32), (x.shape[0], 1)) * twinkle[:, None]
        return PointCloud(
            positions=np.stack([x, y, z], axis=-1).astype(np.float32),
            colors=colors.astype(np.float32),
            luminance=twinkle.astype(np.float32),
            glow=(twinkle * 0.6).astype(np.float32),
            char_override=np.full(x.shape[0], -1, dtype=np.int32),
        )

    def _eval_drifting_petals(self, t: float) -> PointCloud:
        """Floating petals orbiting silhouette in Phase 1, gaining gentle wind bias in Phase 2-4."""
        p = self._drifting_petals
        appear = np.clip((t - p["delay"]) / 0.10, 0.0, 1.0)
        keep = appear > 0.02
        if not np.any(keep):
            return concat_clouds([])

        a0 = p["angle0"][keep]
        rad = p["radius"][keep]
        y0 = p["y0"][keep]
        cycles = p["orbit_cycles"][keep]
        bph = p["bob_phase"][keep]
        wamp = p["wind_amp"][keep]
        app = appear[keep]

        # Gentle wind bias ramps in during Phase 2, stays periodic in Phase 4 for clean looping
        wind_strength = smoothstep(PHASE_1_END, PHASE_2_END, t)
        theta = a0 + 2.0 * math.pi * t * cycles
        wind_x = wind_strength * wamp * np.sin(2.0 * math.pi * t * 2.0 + bph)

        cx = rad * np.cos(theta) + wind_x
        cy = y0 + 0.28 * np.sin(2.0 * math.pi * t * 2.0 + bph)
        cz = rad * 0.72 * np.sin(theta)

        # Render each drifting petal as a tiny 3-point cluster for organic silhouette
        offsets = np.array([[0.0, 0.0, 0.0], [0.05, 0.03, 0.01], [-0.04, -0.02, 0.02]], dtype=np.float32)
        centers = np.stack([cx, cy, cz], axis=-1)
        pts = (centers[:, None, :] + offsets[None, :, :]).reshape(-1, 3)

        lum = np.repeat(app * (0.55 + 0.35 * np.sin(theta + bph)), 3)
        lum = np.clip(lum, 0.15, 0.95)
        colors = lerp_rgb(self.theme.rose_mid, self.theme.rose_bright, lum)
        return PointCloud(
            positions=pts.astype(np.float32),
            colors=colors.astype(np.float32),
            luminance=lum.astype(np.float32),
            glow=(lum * 0.45).astype(np.float32),
            char_override=np.full(pts.shape[0], -1, dtype=np.int32),
        )

    # -----------------------------------------------------------------------
    # Full Frame Evaluation
    # -----------------------------------------------------------------------
    def build_frame_cloud(self, t: float) -> PointCloud:
        """Evaluate the complete 3D bouquet scene at normalized time t in [0.0, 1.0]."""
        # Subtle breathing scale in Phase 0 and synchronized hold in Phase 4
        breath = 1.0 + 0.028 * math.sin(2.0 * math.pi * t * 3.0)

        clouds: List[PointCloud] = [
            self._eval_ambient_dust(t),
            self._eval_drifting_petals(t),
            self._eval_cone_wrap(t),
            self._eval_stems(t),
            self._eval_leaves(t, breath),
            self._eval_ribbon_and_bow(t),
            self._eval_tag(t),
        ]

        for spec in self._roses:
            clouds.append(self._eval_rose(spec, t, breath))

        return concat_clouds(clouds)
