"""Live 24-bit ANSI truecolor terminal player for the procedural 3D ASCII bouquet."""

import ctypes
import os
import shutil
import sys
import time
from typing import Tuple
import numpy as np

from config import (
    ALPHA_LEVELS,
    CAPTION_1,
    CAPTION_2,
    CHAR_RAMP,
    PHASE_0_END,
    PHASE_1_END,
    PHASE_3_END,
    THEMES,
    Theme,
)
from geometry import BouquetScene, PointCloud, clamp, smoothstep


def _enable_windows_ansi() -> None:
    """Enable ANSI VT100 escape sequences in Windows PowerShell / cmd.exe."""
    if os.name != "nt":
        return
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
    except Exception:
        pass


def _project_to_terminal(
    cloud: PointCloud,
    cam_pos: np.ndarray,
    look_at: np.ndarray,
    fov_scale: float,
    cols: int,
    rows: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project 3D point cloud into (rows, cols) character and RGB arrays."""
    char_grid = np.full((rows, cols), 32, dtype=np.int32)
    color_grid = np.zeros((rows, cols, 3), dtype=np.uint8)

    if cloud.positions.shape[0] == 0:
        return char_grid, color_grid

    forward = look_at - cam_pos
    forward = forward / (np.linalg.norm(forward) + 1e-8)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(forward, world_up)
    right = right / (np.linalg.norm(right) + 1e-8)
    up = np.cross(right, forward)

    rel = cloud.positions - cam_pos[None, :]
    cx = rel @ right
    cy = rel @ up
    cz = rel @ forward

    valid = cz > 0.25
    # Terminal character cells are roughly 2x taller than wide -> scale X by ~2.0
    aspect_x = 1.95
    focal_y = rows * 0.88 * fov_scale
    inv_z = np.where(valid, focal_y / np.maximum(cz, 0.25), 0.0)

    gx = np.floor(cols * 0.5 + cx * inv_z * aspect_x).astype(np.int32)
    gy = np.floor(rows * 0.50 - cy * inv_z).astype(np.int32)
    valid &= (gx >= 0) & (gx < cols) & (gy >= 0) & (gy < rows)

    if not np.any(valid):
        return char_grid, color_grid

    gx = gx[valid]
    gy = gy[valid]
    cz = cz[valid]
    colors = cloud.colors[valid]
    lum = cloud.luminance[valid]
    overrides = cloud.char_override[valid]

    # Back-to-front depth sort
    order = np.argsort(-cz)
    gx = gx[order]
    gy = gy[order]
    colors = colors[order]
    lum = lum[order]
    overrides = overrides[order]

    clamped_lum = np.clip(lum, 0.0, 1.0)
    q_lum = np.round(clamped_lum * (ALPHA_LEVELS - 1)) / max(1, ALPHA_LEVELS - 1)
    ramp_codes = np.array([ord(c) for c in CHAR_RAMP], dtype=np.int32)
    ramp_idx = np.clip((clamped_lum * (len(ramp_codes) - 1)).astype(np.int32), 0, len(ramp_codes) - 1)
    char_codes = np.where(overrides >= 32, np.clip(overrides, 32, 126), ramp_codes[ramp_idx])

    # Apply quantized brightness to RGB for crisp terminal contrast
    brightness = np.clip(0.28 + 0.72 * q_lum, 0.0, 1.0)[:, None]
    rgb_u8 = np.clip(colors * brightness, 0, 255).astype(np.uint8)

    char_grid[gy, gx] = char_codes
    color_grid[gy, gx] = rgb_u8
    return char_grid, color_grid


def _get_caption_line(t: float, caption_1: str, caption_2: str) -> Tuple[str, float]:
    """Return (text, alpha) for the active typewriter caption at normalized time t."""
    if t < PHASE_1_END + 0.04:
        type_prog = clamp((t - 0.008) / max(1e-4, PHASE_0_END - 0.005), 0.0, 1.0)
        fade_out = 1.0 - smoothstep(PHASE_0_END + 0.09, PHASE_1_END + 0.02, t)
        n_chars = int(round(type_prog * len(caption_1)))
        if n_chars > 0 and fade_out > 0.05:
            cursor = "▌" if (type_prog < 1.0 or int(t * 30) % 2 == 0) else " "
            return caption_1[:n_chars] + (cursor if type_prog < 1.0 or t < PHASE_0_END + 0.08 else ""), fade_out

    c2_start = 0.62
    c2_end = PHASE_3_END - 0.02
    if t >= c2_start:
        type_prog = clamp((t - c2_start) / max(1e-4, c2_end - c2_start), 0.0, 1.0)
        n_chars = int(round(type_prog * len(caption_2)))
        if n_chars > 0:
            show_cursor = type_prog < 1.0 or (t < PHASE_3_END + 0.06 and int(t * 30) % 2 == 0)
            return caption_2[:n_chars] + ("▌" if show_cursor else ""), 1.0

    return "", 0.0


def _encode_ansi_frame(
    char_grid: np.ndarray,
    color_grid: np.ndarray,
    theme: Theme,
    t: float,
    caption_1: str,
    caption_2: str,
) -> str:
    """Convert character & RGB grids into a single flicker-free ANSI truecolor string."""
    rows, cols = char_grid.shape
    bg_r, bg_g, bg_b = theme.bg
    out = [f"\x1b[H\x1b[48;2;{bg_r};{bg_g};{bg_b}m"]

    for r in range(rows):
        row_chars = char_grid[r]
        row_cols = color_grid[r]
        line_parts = []
        last_rgb = None
        for c in range(cols):
            code = int(row_chars[c])
            if code == 32:
                line_parts.append(" ")
            else:
                rgb = (int(row_cols[c, 0]), int(row_cols[c, 1]), int(row_cols[c, 2]))
                if rgb != last_rgb:
                    line_parts.append(f"\x1b[38;2;{rgb[0]};{rgb[1]};{rgb[2]}m")
                    last_rgb = rgb
                line_parts.append(chr(code))
        out.append("".join(line_parts))
        if r < rows - 1:
            out.append("\n")

    # Render caption on the bottom reserved row
    cap_text, cap_alpha = _get_caption_line(t, caption_1, caption_2)
    cr, cg, cb = theme.caption_color
    cr = int(cr * cap_alpha)
    cg = int(cg * cap_alpha)
    cb = int(cb * cap_alpha)
    padded_cap = cap_text.center(cols)[:cols] if cap_text else (" " * cols)
    out.append(f"\n\x1b[38;2;{cr};{cg};{cb}m{padded_cap}")

    # Subtle status footer
    hint = f" theme:{theme.name} | t={t*100:5.1f}% | Ctrl+C to quit "
    out.append(f"\n\x1b[38;2;95;98;118m{hint.center(cols)[:cols]}\x1b[0m")
    return "".join(out)


def play_in_terminal(
    theme_name: str,
    tag_text: str,
    duration: float = 15.0,
    fps: int = 24,
    seed: int = 20260420,
    loop: bool = True,
) -> None:
    """Animate the 3D ASCII bouquet live inside the terminal with 24-bit ANSI colors."""
    _enable_windows_ansi()
    # Ensure UTF-8 stdout on Windows so Unicode symbols (♥, ▌) render cleanly
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    theme = THEMES[theme_name]
    scene = BouquetScene(theme=theme, tag_text=tag_text, seed=seed)
    frame_dt = 1.0 / max(1, fps)

    # Enter alternate screen buffer and hide cursor
    sys.stdout.write("\x1b[?1049h\x1b[?25l\x1b[2J")
    sys.stdout.flush()

    try:
        start_time = time.perf_counter()
        while True:
            now = time.perf_counter()
            elapsed = now - start_time
            if elapsed >= duration:
                if loop:
                    # Seamlessly hold/loop Phase 4 or restart full choreography
                    start_time = now
                    elapsed = 0.0
                else:
                    elapsed = duration

            t = clamp(elapsed / max(1e-4, duration), 0.0, 1.0)
            term = shutil.get_terminal_size((100, 36))
            cols = max(40, term.columns)
            # Reserve 2 bottom lines for caption & status hint
            rows = max(18, term.lines - 3)

            cam_pos, look_at, fov = scene.get_camera(t)
            cloud = scene.build_frame_cloud(t)
            char_grid, color_grid = _project_to_terminal(cloud, cam_pos, look_at, fov, cols, rows)
            frame_str = _encode_ansi_frame(char_grid, color_grid, theme, t, CAPTION_1, CAPTION_2)

            sys.stdout.write(frame_str)
            sys.stdout.flush()

            if not loop and t >= 1.0:
                time.sleep(1.2)
                break

            sleep_time = frame_dt - (time.perf_counter() - now)
            if sleep_time > 0:
                time.sleep(sleep_time)
    except KeyboardInterrupt:
        pass
    finally:
        # Restore cursor, reset colors, exit alternate screen buffer
        sys.stdout.write("\x1b[0m\x1b[?25h\x1b[?1049l")
        sys.stdout.flush()
