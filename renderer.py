"""3D perspective ASCII glyph rasterizer, bloom compositor, typewriter captions, and scrolling code panel."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import io
import keyword
import math
import tokenize
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from config import (
    ALPHA_LEVELS,
    BLOOM_INTENSITY_TIGHT,
    BLOOM_INTENSITY_WIDE,
    BLOOM_THRESHOLD,
    CAPTION_1,
    CAPTION_2,
    CELL_H,
    CELL_W,
    CHAR_RAMP,
    FONT_SIZE,
    PHASE_0_END,
    PHASE_1_END,
    PHASE_3_END,
    STAGE_RATIO,
    Theme,
)
from geometry import PointCloud, clamp, smoothstep


# ---------------------------------------------------------------------------
# Font Discovery
# ---------------------------------------------------------------------------
def load_mono_font(size: int) -> ImageFont.FreeTypeFont:
    """Locate a crisp monospace TrueType font on Windows/macOS/Linux, with fallback."""
    candidates = [
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/CascadiaMono.ttf",
        "C:/Windows/Fonts/lucon.ttf",
        "C:/Windows/Fonts/cour.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Monaco.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def load_caption_font(size: int) -> ImageFont.FreeTypeFont:
    """Locate a clean monospace/sans font that supports Unicode symbols like ♥."""
    candidates = [
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/CascadiaMono.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Menlo.ttc",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Pre-rendered Glyph Sprite Atlas
# ---------------------------------------------------------------------------
class GlyphAtlas:
    """Pre-rasterizes ASCII characters into (cell_h, cell_w) float32 alpha masks for fast blitting."""

    def __init__(self, cell_w: int = CELL_W, cell_h: int = CELL_H, font_size: int = FONT_SIZE) -> None:
        self.cell_w = cell_w
        self.cell_h = cell_h
        self.font = load_mono_font(font_size)

        # Build lookup table for ASCII 0..127
        self.masks = np.zeros((128, cell_h, cell_w), dtype=np.float32)
        for code in range(32, 127):
            ch = chr(code)
            img = Image.new("L", (cell_w, cell_h), 0)
            draw = ImageDraw.Draw(img)
            bbox = draw.textbbox((0, 0), ch, font=self.font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            ox = (cell_w - tw) // 2 - bbox[0]
            oy = (cell_h - th) // 2 - bbox[1]
            draw.text((ox, oy), ch, fill=255, font=self.font)
            self.masks[code] = np.asarray(img, dtype=np.float32) / 255.0

        self.ramp_codes = np.array([ord(c) for c in CHAR_RAMP], dtype=np.int32)


# ---------------------------------------------------------------------------
# Syntax-Highlighted Scrolling Code Panel
# ---------------------------------------------------------------------------
class ScrollingCodePanel:
    """Pre-renders syntax-highlighted Python source into a tall scrollable terminal canvas."""

    def __init__(self, width: int, height: int, theme: Theme, source_paths: List[Path]) -> None:
        self.width = width
        self.height = height
        self.theme = theme
        self.header_h = 44
        self.viewport_h = max(64, height - self.header_h)
        self.font = load_mono_font(17)
        self.header_font = load_mono_font(16)
        self.line_h = 24

        code_text = self._load_source_bundle(source_paths)
        self._canvas = self._render_code_canvas(code_text)
        self._fade_mask = self._build_vertical_fade(self.viewport_h)
        self._header_img = self._build_header()

    def _load_source_bundle(self, paths: List[Path]) -> str:
        chunks = []
        for p in paths:
            if p.exists():
                chunks.append(f"# === {p.name} ===\n" + p.read_text(encoding="utf-8", errors="ignore"))
        if not chunks:
            return "# 3D Procedural ASCII Bouquet Generator\nprint('for you')\n"
        return "\n\n".join(chunks)

    def _build_header(self) -> Image.Image:
        img = Image.new("RGB", (self.width, self.header_h), (14, 14, 22))
        draw = ImageDraw.Draw(img)
        # Top divider accent line
        draw.line([(0, 0), (self.width, 0)], fill=self.theme.divider, width=2)
        draw.line([(0, self.header_h - 1), (self.width, self.header_h - 1)], fill=(28, 28, 40), width=1)

        # Window control dots
        dots = [(28, (235, 92, 92)), (52, (238, 188, 72)), (76, (92, 204, 118))]
        cy = self.header_h // 2
        for cx, col in dots:
            draw.ellipse([(cx - 6, cy - 6), (cx + 6, cy + 6)], fill=col)

        title = f"bouquet_engine.py  —  theme:{self.theme.name}  |  3D ASCII POINT-CLOUD"
        draw.text((104, cy - 9), title, fill=(175, 180, 198), font=self.header_font)
        return img

    def _token_color(self, tok_type: int, tok_str: str) -> Tuple[int, int, int]:
        if tok_type == tokenize.COMMENT:
            return (104, 112, 134)
        if tok_type == tokenize.STRING:
            return (152, 214, 168)
        if tok_type == tokenize.NUMBER:
            return (242, 184, 118)
        if tok_type == tokenize.NAME:
            if keyword.iskeyword(tok_str):
                return self.theme.code_accent
            if tok_str in ("np", "math", "Image", "ImageDraw", "ImageFilter", "self", "True", "False", "None"):
                return (132, 194, 248)
            if tok_str[0].isupper():
                return (245, 212, 136)
            return (216, 220, 232)
        if tok_type == tokenize.OP:
            return (158, 168, 194)
        return (195, 200, 214)

    def _render_code_canvas(self, code_text: str) -> np.ndarray:
        lines = code_text.splitlines()
        # Limit to a clean, rich scroll length (~260 lines) so scrolling speed feels smooth
        lines = lines[:280]
        total_h = max(self.viewport_h + 200, len(lines) * self.line_h + 120)
        img = Image.new("RGB", (self.width, total_h), self.theme.code_bg)
        draw = ImageDraw.Draw(img)

        gutter_w = 64
        draw.line([(gutter_w, 0), (gutter_w, total_h)], fill=(24, 24, 34), width=1)

        # Draw line numbers
        for idx in range(len(lines)):
            y = 24 + idx * self.line_h
            draw.text((14, y), f"{idx + 1:3d}", fill=(72, 76, 94), font=self.font)

        # Tokenize full valid source before filtering to the first max_lines
        max_lines = len(lines)
        try:
            tokens = list(tokenize.generate_tokens(io.StringIO(code_text + "\n").readline))
            for tok_type, tok_str, (srow, scol), _, _ in tokens:
                if tok_type in (
                    tokenize.NEWLINE,
                    tokenize.NL,
                    tokenize.INDENT,
                    tokenize.DEDENT,
                    tokenize.ENDMARKER,
                    tokenize.ENCODING,
                ):
                    continue
                if srow < 1 or srow > max_lines:
                    continue
                # Handle multiline strings line-by-line
                parts = tok_str.split("\n")
                col_rgb = self._token_color(tok_type, tok_str)
                for offset, part in enumerate(parts):
                    row_idx = (srow - 1) + offset
                    if row_idx >= max_lines:
                        break
                    x = gutter_w + 18 + (scol if offset == 0 else 0) * 10
                    if x >= self.width - 16:
                        continue
                    y = 24 + row_idx * self.line_h
                    draw.text((x, y), part, fill=col_rgb, font=self.font)
        except tokenize.TokenError:
            # Safe fallback if source ends mid-token
            for idx, line in enumerate(lines):
                y = 24 + idx * self.line_h
                draw.text((gutter_w + 18, y), line[:95], fill=(205, 210, 224), font=self.font)

        return np.asarray(img, dtype=np.float32)

    def _build_vertical_fade(self, h: int) -> np.ndarray:
        """Soft top/bottom vignette mask so scrolling code blends cleanly."""
        y = np.linspace(0.0, 1.0, h, dtype=np.float32)
        top_fade = np.clip(y / 0.08, 0.0, 1.0)
        bot_fade = np.clip((1.0 - y) / 0.14, 0.0, 1.0)
        return (top_fade * bot_fade)[:, None, None]

    def render_slice(self, t: float) -> Image.Image:
        """Return a (width, height) RGB Image of the smoothly scrolling code panel."""
        max_scroll = max(1, self._canvas.shape[0] - self.viewport_h)
        # Smooth continuous scroll with gentle ease-in/out
        scroll_f = t * max_scroll * 0.85
        y0 = int(scroll_f) % max_scroll
        frac = scroll_f - math.floor(scroll_f)

        # Sub-pixel vertical interpolation for buttery-smooth scrolling
        y1 = min(y0 + 1, self._canvas.shape[0] - self.viewport_h)
        s0 = self._canvas[y0 : y0 + self.viewport_h]
        s1 = self._canvas[y1 : y1 + self.viewport_h]
        blended = s0 * (1.0 - frac) + s1 * frac

        bg = np.array(self.theme.code_bg, dtype=np.float32)[None, None, :]
        faded = bg + (blended - bg) * self._fade_mask
        viewport_img = Image.fromarray(np.clip(faded, 0, 255).astype(np.uint8), mode="RGB")

        out = Image.new("RGB", (self.width, self.height), self.theme.code_bg)
        out.paste(self._header_img, (0, 0))
        out.paste(viewport_img, (0, self.header_h))
        return out


# ---------------------------------------------------------------------------
# Main 3D ASCII Bouquet Renderer
# ---------------------------------------------------------------------------
class AsciiBouquetRenderer:
    """Projects 3D point clouds into a quantized ASCII grid, applies bloom, captions, and split-screen layout."""

    def __init__(
        self,
        width: int,
        height: int,
        theme: Theme,
        split_screen: bool = True,
        caption_1: str = CAPTION_1,
        caption_2: str = CAPTION_2,
        code_sources: Optional[List[Path]] = None,
    ) -> None:
        self.width = width
        self.height = height
        self.theme = theme
        self.split_screen = split_screen
        self.caption_1 = caption_1
        self.caption_2 = caption_2

        self.stage_h = int(height * STAGE_RATIO) if split_screen else height
        self.panel_h = height - self.stage_h

        self.atlas = GlyphAtlas(CELL_W, CELL_H, FONT_SIZE)
        self.cols = self.width // CELL_W
        self.rows = self.stage_h // CELL_H
        self.grid_w = self.cols * CELL_W
        self.grid_h = self.rows * CELL_H
        self.pad_x = (self.width - self.grid_w) // 2
        self.pad_y = (self.stage_h - self.grid_h) // 2

        self.caption_font = load_caption_font(34)
        self.sub_font = load_mono_font(18)

        self.code_panel: Optional[ScrollingCodePanel] = None
        if split_screen and self.panel_h > 64:
            sources = code_sources or []
            self.code_panel = ScrollingCodePanel(width, self.panel_h, theme, sources)

    # -----------------------------------------------------------------------
    # Perspective Projection
    # -----------------------------------------------------------------------
    def _project_points(
        self,
        positions: np.ndarray,
        cam_pos: np.ndarray,
        look_at: np.ndarray,
        fov_scale: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Project 3D world positions to grid (col, row, depth, valid_mask)."""
        forward = look_at - cam_pos
        forward = forward / (np.linalg.norm(forward) + 1e-8)
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(forward, world_up)
        right = right / (np.linalg.norm(right) + 1e-8)
        up = np.cross(right, forward)

        rel = positions - cam_pos[None, :]
        cx = rel @ right
        cy = rel @ up
        cz = rel @ forward  # positive in front of camera

        valid = cz > 0.25
        focal = min(self.width, self.stage_h) * 0.92 * fov_scale
        inv_z = np.where(valid, focal / np.maximum(cz, 0.25), 0.0)

        px = self.grid_w * 0.5 + cx * inv_z
        py = self.grid_h * 0.52 - cy * inv_z

        gx = np.floor(px / CELL_W).astype(np.int32)
        gy = np.floor(py / CELL_H).astype(np.int32)
        valid &= (gx >= 0) & (gx < self.cols) & (gy >= 0) & (gy < self.rows)
        return gx, gy, cz, valid

    # -----------------------------------------------------------------------
    # Rasterization & Multi-Pass Bloom
    # -----------------------------------------------------------------------
    def _rasterize_stage(
        self,
        cloud: PointCloud,
        cam_pos: np.ndarray,
        look_at: np.ndarray,
        fov_scale: float,
    ) -> Image.Image:
        bg_rgb = np.array(self.theme.bg, dtype=np.float32)
        canvas = np.broadcast_to(bg_rgb, (self.stage_h, self.width, 3)).copy()

        if cloud.positions.shape[0] == 0:
            return Image.fromarray(canvas.astype(np.uint8), mode="RGB")

        gx, gy, cz, valid = self._project_points(cloud.positions, cam_pos, look_at, fov_scale)
        if not np.any(valid):
            return Image.fromarray(canvas.astype(np.uint8), mode="RGB")

        gx = gx[valid]
        gy = gy[valid]
        cz = cz[valid]
        colors = cloud.colors[valid]
        lum = cloud.luminance[valid]
        glow = cloud.glow[valid]
        overrides = cloud.char_override[valid]

        # Back-to-front depth sort (farthest cz first -> nearest overwrites)
        order = np.argsort(-cz)
        gx = gx[order]
        gy = gy[order]
        colors = colors[order]
        lum = lum[order]
        glow = glow[order]
        overrides = overrides[order]

        # Quantize alpha/glow into ALPHA_LEVELS while preserving the full ASCII character ramp
        clamped_lum = np.clip(lum, 0.0, 1.0)
        q_lum = np.round(clamped_lum * (ALPHA_LEVELS - 1)) / max(1, ALPHA_LEVELS - 1)
        ramp_len = len(self.atlas.ramp_codes)
        ramp_idx = np.clip((clamped_lum * (ramp_len - 1)).astype(np.int32), 0, ramp_len - 1)
        char_codes = np.where(overrides >= 32, np.clip(overrides, 32, 126), self.atlas.ramp_codes[ramp_idx])

        # Grid cell buffers
        char_grid = np.full((self.rows, self.cols), 32, dtype=np.int32)
        color_grid = np.zeros((self.rows, self.cols, 3), dtype=np.float32)
        alpha_grid = np.zeros((self.rows, self.cols), dtype=np.float32)
        glow_grid = np.zeros((self.rows, self.cols), dtype=np.float32)

        # Back-to-front painter's assignment into grid cells
        char_grid[gy, gx] = char_codes
        color_grid[gy, gx] = colors
        alpha_grid[gy, gx] = np.clip(0.20 + 0.80 * q_lum, 0.0, 1.0)
        glow_grid[gy, gx] = glow

        # Vectorized glyph blitting: (rows, cols, cell_h, cell_w) -> (grid_h, grid_w)
        masks = self.atlas.masks[char_grid]  # (rows, cols, cell_h, cell_w)
        glyph_alpha = masks * alpha_grid[:, :, None, None]
        # Reshape into 2D image
        glyph_alpha_2d = glyph_alpha.transpose(0, 2, 1, 3).reshape(self.grid_h, self.grid_w, 1)
        color_2d = np.repeat(np.repeat(color_grid, CELL_H, axis=0), CELL_W, axis=1)

        region = canvas[self.pad_y : self.pad_y + self.grid_h, self.pad_x : self.pad_x + self.grid_w]
        region[:] = region * (1.0 - glyph_alpha_2d) + color_2d * glyph_alpha_2d

        # Multi-pass soft bloom on bright petal centers & ribbon highlights
        bright_mask = np.where(glow_grid >= BLOOM_THRESHOLD, glow_grid, 0.0)
        if np.any(bright_mask > 0.0):
            glow_cells = color_grid * bright_mask[:, :, None]
            # Render glow source at 1/2 cell resolution for ultra-fast smooth Gaussian blur
            glow_small = Image.fromarray(np.clip(glow_cells, 0, 255).astype(np.uint8), mode="RGB")
            bw, bh = self.width // 4, self.stage_h // 4
            glow_small = glow_small.resize((bw, bh), Image.Resampling.BILINEAR)

            tight = glow_small.filter(ImageFilter.GaussianBlur(radius=3.5)).resize(
                (self.width, self.stage_h), Image.Resampling.BILINEAR
            )
            wide = glow_small.filter(ImageFilter.GaussianBlur(radius=11.0)).resize(
                (self.width, self.stage_h), Image.Resampling.BILINEAR
            )

            bloom_rgb = (
                np.asarray(tight, dtype=np.float32) * BLOOM_INTENSITY_TIGHT
                + np.asarray(wide, dtype=np.float32) * BLOOM_INTENSITY_WIDE
            )
            # Soft screen/additive blend
            canvas = np.clip(canvas + bloom_rgb, 0.0, 255.0)

        return Image.fromarray(canvas.astype(np.uint8), mode="RGB")

    # -----------------------------------------------------------------------
    # Typewriter Captions & Subtle HUD
    # -----------------------------------------------------------------------
    def _draw_captions(self, stage_img: Image.Image, t: float) -> None:
        draw = ImageDraw.Draw(stage_img, "RGBA")
        r, g, b = self.theme.caption_color

        # Phase 0: CAPTION_1 types in from t=0.008 to t=0.11, lingers, fades out around t=0.22..0.28
        if t < PHASE_1_END + 0.04:
            type_prog = clamp((t - 0.008) / max(1e-4, PHASE_0_END - 0.005), 0.0, 1.0)
            fade_out = 1.0 - smoothstep(PHASE_0_END + 0.09, PHASE_1_END + 0.02, t)
            n_chars = int(round(type_prog * len(self.caption_1)))
            if n_chars > 0 and fade_out > 0.02:
                cursor = "▌" if (type_prog < 1.0 or int(t * 30) % 2 == 0) else " "
                text = self.caption_1[:n_chars] + (cursor if type_prog < 1.0 or t < PHASE_0_END + 0.08 else "")
                alpha = int(255 * fade_out)
                self._draw_centered_caption(draw, text, y=int(self.stage_h * 0.87), rgba=(r, g, b, alpha))

        # Phase 3-4: CAPTION_2 types in cleanly from t=0.62 to t=0.77, holds through end
        c2_start = 0.62
        c2_end = PHASE_3_END - 0.02
        if t >= c2_start:
            type_prog = clamp((t - c2_start) / max(1e-4, c2_end - c2_start), 0.0, 1.0)
            n_chars = int(round(type_prog * len(self.caption_2)))
            if n_chars > 0:
                show_cursor = type_prog < 1.0 or (t < PHASE_3_END + 0.06 and int(t * 30) % 2 == 0)
                text = self.caption_2[:n_chars] + ("▌" if show_cursor else "")
                self._draw_centered_caption(draw, text, y=int(self.stage_h * 0.90), rgba=(r, g, b, 255))

    def _draw_centered_caption(
        self,
        draw: ImageDraw.ImageDraw,
        text: str,
        y: int,
        rgba: Tuple[int, int, int, int],
    ) -> None:
        bbox = draw.textbbox((0, 0), text, font=self.caption_font)
        tw = bbox[2] - bbox[0]
        x = (self.width - tw) // 2
        # Soft dark drop shadow for legibility
        draw.text((x + 2, y + 2), text, fill=(0, 0, 0, int(rgba[3] * 0.75)), font=self.caption_font)
        draw.text((x, y), text, fill=rgba, font=self.caption_font)

    # -----------------------------------------------------------------------
    # Composite Full Frame
    # -----------------------------------------------------------------------
    def render_frame(
        self,
        cloud: PointCloud,
        cam_pos: np.ndarray,
        look_at: np.ndarray,
        fov_scale: float,
        t: float,
    ) -> Image.Image:
        stage_img = self._rasterize_stage(cloud, cam_pos, look_at, fov_scale)
        self._draw_captions(stage_img, t)

        if not self.split_screen or self.code_panel is None:
            return stage_img

        full_img = Image.new("RGB", (self.width, self.height), self.theme.bg)
        full_img.paste(stage_img, (0, 0))
        panel_img = self.code_panel.render_slice(t)
        full_img.paste(panel_img, (0, self.stage_h))
        return full_img
