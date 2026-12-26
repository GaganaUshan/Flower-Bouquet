"""Configuration, color themes, and timeline constants for the GPU 3D Flower Bouquet."""

from dataclasses import dataclass
from typing import Dict, Tuple

# ---------------------------------------------------------------------------
# Resolution, Timing & Determinism
# ---------------------------------------------------------------------------
WIDTH: int = 1080
HEIGHT: int = 1920
FPS: int = 60
DURATION: float = 15.0  # 900 frames at 60 FPS
SEED: int = 20260420

# Rendering mode toggle: True = top 3D GPU stage + bottom scrolling code panel
SPLIT_SCREEN: bool = True
STAGE_RATIO: float = 0.64  # Top 64% live 3D bouquet stage, bottom 36% code panel

# ---------------------------------------------------------------------------
# Text & Caption Parameters
# ---------------------------------------------------------------------------
TAG_TEXT: str = "for you"
CAPTION_1: str = "Real flowers die. These don't."
CAPTION_2: str = "Yours, forever.♥"

# ---------------------------------------------------------------------------
# ASCII / Dot-Matrix Engine Parameters (used by geometry.py & renderer.py)
# ---------------------------------------------------------------------------
CHAR_RAMP: str = " .,:;i1tfLCG08@"
ALPHA_LEVELS: int = 6
CELL_W: int = 8
CELL_H: int = 12
FONT_SIZE: int = 13
BLOOM_THRESHOLD: float = 0.58
BLOOM_INTENSITY_TIGHT: float = 0.55
BLOOM_INTENSITY_WIDE: float = 0.35

# ---------------------------------------------------------------------------
# Theme Definitions (RGB 0..255; converted to linear float32 in shaders)
# ---------------------------------------------------------------------------
RGB = Tuple[int, int, int]


@dataclass(frozen=True)
class Theme:
    name: str
    bg: RGB
    bg_glow: RGB
    code_bg: RGB
    divider: RGB
    # Rose gradient: (deep velvet shadow, mid petal, luminous rim, glowing inner core)
    rose_dark: RGB
    rose_mid: RGB
    rose_bright: RGB
    rose_core: RGB
    # Foliage & stems
    stem_dark: RGB
    stem_light: RGB
    leaf_dark: RGB
    leaf_light: RGB
    # Frosted V-cone wrap
    wrap_dark: RGB
    wrap_light: RGB
    wrap_edge: RGB
    # Satin ribbon & bow
    ribbon_dark: RGB
    ribbon_mid: RGB
    ribbon_bright: RGB
    # Tag & text
    tag_bg: RGB
    tag_border: RGB
    tag_text: RGB
    caption_color: RGB
    dust_color: RGB
    # Code panel syntax accent
    code_accent: RGB

    def f3(self, rgb: RGB) -> Tuple[float, float, float]:
        # Convert sRGB 0..255 to linear light space for accurate HDR bloom & ACES tone mapping
        return (
            (rgb[0] / 255.0) ** 2.2,
            (rgb[1] / 255.0) ** 2.2,
            (rgb[2] / 255.0) ** 2.2,
        )


THEMES: Dict[str, Theme] = {
    "pink": Theme(
        name="pink",
        bg=(5, 5, 10),
        bg_glow=(34, 10, 28),
        code_bg=(8, 8, 13),
        divider=(110, 48, 86),
        rose_dark=(118, 14, 68),
        rose_mid=(232, 48, 138),
        rose_bright=(255, 152, 212),
        rose_core=(255, 224, 240),
        stem_dark=(18, 48, 30),
        stem_light=(52, 118, 76),
        leaf_dark=(14, 42, 28),
        leaf_light=(64, 138, 92),
        wrap_dark=(30, 30, 44),
        wrap_light=(135, 138, 165),
        wrap_edge=(230, 232, 250),
        ribbon_dark=(138, 142, 172),
        ribbon_mid=(220, 224, 246),
        ribbon_bright=(255, 255, 255),
        tag_bg=(24, 20, 32),
        tag_border=(235, 224, 244),
        tag_text=(255, 206, 232),
        caption_color=(250, 234, 244),
        dust_color=(255, 172, 224),
        code_accent=(244, 114, 182),
    ),
    "red": Theme(
        name="red",
        bg=(6, 4, 7),
        bg_glow=(38, 8, 12),
        code_bg=(9, 7, 10),
        divider=(120, 38, 42),
        rose_dark=(104, 8, 18),
        rose_mid=(218, 22, 44),
        rose_bright=(255, 96, 102),
        rose_core=(255, 210, 176),
        stem_dark=(12, 44, 28),
        stem_light=(38, 106, 70),
        leaf_dark=(10, 38, 26),
        leaf_light=(42, 118, 76),
        wrap_dark=(34, 28, 30),
        wrap_light=(132, 114, 104),
        wrap_edge=(242, 214, 168),
        ribbon_dark=(158, 118, 56),
        ribbon_mid=(236, 196, 118),
        ribbon_bright=(255, 242, 196),
        tag_bg=(28, 22, 20),
        tag_border=(240, 206, 138),
        tag_text=(255, 234, 190),
        caption_color=(254, 238, 226),
        dust_color=(255, 200, 142),
        code_accent=(248, 113, 113),
    ),
    "white": Theme(
        name="white",
        bg=(5, 7, 11),
        bg_glow=(18, 26, 40),
        code_bg=(8, 9, 13),
        divider=(78, 98, 118),
        rose_dark=(88, 102, 128),
        rose_mid=(186, 198, 218),
        rose_bright=(238, 244, 255),
        rose_core=(255, 244, 224),
        stem_dark=(26, 46, 42),
        stem_light=(82, 118, 110),
        leaf_dark=(24, 44, 46),
        leaf_light=(98, 138, 132),
        wrap_dark=(28, 36, 48),
        wrap_light=(126, 144, 168),
        wrap_edge=(228, 240, 255),
        ribbon_dark=(126, 142, 168),
        ribbon_mid=(206, 220, 240),
        ribbon_bright=(252, 254, 255),
        tag_bg=(20, 26, 36),
        tag_border=(214, 228, 246),
        tag_text=(246, 250, 255),
        caption_color=(242, 246, 252),
        dust_color=(196, 224, 255),
        code_accent=(148, 196, 235),
    ),
}

# ---------------------------------------------------------------------------
# Timeline Phase Boundaries (Normalized t in [0.0, 1.0])
# Matches 15.0s reference: 0-1.5s, 1.5-4.0s, 4.0-8.0s, 8.0-12.0s, 12.0-15.0s
# ---------------------------------------------------------------------------
PHASE_0_END: float = 1.5 / 15.0   # 0.1000 - Seed & Anchor
PHASE_1_END: float = 4.0 / 15.0   # 0.2667 - Pull-Back & Cone Assembly
PHASE_2_END: float = 8.0 / 15.0   # 0.5333 - Secondary Buds
PHASE_3_END: float = 12.0 / 15.0  # 0.8000 - Crown & Volume Fill
PHASE_4_END: float = 1.0          # 1.0000 - Hold & Seamless Loop
