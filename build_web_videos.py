"""Render both web-ready MP4 videos into web/assets/ for the interactive web app."""

from pathlib import Path
import subprocess
import time

from config import CAPTION_1, CAPTION_2, HEIGHT, SEED, TAG_TEXT, THEMES, WIDTH
from geometry import BouquetScene
from renderer import AsciiBouquetRenderer
from render import render_video as render_gpu_video, resolve_ffmpeg


def render_ascii_red_video(output_path: Path, duration: float = 15.0, fps: int = 30) -> None:
    """Render Option 1: Red Roses procedural 3D ASCII + scrolling code split-screen MP4."""
    ffmpeg_exe = resolve_ffmpeg()
    theme = THEMES["red"]
    root = Path(__file__).resolve().parent
    code_sources = [root / "geometry.py", root / "renderer.py", root / "config.py"]

    scene = BouquetScene(theme=theme, tag_text=TAG_TEXT, seed=SEED)
    renderer = AsciiBouquetRenderer(
        width=WIDTH,
        height=HEIGHT,
        theme=theme,
        split_screen=True,
        caption_1=CAPTION_1,
        caption_2=CAPTION_2,
        code_sources=code_sources,
    )

    total_frames = int(round(duration * fps))
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg_exe,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{WIDTH}x{HEIGHT}",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "20",
        "-preset", "fast",
        "-movflags", "+faststart",
        str(output_path),
    ]

    print(f"[1/2] Rendering Red ASCII Bouquet ({total_frames} frames @ {fps} FPS) -> {output_path}")
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    try:
        for idx in range(total_frames):
            t = idx / max(1, total_frames - 1)
            cam_pos, look_at, fov = scene.get_camera(t)
            cloud = scene.build_frame_cloud(t)
            frame = renderer.render_frame(cloud, cam_pos, look_at, fov, t)
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        err = proc.stderr.read() if proc.stderr else b""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg error {ret}: {err.decode(errors='ignore')}")
    except Exception:
        proc.kill()
        raise
    print(f"  Done in {time.perf_counter() - t0:.1f}s -> {output_path}")


def main() -> None:
    assets_dir = Path(__file__).resolve().parent / "web" / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    # Option 1: Red Roses ASCII split-screen video
    render_ascii_red_video(assets_dir / "red_ascii_bouquet.mp4", duration=15.0, fps=30)

    # Option 2: Luminous Crystalline Ice-Flower GPU bouquet (full-frame 9:16 @ 30 FPS for crisp web streaming)
    print("[2/2] Rendering Ice-Flower GPU Bouquet (450 frames @ 30 FPS) -> web/assets/ice_flower_bouquet.mp4")
    render_gpu_video(
        output_path=assets_dir / "ice_flower_bouquet.mp4",
        theme_name="white",
        tag_text=TAG_TEXT,
        duration=15.0,
        fps=30,
        split_screen=False,
        seed=SEED,
    )
    print("All web assets built successfully!")


if __name__ == "__main__":
    main()
