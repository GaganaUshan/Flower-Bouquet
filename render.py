"""CLI entry point for the GPU 3D Flower Bouquet (live 60 FPS preview, PNG snapshots, and MP4 video)."""

import argparse
from pathlib import Path
import shutil
import subprocess
import time
from typing import List, Optional
import glfw
import moderngl
from PIL import Image

from config import DURATION, FPS, HEIGHT, SEED, SPLIT_SCREEN, TAG_TEXT, THEMES, WIDTH
from gpu_renderer import GPUBouquetRenderer


def resolve_ffmpeg() -> str:
    """Locate system ffmpeg on PATH, or fall back to imageio-ffmpeg bundled binary."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    raise RuntimeError(
        "FFmpeg was not found on PATH and 'imageio-ffmpeg' is not installed.\n"
        "Install FFmpeg (https://ffmpeg.org/) or run: pip install imageio-ffmpeg"
    )


def _code_sources() -> List[Path]:
    root = Path(__file__).resolve().parent
    return [root / "gpu_geometry.py", root / "gpu_renderer.py", root / "config.py"]


def run_live_preview(
    theme_name: str,
    tag_text: str,
    duration: float,
    split_screen: bool,
    seed: int,
) -> None:
    """Open a real-time 60 FPS OpenGL GPU window (Space: restart, 1/2/3: theme, S: split, Esc: quit)."""
    if not glfw.init():
        raise RuntimeError("Failed to initialize GLFW.")

    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
    glfw.window_hint(glfw.RESIZABLE, True)

    # Size portrait 9:16 window cleanly to fit monitor height
    monitor = glfw.get_primary_monitor()
    vid = glfw.get_video_mode(monitor) if monitor else None
    max_h = int(vid.size.height * 0.86) if vid else 960
    win_h = min(960, max(540, max_h))
    win_w = int(round(win_h * (WIDTH / HEIGHT)))

    window = glfw.create_window(win_w, win_h, f"Flower Bouquet — {theme_name} (Space: restart | 1/2/3: theme | S: split | Esc: quit)", None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError("Failed to create OpenGL 3.3 window.")

    glfw.make_context_current(window)
    glfw.swap_interval(1)  # VSync 60 FPS
    ctx = moderngl.create_context(require=330)

    renderer = GPUBouquetRenderer(
        ctx=ctx,
        width=WIDTH,
        height=HEIGHT,
        theme_name=theme_name,
        tag_text=tag_text,
        split_screen=split_screen,
        seed=seed,
        code_sources=_code_sources(),
    )

    state = {
        "elapsed": 0.0,
        "paused": False,
        "last_time": time.perf_counter(),
        "theme": theme_name,
    }

    def on_key(win, key, scancode, action, mods):
        if action not in (glfw.PRESS, glfw.REPEAT):
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(win, True)
        elif key == glfw.KEY_SPACE and action == glfw.PRESS:
            state["elapsed"] = 0.0
        elif key == glfw.KEY_P and action == glfw.PRESS:
            state["paused"] = not state["paused"]
        elif key == glfw.KEY_S and action == glfw.PRESS:
            renderer.split_screen = not renderer.split_screen
        elif key == glfw.KEY_1 and action == glfw.PRESS:
            renderer.set_theme("pink")
            state["theme"] = "pink"
            glfw.set_window_title(win, "Flower Bouquet — pink (Space: restart | 1/2/3: theme | S: split | Esc: quit)")
        elif key == glfw.KEY_2 and action == glfw.PRESS:
            renderer.set_theme("red")
            state["theme"] = "red"
            glfw.set_window_title(win, "Flower Bouquet — red (Space: restart | 1/2/3: theme | S: split | Esc: quit)")
        elif key == glfw.KEY_3 and action == glfw.PRESS:
            renderer.set_theme("white")
            state["theme"] = "white"
            glfw.set_window_title(win, "Flower Bouquet — white (Space: restart | 1/2/3: theme | S: split | Esc: quit)")
        elif key == glfw.KEY_RIGHT:
            state["elapsed"] = (state["elapsed"] + 0.5) % duration
        elif key == glfw.KEY_LEFT:
            state["elapsed"] = (state["elapsed"] - 0.5) % duration

    glfw.set_key_callback(window, on_key)

    try:
        while not glfw.window_should_close(window):
            now = time.perf_counter()
            dt = now - state["last_time"]
            state["last_time"] = now
            if not state["paused"]:
                state["elapsed"] = (state["elapsed"] + dt) % duration

            t = state["elapsed"] / max(1e-4, duration)
            fb_w, fb_h = glfw.get_framebuffer_size(window)
            renderer.render(t, target_fbo=None, viewport=(0, 0, fb_w, fb_h))
            glfw.swap_buffers(window)
            glfw.poll_events()
    finally:
        glfw.terminate()


def _create_offscreen_renderer(
    theme_name: str,
    tag_text: str,
    split_screen: bool,
    seed: int,
) -> tuple[moderngl.Context, GPUBouquetRenderer]:
    ctx = moderngl.create_standalone_context(require=330)
    renderer = GPUBouquetRenderer(
        ctx=ctx,
        width=WIDTH,
        height=HEIGHT,
        theme_name=theme_name,
        tag_text=tag_text,
        split_screen=split_screen,
        seed=seed,
        code_sources=_code_sources(),
    )
    return ctx, renderer


def render_snaps(
    times_sec: List[float],
    out_dir: Path,
    theme_name: str,
    tag_text: str,
    duration: float,
    split_screen: bool,
    seed: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx, renderer = _create_offscreen_renderer(theme_name, tag_text, split_screen, seed)
    try:
        for sec in times_sec:
            t = max(0.0, min(1.0, sec / max(1e-4, duration)))
            rgb = renderer.read_rgb_frame(t)
            img = Image.frombytes("RGB", (WIDTH, HEIGHT), rgb)
            path = out_dir / f"bouquet_{theme_name}_{sec:05.2f}s.png"
            img.save(path)
            print(f"Saved snapshot (t={sec:.2f}s) -> {path}")
    finally:
        ctx.release()


def render_video(
    output_path: Path,
    theme_name: str,
    tag_text: str,
    duration: float,
    fps: int,
    split_screen: bool,
    seed: int,
) -> None:
    ffmpeg_exe = resolve_ffmpeg()
    total_frames = max(1, int(round(duration * fps)))
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ctx, renderer = _create_offscreen_renderer(theme_name, tag_text, split_screen, seed)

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
        "-crf", "18",
        "-preset", "medium",
        "-movflags", "+faststart",
        str(output_path),
    ]

    print(
        f"GPU Rendering {total_frames} frames ({WIDTH}x{HEIGHT} @ {fps} FPS, {duration:.2f}s) "
        f"| theme={theme_name} | split={split_screen} -> {output_path}"
    )

    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    try:
        for idx in range(total_frames):
            t = idx / max(1, total_frames - 1) if total_frames > 1 else 0.0
            proc.stdin.write(renderer.read_rgb_frame(t))

            if (idx + 1) % max(1, fps) == 0 or idx == total_frames - 1:
                elapsed = time.perf_counter() - t0
                rate = (idx + 1) / max(1e-6, elapsed)
                eta = (total_frames - idx - 1) / max(1e-6, rate)
                print(
                    f"\r  Frame {idx + 1:4d}/{total_frames} "
                    f"({100.0 * (idx + 1) / total_frames:5.1f}%) | "
                    f"{rate:5.1f} fps | ETA {eta:5.1f}s",
                    end="",
                    flush=True,
                )
        proc.stdin.close()
        stderr_bytes = proc.stderr.read() if proc.stderr else b""
        ret = proc.wait()
        print()
        if ret != 0:
            raise RuntimeError(f"FFmpeg exited with code {ret}:\n{stderr_bytes.decode(errors='ignore')}")
    except Exception:
        proc.kill()
        raise
    finally:
        ctx.release()

    print(f"Done in {time.perf_counter() - t0:.2f}s -> {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time GPU 3D Flower Bouquet (moderngl + GLSL) — live preview, PNG snaps, or MP4 video."
    )
    parser.add_argument("--theme", choices=sorted(THEMES.keys()), default="pink", help="Color theme (default: pink).")
    parser.add_argument("--tag", type=str, default=TAG_TEXT, help=f'Gift tag text (default: "{TAG_TEXT}").')
    parser.add_argument("--duration", type=float, default=DURATION, help=f"Loop duration in seconds (default: {DURATION}).")
    parser.add_argument("--fps", type=int, default=FPS, help=f"Video FPS (default: {FPS}).")
    parser.add_argument("--no-split", action="store_true", help="Full-frame 9:16 3D bouquet (hide bottom code panel).")
    parser.add_argument("--seed", type=int, default=SEED, help=f"Deterministic RNG seed (default: {SEED}).")
    parser.add_argument(
        "--snap",
        type=str,
        default=None,
        help="Comma-separated timestamps in seconds to save PNG snapshots (e.g. --snap 1.2,7.5,13.5).",
    )
    parser.add_argument("--out", type=str, default="snaps", help="Output folder for --snap PNGs (default: snaps).")
    parser.add_argument(
        "--video",
        "--output",
        dest="video",
        type=str,
        default=None,
        help="Render full H.264 MP4 video to this path (e.g. --video bouquet.mp4).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    split_mode = SPLIT_SCREEN and (not args.no_split)

    if args.snap:
        times = [float(x.strip()) for x in args.snap.split(",") if x.strip()]
        render_snaps(times, Path(args.out), args.theme, args.tag, args.duration, split_mode, args.seed)
    elif args.video:
        render_video(Path(args.video), args.theme, args.tag, args.duration, args.fps, split_mode, args.seed)
    else:
        run_live_preview(args.theme, args.tag, args.duration, split_mode, args.seed)


if __name__ == "__main__":
    main()
