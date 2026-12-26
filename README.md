# GPU 3D Flower Bouquet (`moderngl` + GLSL)

A real-time 9:16 (`1080x1920`, `60 FPS`) procedural 3D blooming rose bouquet built with **Python**, **NumPy**, **OpenGL 3.3 Core GLSL (`moderngl`)**, and **GLFW** — no 3D engine and no external image assets.

## Features
- **Translucent Glowing Rose Petals:** 12 Fibonacci-spiral 3D petal meshes animated in the GLSL vertex shader with backlit Fresnel rim radiance, warm inner subsurface core glow, procedural petal veins, and sparkle micro-glints.
- **110,000+ Luminous Particle Grains:** Rose shimmer dust, frosted cone sparkle grains, orbiting wind-biased embers, and deep-space bokeh motes rendered as additive GPU point sprites.
- **Multi-Pass GPU HDR Bloom + ACES Filmic Tone Mapping:** Floating-point `RGBA16F` rendering with 2-scale separable Gaussian bloom.
- **Deterministic 5-Phase Choreography (15s seamless loop):**
  - **Phase 0 (0.0s–1.5s):** Single hero rose unfurls from a tight spiral core + typewriter `CAPTION_1`.
  - **Phase 1 (1.5s–4.0s):** Camera pulls back, stems anchor, translucent leaves fan out, frosted V-cone wrap extrudes upward, glowing embers begin orbiting.
  - **Phase 2 (4.0s–8.0s):** 6 staggered secondary flank roses and buds bloom with soft glow pulses.
  - **Phase 3 (8.0s–12.0s):** 5 upper/rear crown roses complete the dome silhouette, satin ribbon & bow tighten, `"for you"` tag swings on a damped pendulum, typewriter `CAPTION_2`.
  - **Phase 4 (12.0s–15.0s):** Synchronized breathing hold, ribbon shimmer wave, seamless looping embers.
- **3 Live Themes & Optional Split-Screen Code Panel:** `pink`, `red`, and `white`.

## Setup

```powershell
pip install -r requirements.txt
```

## Run

```powershell
# Live 60 FPS GPU preview window
python render.py

# Live preview in red or white theme, or full-frame without code panel
python render.py --theme red
python render.py --theme white --no-split

# Save full-res 1080x1920 PNG snapshots at specific timestamps (seconds)
python render.py --snap 1.2,7.5,13.5 --out snaps

# Render full 15s 1080x1920 @ 60 FPS H.264 MP4 video
python render.py --theme pink --tag "for you" --video bouquet.mp4
```

### Live Preview Controls
- `Space` — Restart 15s animation
- `P` — Pause / Resume
- `1` / `2` / `3` — Switch `pink` / `red` / `white` theme live
- `S` — Toggle split-screen scrolling code panel live
- `Left` / `Right` — Scrub timeline backward / forward
- `Esc` — Quit
