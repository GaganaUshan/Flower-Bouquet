"""Real-time OpenGL 3.3 Core (moderngl) 3D Bouquet Renderer with GLSL shaders, HDR bloom, and code panel."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import io
import keyword
import math
import tokenize
import moderngl
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import (
    CAPTION_1,
    CAPTION_2,
    PHASE_0_END,
    PHASE_1_END,
    PHASE_2_END,
    PHASE_3_END,
    STAGE_RATIO,
    THEMES,
    Theme,
)
from gpu_geometry import (
    RoseSpec,
    build_cone_wrap_mesh,
    build_leaves_mesh,
    build_luminous_particles,
    build_ribbon_bow_mesh,
    build_rose_petal_mesh,
    build_rose_specs,
    build_stems_mesh,
    build_tag_card_mesh,
    clamp,
    get_camera_state,
    look_at_matrix,
    perspective_matrix,
    rotation_matrix_xyz,
    smootherstep,
    smoothstep,
)


# ---------------------------------------------------------------------------
# Font Helpers for Tag Texture, Captions & Code Panel
# ---------------------------------------------------------------------------
def _load_font(size: int, prefer_sans: bool = False) -> ImageFont.FreeTypeFont:
    mono = [
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/CascadiaMono.ttf",
        "C:/Windows/Fonts/lucon.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/System/Library/Fonts/Menlo.ttc",
    ]
    sans = [
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/georgia.ttf",
        "C:/Windows/Fonts/consola.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in (sans if prefer_sans else mono):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# GLSL 330 Core Shaders
# ---------------------------------------------------------------------------
QUAD_VS = """
#version 330 core
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

BG_FS = """
#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform vec3 u_bg;
uniform vec3 u_bg_glow;
uniform float u_time;
void main() {
    vec2 p = v_uv - vec2(0.5, 0.54);
    p.x *= 0.72;
    float d = length(p);
    float pulse = 0.88 + 0.12 * sin(u_time * 6.28318 * 2.0);
    float halo = exp(-d * d * 4.2) * pulse;
    vec3 col = u_bg + u_bg_glow * halo * 1.15;
    fragColor = vec4(col, 1.0);
}
"""

PETAL_VS = """
#version 330 core
in vec3 in_p0;    // (u in [-1,1], v in [0,1], ring in [0,1])
in vec2 in_p1;    // (spiral_angle, petal_seed)

uniform mat4 u_mvp;
uniform mat4 u_model;
uniform float u_bloom;
uniform float u_bud_factor;
uniform float u_scale;
uniform float u_time;

out vec3 v_world_pos;
out vec3 v_normal;
out vec2 v_uv;
out float v_ring;
out float v_seed;
out float v_rp;

vec3 eval_petal(float u, float v, float ring, float ang, float rp) {
    float width_prof = sin(clamp(v, 0.02, 1.0) * 3.14159 * 0.90) * (0.62 + 0.42 * v);
    float open_ang = 0.16 + 1.02 * ring * rp * u_bud_factor;
    float r_base = (0.05 + 0.42 * pow(max(0.0, ring), 0.86)) * (0.30 + 0.70 * rp);
    float p_len = (0.24 + 0.52 * ring) * (0.28 + 0.72 * rp);
    float p_wid = (0.17 + 0.30 * ring) * (0.42 + 0.58 * rp) * width_prof;

    // Cupped velvet curl + delicate organic edge wave
    float curl = 0.28 * v * v * (0.35 + 0.65 * rp) * cos(u * 1.25);
    float tip_roll = 0.11 * pow(v, 3.0) * rp * ring;
    float px = u * p_wid;
    float py = v * p_len * 0.94 - curl * 0.22 - tip_roll - 0.16 * ring * rp;
    float pz = r_base + v * p_len * open_ang - 0.14 * (u * u) * (1.0 - 0.35 * ring) + tip_roll * 0.5;

    float ca = cos(ang);
    float sa = sin(ang);
    return vec3(px * ca + pz * sa, py, -px * sa + pz * ca) * u_scale;
}

void main() {
    float u = in_p0.x;
    float v = in_p0.y;
    float ring = in_p0.z;
    float ang = in_p1.x;
    float seed = in_p1.y;

    float rp = clamp((u_bloom * 1.38) - ring * 0.42, 0.0, 1.0);
    rp = rp * rp * (3.0 - 2.0 * rp);

    vec3 local = eval_petal(u, v, ring, ang, rp);
    // Analytical finite-difference normal for crisp Fresnel & specular rim
    float eps = 0.025;
    vec3 du = eval_petal(u + eps, v, ring, ang, rp) - eval_petal(u - eps, v, ring, ang, rp);
    vec3 dv = eval_petal(u, min(1.0, v + eps), ring, ang, rp) - eval_petal(u, max(0.0, v - eps), ring, ang, rp);
    vec3 n_local = normalize(cross(du, dv) + vec3(0.0, 1e-4, 0.0));

    vec4 world = u_model * vec4(local, 1.0);
    v_world_pos = world.xyz;
    v_normal = normalize(mat3(u_model) * n_local);
    v_uv = vec2(u, v);
    v_ring = ring;
    v_seed = seed;
    v_rp = rp;

    gl_Position = u_mvp * world;
}
"""

PETAL_FS = """
#version 330 core
in vec3 v_world_pos;
in vec3 v_normal;
in vec2 v_uv;
in float v_ring;
in float v_seed;
in float v_rp;

uniform vec3 u_cam_pos;
uniform vec3 u_rose_dark;
uniform vec3 u_rose_mid;
uniform vec3 u_rose_bright;
uniform vec3 u_rose_core;
uniform float u_color_shift;
uniform float u_pulse;
uniform float u_time;
uniform float u_pass; // 0 = velvet translucent base, 1 = additive crystalline rim & core glow

out vec4 fragColor;

void main() {
    if (v_rp < 0.02) discard;

    vec3 N = normalize(v_normal);
    vec3 V = normalize(u_cam_pos - v_world_pos);
    if (!gl_FrontFacing) N = -N;

    float ndv = clamp(abs(dot(N, V)), 0.0, 1.0);
    float fresnel = pow(max(0.0, 1.0 - ndv), 2.35);

    vec3 L = normalize(vec3(0.35, 0.82, 0.58));
    float diff = 0.45 + 0.55 * max(dot(N, L), 0.0);

    float u = v_uv.x;
    float v = v_uv.y;

    // Delicate procedural petal veins radiating from base
    float vein_fan = sin((u * 14.0 / (0.35 + v)) + v * 4.5 + v_seed * 6.283);
    float veins = smoothstep(0.68, 0.98, abs(vein_fan)) * (0.25 + 0.75 * v) * 0.28;

    // Inner core subsurface glow + outer translucent rim frost
    float core_glow = exp(-v_ring * 3.1) * (1.0 - 0.55 * v);
    float rim_frost = smoothstep(0.62, 1.0, v) * (0.45 + 0.55 * fresnel);

    float grad = clamp(0.22 + 0.52 * v + 0.22 * (1.0 - v_ring) + u_color_shift, 0.0, 1.0);
    vec3 base_col = mix(u_rose_dark, u_rose_mid, smoothstep(0.0, 0.55, grad));
    base_col = mix(base_col, u_rose_bright, smoothstep(0.45, 1.0, grad));

    // Subtle sparkle micro-glint
    float glint = pow(max(0.0, sin(u * 31.0 + v * 23.0 + u_time * 12.566 + v_seed * 19.0)), 14.0) * 0.35;

    if (u_pass < 0.5) {
        vec3 col = base_col * diff * (0.65 + 0.35 * v_rp);
        col += u_rose_core * (core_glow * 0.55 + u_pulse * (1.0 - v_ring) * 0.35);
        col += u_rose_bright * (veins * 0.45 + rim_frost * 0.38);
        float alpha = clamp(0.58 + 0.34 * (1.0 - v * 0.3) + 0.18 * fresnel, 0.0, 0.92) * smoothstep(0.02, 0.22, v_rp);
        fragColor = vec4(col, alpha);
    } else {
        // Additive crystalline Fresnel & subsurface glow pass (ice-flower radiance!)
        vec3 glow_col = u_rose_bright * (fresnel * 0.65 + rim_frost * 0.42 + veins * 0.55 + glint);
        glow_col += u_rose_core * (core_glow * (0.72 + u_pulse * 0.95));
        float alpha = smoothstep(0.02, 0.25, v_rp) * 0.62;
        fragColor = vec4(glow_col * alpha, alpha);
    }
}
"""

MESH_VS = """
#version 330 core
in vec3 in_pos;
in vec3 in_norm;
in vec2 in_uv;
in vec2 in_meta;

uniform mat4 u_mvp;
uniform mat4 u_model;

out vec3 v_world_pos;
out vec3 v_normal;
out vec2 v_uv;
out vec2 v_meta;

void main() {
    vec4 world = u_model * vec4(in_pos, 1.0);
    v_world_pos = world.xyz;
    v_normal = normalize(mat3(u_model) * in_norm);
    v_uv = in_uv;
    v_meta = in_meta;
    gl_Position = u_mvp * world;
}
"""

MESH_FS = """
#version 330 core
in vec3 v_world_pos;
in vec3 v_normal;
in vec2 v_uv;
in vec2 v_meta;

uniform vec3 u_cam_pos;
uniform vec3 u_col_dark;
uniform vec3 u_col_light;
uniform vec3 u_col_edge;
uniform float u_progress;   // growth / extrude progress
uniform float u_progress2;  // secondary progress (e.g. bow)
uniform float u_shimmer;    // Phase 4 ribbon shimmer phase
uniform float u_shimmer_w;  // Phase 4 ribbon shimmer weight
uniform float u_time;
uniform int u_mode;         // 0=stems, 1=leaves, 2=cone wrap, 3=ribbon/bow

out vec4 fragColor;

void main() {
    vec3 N = normalize(v_normal);
    vec3 V = normalize(u_cam_pos - v_world_pos);
    if (!gl_FrontFacing) N = -N;

    float ndv = clamp(abs(dot(N, V)), 0.0, 1.0);
    float fresnel = pow(max(0.0, 1.0 - ndv), 2.2);
    vec3 L = normalize(vec3(0.3, 0.8, 0.6));
    float diff = 0.42 + 0.58 * max(dot(N, L), 0.0);

    if (u_mode == 0) {
        // Stems: meta = (delay, s along stem)
        float grow = smoothstep(v_meta.x, v_meta.x + 0.11, u_time);
        if (v_meta.y > grow || grow < 0.02) discard;
        vec3 col = mix(u_col_dark, u_col_light, diff) + u_col_light * fresnel * 0.25;
        fragColor = vec4(col, 0.90 * smoothstep(0.0, 0.15, grow));
    } else if (u_mode == 1) {
        // Foliage leaves: meta = (delay, v along leaf)
        float grow = smoothstep(v_meta.x, v_meta.x + 0.11, u_time);
        if (v_meta.y > grow || grow < 0.02) discard;
        float midrib = exp(-pow((v_uv.x - 0.5) * 9.0, 2.0)) * 0.35;
        vec3 col = mix(u_col_dark, u_col_light, diff * 0.75 + midrib) + u_col_light * fresnel * 0.55;
        fragColor = vec4(col, (0.55 + 0.30 * fresnel) * grow);
    } else if (u_mode == 2) {
        // Frosted translucent V-cone wrap: meta = (height h, is_rim)
        if (v_meta.x > u_progress || u_progress < 0.01) discard;
        float edge_fade = smoothstep(u_progress, max(0.0, u_progress - 0.08), v_meta.x);
        // Subtle silk/frosted diagonal weave
        float weave = 0.5 + 0.5 * sin((v_uv.x * 90.0 + v_uv.y * 45.0)) * sin((v_uv.x * 90.0 - v_uv.y * 45.0));
        vec3 col = mix(u_col_dark, u_col_light, diff * 0.65 + weave * 0.18);
        col += u_col_edge * (fresnel * 0.85 + v_meta.y * 0.85);
        float alpha = clamp(0.24 + 0.44 * fresnel + 0.35 * v_meta.y, 0.0, 0.88) * edge_fade;
        fragColor = vec4(col, alpha);
    } else {
        // Satin ribbon & bow: meta.x = 0 (waist) or 1 (bow/tails), meta.y = u_shimmer
        float prog = (v_meta.x < 0.5) ? u_progress : u_progress2;
        if (prog < 0.01) discard;
        if (v_meta.x < 0.5 && v_meta.y > prog) discard;
        if (v_meta.x >= 0.5 && v_meta.y > prog) discard;

        float shim_d = abs(fract(v_meta.y - u_shimmer + 0.5) - 0.5);
        float shim = u_shimmer_w * exp(-pow(shim_d / 0.10, 2.0));
        float satin = pow(max(dot(reflect(-L, N), V), 0.0), 12.0) * 0.55;
        vec3 col = mix(u_col_dark, u_col_light, diff * 0.7 + 0.3) + u_col_edge * (fresnel * 0.45 + satin + shim * 1.35);
        fragColor = vec4(col, 0.94 * smoothstep(0.0, 0.12, prog));
    }
}
"""

TAG_VS = """
#version 330 core
in vec3 in_pos;
in vec2 in_uv;
uniform mat4 u_mvp;
uniform mat4 u_model;
out vec2 v_uv;
void main() {
    v_uv = in_uv;
    gl_Position = u_mvp * u_model * vec4(in_pos, 1.0);
}
"""

TAG_FS = """
#version 330 core
in vec2 v_uv;
uniform sampler2D u_tex;
uniform vec3 u_border_col;
uniform float u_alpha;
out vec4 fragColor;
void main() {
    if (u_alpha < 0.01) discard;
    if (v_uv.x < 0.0) {
        // Hanging silk string
        fragColor = vec4(u_border_col * 0.95, u_alpha * 0.85);
        return;
    }
    vec4 tex = texture(u_tex, v_uv);
    fragColor = vec4(tex.rgb, tex.a * u_alpha);
}
"""

PARTICLE_VS = """
#version 330 core
in vec3 in_pos;
in vec3 in_aux;
in vec4 in_params;   // (kind, delay, duration, phase)
in vec2 in_extra;    // (size, color_mix)

uniform mat4 u_mvp;
uniform float u_time;
uniform float u_point_scale;
uniform vec3 u_rose_mid;
uniform vec3 u_rose_bright;
uniform vec3 u_rose_core;
uniform vec3 u_wrap_edge;
uniform vec3 u_dust_col;

out vec3 v_color;
out float v_alpha;

void main() {
    float kind = in_params.x;
    float delay = in_params.y;
    float dur = max(0.001, in_params.z);
    float phase = in_params.w;
    float psize = in_extra.x;
    float cmix = in_extra.y;

    float prog = smoothstep(delay, delay + dur, u_time);
    vec3 pos = in_pos;
    float alpha = 0.0;
    vec3 col = u_dust_col;

    float twinkle = 0.55 + 0.45 * sin(u_time * 6.28318 * 4.0 + phase);

    if (kind < 0.5) {
        // Rose shimmer grains
        if (prog > 0.01) {
            float breath = 1.0 + 0.025 * sin(u_time * 6.28318 * 3.0);
            float burst = sin(clamp((u_time - (delay + dur * 0.5)) / 0.14, 0.0, 1.0) * 3.14159);
            pos = in_pos * breath + in_aux * (0.04 * sin(u_time * 6.28318 * 2.0 + phase) + burst * 0.06);
            col = mix(u_rose_mid, u_rose_bright, cmix);
            col = mix(col, u_rose_core, smoothstep(0.65, 1.0, cmix) + burst * 0.4);
            alpha = prog * (0.28 + 0.52 * twinkle + 0.35 * burst);
        }
    } else if (kind < 1.5) {
        // Frosted cone wrap sparkle grains
        if (prog > 0.01) {
            col = mix(u_wrap_edge * 0.7, u_wrap_edge * 1.25, cmix);
            alpha = prog * (0.14 + 0.32 * twinkle);
        }
    } else if (kind < 2.5) {
        // Orbiting & wind-biased drifting petal embers (seamless integer cycles)
        if (prog > 0.01) {
            float a0 = in_pos.x;
            float rad = in_pos.y;
            float y0 = in_pos.z;
            float cycles = in_aux.x;
            float wind_amp = in_aux.y;
            float bob_amp = in_aux.z;

            float wind_w = smoothstep(0.2667, 0.5333, u_time);
            float theta = a0 + 6.2831853 * u_time * cycles;
            float wx = wind_w * wind_amp * sin(6.2831853 * u_time * 2.0 + phase);
            pos = vec3(
                rad * cos(theta) + wx,
                y0 + bob_amp * sin(6.2831853 * u_time * 2.0 + phase),
                rad * 0.75 * sin(theta)
            );
            col = mix(u_rose_mid, u_rose_core, cmix);
            alpha = prog * (0.35 + 0.55 * twinkle);
        }
    } else {
        // Deep-space ambient bokeh dust motes
        float rad = in_aux.x;
        float spd = in_aux.y;
        float ph2 = in_aux.z;
        float ang = 6.2831853 * u_time * spd + ph2;
        pos = in_pos + vec3(rad * cos(ang), rad * 0.7 * sin(ang), rad * 0.4 * sin(ang * 0.5));
        col = mix(u_dust_col * 0.65, vec3(1.0), cmix * 0.45);
        alpha = 0.22 + 0.50 * twinkle;
    }

    vec4 clip = u_mvp * vec4(pos, 1.0);
    gl_Position = clip;
    float dist = max(0.8, clip.w);
    gl_PointSize = clamp((psize * u_point_scale) / dist, 1.0, 26.0);
    v_color = col;
    v_alpha = alpha;
}
"""

PARTICLE_FS = """
#version 330 core
in vec3 v_color;
in float v_alpha;
out vec4 fragColor;
void main() {
    if (v_alpha < 0.01) discard;
    vec2 c = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(c, c);
    if (r2 > 1.0) discard;
    float soft = exp(-r2 * 4.2);
    float core = exp(-r2 * 14.0) * 0.65;
    fragColor = vec4(v_color * (soft + core) * v_alpha, (soft + core) * v_alpha);
}
"""

BLOOM_THRESH_FS = """
#version 330 core
in vec2 v_uv;
uniform sampler2D u_tex;
uniform float u_thresh;
out vec4 fragColor;
void main() {
    vec3 col = texture(u_tex, v_uv).rgb;
    if (any(isnan(col)) || any(isinf(col))) col = vec3(0.0);
    col = clamp(col, vec3(0.0), vec3(12.0));
    float lum = dot(col, vec3(0.2126, 0.7152, 0.0722));
    float soft = smoothstep(u_thresh, u_thresh + 0.45, lum);
    fragColor = vec4(col * soft, 1.0);
}
"""

BLUR_FS = """
#version 330 core
in vec2 v_uv;
uniform sampler2D u_tex;
uniform vec2 u_dir;
out vec4 fragColor;
void main() {
    vec2 step_uv = u_dir / vec2(textureSize(u_tex, 0));
    vec3 sum = texture(u_tex, v_uv).rgb * 0.227027;
    float w[4] = float[](0.1945946, 0.1216216, 0.054054, 0.016216);
    for (int i = 1; i <= 4; ++i) {
        sum += texture(u_tex, v_uv + step_uv * float(i) * 1.45).rgb * w[i - 1];
        sum += texture(u_tex, v_uv - step_uv * float(i) * 1.45).rgb * w[i - 1];
    }
    fragColor = vec4(sum, 1.0);
}
"""

COMPOSITE_FS = """
#version 330 core
in vec2 v_uv;
uniform sampler2D u_scene;
uniform sampler2D u_bloom1;
uniform sampler2D u_bloom2;
uniform sampler2D u_caption_tex;
uniform sampler2D u_code_tex;
uniform sampler2D u_header_tex;
uniform int u_split;
uniform float u_stage_ratio;
uniform float u_scroll_v;
uniform float u_code_view_frac;
uniform vec3 u_code_bg;
out vec4 fragColor;

vec3 aces_tonemap(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
    // OpenGL v_uv.y = 1.0 at top of screen, 0.0 at bottom
    float top_cut = (u_split == 1) ? (1.0 - u_stage_ratio) : 0.0;

    if (u_split == 0 || v_uv.y >= top_cut) {
        vec2 suv = vec2(v_uv.x, (v_uv.y - top_cut) / max(0.001, 1.0 - top_cut));
        vec3 hdr = texture(u_scene, suv).rgb;
        vec3 b1 = texture(u_bloom1, suv).rgb;
        vec3 b2 = texture(u_bloom2, suv).rgb;
        vec3 col = hdr + b1 * 0.72 + b2 * 0.55;
        col = aces_tonemap(col * 1.12);
        // Subtle cinematic vignette
        vec2 vp = suv - 0.5;
        col *= clamp(1.0 - dot(vp, vp) * 0.55, 0.45, 1.0);
        // Gamma encode to sRGB
        col = pow(max(col, vec3(0.0)), vec3(1.0 / 2.2));

        // Blend crisp typewriter caption overlay (PIL image has y=0 at top)
        vec4 cap = texture(u_caption_tex, vec2(suv.x, 1.0 - suv.y));
        col = mix(col, cap.rgb, cap.a);
        fragColor = vec4(col, 1.0);
    } else {
        // Bottom scrolling syntax-highlighted code panel
        float py = v_uv.y / max(0.001, top_cut); // 1.0 at divider top, 0.0 at bottom
        float header_frac = 0.065;
        if (py > 1.0 - header_frac) {
            float hy = (1.0 - py) / header_frac;
            vec3 hcol = texture(u_header_tex, vec2(v_uv.x, hy)).rgb;
            fragColor = vec4(hcol, 1.0);
        } else {
            float body_y = (1.0 - header_frac - py) / (1.0 - header_frac); // 0 at top of code, 1 at bottom
            float tex_y = fract(u_scroll_v + body_y * u_code_view_frac);
            vec3 ccol = texture(u_code_tex, vec2(v_uv.x, tex_y)).rgb;
            float fade_top = smoothstep(0.0, 0.08, body_y);
            float fade_bot = smoothstep(1.0, 0.84, body_y);
            ccol = mix(u_code_bg, ccol, fade_top * fade_bot);
            fragColor = vec4(ccol, 1.0);
        }
    }
}
"""


# ---------------------------------------------------------------------------
# GPU Code Panel & Tag Texture Builders
# ---------------------------------------------------------------------------
def _render_tag_texture(tag_text: str, theme: Theme) -> Image.Image:
    w, h = 512, 200
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    bg = (*theme.tag_bg, 225)
    border = (*theme.tag_border, 245)
    draw.rounded_rectangle([(8, 8), (w - 8, h - 8)], radius=24, fill=bg, outline=border, width=5)
    draw.rounded_rectangle([(18, 18), (w - 18, h - 18)], radius=16, outline=(*theme.tag_border, 110), width=2)
    # Small eyelet hole at top center
    draw.ellipse([(w // 2 - 8, 22), (w // 2 + 8, 38)], fill=(5, 5, 10, 255), outline=border, width=2)

    font = _load_font(62, prefer_sans=True)
    label = tag_text.strip() or "for you"
    bbox = draw.textbbox((0, 0), label, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx = (w - tw) // 2 - bbox[0]
    ty = (h - th) // 2 - bbox[1] + 8
    draw.text((tx, ty), label, fill=(*theme.tag_text, 255), font=font)
    return img


def _render_code_textures(
    width: int,
    panel_h: int,
    theme: Theme,
    source_paths: List[Path],
) -> Tuple[Image.Image, Image.Image, float]:
    """Pre-render syntax-highlighted code canvas & header bar as GPU textures."""
    header_h = 46
    hdr = Image.new("RGB", (width, header_h), (14, 14, 22))
    hdraw = ImageDraw.Draw(hdr)
    hdraw.line([(0, 0), (width, 0)], fill=theme.divider, width=2)
    hdraw.line([(0, header_h - 1), (width, header_h - 1)], fill=(28, 28, 42), width=1)
    cy = header_h // 2
    for cx, col in [(28, (235, 92, 92)), (52, (238, 188, 72)), (76, (92, 204, 118))]:
        hdraw.ellipse([(cx - 6, cy - 6), (cx + 6, cy + 6)], fill=col)
    hfont = _load_font(16)
    hdraw.text((104, cy - 9), f"bouquet_gpu.py  —  theme:{theme.name}  |  OPENGL GLSL SHADERS", fill=(182, 188, 208), font=hfont)

    chunks = []
    for p in source_paths:
        if p.exists():
            chunks.append(f"# === {p.name} ===\n" + p.read_text(encoding="utf-8", errors="ignore"))
    code_text = "\n\n".join(chunks) if chunks else "# GPU 3D Bouquet\n"
    all_lines = code_text.splitlines()
    lines = all_lines[:260]
    line_h = 24
    total_h = max(panel_h + 400, len(lines) * line_h + 64)

    img = Image.new("RGB", (width, total_h), theme.code_bg)
    draw = ImageDraw.Draw(img)
    font = _load_font(17)
    gutter_w = 64
    draw.line([(gutter_w, 0), (gutter_w, total_h)], fill=(24, 24, 36), width=1)

    for idx in range(len(lines)):
        draw.text((14, 20 + idx * line_h), f"{idx + 1:3d}", fill=(72, 76, 96), font=font)

    def tok_col(ttype: int, tstr: str) -> Tuple[int, int, int]:
        if ttype == tokenize.COMMENT:
            return (104, 112, 134)
        if ttype == tokenize.STRING:
            return (152, 214, 168)
        if ttype == tokenize.NUMBER:
            return (242, 184, 118)
        if ttype == tokenize.NAME:
            if keyword.iskeyword(tstr):
                return theme.code_accent
            if tstr in ("np", "math", "moderngl", "glfw", "self", "True", "False", "None"):
                return (132, 194, 248)
            if tstr[0].isupper():
                return (245, 212, 136)
            return (216, 220, 232)
        if ttype == tokenize.OP:
            return (158, 168, 194)
        return (195, 200, 214)

    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(code_text + "\n").readline))
        for ttype, tstr, (srow, scol), _, _ in tokens:
            if ttype in (tokenize.NEWLINE, tokenize.NL, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER, tokenize.ENCODING):
                continue
            if srow < 1 or srow > len(lines):
                continue
            col_rgb = tok_col(ttype, tstr)
            for off, part in enumerate(tstr.split("\n")):
                r_idx = (srow - 1) + off
                if r_idx >= len(lines):
                    break
                x = gutter_w + 18 + (scol if off == 0 else 0) * 10
                if x < width - 16:
                    draw.text((x, 20 + r_idx * line_h), part, fill=col_rgb, font=font)
    except tokenize.TokenError:
        for idx, line in enumerate(lines):
            draw.text((gutter_w + 18, 20 + idx * line_h), line[:92], fill=(205, 210, 224), font=font)

    view_frac = min(1.0, max(0.05, (panel_h - header_h) / float(total_h)))
    return img, hdr, view_frac


# ---------------------------------------------------------------------------
# Main ModernGL Bouquet Engine
# ---------------------------------------------------------------------------
class GPUBouquetRenderer:
    """Real-time OpenGL 3.3 Core 3D Bouquet Renderer with HDR bloom, 110k particles & code panel."""

    def __init__(
        self,
        ctx: moderngl.Context,
        width: int,
        height: int,
        theme_name: str = "pink",
        tag_text: str = "for you",
        split_screen: bool = True,
        seed: int = 20260420,
        code_sources: Optional[List[Path]] = None,
    ) -> None:
        self.ctx = ctx
        self.width = width
        self.height = height
        self.tag_text = tag_text
        self.split_screen = split_screen
        self.code_sources = code_sources or []
        self.theme = THEMES[theme_name]

        self.ctx.enable(moderngl.PROGRAM_POINT_SIZE)

        # Stage dimensions for HDR 3D rendering
        self.stage_w = width
        self.stage_h = int(height * STAGE_RATIO) if split_screen else height

        # Compile GLSL programs
        self.bg_prog = ctx.program(vertex_shader=QUAD_VS, fragment_shader=BG_FS)
        self.petal_prog = ctx.program(vertex_shader=PETAL_VS, fragment_shader=PETAL_FS)
        self.mesh_prog = ctx.program(vertex_shader=MESH_VS, fragment_shader=MESH_FS)
        self.tag_prog = ctx.program(vertex_shader=TAG_VS, fragment_shader=TAG_FS)
        self.particle_prog = ctx.program(vertex_shader=PARTICLE_VS, fragment_shader=PARTICLE_FS)
        self.bloom_thresh_prog = ctx.program(vertex_shader=QUAD_VS, fragment_shader=BLOOM_THRESH_FS)
        self.blur_prog = ctx.program(vertex_shader=QUAD_VS, fragment_shader=BLUR_FS)
        self.comp_prog = ctx.program(vertex_shader=QUAD_VS, fragment_shader=COMPOSITE_FS)

        # Fullscreen quad
        quad_vbo = ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], dtype=np.float32).tobytes())
        self.quad_bg = ctx.vertex_array(self.bg_prog, [(quad_vbo, "2f", "in_pos")])
        self.quad_thresh = ctx.vertex_array(self.bloom_thresh_prog, [(quad_vbo, "2f", "in_pos")])
        self.quad_blur = ctx.vertex_array(self.blur_prog, [(quad_vbo, "2f", "in_pos")])
        self.quad_comp = ctx.vertex_array(self.comp_prog, [(quad_vbo, "2f", "in_pos")])

        # Build 3D procedural geometry once & upload to GPU
        self.roses: List[RoseSpec] = build_rose_specs()
        self._build_geometry_vaos(seed)

        # Framebuffers for HDR scene + 2-scale GPU Bloom
        self._init_framebuffers()

        # Captions & theme textures
        self.caption_font = _load_font(36, prefer_sans=False)
        self._last_caption_key = ""
        self.caption_tex = ctx.texture((self.stage_w, self.stage_h), 4)
        self.caption_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._clear_caption_tex()

        self.tag_tex: Optional[moderngl.Texture] = None
        self.code_tex: Optional[moderngl.Texture] = None
        self.header_tex: Optional[moderngl.Texture] = None
        self.code_view_frac: float = 0.25
        self.set_theme(theme_name)

    def _build_geometry_vaos(self, seed: int) -> None:
        # 1. Rose petal mesh (shared across all 12 roses, animated in vertex shader)
        pv, pi = build_rose_petal_mesh(n_petals=34, nu=9, nv=11)
        self.petal_vao = self.ctx.vertex_array(
            self.petal_prog,
            [(self.ctx.buffer(pv.tobytes()), "3f 2f", "in_p0", "in_p1")],
            self.ctx.buffer(pi.tobytes()),
        )

        # 2. Stems, Leaves, V-Cone Wrap, Ribbon/Bow
        def make_mesh_vao(verts: np.ndarray, idx: np.ndarray) -> moderngl.VertexArray:
            return self.ctx.vertex_array(
                self.mesh_prog,
                [(self.ctx.buffer(verts.tobytes()), "3f 3f 2f 2f", "in_pos", "in_norm", "in_uv", "in_meta")],
                self.ctx.buffer(idx.tobytes()),
            )

        self.stems_vao = make_mesh_vao(*build_stems_mesh(self.roses))
        self.leaves_vao = make_mesh_vao(*build_leaves_mesh())
        self.cone_vao = make_mesh_vao(*build_cone_wrap_mesh())
        self.ribbon_vao = make_mesh_vao(*build_ribbon_bow_mesh())

        # 3. Gift tag card
        tv, ti = build_tag_card_mesh()
        self.tag_vao = self.ctx.vertex_array(
            self.tag_prog,
            [(self.ctx.buffer(tv.tobytes()), "3f 2f", "in_pos", "in_uv")],
            self.ctx.buffer(ti.tobytes()),
        )

        # 4. 110,000+ Luminous Particle Grains
        parts = build_luminous_particles(self.roses, seed=seed)
        self.particle_count = parts.shape[0]
        self.particle_vao = self.ctx.vertex_array(
            self.particle_prog,
            [(self.ctx.buffer(parts.tobytes()), "3f 3f 4f 2f", "in_pos", "in_aux", "in_params", "in_extra")],
        )

    def _init_framebuffers(self) -> None:
        sw, sh = self.stage_w, self.stage_h
        self.scene_tex = self.ctx.texture((sw, sh), 4, dtype="f2")
        self.scene_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.scene_depth = self.ctx.depth_renderbuffer((sw, sh))
        self.scene_fbo = self.ctx.framebuffer(color_attachments=[self.scene_tex], depth_attachment=self.scene_depth)

        # Half-res & quarter-res ping-pong bloom targets
        w1, h1 = max(2, sw // 2), max(2, sh // 2)
        w2, h2 = max(2, sw // 4), max(2, sh // 4)
        self.b1_a = self.ctx.texture((w1, h1), 4, dtype="f2")
        self.b1_b = self.ctx.texture((w1, h1), 4, dtype="f2")
        self.b2_a = self.ctx.texture((w2, h2), 4, dtype="f2")
        self.b2_b = self.ctx.texture((w2, h2), 4, dtype="f2")
        for tex in (self.b1_a, self.b1_b, self.b2_a, self.b2_b):
            tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            tex.repeat_x = False
            tex.repeat_y = False

        self.fbo_b1_a = self.ctx.framebuffer(color_attachments=[self.b1_a])
        self.fbo_b1_b = self.ctx.framebuffer(color_attachments=[self.b1_b])
        self.fbo_b2_a = self.ctx.framebuffer(color_attachments=[self.b2_a])
        self.fbo_b2_b = self.ctx.framebuffer(color_attachments=[self.b2_b])

        # Offscreen output FBO for PNG snapshots & FFmpeg video capture
        self.out_tex = self.ctx.texture((self.width, self.height), 3)
        self.out_fbo = self.ctx.framebuffer(color_attachments=[self.out_tex])

    def set_theme(self, theme_name: str) -> None:
        self.theme = THEMES[theme_name]
        # Rebuild tag texture & code panel textures for this theme
        if self.tag_tex:
            self.tag_tex.release()
        tag_img = _render_tag_texture(self.tag_text, self.theme)
        self.tag_tex = self.ctx.texture(tag_img.size, 4, tag_img.tobytes())
        self.tag_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)

        if self.code_tex:
            self.code_tex.release()
        if self.header_tex:
            self.header_tex.release()
        panel_h = max(120, self.height - int(self.height * STAGE_RATIO))
        code_img, hdr_img, view_frac = _render_code_textures(self.width, panel_h, self.theme, self.code_sources)
        self.code_view_frac = view_frac
        self.code_tex = self.ctx.texture(code_img.size, 3, code_img.tobytes())
        self.code_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.code_tex.repeat_y = True
        self.header_tex = self.ctx.texture(hdr_img.size, 3, hdr_img.tobytes())
        self.header_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._last_caption_key = ""

    def _clear_caption_tex(self) -> None:
        zeros = bytes(self.stage_w * self.stage_h * 4)
        self.caption_tex.write(zeros)

    def _update_caption_texture(self, t: float) -> None:
        text = ""
        alpha = 0.0
        y_frac = 0.89

        if t < PHASE_1_END + 0.04:
            tp = clamp((t - 0.008) / max(1e-4, PHASE_0_END - 0.005), 0.0, 1.0)
            fade = 1.0 - smoothstep(PHASE_0_END + 0.09, PHASE_1_END + 0.02, t)
            n = int(round(tp * len(CAPTION_1)))
            if n > 0 and fade > 0.02:
                cur = "▌" if (tp < 1.0 or int(t * 30) % 2 == 0) else " "
                text = CAPTION_1[:n] + (cur if tp < 1.0 or t < PHASE_0_END + 0.08 else "")
                alpha = fade
                y_frac = 0.88
        elif t >= 0.62:
            tp = clamp((t - 0.62) / max(1e-4, PHASE_3_END - 0.64), 0.0, 1.0)
            n = int(round(tp * len(CAPTION_2)))
            if n > 0:
                show_cur = tp < 1.0 or (t < PHASE_3_END + 0.06 and int(t * 30) % 2 == 0)
                text = CAPTION_2[:n] + ("▌" if show_cur else "")
                alpha = 1.0
                y_frac = 0.90

        key = f"{self.theme.name}|{text}|{int(alpha * 30)}"
        if key == self._last_caption_key:
            return
        self._last_caption_key = key

        if not text or alpha <= 0.01:
            self._clear_caption_tex()
            return

        img = Image.new("RGBA", (self.stage_w, self.stage_h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        bbox = draw.textbbox((0, 0), text, font=self.caption_font)
        tw = bbox[2] - bbox[0]
        x = (self.stage_w - tw) // 2
        y = int(self.stage_h * y_frac)
        a_byte = int(255 * alpha)
        r, g, b = self.theme.caption_color
        # Soft drop shadow for clean legibility over glowing particles
        draw.text((x + 2, y + 2), text, fill=(0, 0, 0, int(a_byte * 0.72)), font=self.caption_font)
        draw.text((x, y), text, fill=(r, g, b, a_byte), font=self.caption_font)
        self.caption_tex.write(img.tobytes())

    # -----------------------------------------------------------------------
    # Render Frame (To Screen or Offscreen FBO)
    # -----------------------------------------------------------------------
    def render(self, t: float, target_fbo: Optional[moderngl.Framebuffer] = None, viewport: Optional[Tuple[int, int, int, int]] = None) -> None:
        self._update_caption_texture(t)

        # Compute camera & view-projection matrix
        cam_pos, look_at, fov_rad = get_camera_state(t)
        aspect = self.stage_w / float(self.stage_h)
        proj = perspective_matrix(fov_rad, aspect, 0.1, 60.0)
        view = look_at_matrix(cam_pos, look_at, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        vp = (proj @ view).astype(np.float32)
        vp_bytes = vp.T.tobytes()  # OpenGL column-major

        # -------------------------------------------------------------------
        # PASS 1: Render 3D Scene into HDR RGBA16F Framebuffer
        # -------------------------------------------------------------------
        self.scene_fbo.use()
        self.ctx.viewport = (0, 0, self.stage_w, self.stage_h)
        self.ctx.clear(0.0, 0.0, 0.0, 1.0, depth=1.0)

        # 1a. Deep atmospheric backdrop
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.BLEND)
        self.bg_prog["u_bg"].value = self.theme.f3(self.theme.bg)
        self.bg_prog["u_bg_glow"].value = self.theme.f3(self.theme.bg_glow)
        self.bg_prog["u_time"].value = t
        self.quad_bg.render(moderngl.TRIANGLE_STRIP)

        # 1b. Stems & Foliage Leaves (depth tested)
        self.ctx.enable(moderngl.DEPTH_TEST)
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)

        ident = np.eye(4, dtype=np.float32)
        self.mesh_prog["u_mvp"].write(vp_bytes)
        self.mesh_prog["u_model"].write(ident.T.tobytes())
        self.mesh_prog["u_cam_pos"].value = tuple(float(x) for x in cam_pos)
        self.mesh_prog["u_time"].value = t

        # Stems
        self.mesh_prog["u_mode"].value = 0
        self.mesh_prog["u_col_dark"].value = self.theme.f3(self.theme.stem_dark)
        self.mesh_prog["u_col_light"].value = self.theme.f3(self.theme.stem_light)
        self.mesh_prog["u_col_edge"].value = self.theme.f3(self.theme.stem_light)
        self.stems_vao.render()

        # Leaves
        self.mesh_prog["u_mode"].value = 1
        self.mesh_prog["u_col_dark"].value = self.theme.f3(self.theme.leaf_dark)
        self.mesh_prog["u_col_light"].value = self.theme.f3(self.theme.leaf_light)
        self.mesh_prog["u_col_edge"].value = self.theme.f3(self.theme.leaf_light)
        self.leaves_vao.render()

        # 1c. 12 Translucent Glowing Roses (Base Pass + Additive Fresnel Radiance Pass)
        breath = 1.0 + 0.028 * math.sin(2.0 * math.pi * t * 3.0)
        sway_w = smoothstep(PHASE_2_END, PHASE_3_END, t)

        self.petal_prog["u_mvp"].write(vp_bytes)
        self.petal_prog["u_cam_pos"].value = tuple(float(x) for x in cam_pos)
        self.petal_prog["u_rose_dark"].value = self.theme.f3(self.theme.rose_dark)
        self.petal_prog["u_rose_mid"].value = self.theme.f3(self.theme.rose_mid)
        self.petal_prog["u_rose_bright"].value = self.theme.f3(self.theme.rose_bright)
        self.petal_prog["u_rose_core"].value = self.theme.f3(self.theme.rose_core)
        self.petal_prog["u_time"].value = t

        # Sort roses back-to-front relative to camera for clean translucency
        rose_order = sorted(
            self.roses,
            key=lambda sp: -float(np.linalg.norm(np.array(sp.pos, dtype=np.float32) - cam_pos)),
        )

        # Pass A: Translucent velvet base with depth
        self.ctx.depth_mask = True
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        self.petal_prog["u_pass"].value = 0.0
        for spec in rose_order:
            self._draw_rose(spec, t, breath, sway_w)

        # Pass B: Additive crystalline Fresnel & subsurface core glow (depth read, no write)
        self.ctx.depth_mask = False
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE)
        self.petal_prog["u_pass"].value = 1.0
        for spec in rose_order:
            self._draw_rose(spec, t, breath, sway_w)

        # 1d. Frosted Translucent V-Cone Wrap
        cone_prog = smootherstep(PHASE_0_END + 0.02, PHASE_1_END + 0.02, t)
        if cone_prog > 0.01:
            self.ctx.depth_mask = False
            self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
            self.mesh_prog["u_mode"].value = 2
            self.mesh_prog["u_progress"].value = cone_prog
            self.mesh_prog["u_col_dark"].value = self.theme.f3(self.theme.wrap_dark)
            self.mesh_prog["u_col_light"].value = self.theme.f3(self.theme.wrap_light)
            self.mesh_prog["u_col_edge"].value = self.theme.f3(self.theme.wrap_edge)
            self.cone_vao.render()

        # 1e. Satin Ribbon Waistband & Double-Loop Bow
        waist_prog = smootherstep(PHASE_2_END + 0.04, PHASE_2_END + 0.16, t)
        bow_prog = smootherstep(PHASE_2_END + 0.10, PHASE_3_END - 0.02, t)
        if waist_prog > 0.01:
            self.ctx.depth_mask = True
            self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
            shim_w = smoothstep(PHASE_3_END - 0.02, PHASE_3_END + 0.02, t)
            shim_pos = ((t - PHASE_3_END) / max(1e-4, 1.0 - PHASE_3_END)) * 2.0
            self.mesh_prog["u_mode"].value = 3
            self.mesh_prog["u_progress"].value = waist_prog
            self.mesh_prog["u_progress2"].value = bow_prog
            self.mesh_prog["u_shimmer"].value = shim_pos
            self.mesh_prog["u_shimmer_w"].value = shim_w
            self.mesh_prog["u_col_dark"].value = self.theme.f3(self.theme.ribbon_dark)
            self.mesh_prog["u_col_light"].value = self.theme.f3(self.theme.ribbon_mid)
            self.mesh_prog["u_col_edge"].value = self.theme.f3(self.theme.ribbon_bright)
            self.ribbon_vao.render()

        # 1f. Swinging "for you" Gift Tag Card (damped pendulum arc)
        tag_start = PHASE_2_END + 0.12
        tag_prog = smoothstep(tag_start, tag_start + 0.08, t)
        if tag_prog > 0.01 and self.tag_tex is not None:
            dt = max(0.0, t - tag_start)
            pend = 0.56 * math.exp(-5.6 * dt) * math.cos(24.0 * dt) + 0.045 * math.sin(2.0 * math.pi * t * 2.0)
            model = np.eye(4, dtype=np.float32)
            R = rotation_matrix_xyz(0.06, -0.14, pend) * tag_prog
            model[:3, :3] = R
            model[:3, 3] = np.array([0.46, -1.28, 0.90], dtype=np.float32)

            self.ctx.depth_mask = True
            self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
            self.tag_tex.use(location=0)
            self.tag_prog["u_mvp"].write(vp_bytes)
            self.tag_prog["u_model"].write(model.T.tobytes())
            self.tag_prog["u_tex"].value = 0
            self.tag_prog["u_border_col"].value = self.theme.f3(self.theme.tag_border)
            self.tag_prog["u_alpha"].value = tag_prog
            self.tag_vao.render()

        # 1g. 110,000+ Luminous Particle Grains (Additive Glow)
        self.ctx.depth_mask = False
        self.ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE)
        self.particle_prog["u_mvp"].write(vp_bytes)
        self.particle_prog["u_time"].value = t
        self.particle_prog["u_point_scale"].value = self.stage_h * 0.0042
        self.particle_prog["u_rose_mid"].value = self.theme.f3(self.theme.rose_mid)
        self.particle_prog["u_rose_bright"].value = self.theme.f3(self.theme.rose_bright)
        self.particle_prog["u_rose_core"].value = self.theme.f3(self.theme.rose_core)
        self.particle_prog["u_wrap_edge"].value = self.theme.f3(self.theme.wrap_edge)
        self.particle_prog["u_dust_col"].value = self.theme.f3(self.theme.dust_color)
        self.particle_vao.render(moderngl.POINTS, vertices=self.particle_count)

        self.ctx.depth_mask = True

        # -------------------------------------------------------------------
        # PASS 2: Multi-Scale GPU HDR Bloom
        # -------------------------------------------------------------------
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.BLEND)

        # Bright-pass -> b1_a
        self.fbo_b1_a.use()
        self.ctx.viewport = (0, 0, self.b1_a.width, self.b1_a.height)
        self.scene_tex.use(location=0)
        self.bloom_thresh_prog["u_tex"].value = 0
        self.bloom_thresh_prog["u_thresh"].value = 0.42
        self.quad_thresh.render(moderngl.TRIANGLE_STRIP)

        # Separable Gaussian Blur on half-res (b1_a -> b1_b -> b1_a)
        for _ in range(2):
            self.fbo_b1_b.use()
            self.b1_a.use(location=0)
            self.blur_prog["u_tex"].value = 0
            self.blur_prog["u_dir"].value = (1.0, 0.0)
            self.quad_blur.render(moderngl.TRIANGLE_STRIP)

            self.fbo_b1_a.use()
            self.b1_b.use(location=0)
            self.blur_prog["u_dir"].value = (0.0, 1.0)
            self.quad_blur.render(moderngl.TRIANGLE_STRIP)

        # Downsample & wide blur on quarter-res (b1_a -> b2_a -> b2_b -> b2_a)
        self.fbo_b2_a.use()
        self.ctx.viewport = (0, 0, self.b2_a.width, self.b2_a.height)
        self.b1_a.use(location=0)
        self.blur_prog["u_dir"].value = (1.5, 0.0)
        self.quad_blur.render(moderngl.TRIANGLE_STRIP)

        for _ in range(2):
            self.fbo_b2_b.use()
            self.b2_a.use(location=0)
            self.blur_prog["u_dir"].value = (0.0, 1.6)
            self.quad_blur.render(moderngl.TRIANGLE_STRIP)

            self.fbo_b2_a.use()
            self.b2_b.use(location=0)
            self.blur_prog["u_dir"].value = (1.6, 0.0)
            self.quad_blur.render(moderngl.TRIANGLE_STRIP)

        # -------------------------------------------------------------------
        # PASS 3: Final ACES Filmic Composite + Captions + Optional Split Code
        # -------------------------------------------------------------------
        if target_fbo is not None:
            target_fbo.use()
            self.ctx.viewport = viewport or (0, 0, target_fbo.width, target_fbo.height)
        else:
            self.ctx.screen.use()
            self.ctx.viewport = viewport or (0, 0, self.width, self.height)

        self.scene_tex.use(location=0)
        self.b1_a.use(location=1)
        self.b2_a.use(location=2)
        self.caption_tex.use(location=3)
        assert self.code_tex is not None and self.header_tex is not None
        self.code_tex.use(location=4)
        self.header_tex.use(location=5)

        self.comp_prog["u_scene"].value = 0
        self.comp_prog["u_bloom1"].value = 1
        self.comp_prog["u_bloom2"].value = 2
        self.comp_prog["u_caption_tex"].value = 3
        self.comp_prog["u_code_tex"].value = 4
        self.comp_prog["u_header_tex"].value = 5
        self.comp_prog["u_split"].value = 1 if self.split_screen else 0
        self.comp_prog["u_stage_ratio"].value = STAGE_RATIO
        self.comp_prog["u_scroll_v"].value = t * 0.72
        self.comp_prog["u_code_view_frac"].value = self.code_view_frac
        self.comp_prog["u_code_bg"].value = (
            self.theme.code_bg[0] / 255.0,
            self.theme.code_bg[1] / 255.0,
            self.theme.code_bg[2] / 255.0,
        )
        self.quad_comp.render(moderngl.TRIANGLE_STRIP)

    def _draw_rose(self, spec: RoseSpec, t: float, breath: float, sway_w: float) -> None:
        bloom = smoothstep(spec.delay, spec.delay + spec.duration, t)
        if bloom <= 0.002:
            return

        sway_x = sway_w * spec.sway_amp * math.sin(2.0 * math.pi * t * 2.0 + spec.sway_phase)
        sway_z = sway_w * spec.sway_amp * math.cos(2.0 * math.pi * t * 2.0 + spec.sway_phase)

        pos = np.array(spec.pos, dtype=np.float32)
        if spec.is_hero:
            p1 = smootherstep(PHASE_0_END, PHASE_1_END, t)
            pos = np.array([0.0, 0.76 * (1.0 - p1) + 0.72 * p1, 0.56 * (1.0 - p1) + 0.36 * p1], dtype=np.float32)

        model = np.eye(4, dtype=np.float32)
        model[:3, :3] = rotation_matrix_xyz(spec.rot[0] + sway_x, spec.rot[1], spec.rot[2] + sway_z)
        model[:3, 3] = pos

        # Heartbeat glow pulse when each rose opens
        pt = clamp((t - (spec.delay + spec.duration * 0.55)) / 0.14, 0.0, 1.0)
        pulse = math.sin(pt * math.pi) if (0.0 < pt < 1.0) else 0.0

        self.petal_prog["u_model"].write(model.T.tobytes())
        self.petal_prog["u_bloom"].value = bloom
        self.petal_prog["u_bud_factor"].value = 0.60 if spec.is_bud else 1.0
        self.petal_prog["u_scale"].value = spec.scale * (0.28 + 0.72 * bloom) * breath
        self.petal_prog["u_color_shift"].value = spec.color_shift
        self.petal_prog["u_pulse"].value = pulse
        self.petal_vao.render()

    def read_rgb_frame(self, t: float) -> bytes:
        """Render frame to offscreen FBO and return top-down RGB24 bytes for PIL/FFmpeg."""
        self.render(t, target_fbo=self.out_fbo, viewport=(0, 0, self.width, self.height))
        raw = self.out_fbo.read(components=3, alignment=1)
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(self.height, self.width, 3)
        return np.ascontiguousarray(arr[::-1]).tobytes()
