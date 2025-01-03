"""LAPS v2 cinematic engine: Open3D filament (EGL offscreen, sun + IBL + ambient occlusion + shadows) rendered at 2x and area-downsampled,
glass inset cards, callouts anchored to 3D points, counters, scrubber, chapter cards. Engine only; the shots live in laps_v2_videos.py.
World frame = frame-0 LiDAR frame (x right, y forward, z up); the sensor is 1.19 m above the floor.
"""
import sys, os, time, subprocess, json
from pathlib import Path
import numpy as np, cv2, pandas as pd
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; sys.path.insert(0, str(ROOT / "common")); sys.path.insert(0, str(HERE))
import laps_analysis as A
import open3d as o3d, open3d.visualization.rendering as rr
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import PchipInterpolator, CubicSpline
from scipy.spatial.transform import Rotation as Rot, Slerp
from scipy.spatial import cKDTree
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

W, H, FPS = 1920, 1080, 30
CACHE, RUNS, KEY = A.CACHE, A.RUNS, A.KEY
V2 = HERE / "deliverables" / "v2"
IBL = str(Path(o3d.__file__).parent / "resources" / "hall")          # <name>_ibl.ktx shipped with the installed Open3D
FD = "/usr/share/fonts/truetype/dejavu/"
_fc = {}
def font(sz, bold=False):
    k = (sz, bold)
    if k not in _fc: _fc[k] = ImageFont.truetype(FD + ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), sz)
    return _fc[k]
hexrgb = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5)) if len(h) == 7 else tuple(int(h[i] * 2, 16) for i in (1, 2, 3))
# ---- colour system (Okabe-Ito based, lightened for dark backgrounds; the same hues are used in the v2 figures)
COL = dict(laps="#56b4e9", randret="#f0824a", sampoff="#2fd1a0", randboth="#f2c14e", t50="#d98bc0", gt="#e8e8e8", warn="#ff6b5a", ok="#4cd6a0", dim="#8a93a6", ink="#eef1f7", gold="#ffd166")
NM = {"laps": "LAPS (shipped)", "randret": "random retention (baseline)", "sampoff": "sampling off", "randboth": "random + sampling off", "t50": "LAPS, threshold 50"}
ERRMAP = LinearSegmentedColormap.from_list("err", ["#2ec4e6", "#6fdca8", "#f6e27a", "#f2994a", "#d9480f"])     # 0 cm teal, 3 green, 7 yellow, 11 orange, >= 15 cm vermillion
AGEMAP = LinearSegmentedColormap.from_list("age", ["#b388ff", "#56b4e9", "#4cd6a0", "#ffd166"])          # insertion age: early (violet) to late (yellow)
SDFMAP = LinearSegmentedColormap.from_list("sdf", ["#d55e00", "#7a3a1a", "#15181f", "#1d4f7a", "#56b4e9"])               # inside (negative) vermillion, outside (positive) blue
def err_rgb(d, hi=0.15): return ERRMAP(np.clip(np.asarray(d, float) / hi, 0, 1))[:, :3]
def age_rgb(f, f1=588.0): return AGEMAP(np.clip(np.asarray(f, float) / f1, 0, 1))[..., :3]
smooth = lambda x: (lambda t: t * t * (3 - 2 * t))(np.clip(x, 0, 1))
def ease_io(x): return smooth(x)
def lerp(a, b, t): return a + (b - a) * t
def norm(v): return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)

# ============================================================================== data
class Data:
    def __init__(s):
        P = np.loadtxt(RUNS / "input/poses.txt").reshape(-1, 3, 4); s.path = P[:, :, 3].copy(); s.Rm = P[:, :, :3]; s.n = len(P); idx = np.arange(s.n)
        s.cs = CubicSpline(idx, s.path); s.sl = Slerp(idx, Rot.from_matrix(s.Rm)); s.tp = cKDTree(s.path)
        s.sm = A.load_snapshot_metrics().set_index(["run", "frame"]); s.frames = sorted(f for (r, f) in s.sm.index if r == "laps" and f != A.FINAL)
        s.ps = pd.read_csv(CACHE / "pool_stats.csv").set_index(["run", "frame"]); s.fg = pd.read_csv(CACHE / "forgetting_curves.csv").set_index(["run", "frame"])
        s.rep = json.load(open(CACHE / "report_numbers.json")); s.ref = np.load(RUNS / "ref_official_12m_lidar0.npy"); s._snap = {}; s._dump = {}
    def pose(s, f):
        f = float(np.clip(f, 0, s.n - 1)); return s.cs(f), s.sl([f]).as_matrix()[0]
    def snap(s, run, fr, crop=13.0):
        k = (run, fr)
        if k not in s._snap:
            if len(s._snap) > 14: s._snap.pop(next(iter(s._snap)))
            z = np.load(CACHE / "snap" / run / f"snap_{fr:04d}.npz"); V = z["V"].astype(np.float64); F = z["F"]; dv = z["dv"].astype(np.float32)
            keep = (s.tp.query(V)[0] < crop)[F].all(1); F = F[keep]; used = np.unique(F); remap = -np.ones(len(V), int); remap[used] = np.arange(len(used))
            s._snap[k] = dict(V=V[used], F=remap[F].astype(np.int32), dv=dv[used], dr=z["dr"])
        return s._snap[k]
    def dump(s, run, fr):
        k = (run, fr)
        if k not in s._dump:
            if len(s._dump) > 6: s._dump.pop(next(iter(s._dump)))
            s._dump[k] = dict(np.load(RUNS / KEY[run][1] / "dumps" / f"snap_{fr:04d}.npz"))
        return s._dump[k]
    def snap_frame(s, f, final_ok=True):
        """latest snapshot at or before map frame f (frames 14, 29, ... 584; the final mesh is labelled 588)"""
        c = [x for x in s.frames if x <= f]; return c[-1] if c else s.frames[0]

# ============================================================================== geometry builders
def tube(P, colors, r, sides=10):
    """swept tube along polyline P (n,3) with per-point colours; returns an Open3D lit mesh"""
    P = np.asarray(P, float); n = len(P); T = norm(np.gradient(P, axis=0)); N = norm(np.cross(T, [0, 0, 1.0])); B = np.cross(T, N); a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    rad = np.broadcast_to(np.asarray(r, float), (n,))[:, None, None]
    Vv = P[:, None, :] + rad * (np.cos(a)[None, :, None] * N[:, None, :] + np.sin(a)[None, :, None] * B[:, None, :]); Cc = np.repeat(np.asarray(colors, float)[:, None, :], sides, 1)
    i = np.arange(n - 1)[:, None] * sides; j = np.arange(sides)[None, :]; a0 = i + j; a1 = i + (j + 1) % sides; F = np.concatenate([np.stack([a0, a1, a0 + sides], -1).reshape(-1, 3), np.stack([a1, a1 + sides, a0 + sides], -1).reshape(-1, 3)])
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(Vv.reshape(-1, 3)), o3d.utility.Vector3iVector(F)); m.vertex_colors = o3d.utility.Vector3dVector(Cc.reshape(-1, 3)); m.compute_vertex_normals(); return m
def tri_mesh(V, F, C, normals=True):
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.asarray(V, float)), o3d.utility.Vector3iVector(np.asarray(F, np.int32))); m.vertex_colors = o3d.utility.Vector3dVector(np.asarray(C, float))
    if normals: m.compute_vertex_normals()
    return m
SUN = norm(np.array([0.35, 0.45, -0.82]))
def quad_mesh(corners, tex_rgba, normal=None):
    """textured quad (corners p00,p10,p11,p01 = lower-left, lower-right, upper-right, upper-left of the image) with an RGBA texture; tex row 0 = top"""
    p = np.asarray(corners, float); m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(p), o3d.utility.Vector3iVector([[0, 1, 2], [0, 2, 3]]))
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float); m.triangle_uvs = o3d.utility.Vector2dVector(uv[[0, 1, 2, 0, 2, 3]]); m.compute_vertex_normals()
    if normal is not None: m.vertex_normals = o3d.utility.Vector3dVector(np.tile(normal, (4, 1)))          # fixed normal = uniform shading of the flat card (texture colours stay readable)
    mat = rr.MaterialRecord(); mat.shader = "defaultLitTransparency"; mat.base_color = [1, 1, 1, 1]; mat.base_roughness = 1.0; mat.base_reflectance = 0.0; mat.albedo_img = o3d.geometry.Image(np.ascontiguousarray(tex_rgba)); return m, mat
def circle_pts(c, r, n=120, z=None):
    a = np.linspace(0, 2 * np.pi, n + 1); return np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a), np.full(n + 1, c[2] if z is None else z)], 1)
def mat_lit(rough=0.75, refl=0.35, metal=0.0):
    m = rr.MaterialRecord(); m.shader = "defaultLit"; m.base_roughness = rough; m.base_reflectance = refl; m.base_metallic = metal; return m
def mat_unlit(alpha=1.0, color=(1, 1, 1), point=None, line=None):
    m = rr.MaterialRecord(); m.shader = "defaultUnlit" if alpha >= 1 else "defaultLitTransparency"; m.base_color = [*color, alpha]
    if point: m.point_size = point
    if line: m.shader = "unlitLine"; m.line_width = line
    return m
def sdf_texture(S, sp, band=0.3, up=3, alpha=0.88):
    """signed-distance slice -> RGBA texture: diverging signed colour map, bright zero level set, transparent where unmapped"""
    ok = ~np.isnan(S); Sf = np.where(ok, S, 0.0).astype(np.float32); big = cv2.resize(Sf, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC); mk = cv2.resize(ok.astype(np.float32), None, fx=up, fy=up, interpolation=cv2.INTER_LINEAR)
    mk = cv2.GaussianBlur(mk, (0, 0), 1.2); rgb = SDFMAP(np.clip(big / band, -1, 1) * 0.5 + 0.5)[..., :3]
    g = 1.0 - smooth(np.abs(big) / 0.018)                               # zero level set, ~2 cm wide
    rgb = rgb * (1 - g[..., None]) + g[..., None] * np.array([1, 1, 1.0]); a = np.clip(mk * 1.6 - 0.5, 0, 1) * alpha; a = np.maximum(a, g * np.clip(mk * 3 - 1.5, 0, 1))
    return (np.dstack([rgb, a]) * 255).astype(np.uint8)

# ============================================================================== camera path
class CamPath:
    """keyframes [(t, eye, target, fov)]; PCHIP through eye/target (monotone, no overshoot) with ease-in/out on the whole shot"""
    def __init__(s, keys, ease=True):
        t = np.array([k[0] for k in keys], float); s.t0, s.t1 = t[0], t[-1]; s.ease = ease
        s.e = PchipInterpolator(t, np.array([k[1] for k in keys], float), axis=0); s.c = PchipInterpolator(t, np.array([k[2] for k in keys], float), axis=0); s.f = PchipInterpolator(t, np.array([k[3] if len(k) > 3 else 50.0 for k in keys], float))
    def at(s, t):
        t = float(np.clip(t, s.t0, s.t1)); return s.e(t), s.c(t), float(s.f(t))
def orbit(c, r, az0, az1, elev, n=7, t0=0.0, t1=1.0, fov=45):
    keys = []
    for q in np.linspace(0, 1, n):
        az = np.radians(lerp(az0, az1, q)); e = np.radians(elev); keys.append((lerp(t0, t1, q), np.asarray(c) + r * np.array([np.sin(az) * np.cos(e), -np.cos(az) * np.cos(e), np.sin(e)]), np.asarray(c), fov))
    return keys

# ============================================================================== 3D stage
class Stage:
    def __init__(s, ss=2, sun_dir=(0.35, 0.45, -0.82), sun_int=60000, ibl_int=14000, shadows=False):
        s.ss = ss; s.r = rr.OffscreenRenderer(int(W * ss), int(H * ss)); s.sc = s.r.scene; s.s = s.sc.scene
        s.s.set_sun_light(list(sun_dir), [1.0, 0.96, 0.9], sun_int); s.s.enable_sun_light(True); s.s.set_indirect_light(IBL); s.s.set_indirect_light_intensity(ibl_int); s.s.enable_indirect_light(True)
        s.sc.view.set_ambient_occlusion(True, True) if hasattr(s.sc.view, "set_ambient_occlusion") else None
        s.sc.view.set_antialiasing(True, True); s.sc.view.set_post_processing(True); s.sc.view.set_shadowing(shadows, rr.View.ShadowType.PCF)
        s.set_bg(); s.fov = 45.0; s.eye = np.array([0, -30, 20.0]); s.tgt = np.zeros(3); s.names = set()
    def set_bg(s, top=(8, 11, 20), bot=(34, 42, 60), glow=(0.0, 0.0, 0.0)):
        h, w = int(H * s.ss), int(W * s.ss); y = np.linspace(0, 1, h)[:, None, None] ** 0.9; top, bot = np.array(top, float), np.array(bot, float); g = top * (1 - y) + bot * y
        yy, xx = np.mgrid[0:h, 0:w]; v = 1 - 0.28 * (((xx / w - 0.5) * 1.5) ** 2 + ((yy / h - 0.55) * 1.2) ** 2)               # soft vignette
        img = np.clip(g * v[..., None] * np.ones((1, w, 3)), 0, 255).astype(np.uint8); s.bg = np.ascontiguousarray(img)
        s.sc.set_background([top[0] / 255, top[1] / 255, top[2] / 255, 1.0], o3d.geometry.Image(s.bg))
    def put(s, name, geom, mat):
        if s.sc.has_geometry(name): s.sc.remove_geometry(name)
        s.sc.add_geometry(name, geom, mat); s.names.add(name)
    def drop(s, *names):
        for n in names:
            if s.sc.has_geometry(n): s.sc.remove_geometry(n)
    def clear(s): s.s.clear_geometry() if hasattr(s.s, "clear_geometry") else s.sc.clear_geometry()
    def show(s, name, vis):
        if s.s.has_geometry(name): s.s.show_geometry(name, vis)
    def ground(s, c, half=60.0, z=-1.27):
        """grid floor with radial fade (alpha) so it dissolves into the background"""
        n = 3072; yy, xx = np.mgrid[0:n, 0:n] / (n - 1.0); u = (xx - 0.5) * 2 * half; v = (yy - 0.5) * 2 * half; r = np.hypot(u, v) / half
        gl = np.minimum(np.minimum(u % 5.0, 5.0 - u % 5.0), np.minimum(v % 5.0, 5.0 - v % 5.0)); line = 1 - smooth(gl / 0.07)
        fine = np.minimum(np.minimum(u % 1.0, 1.0 - u % 1.0), np.minimum(v % 1.0, 1.0 - v % 1.0)); fl = (1 - smooth(fine / 0.03)) * 0.35
        a = np.clip(1 - r, 0, 1) ** 1.6; base = 0.10 + 0.05 * np.clip(1 - r * 1.2, 0, 1); rgb = np.stack([base * 0.9, base * 1.0, base * 1.35], -1) + np.maximum(line, fl)[..., None] * np.array([0.18, 0.26, 0.4])
        tex = (np.dstack([np.clip(rgb, 0, 1), np.clip(a * (0.55 + 0.5 * np.maximum(line, fl)), 0, 1)]) * 255).astype(np.uint8)
        m, mat = quad_mesh([[c[0] - half, c[1] - half, z], [c[0] + half, c[1] - half, z], [c[0] + half, c[1] + half, z], [c[0] - half, c[1] + half, z]], tex[::-1], normal=[0, 0, 1.0]); s.put("ground", m, mat)
    def cam(s, eye, tgt, fov):
        s.eye, s.tgt, s.fov = np.asarray(eye, float), np.asarray(tgt, float), float(fov); s.r.setup_camera(fov, s.tgt, s.eye, [0, 0, 1])
    def project(s, P):
        """3D -> 1080p pixel (x, y, depth); matches setup_camera (vertical fov)"""
        P = np.atleast_2d(P).astype(float); f = norm(s.tgt - s.eye); r = norm(np.cross(f, [0, 0, 1.0])); u = np.cross(r, f); d = P - s.eye; zc = d @ f; fy = (H / 2) / np.tan(np.radians(s.fov) / 2)
        return np.stack([W / 2 + fy * (d @ r) / zc, H / 2 - fy * (d @ u) / zc, zc], 1)
    def render(s):
        im = np.asarray(s.r.render_to_image()); return cv2.resize(cv2.cvtColor(im, cv2.COLOR_RGB2BGR), (W, H), interpolation=cv2.INTER_AREA)

def robot_glyph():
    """small sensor-robot glyph at the origin (body box + LiDAR puck), schematic"""
    body = o3d.geometry.TriangleMesh.create_box(0.7, 0.45, 0.25); body.translate([-0.35, -0.225, -0.9]); body.paint_uniform_color([0.85, 0.88, 0.95])
    puck = o3d.geometry.TriangleMesh.create_cylinder(0.12, 0.2, 20); puck.translate([0, 0, -0.03]); puck.paint_uniform_color([1.0, 0.82, 0.3])
    arrow = o3d.geometry.TriangleMesh.create_cone(0.12, 0.35, 16); arrow.rotate(Rot.from_euler("x", -90, degrees=True).as_matrix(), center=[0, 0, 0]); arrow.translate([0, 0.55, -0.78]); arrow.paint_uniform_color([1.0, 0.82, 0.3])
    m = body + puck + arrow; m.compute_vertex_normals(); return m
def pose_T(p, R): T = np.eye(4); T[:3, :3] = R; T[:3, 3] = p; return T

# ============================================================================== 2D overlay
_rm = {}
def round_mask(w, h, r):
    k = (w, h, r)
    if k not in _rm:
        m = np.zeros((h * 4, w * 4), np.uint8); cv2.rectangle(m, (r * 4, 0), (w * 4 - r * 4 - 1, h * 4 - 1), 255, -1); cv2.rectangle(m, (0, r * 4), (w * 4 - 1, h * 4 - r * 4 - 1), 255, -1)
        for cx, cy in ((r, r), (w - r - 1, r), (r, h - r - 1), (w - r - 1, h - r - 1)): cv2.circle(m, (cx * 4, cy * 4), r * 4, 255, -1, cv2.LINE_AA)
        _rm[k] = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return _rm[k]
def glass(base, x, y, w, h, r=16, tint=(16, 20, 32), a=0.62, blur=14.0, shadow=0.55):
    """translucent blurred card with soft drop shadow, applied in place on a float32 BGR frame"""
    x0, y0, x1, y1 = max(0, x - 46), max(0, y - 34), min(W, x + w + 46), min(H, y + h + 58); sh = np.zeros((y1 - y0, x1 - x0), np.float32)
    ys, xs = max(0, y - y0 + 10), max(0, x - x0)
    mm = round_mask(w, h, r); ya, xa = y - y0 + 10, x - x0; sh_h = min(h, sh.shape[0] - ya); sh_w = min(w, sh.shape[1] - xa)
    if sh_h > 0 and sh_w > 0 and ya >= 0 and xa >= 0: sh[ya:ya + sh_h, xa:xa + sh_w] = mm[:sh_h, :sh_w]
    sh = cv2.GaussianBlur(sh, (0, 0), 14); card_src = base[y:y + h, x:x + w].copy(); base[y0:y1, x0:x1] *= (1 - shadow * sh)[..., None]
    bl = cv2.GaussianBlur(card_src, (0, 0), blur) * 0.78; bl = bl * (1 - a) + np.array(tint[::-1], np.float32) * a; m = mm[..., None]; base[y:y + h, x:x + w] = base[y:y + h, x:x + w] * (1 - m) + bl * m

class Overlay:
    """2x RGBA layer drawn with PIL, area-downsampled onto the frame (all strokes and glyphs anti-aliased)"""
    def __init__(s, k=2): s.k = k; s.im = Image.new("RGBA", (W * k, H * k), (0, 0, 0, 0)); s.d = ImageDraw.Draw(s.im)
    def _c(s, c, a=1.0): c = hexrgb(c) if isinstance(c, str) else tuple(int(v) for v in c); return (*c, int(255 * np.clip(a, 0, 1)))
    def text(s, x, y, t, sz=20, c="#eef1f7", a=1.0, bold=False, anchor="la"):
        s.d.text((x * s.k, y * s.k), str(t), font=font(int(sz * s.k), bold), fill=s._c(c, a), anchor=anchor)
    def tw(s, t, sz, bold=False): return font(int(sz * s.k), bold).getlength(str(t)) / s.k
    def line(s, p, c="#eef1f7", w=2.0, a=1.0): s.d.line([(x * s.k, y * s.k) for x, y in p], fill=s._c(c, a), width=max(1, int(w * s.k)), joint="curve")
    def dot(s, x, y, r=5, c="#eef1f7", a=1.0, ring=None):
        k = s.k; s.d.ellipse([(x - r) * k, (y - r) * k, (x + r) * k, (y + r) * k], fill=s._c(c, a), outline=(s._c(ring) if ring else None), width=int(2 * k) if ring else 0)
    def rect(s, x, y, w, h, c, a=1.0, r=0): k = s.k; s.d.rounded_rectangle([x * k, y * k, (x + w) * k, (y + h) * k], radius=r * k, fill=s._c(c, a))
    def rim(s, x, y, w, h, r=16, c="#ffffff", a=0.16): k = s.k; s.d.rounded_rectangle([x * k, y * k, (x + w) * k, (y + h) * k], radius=r * k, outline=s._c(c, a), width=int(1.5 * k))
    def paste(s, rgba, x, y): s.im.alpha_composite(Image.fromarray(rgba), (int(x * s.k), int(y * s.k)))
    def pill(s, x, y, t, c, sz=13, a=0.9, tc="#0b0e16"):
        w = s.tw(t, sz, True) + 14; s.rect(x, y, w, sz + 8, c, a, r=(sz + 8) / 2); s.text(x + 7, y + 3, t, sz, tc, bold=True); return w + 6
    def apply(s, base):
        small = s.im.convert("RGBa").resize((W, H), Image.LANCZOS).convert("RGBA"); a = np.asarray(small).astype(np.float32); al = a[..., 3:4] / 255.0
        base[:] = base * (1 - al) + a[..., [2, 1, 0]] * al
        return base

def callout(ov, st, anchor, text_lines, off=(90, -70), c="#ffd166", sz=17, label_w=None, a=1.0, bold_first=True):
    """text card with a leader line from a 3D anchor projected through the stage camera"""
    x, y, z = st.project(np.asarray(anchor))[0]
    if z <= 0.1 or not (-50 < x < W + 50 and -50 < y < H + 50): return
    tx, ty = x + off[0], y + off[1]; w = label_w or max(ov.tw(t, sz, i == 0 and bold_first) for i, t in enumerate(text_lines)) + 22; hgt = len(text_lines) * (sz + 7) + 12
    tx = float(np.clip(tx, 12, W - w - 12)); ty = float(np.clip(ty, 12, H - hgt - 90)); ex = tx if off[0] > 0 else tx + w; ey = ty + hgt / 2
    ov.line([(x, y), (x + (ex - x) * 0.35, ey), (ex, ey)], c, 1.8, 0.9 * a); ov.dot(x, y, 6, c, a, ring="#10131c"); ov.dot(x, y, 14, c, 0.18 * a)
    ov.rect(tx, ty, w, hgt, "#0d111b", 0.78 * a, r=8); ov.rim(tx, ty, w, hgt, 8, c, 0.5 * a)
    for i, t in enumerate(text_lines): ov.text(tx + 11, ty + 7 + i * (sz + 7), t, sz, c if i == 0 else "#dfe4ee", a, bold=(i == 0 and bold_first))

def fmt_num(v, d=3): return f"{v:.{d}f}"
class Plot2D:
    """small dark-friendly plot: static artists rendered once by matplotlib (transparent bg, at 2x), dynamic marks are drawn by the Overlay through map()"""
    def __init__(s, w, h, xlim, ylim, xlabel="", ylabel="", title="", logy=False, ticks=None, hist=None, k=2, pad=(46, 12, 10, 36)):
        s.w, s.h, s.k, s.xlim, s.ylim, s.pad = w, h, k, xlim, ylim, pad; fig = plt.figure(figsize=(w / 100, h / 100), dpi=100 * k); ax = fig.add_axes((pad[0] / w, pad[3] / h, 1 - (pad[0] + pad[1]) / w, 1 - (pad[3] + pad[2] + (14 if title else 0)) / h))
        fig.patch.set_alpha(0); ax.patch.set_alpha(0); s.fig, s.ax = fig, ax; ax.set_xlim(xlim); ax.set_ylim(ylim)
        if logy: ax.set_yscale("log")
        for sp in ax.spines.values(): sp.set_color("#5a6278"); sp.set_linewidth(0.7)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.tick_params(colors="#b9c0d0", labelsize=7.5, length=2.5, width=0.6, pad=2); ax.grid(True, color="#ffffff", alpha=0.07, lw=0.5)
        ax.set_xlabel(xlabel, color="#b9c0d0", fontsize=8, labelpad=1); ax.set_ylabel(ylabel, color="#b9c0d0", fontsize=8, labelpad=2)
        if title: fig.text(pad[0] / w, 1 - 12 / h, title, color="#eef1f7", fontsize=8.5, fontweight="bold", va="center")
    def add(s, f): f(s.ax); return s
    def finish(s):
        s.fig.canvas.draw(); s.rgba = np.asarray(s.fig.canvas.buffer_rgba()).copy(); s.tr = s.ax.transData; plt.close(s.fig); return s
    def map(s, x, y):
        """data -> pixel inside the plot image (1x units)"""
        p = s.tr.transform(np.column_stack([np.atleast_1d(x), np.atleast_1d(y)])); return p[:, 0] / s.k, s.h - p[:, 1] / s.k

def hist_bars(ax, y, color_fn, width=1.0): ax.bar(np.arange(len(y)), y, width=width, color=color_fn(np.arange(len(y))), linewidth=0)

# ============================================================================== composition helpers
def vignette():
    yy, xx = np.mgrid[0:H, 0:W]; v = 1 - 0.30 * (((xx / W - 0.5) * 1.55) ** 2 + ((yy / H - 0.5) * 1.35) ** 2); return np.clip(v, 0.55, 1)[..., None].astype(np.float32)
VIG = vignette()
def grade(img):
    """gentle filmic grade on the downsampled frame: vignette + slight contrast"""
    f = img.astype(np.float32) / 255.0; f = f * VIG; f = f + 0.14 * (f - 0.5) * (1 - np.abs(f - 0.5) * 2) ; return np.clip(f, 0, 1) * 255.0

def counter(v0, v1, t): return lerp(v0, v1, smooth(t))

PROV = {"PROVIDED": "#7bd88f", "DERIVED": "#7aa7ff", "ESTIMATED": "#ffd166", "UNAVAILABLE": "#ff6b5a"}
def stamps(ov, x, y, items):
    for t in items: x += ov.pill(x, y, t, PROV[t], 11, 0.85)
    return x
    return x

def timeline(ov, t, T, chapters, events, y=1042, x0=170, x1=1750):
    """bottom scrubber: chapter segments, event markers, playhead"""
    ov.rect(x0 - 150, y - 16, x1 - x0 + 300, 46, "#0b0e16", 0.55, r=14); ov.text(x0 - 130, y - 4, f"{int(t // 60)}:{int(t % 60):02d}", 16, "#eef1f7", bold=True); ov.text(x1 + 30, y - 4, f"{int(T // 60)}:{int(T % 60):02d}", 16, "#aab2c5")
    for (ta, tb, name) in chapters:
        xa, xb = lerp(x0, x1, ta / T), lerp(x0, x1, tb / T); ov.rect(xa + 1, y + 3, xb - xa - 2, 6, "#3a4258", 0.9, r=3)
        if t > ta: ov.rect(xa + 1, y + 3, max(lerp(x0, x1, min(t, tb) / T) - xa - 2, 0.5), 6, "#56b4e9", 1.0, r=3)
        ov.text((xa + xb) / 2, y - 17, name, 12, "#c9d0df" if ta <= t < tb else "#7d869b", anchor="ma")
    for (te, lab) in events:
        xe = lerp(x0, x1, te / T); ov.rect(xe - 3, y + 1, 6, 10, "#ffd166", 1.0, r=3)
    xp = lerp(x0, x1, t / T); ov.dot(xp, y + 6, 9, "#ffffff", 1.0, ring="#56b4e9"); ov.dot(xp, y + 6, 20, "#56b4e9", 0.18)

def chapter_card(ov, t, t0, num, title, sub, dur=3.6, x=70, y=84):
    """slide-in chapter title at top-left: fades in over 0.5 s, holds, fades out over 0.6 s"""
    u = t - t0
    if u < 0 or u > dur: return
    a = smooth(u / 0.5) * (1 - smooth((u - (dur - 0.6)) / 0.6)); dx = (1 - smooth(u / 0.7)) * -40
    ov.rect(x + dx - 18, y - 6, 6, 74, "#56b4e9", a, r=3); ov.text(x + dx, y - 6, f"CHAPTER {num}", 15, "#56b4e9", a, bold=True); ov.text(x + dx, y + 14, title, 36, "#ffffff", a, bold=True); ov.text(x + dx, y + 60, sub, 18, "#c4cbdb", a)

def title_card(ov, base, t, t0, dur, title, sub, small=""):
    """full-frame opening card: darkens the shot, centred title"""
    u = t - t0
    if u < 0 or u > dur: return base
    a = (1 - smooth((u - (dur - 0.9)) / 0.9)) * smooth(u / 0.4); base = base * (1 - 0.62 * a)
    ov.text(W / 2, 440, title, 46, "#ffffff", a, bold=True, anchor="ma"); ov.text(W / 2, 520, sub, 24, "#cdd4e4", a, anchor="ma")
    if small: ov.text(W / 2, 572, small, 17, "#9aa3b8", a, anchor="ma")
    ov.rect(W / 2 - 60, 505, 120, 3, "#56b4e9", a, r=2); return base

class Writer:
    """raw BGR frames -> H.264 yuv420p 30 fps via ffmpeg"""
    def __init__(s, out, crf=17):
        s.p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", "medium", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    def write(s, img): s.p.stdin.write(np.ascontiguousarray(np.clip(img, 0, 255).astype(np.uint8)).tobytes())
    def close(s): s.p.stdin.close(); s.p.wait()
