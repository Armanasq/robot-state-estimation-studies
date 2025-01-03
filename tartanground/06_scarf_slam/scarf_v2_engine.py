"""v2 cinematic engine for the ScaRF-SLAM videos: Open3D filament (EGL offscreen, lit materials, AO, 2x supersampling) + OpenCV/PIL overlay (rounded blurred cards, callouts with projected 3D anchors, counters, scrubber).
Everything is 1920x1080 @ 30 fps; 10 Hz poses are slerp/lerp-interpolated for display."""
import subprocess, sys, time, os
from functools import lru_cache
from pathlib import Path
import numpy as np, cv2, matplotlib
import open3d as o3d, open3d.visualization.rendering as rr
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation as Rot, Slerp
W, H, FPS = 1920, 1080, 30
DISP = np.array([1, -1, -1.0])                                    # NED world -> z-up display (proper rotation, 180 deg about x)
def D3(P): return np.asarray(P, np.float64) * DISP
# ---- colour system (Okabe-Ito based, colour-blind safe) ----
OI = dict(blue="#0072B2", orange="#E69F00", green="#009E73", sky="#56B4E9", verm="#D55E00", purple="#CC79A7", yellow="#F0E442")
RUNCOL = {"gt_main": "#56B4E9", "gt_no_submap_scale": "#009E73", "gt_no_scale_opt": "#E69F00", "pert_0.1m_1deg": "#F0E442", "pert_0.3m_3deg": "#D55E00", "kiss": "#CC79A7"}
def rgb01(h): return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0
_ERR = matplotlib.colormaps["magma"]
def err_color(e, emax=0.20):
    """error heat: magma lifted to [0.18, 1] so low error stays visible on the dark background; clipped at emax (0.20 m) like the v1 / report colour scale"""
    return np.asarray(_ERR(0.18 + 0.82 * np.clip(np.nan_to_num(e, nan=emax) / emax, 0, 1)))[..., :3]
def hue(j): return np.array(matplotlib.colors.hsv_to_rgb([(j * 0.137) % 1, 0.55, 1.0]))
@lru_cache(None)
def font(sz, bold=False): return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans%s.ttf" % ("-Bold" if bold else ""), sz)
def ease(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)
def seg(t, a, b): return float(np.clip((t - a) / max(b - a, 1e-9), 0, 1))
def fade(t, a, b, c, d): return ease(seg(t, a, b)) * (1 - ease(seg(t, c, d)))     # in over [a,b], out over [c,d]
BG_TOP, BG_BOT = np.array([34, 40, 56]) / 255.0, np.array([10, 11, 16]) / 255.0

# ---------------------------------------------------------------- 3D
PTS = [1.0]                                                        # point size scale (supersampling / 2)
def pmat(size, lit=True, shader=None):
    m = rr.MaterialRecord(); m.shader = shader or ("defaultLit" if lit else "defaultUnlit"); m.point_size = size * PTS[0]; return m
def lmat(w): m = rr.MaterialRecord(); m.shader = "unlitLine"; m.line_width = w; return m
def mmat(lit=True): m = rr.MaterialRecord(); m.shader = "defaultLit" if lit else "defaultUnlit"; return m
def make_pc(P, C, N=None):
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(P, np.float64))); C = np.asarray(C, np.float64); pc.colors = o3d.utility.Vector3dVector(np.tile(C, (len(P), 1)) if C.ndim == 1 else C)
    if N is not None: pc.normals = o3d.utility.Vector3dVector(np.asarray(N, np.float64))
    return pc
def tube(P, colors, radius, sides=8):
    """thick trajectory tube (cylinder segments, per-vertex colour) from a polyline P (n,3), colours (n,3)"""
    P = np.asarray(P, float); n = len(P); T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    up = np.array([0, 0, 1.0]); B1 = np.cross(T, up); B1 /= np.linalg.norm(B1, axis=1, keepdims=True) + 1e-12; B2 = np.cross(T, B1); a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ring = (np.cos(a)[None, :, None] * B1[:, None] + np.sin(a)[None, :, None] * B2[:, None]) * radius; V = (P[:, None] + ring).reshape(-1, 3); C = np.repeat(np.asarray(colors, float), sides, axis=0)
    idx = np.arange(n * sides).reshape(n, sides); F = []
    for s in range(sides): s2 = (s + 1) % sides; F += [np.c_[idx[:-1, s], idx[1:, s], idx[1:, s2]], np.c_[idx[:-1, s], idx[1:, s2], idx[:-1, s2]]]
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(np.vstack(F).astype(np.int32))); m.vertex_colors = o3d.utility.Vector3dVector(C); m.compute_vertex_normals(); return m
def sphere_mesh(p, r, col, res=12):
    s = o3d.geometry.TriangleMesh.create_sphere(r, res); s.translate(p); s.paint_uniform_color(col); s.compute_vertex_normals(); return s
def lineset(A, B, col):
    n = len(A); ls = o3d.geometry.LineSet(o3d.utility.Vector3dVector(np.vstack([A, B])), o3d.utility.Vector2iVector([[i, n + i] for i in range(n)]))
    c = np.asarray(col, float); ls.colors = o3d.utility.Vector3dVector(np.tile(c, (n, 1)) if c.ndim == 1 else c); return ls
def frustum_lines(Tcw, s):
    c = np.array([[0, 0, 0], [-.8, -.8, 1.2], [.8, -.8, 1.2], [.8, .8, 1.2], [-.8, .8, 1.2]]) * s; w = c @ Tcw[:3, :3].T + Tcw[:3, 3]; e = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)]
    return w[[a for a, _ in e]], w[[b for _, b in e]]

class View3D:
    """one filament offscreen viewport. Geometry is added once and shown / hidden / transformed per frame."""
    def __init__(self, w, h, ss=2, fov=52.0, sun=(0.45, 0.35, -0.8), sun_int=42000, ibl=16000, ao=True, bg=None):
        self.w, self.h, self.ss, self.fov = w, h, ss, fov; PTS[0] = max(ss / 2.0, 0.65); self.rd = rr.OffscreenRenderer(int(w * ss), int(h * ss)); s = self.rd.scene; self.bg = np.array(bg if bg is not None else (0.062, 0.068, 0.090))
        s.set_background(list(self.bg) + [1.0]); s.show_skybox(False); s.show_axes(False); s.show_ground_plane(False, rr.Scene.GroundPlane.XY) if hasattr(rr.Scene, "GroundPlane") else None
        s.view.set_post_processing(True); s.view.set_antialiasing(True, False); s.view.set_sample_count(4); s.view.set_ambient_occlusion(ao, ao)
        s.set_lighting(rr.Open3DScene.LightingProfile.NO_SHADOWS, np.array(sun)); s.scene.set_sun_light(np.array(sun) / np.linalg.norm(sun), [1.0, 0.96, 0.9], sun_int); s.scene.enable_sun_light(True); s.scene.set_indirect_light_intensity(ibl)
        self.names = set(); self.sc = s; self.camera([0, -5, 2], [0, 0, 0]); im0 = np.asarray(self.rd.render_to_image()); self.bgpix = im0[0, 0].astype(int)      # calibrate: the post-processed background value of an empty scene
    def add(self, name, geom, mat):
        if name in self.names: self.sc.remove_geometry(name)
        self.sc.add_geometry(name, geom, mat); self.names.add(name)
    def show(self, name, v=True): self.sc.show_geometry(name, v)
    def xform(self, name, M): self.sc.set_geometry_transform(name, np.asarray(M, np.float64))
    def remove(self, name):
        if name in self.names: self.sc.remove_geometry(name); self.names.discard(name)
    def camera(self, eye, ctr, fov=None, up=(0, 0, 1)):
        self.eye, self.ctr, self.up = np.asarray(eye, float), np.asarray(ctr, float), np.asarray(up, float); self.cfov = fov or self.fov; self.rd.setup_camera(self.cfov, self.ctr, self.eye, self.up)
    def project(self, P):
        """3D display-world points -> pixel (x, y at 1x) and camera depth, from the current camera"""
        f = self.ctr - self.eye; f /= np.linalg.norm(f); r = np.cross(f, self.up); r /= np.linalg.norm(r); d = np.cross(f, r); P = np.atleast_2d(P) - self.eye; z = P @ f; fl = (self.h / 2) / np.tan(np.radians(self.cfov) / 2)
        return np.c_[self.w / 2 + fl * (P @ r) / z, self.h / 2 + fl * (P @ d) / z], z
    def render(self):
        """-> float32 RGB (h,w,3) at 1x: supersampled with area filtering; background pixels (calibrated empty-scene value) replaced by the vertical gradient with fractional coverage at edges"""
        im = np.asarray(self.rd.render_to_image()); lo = np.clip(self.bgpix - 1, 0, 255).astype(np.uint8); hi = np.clip(self.bgpix + 1, 0, 255).astype(np.uint8); m = cv2.inRange(im, lo, hi)
        if im.shape[1] != self.w: im = cv2.resize(im, (self.w, self.h), interpolation=cv2.INTER_AREA); m = cv2.resize(m, (self.w, self.h), interpolation=cv2.INTER_AREA)
        a = (m.astype(np.float32) / 255.0)[:, :, None]; g = (BG_TOP[None, :] * (1 - np.linspace(0, 1, self.h)[:, None]) + BG_BOT[None, :] * np.linspace(0, 1, self.h)[:, None]) * 255
        return im.astype(np.float32) + a * (g[:, None, :].astype(np.float32) - self.bgpix.astype(np.float32))

def ground_grid(cx, cy, z, half=45, step=3.0, fadeR=40.0, base=(0.20, 0.24, 0.32)):
    g = np.arange(-half, half + 1e-6, step); A = [[cx + a, cy - half, z] for a in g] + [[cx - half, cy + a, z] for a in g]; B = [[cx + a, cy + half, z] for a in g] + [[cx - half, cy + a, z] for a in g]
    A, B = np.array(A), np.array(B); n = 24; segs = []; cols = []
    for a, b in zip(A, B):
        t = np.linspace(0, 1, n + 1)[:, None]; pts = a * (1 - t) + b * t
        for i in range(n): segs.append((pts[i], pts[i + 1])); m = 0.5 * (pts[i] + pts[i + 1]); f = np.clip(1 - np.hypot(m[0] - cx, m[1] - cy) / fadeR, 0, 1) ** 1.5; cols.append(np.array(base) * f + BG_BOT * (1 - f) * 0.0)
    a = np.array([s[0] for s in segs]); b = np.array([s[1] for s in segs]); return lineset(a, b, np.array(cols))

# ---------------------------------------------------------------- camera choreography
class CamPath:
    """smooth camera path through (t, eye, target) keys: clamped cubic splines (zero velocity at both ends = ease in / out), optional fov keys"""
    def __init__(self, keys):
        t = np.array([k[0] for k in keys], float); self.se = CubicSpline(t, np.array([k[1] for k in keys], float), bc_type="clamped"); self.sc = CubicSpline(t, np.array([k[2] for k in keys], float), bc_type="clamped"); self.t0, self.t1 = t[0], t[-1]
    def __call__(self, t): t = np.clip(t, self.t0, self.t1); return self.se(t), self.sc(t)
def orbit_keys(ctr, r, z, a0, a1, t0, t1, n=7, ctr_z=0.0):
    ts = np.linspace(t0, t1, n); a = np.radians(np.linspace(a0, a1, n)); return [(t, np.array(ctr) + [r * np.cos(x), r * np.sin(x), z], np.array(ctr) + [0, 0, ctr_z]) for t, x in zip(ts, a)]

class PoseInterp:
    """10 Hz camera poses -> any time by slerp / lerp (DISPLAY interpolation, stated on screen)"""
    def __init__(self, t, Tm): self.t, self.p, self.sl = t, Tm[:, :3, 3], Slerp(t, Rot.from_matrix(Tm[:, :3, :3]))
    def __call__(self, x):
        x = np.clip(x, self.t[0], self.t[-1]); i = np.clip(np.searchsorted(self.t, x) - 1, 0, len(self.t) - 2); a = (x - self.t[i]) / (self.t[i + 1] - self.t[i]); p = self.p[i] * (1 - a) + self.p[i + 1] * a
        T = np.eye(4); T[:3, :3] = self.sl(x).as_matrix(); T[:3, 3] = p; return T

# ---------------------------------------------------------------- 2D overlay
class Frame:
    """BGR float canvas + RGBA text layer. cards blur and darken what is under them (translucent backing) and cast a soft shadow."""
    def __init__(self, img_rgb): self.im = np.ascontiguousarray(img_rgb[:, :, ::-1]).astype(np.float32); self.h, self.w = self.im.shape[:2]; self.ops = []
    def vignette(self, strength=0.35):
        if not hasattr(Frame, "_vg"): y, x = np.mgrid[0:H, 0:W]; r = np.hypot((x - W / 2) / (W / 2), (y - H / 2) / (H / 2)); Frame._vg = (1 - strength * np.clip(r - 0.55, 0, 1) ** 1.6)[:, :, None].astype(np.float32)
        self.im *= Frame._vg
    def card(self, x, y, w, h, r=18, alpha=0.62, tint=(14, 16, 24), shadow=True, border=True, a=1.0):
        x0, y0 = max(0, x - 40), max(0, y - 40); x1, y1 = min(self.w, x + w + 60), min(self.h, y + h + 60); roi = self.im[y0:y1, x0:x1]; sh, sw = roi.shape[:2]; m = np.zeros((sh, sw), np.float32); cv2.rectangle(m, (x - x0 + r, y - y0), (x - x0 + w - r, y - y0 + h), 1, -1); cv2.rectangle(m, (x - x0, y - y0 + r), (x - x0 + w, y - y0 + h - r), 1, -1)
        for cx, cy in ((x + r, y + r), (x + w - r, y + r), (x + r, y + h - r), (x + w - r, y + h - r)): cv2.circle(m, (cx - x0, cy - y0), r, 1, -1, cv2.LINE_AA)
        m = cv2.GaussianBlur(m, (0, 0), 0.8) * a
        if shadow: s = np.zeros_like(m); s[6:, :] = m[:-6, :]; s = cv2.GaussianBlur(s, (0, 0), 9) * 0.55 * a; roi *= (1 - s)[:, :, None]
        bl = cv2.GaussianBlur(roi, (0, 0), 7) * (1 - alpha) + np.array(tint, np.float32)[::-1] * alpha; roi[:] = roi * (1 - m[:, :, None]) + bl * m[:, :, None]
        if border:
            edge = np.clip(m - cv2.erode(m, np.ones((3, 3), np.uint8)), 0, 1)[:, :, None] * 0.18 * 255; roi += edge * a
        return (x, y, w, h)
    def image(self, img_bgr, x, y, w, h, r=14, a=1.0):
        im = cv2.resize(img_bgr, (w, h), interpolation=cv2.INTER_AREA if img_bgr.shape[1] > w else cv2.INTER_LINEAR).astype(np.float32); m = np.zeros((h, w), np.float32); cv2.rectangle(m, (r, 0), (w - r, h), 1, -1); cv2.rectangle(m, (0, r), (w, h - r), 1, -1)
        for cx, cy in ((r, r), (w - r, r), (r, h - r), (w - r, h - r)): cv2.circle(m, (cx, cy), r, 1, -1, cv2.LINE_AA)
        m = (m * a)[:, :, None]; x0, y0 = max(x, 0), max(y, 0); roi = self.im[y0:y + h, x0:x + w]; mm = m[y0 - y:y0 - y + roi.shape[0], :roi.shape[1]]; roi[:] = roi * (1 - mm) + im[y0 - y:y0 - y + roi.shape[0], :roi.shape[1]] * mm
    def text(self, x, y, s, sz=18, bold=False, col=(236, 238, 242), a=1.0, anchor="la", shadow=True): self.ops.append(("t", x, y, s, sz, bold, col, a, anchor, shadow))
    def line(self, p, q, col, th=2, a=1.0): self.ops.append(("l", p, q, col, th, a))
    def dot(self, p, r, col, a=1.0, ring=True): self.ops.append(("d", p, r, col, a, ring))
    def callout(self, anchor_xy, box_xy, lines, col=(255, 214, 120), a=1.0, w=None, sz=15):
        """label card at box_xy with a leader line + dot at the projected 3D anchor"""
        tw = w or max(font(sz).getlength(s) for s in lines) + 24; th = len(lines) * (sz + 6) + 14; bx, by = int(box_xy[0]), int(box_xy[1]); self.ops.append(("l", anchor_xy, (bx + (0 if anchor_xy[0] < bx + tw / 2 else tw), by + th / 2), col, 2, a * 0.9)); self.dot(anchor_xy, 6, col, a)
        self.card(bx, by, int(tw), th, r=10, alpha=0.7, a=a); 
        for i, s in enumerate(lines): self.text(bx + 12, by + 8 + i * (sz + 6), s, sz, i == 0, col if i == 0 else (225, 228, 235), a)
    def bar(self, x, y, w, h, frac, col, bg=(60, 64, 76), a=1.0): self.ops.append(("b", x, y, w, h, frac, col, bg, a))
    def out(self):
        base = self.im; lay = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
        big = np.zeros((self.h, self.w, 4), np.float32)
        ov = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)[:, :, ::-1]).convert("RGBA"); d = ImageDraw.Draw(ov, "RGBA")
        # vector items drawn with cv2 AA on a 1x float canvas first
        cvim = base
        for op in self.ops:
            if op[0] == "l": _, p, q, col, th, a = op; ov_ = cvim.copy(); cv2.line(ov_, tuple(int(v) for v in p), tuple(int(v) for v in q), col[::-1], th, cv2.LINE_AA); cvim = cvim * (1 - a) + ov_ * a if a < 1 else ov_
            elif op[0] == "d": _, p, r, col, a, ring = op; ov_ = cvim.copy(); cv2.circle(ov_, tuple(int(v) for v in p), r, col[::-1], -1, cv2.LINE_AA); cv2.circle(ov_, tuple(int(v) for v in p), r + 3, (255, 255, 255), 1, cv2.LINE_AA) if ring else None; cvim = cvim * (1 - a) + ov_ * a
            elif op[0] == "b": _, x, y, w, h, fr, col, bg, a = op; ov_ = cvim.copy(); cv2.rectangle(ov_, (x, y), (x + w, y + h), bg[::-1], -1); cv2.rectangle(ov_, (x, y), (x + int(w * np.clip(fr, 0, 1)), y + h), col[::-1], -1); cvim = cvim * (1 - a) + ov_ * a
        pil = Image.fromarray(np.clip(cvim, 0, 255).astype(np.uint8)[:, :, ::-1]).convert("RGBA"); tl = Image.new("RGBA", pil.size, (0, 0, 0, 0)); dt = ImageDraw.Draw(tl)
        for op in self.ops:
            if op[0] != "t": continue
            _, x, y, s, sz, bold, col, a, anc, sh = op; f = font(sz, bold)
            if sh: dt.text((x + 1, y + 2), s, font=f, fill=(0, 0, 0, int(150 * a)), anchor=anc)
            dt.text((x, y), s, font=f, fill=(*col, int(255 * a)), anchor=anc)
        return cv2.cvtColor(np.asarray(Image.alpha_composite(pil, tl).convert("RGB")), cv2.COLOR_RGB2BGR)

# ---------------------------------------------------------------- compound widgets
def counter(a, b, t): return a + (b - a) * ease(t)
def provenance_chip(F, x, y, kind, a=1.0):
    col = {"PROVIDED": (86, 180, 233), "DERIVED": (240, 228, 66), "ESTIMATED": (230, 159, 0), "UNAVAILABLE": (170, 170, 170)}[kind]; w = int(font(12, True).getlength(kind)) + 18
    F.card(x, y, w, 22, r=11, alpha=0.7, shadow=False, a=a); F.text(x + 9, y + 3, kind, 12, True, col, a, shadow=False); return w + 6
def scrubber(F, t, dur, chapters, events=(), a=1.0, y=1040):
    """bottom timeline: chapters (name, t0, t1), event markers (t, label colour)"""
    x0, x1 = 120, W - 120; F.card(x0 - 16, y - 12, x1 - x0 + 32, 44, r=16, alpha=0.55, shadow=False, a=a)
    for (n, a0, a1), c in zip(chapters, [(86, 180, 233), (0, 158, 115), (230, 159, 0), (204, 121, 167), (213, 94, 0), (240, 228, 66)]):
        xa, xb = int(x0 + (x1 - x0) * a0 / dur), int(x0 + (x1 - x0) * a1 / dur); F.bar(xa + 1, y + 8, xb - xa - 2, 6, 1.0 if t >= a1 else seg(t, a0, a1), c, (50, 54, 66), a); F.text((xa + xb) // 2, y + 18, n, 12, False, (190, 195, 205), a * 0.9, "ma", False)
    for (te, col) in events: F.dot((int(x0 + (x1 - x0) * te / dur), y + 11), 4, col, a, ring=False)
    F.dot((int(x0 + (x1 - x0) * t / dur), y + 11), 7, (255, 255, 255), a, ring=False)
def title_card(F, t, a0, a1, title, sub, a=1.0):
    k = fade(t, a0, a0 + 0.6, a1 - 0.6, a1)
    if k > 0: off = int(24 * (1 - ease(seg(t, a0, a0 + 0.8)))); F.card(110, 70 + off, 1100, 120, r=22, alpha=0.6, a=k * a); F.text(140, 86 + off, title, 38, True, (245, 246, 250), k * a); F.text(140, 140 + off, sub, 19, False, (190, 198, 212), k * a)
def chapter_card(F, t, a0, a1, num, title, sub=""):
    k = fade(t, a0, a0 + 0.5, a1 - 0.5, a1)
    if k > 0:
        off = int(30 * (1 - ease(seg(t, a0, a0 + 0.7)))); F.card(60 - off, 60, 760, 96 if sub else 70, r=20, alpha=0.62, a=k); F.text(84 - off, 70, f"{num}", 40, True, (86, 180, 233), k); F.text(130 - off, 76, title, 28, True, (245, 246, 250), k)
        if sub: F.text(132 - off, 120, sub, 16, False, (190, 198, 212), k)
def tag_interp(F, a=1.0): F.text(W - 24, H - 100, "poses interpolated 10 Hz -> 30 fps for display (slerp / lerp)", 13, False, (160, 168, 184), a * 0.9, "ra")

# ---------------------------------------------------------------- output
class Writer:
    def __init__(self, path, qc=None):
        self.qc, self.path, self.n, self.t0 = qc, Path(path), 0, time.time(); self.p = None
        if qc is None: self.tmp = str(path) + ".part.mp4"; self.p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "medium", "-movflags", "+faststart", self.tmp], stdin=subprocess.PIPE)
    def add(self, i, fr, qcdir=None):
        if self.qc is not None:
            if i in self.qc: cv2.imwrite(str(qcdir / f"{self.path.stem}_{i:05d}.png"), fr); print("qc", i, flush=True)
        else:
            self.p.stdin.write(np.ascontiguousarray(fr).tobytes())
            if i % 60 == 0: print(time.strftime("%H:%M:%S"), self.path.stem, i, f"{time.time() - self.t0:.0f}s", flush=True)
    def close(self):
        if self.qc is None: self.p.stdin.close(); self.p.wait(); os.replace(self.tmp, str(self.path)); print("wrote", self.path, flush=True)
        sys.stdout.flush(); os._exit(0)           # Open3D renderers abort when destroyed in arbitrary order; the file is complete

# render_queue hooks (env RQ_PART="i/n" renders frames N*i//n .. N*(i+1)//n; RQ_OUT overrides the output path)
def rq_range(N):
    p = os.environ.get("RQ_PART")
    if not p: return range(N)
    i, n = map(int, p.split("/")); return range(N * i // n, N * (i + 1) // n)
def rq_out(default): return Path(os.environ.get("RQ_OUT", str(default)))
