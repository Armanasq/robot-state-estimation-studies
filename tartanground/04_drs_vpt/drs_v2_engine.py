"""DRS-VPT v2 cinematic engine: Open3D filament (EGL offscreen, lit materials, AO, 2x supersampling) hero 3D shot + 2D compositing
(rounded translucent cards with blurred backing and drop shadow, callouts anchored to projected 3D points, counters, timeline, chapter cards).
Not the v1 engine (common/tg_video.py)."""
import os, subprocess, sys
from functools import lru_cache
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
import open3d as o3d, open3d.visualization.rendering as rr
from scipy.interpolate import CubicHermiteSpline

W, H, SS, FPS = 1920, 1080, 2, 30
FONTDIR = "/usr/share/fonts/truetype/dejavu/"
@lru_cache(None)
def font(sz, bold=False): return ImageFont.truetype(FONTDIR + ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), sz)
def rgb255(c): return tuple(int(round(255 * x)) for x in c) if max(c) <= 1.0 else tuple(int(x) for x in c)
def hexc(h): h = h.lstrip("#"); return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))

def smooth(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)
def smoother(x): x = np.clip(x, 0, 1); return x ** 3 * (x * (6 * x - 15) + 10)
def seg(t, a, b): return float(np.clip((t - a) / max(b - a, 1e-9), 0, 1))
def lerp(a, b, s): return a + (b - a) * s

class Path:
    """Catmull-Rom camera path through (time, vector) keys, zero velocity at both ends"""
    def __init__(self, keys):
        t = np.array([k[0] for k in keys], float); X = np.array([k[1] for k in keys], float); d = np.zeros_like(X)
        d[1:-1] = (X[2:] - X[:-2]) / (t[2:] - t[:-2])[:, None]; self.f = CubicHermiteSpline(t, X, d); self.t0, self.t1 = t[0], t[-1]
    def __call__(self, t): return self.f(np.clip(t, self.t0, self.t1))

def lookat_extrinsic(eye, tgt, up=(0, 0, 1)):
    z = np.asarray(tgt, float) - eye; z /= np.linalg.norm(z); x = np.cross(z, up); x /= np.linalg.norm(x); y = np.cross(z, x)
    E = np.eye(4); E[:3, :3] = np.stack([x, y, z]); E[:3, 3] = -E[:3, :3] @ eye; return E

def intrinsics(fov_deg, w=W, h=H):
    f = 0.5 * h / np.tan(np.radians(fov_deg) / 2); return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])

def project_pts(P, E, K):
    Xc = P @ E[:3, :3].T + E[:3, 3]; z = Xc[:, 2]; uv = (Xc[:, :2] / np.maximum(z[:, None], 1e-6)) * K[0, 0] + K[:2, 2]; return uv, z

# ------------------------------------------------------------------ geometry builders
def _perp(t):
    a = np.where(np.abs(t[:, 2:3]) < 0.9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]])); n = np.cross(t, a); return n / np.linalg.norm(n, axis=1, keepdims=True)

def tube(P, r, colors, sides=10):
    """P (n,3) polyline, r scalar or (n,), colors (n,3) in 0..1 -> merged lit TriangleMesh"""
    P = np.asarray(P, float); n = len(P); r = np.broadcast_to(np.asarray(r, float), (n,)); C = np.broadcast_to(np.asarray(colors, float), (n, 3))
    tg = np.gradient(P, axis=0); tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-9); a = _perp(tg); b = np.cross(tg, a)
    ang = np.linspace(0, 2 * np.pi, sides, endpoint=False); ring = (np.cos(ang)[None, :, None] * a[:, None] + np.sin(ang)[None, :, None] * b[:, None]) * r[:, None, None]
    V = (P[:, None] + ring).reshape(-1, 3); Col = np.repeat(C, sides, axis=0)
    i = np.arange(n - 1)[:, None] * sides + np.arange(sides)[None]; j = np.arange(n - 1)[:, None] * sides + (np.arange(sides)[None] + 1) % sides
    F = np.concatenate([np.stack([i, j, i + sides], -1), np.stack([j, j + sides, i + sides], -1)], 1).reshape(-1, 3)
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F)); m.vertex_colors = o3d.utility.Vector3dVector(Col); m.compute_vertex_normals(); return m

def segments(A, B, r, colors, sides=8):
    """N independent cylinders A_i -> B_i"""
    A = np.asarray(A, float); B = np.asarray(B, float); N = len(A); C = np.broadcast_to(np.asarray(colors, float), (N, 3))
    ms = []; V = []; F = []; Col = []; off = 0
    tg = B - A; tg /= np.maximum(np.linalg.norm(tg, axis=1, keepdims=True), 1e-9); a = _perp(tg); b = np.cross(tg, a); ang = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    ring = (np.cos(ang)[None, :, None] * a[:, None] + np.sin(ang)[None, :, None] * b[:, None]) * r
    V = np.concatenate([A[:, None] + ring, B[:, None] + ring], 1).reshape(-1, 3); Col = np.repeat(C, 2 * sides, axis=0)
    base = (np.arange(N) * 2 * sides)[:, None]; i = base + np.arange(sides)[None]; j = base + (np.arange(sides)[None] + 1) % sides
    F = np.concatenate([np.stack([i, j, i + sides], -1), np.stack([j, j + sides, i + sides], -1)], 1).reshape(-1, 3)
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F)); m.vertex_colors = o3d.utility.Vector3dVector(Col); m.compute_vertex_normals(); return m

def sphere(c, r, color, res=14):
    m = o3d.geometry.TriangleMesh.create_sphere(r, res); m.translate(c); m.paint_uniform_color(color); m.compute_vertex_normals(); return m

def pcd(P, colors, normals=None):
    p = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(P, float))); p.colors = o3d.utility.Vector3dVector(np.clip(np.asarray(colors, float), 0, 1))
    if normals is not None: p.normals = o3d.utility.Vector3dVector(normals)
    return p

def textured_quad(corners, img_rgb, double=True, normal=None):
    """corners (4,3): TL, TR, BR, BL; textured mesh (double sided unless double=False)"""
    tri = [[0, 1, 2], [0, 2, 3]] + ([[0, 2, 1], [0, 3, 2]] if double else []); uv = [[0, 1], [1, 1], [1, 0], [0, 1], [1, 0], [0, 0]] + ([[0, 1], [1, 0], [1, 1], [0, 1], [0, 0], [1, 0]] if double else [])
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(corners), o3d.utility.Vector3iVector(tri)); m.triangle_uvs = o3d.utility.Vector2dVector(np.array(uv, float))
    if normal is not None: m.vertex_normals = o3d.utility.Vector3dVector(np.tile(np.asarray(normal, float), (4, 1)))
    else: m.compute_vertex_normals()
    return m, o3d.geometry.Image(np.ascontiguousarray(img_rgb))

def frustum_pts(c, R, d, half=1.0):
    """camera centre c and R_lidar_from_cam; apex + 4 image-plane corners (TL, TR, BR, BL) at distance d, 90 deg fov"""
    cs = np.array([[-half, -half, 1], [half, -half, 1], [half, half, 1], [-half, half, 1]]) * d; return c, (cs @ R.T) + c

class Stage3D:
    def __init__(self, bg_top=(9, 12, 22), bg_bot=(26, 33, 52), w=W, h=H, ss=SS):
        self.w, self.h, self.ss = w, h, ss; self.rd = rr.OffscreenRenderer(w * ss, h * ss); self.sc = self.rd.scene; self.names = set()
        yy = np.linspace(0, 1, h * ss)[:, None, None]; top = np.array(bg_top, float); bot = np.array(bg_bot, float)
        g = (1 - yy) * top + yy * bot; g = g + 18 * np.exp(-((yy - 0.55) / 0.18) ** 2)            # soft horizon band
        self.bg = np.repeat(g, w * ss, axis=1).astype(np.uint8); self.sc.set_background([0, 0, 0, 1], o3d.geometry.Image(np.ascontiguousarray(self.bg)))
        self.sc.view.set_post_processing(True); self.sc.view.set_antialiasing(True, True); self.sc.view.set_ambient_occlusion(True, 0.45 * ss, 12, 0.3, 0.0) if False else None
        try: self.sc.view.set_ambient_occlusion(True)
        except Exception: pass
        self.sc.set_lighting(rr.Open3DScene.LightingProfile.SOFT_SHADOWS, np.array([0.45, 0.55, -0.7]))
        self.sc.scene.set_sun_light(np.array([0.45, 0.55, -0.7]), np.array([1.0, 0.97, 0.9]), float(os.environ.get("DRS_SUN", 42000))); self.sc.scene.enable_sun_light(True)
        self.sc.scene.set_indirect_light_intensity(float(os.environ.get("DRS_IBL", 19000)))
        self.mat = {}
        self.cam_K = None; self.cam_E = None
    def _m(self, kind, **kw):
        m = rr.MaterialRecord(); m.shader = kind
        for k, v in kw.items(): setattr(m, k, v)
        return m
    def clear(self): self.sc.clear_geometry(); self.names.clear()
    def add(self, name, geom, kind="defaultLit", **kw):
        if name in self.names: self.sc.remove_geometry(name)
        self.sc.add_geometry(name, geom, self._m(kind, **kw)); self.names.add(name)
    def add_points(self, name, P, colors, size=5.0, normals=None, lit=True):
        self.add(name, pcd(P, colors, normals), "defaultLit" if lit and normals is not None else "defaultUnlit", point_size=size * self.ss)
    def add_lines(self, name, A, B, colors, width=2.0):
        n = len(A); ls = o3d.geometry.LineSet(o3d.utility.Vector3dVector(np.vstack([A, B])), o3d.utility.Vector2iVector([[i, n + i] for i in range(n)]))
        ls.colors = o3d.utility.Vector3dVector(np.broadcast_to(np.asarray(colors, float), (n, 3)).copy()); self.add(name, ls, "unlitLine", line_width=width * self.ss)
    def add_glow(self, name, c, r, color, layers=((1.0, 0.55), (1.8, 0.22), (3.0, 0.09))):
        """soft glow: nested translucent spheres"""
        for k, (s, a) in enumerate(layers):
            self.add(f"{name}_g{k}", sphere(c, r * s, color), "defaultLitTransparency", base_color=[*color, a])
    def add_textured(self, name, corners, img, alpha=1.0):
        m, im = textured_quad(corners, img); self.add(name, m, "defaultUnlit", albedo_img=im, base_color=[1, 1, 1, 1])
    def remove(self, name):
        if name in self.names: self.sc.remove_geometry(name); self.names.discard(name)
    def remove_prefix(self, p):
        for n in [n for n in self.names if n.startswith(p)]: self.remove(n)
    def camera(self, eye, tgt, fov=45.0, up=(0, 0, 1)):
        self.K = intrinsics(fov, self.w * self.ss, self.h * self.ss); self.E = lookat_extrinsic(np.asarray(eye, float), np.asarray(tgt, float), up)
        self.rd.setup_camera(self.K, self.E, self.w * self.ss, self.h * self.ss); self.eye = np.asarray(eye, float)
    def render(self):
        im = np.asarray(self.rd.render_to_image()); return cv2.resize(im, (self.w, self.h), interpolation=cv2.INTER_AREA)
    def proj(self, P):
        """world points -> (u, v) in output (1x) pixels, depth"""
        uv, z = project_pts(np.atleast_2d(P), self.E, self.K); return uv / self.ss, z

def ground_grid(center, extent=40.0, step=2.0, z=0.0, color=(0.55, 0.62, 0.8), fade=28.0):
    xs = np.arange(-extent, extent + 1e-6, step); A = []; B = []; C = []
    for x in xs:
        for (a, b) in ((np.array([x, -extent]), np.array([x, extent])), (np.array([-extent, x]), np.array([extent, x]))):
            pa = np.linspace(a, b, 40); pa3 = np.c_[pa + center[:2], np.full(40, z)]; A.append(pa3[:-1]); B.append(pa3[1:]); d = np.linalg.norm(0.5 * (pa[:-1] + pa[1:]), axis=1); C.append(np.exp(-(d / fade) ** 2)[:, None] * 0.35)
    A = np.vstack(A); B = np.vstack(B); C = np.vstack(C); return A, B, C

# ------------------------------------------------------------------ 2D compositing
class Canvas:
    def __init__(self, img, w=W, h=H): self.img = img.copy(); self.w, self.h = w, h; self.tq = []
    # --- full-frame effects
    def bloom(self, strength=0.35, thr=170):
        f = self.img.astype(np.float32); b = np.clip(f - thr, 0, None); b = cv2.GaussianBlur(b, (0, 0), 14) + 0.6 * cv2.GaussianBlur(b, (0, 0), 5); self.img = np.clip(f + strength * b * 2.2, 0, 255).astype(np.uint8)
    def vignette(self, a=0.42):
        if not hasattr(Canvas, "_vig"):
            y, x = np.mgrid[0:H, 0:W]; r = np.sqrt(((x - W / 2) / (W / 2)) ** 2 + ((y - H / 2) / (H / 2)) ** 2) / np.sqrt(2); Canvas._vig = (1 - a * smooth((r - 0.35) / 0.65) ** 1.2)[..., None].astype(np.float32)
        self.img = (self.img.astype(np.float32) * Canvas._vig).astype(np.uint8)
    def fade(self, a, color=(0, 0, 0)):
        if a <= 0: return
        self.img = (self.img.astype(np.float32) * (1 - a) + np.array(color, np.float32) * a).astype(np.uint8)
    # --- cards
    @staticmethod
    @lru_cache(32)
    def _rmask(w, h, r):
        m = np.zeros((h * 4, w * 4), np.uint8); cv2.rectangle(m, (r * 4, 0), (w * 4 - r * 4 - 1, h * 4 - 1), 255, -1); cv2.rectangle(m, (0, r * 4), (w * 4 - 1, h * 4 - r * 4 - 1), 255, -1)
        for cx, cy in ((r, r), (w - r - 1, r), (r, h - r - 1), (w - r - 1, h - r - 1)): cv2.circle(m, (cx * 4, cy * 4), r * 4, 255, -1, cv2.LINE_AA)
        return cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255.0
    @staticmethod
    @lru_cache(32)
    def _shadow(w, h, r, blur=22):
        m = np.zeros((h + 4 * blur, w + 4 * blur), np.float32); m[2 * blur:2 * blur + h, 2 * blur:2 * blur + w] = Canvas._rmask(w, h, r)[..., 0]; return cv2.GaussianBlur(m, (0, 0), blur / 2)
    def card(self, x, y, w, h, content=None, r=16, tint=(14, 18, 30), alpha=0.62, border=(255, 255, 255), balpha=0.22, shadow=0.55, opacity=1.0):
        """rounded translucent card with blurred backing + drop shadow; content (h,w,3) uint8 pasted opaque over the backing (None: backing only)"""
        x, y, w, h = int(x), int(y), int(w), int(h)
        if w < 4 or h < 4 or opacity <= 0: return
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, self.w), min(y + h, self.h)
        if x1 <= x0 or y1 <= y0: return
        sh = self._shadow(w, h, r); bl = 22; sx, sy = x - 2 * bl + 6, y - 2 * bl + 14
        X0, Y0, X1, Y1 = max(sx, 0), max(sy, 0), min(sx + sh.shape[1], self.w), min(sy + sh.shape[0], self.h)
        if X1 > X0 and Y1 > Y0:
            s = sh[Y0 - sy:Y1 - sy, X0 - sx:X1 - sx, None] * shadow * opacity; self.img[Y0:Y1, X0:X1] = (self.img[Y0:Y1, X0:X1] * (1 - s)).astype(np.uint8)
        m = self._rmask(w, h, r)[y0 - y:y1 - y, x0 - x:x1 - x]; roi = self.img[y0:y1, x0:x1].astype(np.float32); back = cv2.GaussianBlur(roi, (0, 0), 12) * (1 - alpha) + np.array(tint, np.float32) * alpha
        if content is not None: c = content[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32); back = c
        edge = np.clip(cv2.GaussianBlur(m, (0, 0), 1.2) - cv2.erode(m, np.ones((3, 3))), 0, 1)[..., None] if m.ndim == 2 else None
        out = roi * (1 - m * opacity) + back * m * opacity
        if balpha > 0:
            mm = self._rmask(w, h, r)[y0 - y:y1 - y, x0 - x:x1 - x, 0]; ring = np.clip(mm - cv2.erode(mm, np.ones((3, 3), np.uint8)), 0, 1)[..., None]; out = out * (1 - ring * balpha * opacity) + np.array(border, np.float32) * ring * balpha * opacity
        self.img[y0:y1, x0:x1] = np.clip(out, 0, 255).astype(np.uint8)
    # --- text (queued, drawn once)
    def text(self, xy, s, size=20, color=(235, 238, 245), bold=False, anchor="la", shadow=True, alpha=1.0):
        self.tq.append((xy, s, size, color, bold, anchor, shadow, alpha))
    def flush(self):
        if not self.tq: return
        pil = Image.fromarray(self.img); ov = Image.new("RGBA", pil.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
        for (xy, s, size, color, bold, anchor, shadow, alpha) in self.tq:
            f = font(size, bold); a = int(255 * alpha)
            if shadow: d.text((xy[0] + 1.5, xy[1] + 1.5), s, font=f, fill=(0, 0, 0, int(150 * alpha)), anchor=anchor)
            d.text(xy, s, font=f, fill=(*color[:3], a), anchor=anchor)
        self.img = np.asarray(Image.alpha_composite(pil.convert("RGBA"), ov).convert("RGB")); self.tq = []
    # --- shapes
    def line(self, p, q, color, th=2, alpha=1.0):
        if alpha >= 1: cv2.line(self.img, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), rgb255(color), th, cv2.LINE_AA)
        else: o = self.img.copy(); cv2.line(o, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), rgb255(color), th, cv2.LINE_AA); self.img = cv2.addWeighted(o, alpha, self.img, 1 - alpha, 0)
    def circle(self, c, r, color, th=-1): cv2.circle(self.img, (int(c[0]), int(c[1])), int(r), rgb255(color), th, cv2.LINE_AA)
    def pill(self, x, y, label, color, size=13, h=24, alpha=0.85):
        w = int(font(size, True).getlength(label)) + 22; tmp = np.zeros((h, w, 3), np.uint8); tmp[:] = np.array(color, np.uint8) // 5
        self.card(x, y, w, h, tmp, r=h // 2, border=color, balpha=0.9, shadow=0.3, opacity=alpha); self.text((x + w / 2, y + h / 2 + 1), label, size, color=tuple(min(255, int(c * 1.15 + 40)) for c in color), bold=True, anchor="mm", shadow=False); return w
    def callout(self, anchor_xy, box_xy, lines, color=(255, 255, 255), size=17, title=None, w=None, alpha=1.0, mid_elbow=True):
        """leader line from a projected 3D anchor to a text box"""
        if not (np.isfinite(anchor_xy[0]) and np.isfinite(anchor_xy[1])) or alpha <= 0.02: return
        tw = max([font(size).getlength(l) for l in lines] + ([font(size + 2, True).getlength(title)] if title else [0])) + 28; w = int(w or tw); hh = int(len(lines) * (size + 7) + (size + 12 if title else 0) + 16)
        bx, by = box_xy; ax, ay = anchor_xy; ex = bx if ax < bx else bx + w; ey = by + 14
        self.line((ax, ay), (ex, ey), color, 2, alpha * 0.9); self.circle((ax, ay), 6, color, 2); self.circle((ax, ay), 2, color, -1)
        self.card(bx, by, w, hh, r=10, opacity=alpha, border=color, balpha=0.5)
        y = by + 10
        if title: self.text((bx + 14, y), title, size + 2, color=color, bold=True, alpha=alpha); y += size + 12
        for l in lines: self.text((bx + 14, y), l, size, alpha=alpha); y += size + 7
    def finish(self): self.flush(); return self.img

def counter(v, fmt="{:.2f}"): return fmt.format(v)

def timeline(cv, t, T, chapters, y=1040, x0=120, x1=1800, events=()):
    """bottom scrubber with chapter segments (list of (t_start, label)) and event markers"""
    cv.card(x0 - 30, y - 18, x1 - x0 + 60, 40, r=14, alpha=0.7, balpha=0.12, shadow=0.35)
    cv.line((x0, y + 2), (x1, y + 2), (70, 78, 100), 4)
    for k, (ts, lab) in enumerate(chapters):
        xs = x0 + (x1 - x0) * ts / T; te = chapters[k + 1][0] if k + 1 < len(chapters) else T; xe = x0 + (x1 - x0) * te / T
        done = np.clip((t - ts) / max(te - ts, 1e-6), 0, 1)
        if done > 0: cv.line((xs + 1, y + 2), (xs + (xe - xs) * done - 1, y + 2), (230, 236, 250), 4)
        cv.line((xs, y - 8), (xs, y + 12), (150, 160, 185), 2); cv.text((xs + 6, y - 15), lab, 12, color=(170, 180, 205), shadow=False)
    for (te_, col) in events: xe = x0 + (x1 - x0) * te_ / T; cv.circle((xe, y + 2), 5, col, -1)
    xp = x0 + (x1 - x0) * np.clip(t / T, 0, 1); cv.circle((xp, y + 2), 8, (255, 255, 255), -1); cv.circle((xp, y + 2), 12, (255, 255, 255), 1)
    m, s = divmod(t, 60); cv.text((x1 + 36, y + 2), f"{int(m)}:{s:04.1f}", 14, color=(190, 198, 220), anchor="lm", shadow=False)

def chapter_card(cv, t, t0, dur, num, title, sub):
    """title card sliding in from the left and fading out"""
    u = t - t0
    if u < 0 or u > dur: return
    a = smooth(u / 0.5) * (1 - smooth((u - (dur - 0.6)) / 0.6)); dx = (1 - smooth(u / 0.6)) * 60
    cv.card(70 - dx, 156, 640, 118, r=18, alpha=0.72, opacity=a, border=(255, 255, 255), balpha=0.25)
    cv.text((98 - dx, 174), f"CHAPTER {num}", 14, color=(150, 190, 255), bold=True, alpha=a); cv.text((98 - dx, 196), title, 32, bold=True, alpha=a); cv.text((98 - dx, 241), sub, 16, color=(185, 195, 215), alpha=a)

def rgb_gradient_bar(n=256, name="inferno"):
    import matplotlib; return (matplotlib.colormaps[name](np.linspace(0, 1, n))[:, :3] * 255).astype(np.uint8)

def colorbar(cv, x, y, w, h, name, lo, hi, label, ticks=3, fmt="{:.2f}"):
    bar = rgb_gradient_bar(w, name)[None].repeat(h, 0); cv.img[y:y + h, x:x + w] = bar; cv.text((x, y - 6), label, 13, color=(200, 208, 225), anchor="ls", shadow=False)
    for k in range(ticks): v = lo + (hi - lo) * k / (ticks - 1); cv.text((x + w * k / (ticks - 1), y + h + 3), fmt.format(v), 12, color=(190, 198, 215), anchor="ma" if 0 < k < ticks - 1 else ("la" if k == 0 else "ra"), shadow=False)

# ------------------------------------------------------------------ video writer
class Writer:
    def __init__(self, path, w=W, h=H, fps=FPS, crf=17):
        self.p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                                   "-crf", str(crf), "-preset", "medium", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    def write(self, img): self.p.stdin.write(np.ascontiguousarray(img).tobytes())
    def close(self): self.p.stdin.close(); self.p.wait()

def concat_segments(paths, out):
    lst = str(out) + ".txt"; open(lst, "w").write("".join(f"file '{p}'\n" for p in paths))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", "-movflags", "+faststart", str(out)], check=True); os.remove(lst)
