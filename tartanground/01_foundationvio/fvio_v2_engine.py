"""FoundationVIO v2 render engine: Open3D filament (EGL offscreen, sun + IBL + ambient occlusion) rendered at 2x and area-downsampled, plus a PIL overlay toolkit
(rounded translucent cards over a blurred backing, drop shadows, callouts with leader lines anchored to projected 3D points, scrubber, title cards, vignette).
Display frame: world NED * diag(1,-1,-1)  => x, y horizontal, z up.  All overlay coordinates are in 1920x1080 units (drawn at 2x, then area-downsampled)."""
import os, sys, time, subprocess
from pathlib import Path
import numpy as np, cv2
import matplotlib; matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial.transform import Rotation as Rot, Slerp
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "common")); sys.path.insert(0, str(Path(__file__).resolve().parent))
W, H, SS = 1920, 1080, 2; Q = SS                                    # output size, supersampling (render + overlay at 2x, downsample with area filtering)
CACHE = Path(os.environ.get("FVIO_V2_CACHE", "/tmp/tg_scratch/fvio_v2/cache"))
DEL = Path(__file__).resolve().parent / "deliverables"; V2 = DEL / "v2"; D = np.array([1, -1, -1.0]); DM = np.diag([1, -1, -1.0])
# ---------------------------------------------------------------- colour system (Okabe-Ito based, colour-blind safe; same hexes in the v2 figures)
GT, FULL, NOIMU, ODOM, CONS, LC, YEL, GRN = "#F2F2F2", "#56B4E9", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#F0E442", "#009E73"
RUNCOL = {"slam": FULL, "odom": ODOM, "noimu_slam": NOIMU, "noimu_odom": "#F5C46B", "consumer_odom": CONS}
RUNLAB = {"slam": "IMU + loop closure", "odom": "IMU, odometry only", "noimu_slam": "no IMU + loop closure", "noimu_odom": "no IMU, odometry only", "consumer_odom": "consumer-grade IMU noise"}
ERR = LinearSegmentedColormap.from_list("err", ["#56B4E9", "#F0E442", "#D55E00"])                 # low -> high error
PROV = {"PROVIDED": "#3DDC97", "DERIVED": "#F0E442", "ESTIMATED": "#56B4E9", "UNAVAILABLE": "#9aa3b2", "SCHEMATIC": "#CC79A7"}
def rgb(h): return np.array(to_rgb(h))
def err_rgb(x, hi=1.0): return np.asarray(ERR(np.clip(np.asarray(x) / hi, 0, 1)))[..., :3]
def smooth(x): x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)
def lerp(a, b, t): return a + (b - a) * t
FD, FDB = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"; _fc = {}
def font(sz, bold=False):
    k = (sz, bold)
    if k not in _fc: _fc[k] = ImageFont.truetype(FDB if bold else FD, int(round(sz * Q)))
    return _fc[k]

# ---------------------------------------------------------------- data (aligned trajectories etc.)
class Traj:
    """a 5 Hz (or 10 Hz) pose track with spline positions and slerp rotations, queried at any time (display interpolation 5/10 Hz -> 30 fps)"""
    def __init__(self, ts, p, R, err=None, rot=None):
        self.ts, self.p, self.R, self.err, self.rot = np.asarray(ts), np.asarray(p), np.asarray(R), err, rot
        self.cs = CubicSpline(self.ts, self.p, bc_type="natural"); self.sl = Slerp(self.ts, Rot.from_matrix(self.R))
    def t0(self): return self.ts[0]
    def t1(self): return self.ts[-1]
    def pos(self, t): return self.cs(np.clip(t, self.ts[0], self.ts[-1]))
    def rotm(self, t): return self.sl(np.clip(t, self.ts[0], self.ts[-1])).as_matrix()
    def e(self, t, which="err"): return np.interp(t, self.ts, getattr(self, which))
    def dense(self, t, hz=20):
        t = min(t, self.ts[-1]); n = max(int(np.ceil((t - self.ts[0]) * hz)), 1); tt = np.r_[np.linspace(self.ts[0], t, n + 1)]; return tt, self.cs(tt)

class Data:
    def __init__(self):
        import tg_data as T, tg_geom as G, fvio_analysis as A
        self.T, self.G, self.A = T, G, A; self.seq = T.TartanGroundSeq(); Twb = G.T_world_body(self.seq.pose7()); self.Pw = Twb[:, :3, 3]; self.Rw = Twb[:, :3, :3]
        tg = np.arange(self.seq.n) / T.IMG_HZ; self.gt = Traj(tg, self.Pw * D, np.einsum("ij,njk,kl->nil", DM, self.Rw, DM)); self.imu = self.seq.imu(); self.runs = {}
        import pandas as pd
        self.bt = pd.read_csv(DEL / "per_batch.csv"); self.met = pd.read_csv(DEL / "metrics.csv").set_index("run"); self.graph = pd.read_csv(A.RUNS / "slam/graph_events.csv"); self.lc = pd.read_csv(A.RUNS / "slam/lc_events.csv")
        self.sot = pd.read_csv(A.RUNS / "slam/scale_over_time.csv")
        for nm in A.NAMES:
            r = A.load_run(nm)
            if r is None: continue
            m, al = A.metrics_for(r); Rd = np.einsum("ij,njk,kl->nil", DM, al["R"] @ r["R"], DM)
            tr = Traj(r["ts"], al["pa"] * D, Rd, al["err"], al["rot"]); tr.m, tr.al, tr.raw_p, tr.raw_R, tr.k = m, al, r["p"], r["R"], r["k"]; self.runs[nm] = tr
    def image(self, t): k = int(np.clip(round(t * 10), 0, self.seq.n - 1)); return self.seq.image(k)
    def depth_img(self, t):
        k = int(np.clip(round(t * 10), 0, self.seq.n - 1)); z = self.seq.depth(k); c = (matplotlib.colormaps["magma"](np.clip(1 - z / 14, 0, 1))[:, :, :3] * 255).astype(np.uint8)[:, :, ::-1]; c[z > 100] = (28, 22, 20); return c

# ---------------------------------------------------------------- geometry builders
import open3d as o3d, open3d.visualization.rendering as rr
def lit(shader="defaultLit", **kw):
    m = rr.MaterialRecord(); m.shader = shader
    for k, v in kw.items(): setattr(m, k, v)
    return m
def tube(P, col, r=0.06, sides=10):
    """triangle-mesh tube along polyline P (N,3); col (N,3) or (3,); r scalar or (N,)"""
    P = np.asarray(P, float); n = len(P)
    if n < 2 or np.linalg.norm(np.diff(P, axis=0), axis=1).sum() < 1e-3: return None
    r = np.broadcast_to(np.asarray(r, float), (n,)); col = np.broadcast_to(np.asarray(col, float), (n, 3)) if np.ndim(col) == 1 else np.asarray(col, float)
    t = np.gradient(P, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9; ref = np.where(np.abs(t[:, 2:3]) > 0.9, [[1, 0, 0]], [[0, 0, 1]]); a = np.cross(t, ref); a /= np.linalg.norm(a, axis=1, keepdims=True) + 1e-9; b = np.cross(t, a)
    ang = np.linspace(0, 2 * np.pi, sides, endpoint=False); ring = np.cos(ang)[None, :, None] * a[:, None, :] + np.sin(ang)[None, :, None] * b[:, None, :]
    V = (P[:, None, :] + r[:, None, None] * ring).reshape(-1, 3); C = np.repeat(col, sides, axis=0)
    i = np.arange(n - 1)[:, None] * sides; j = np.arange(sides)[None, :]; j1 = (j + 1) % sides
    F = np.concatenate([np.stack([i + j, i + j1, i + sides + j], -1).reshape(-1, 3), np.stack([i + j1, i + sides + j1, i + sides + j], -1).reshape(-1, 3)])
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F.astype(np.int32))); m.vertex_colors = o3d.utility.Vector3dVector(C); m.compute_vertex_normals(); return m
def arrow(p0, p1, col, r=0.07, head=0.35):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float); d = p1 - p0; L = np.linalg.norm(d)
    if L < 1e-3: return None
    u = d / L; hl = min(head, 0.45 * L); neck = p1 - u * hl; shaft = tube(np.array([p0, neck]), col, r); cone = o3d.geometry.TriangleMesh.create_cone(r * 2.6, hl, resolution=12); z = np.array([0, 0, 1.0])
    v = np.cross(z, u); s = np.linalg.norm(v); Rm = np.eye(3) if s < 1e-9 else o3d.geometry.get_rotation_matrix_from_axis_angle(v / s * np.arctan2(s, z @ u))
    cone.rotate(Rm, center=(0, 0, 0)); cone.translate(neck); cone.paint_uniform_color(col); cone.compute_vertex_normals(); return shaft + cone
def ball(p, r, col, res=14):
    s = o3d.geometry.TriangleMesh.create_sphere(r, res); s.translate(np.asarray(p, float)); s.paint_uniform_color(col); s.compute_vertex_normals(); return s
def ribbon(P, up, h, col):
    """vertical ribbon: strip between P and P + up*h (h per point), vertex colours"""
    P = np.asarray(P, float); n = len(P); V = np.vstack([P, P + np.asarray(up)[None] * np.asarray(h)[:, None]]); C = np.vstack([col, col])
    i = np.arange(n - 1); F = np.concatenate([np.stack([i, i + 1, n + i], -1), np.stack([i + 1, n + i + 1, n + i], -1), np.stack([i, n + i, i + 1], -1), np.stack([i + 1, n + i, n + i + 1], -1)])
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F.astype(np.int32))); m.vertex_colors = o3d.utility.Vector3dVector(C); m.compute_vertex_normals(); return m
def arc(p0, p1, lift, n=40):
    s = np.linspace(0, 1, n)[:, None]; return p0 + (p1 - p0) * s + np.array([0, 0, 1.0]) * lift * np.sin(np.pi * s)
def frustum_lines(T, sc=0.5):
    c = np.array([[0, 0, 0], [-.8, -.6, 1.2], [.8, -.6, 1.2], [.8, .6, 1.2], [-.8, .6, 1.2]]) * sc; w = c @ T[:3, :3].T + T[:3, 3]; idx = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)]
    return w, idx

# ---------------------------------------------------------------- stage
HORIZON, ZENITH = np.array([0.15, 0.18, 0.25]), np.array([0.025, 0.03, 0.06])
class Stage:
    def __init__(self, ss=1.5, fov=50.0, sun=24000, ibl=16000):
        self.w, self.h, self.ss, self.fov = int(W * ss), int(H * ss), ss, fov; self.rd = rr.OffscreenRenderer(self.w, self.h); self.sc = self.rd.scene; self.names = set(); self.up = np.array([0, 0, 1.0])
        self.sc.set_background([*HORIZON, 1]); self.sc.set_lighting(rr.Open3DScene.LightingProfile.SOFT_SHADOWS, [-0.45, 0.4, -0.8]); self.sc.scene.set_sun_light([-0.45, 0.4, -0.8], [1.0, 0.95, 0.88], sun); self.sc.scene.enable_sun_light(True)
        try: self.sc.scene.set_indirect_light_intensity(ibl)
        except Exception: pass
        self.sc.view.set_ambient_occlusion(True, ssct_enabled=True) if hasattr(self.sc.view, "set_ambient_occlusion") else None; self.sc.view.set_antialiasing(True); self.sc.view.set_post_processing(True)
        self._sky(); self._grid()
    def _sky(self):
        s = o3d.geometry.TriangleMesh.create_sphere(90.0, 48); V = np.asarray(s.vertices); z = V[:, 2] / 90.0
        col = np.where(z[:, None] > 0, HORIZON + (ZENITH - HORIZON) * np.clip(z[:, None] * 1.6, 0, 1) ** 0.7, HORIZON * 0.55 + (ZENITH - HORIZON) * 0.0); s.vertex_colors = o3d.utility.Vector3dVector(col)
        s.triangles = o3d.utility.Vector3iVector(np.asarray(s.triangles)[:, ::-1].copy()); self.add("sky", s, lit("defaultUnlit"))
    def _grid(self, half=34, step=2.0, z=-0.985):
        g = np.arange(-half, half + 1e-6, step); A = [[a, -half, z] for a in g] + [[-half, a, z] for a in g]; B = [[a, half, z] for a in g] + [[half, a, z] for a in g]; A, B = np.array(A), np.array(B)
        ls = o3d.geometry.LineSet(o3d.utility.Vector3dVector(np.vstack([A, B])), o3d.utility.Vector2iVector([[i, len(A) + i] for i in range(len(A))]))
        mid = (A + B) / 2; ln = np.concatenate([[[0.2, 0.24, 0.33]] * len(A)]) ; ls.colors = o3d.utility.Vector3dVector(ln * 0.8); self.add("grid", ls, lit("unlitLine", line_width=1.0))
    def add(self, name, geom, mat):
        if name in self.names: self.sc.remove_geometry(name)
        if geom is None: self.names.discard(name); return
        self.sc.add_geometry(name, geom, mat); self.names.add(name)
    def remove(self, name):
        if name in self.names: self.sc.remove_geometry(name); self.names.discard(name)
    def show(self, name, v):
        if name in self.names: self.sc.show_geometry(name, bool(v))
    def render(self, eye, ctr, fov=None):
        fov = fov or self.fov; self.rd.setup_camera(fov, np.asarray(ctr, float), np.asarray(eye, float), self.up); im = np.asarray(self.rd.render_to_image())
        return cv2.cvtColor(im, cv2.COLOR_RGB2BGR)

def project(P, eye, ctr, fov=50.0, size=(W, H)):
    """3D (N,3) -> pixel (N,2) in the 1920x1080 output + camera-space depth; same convention as Stage.render"""
    P = np.atleast_2d(P); eye, ctr = np.asarray(eye, float), np.asarray(ctr, float); f = ctr - eye; f /= np.linalg.norm(f); r = np.cross(f, [0, 0, 1.0]); r /= np.linalg.norm(r); u = np.cross(r, f)
    d = P - eye; x, y, z = d @ r, d @ u, d @ f; fl = (size[1] / 2) / np.tan(np.radians(fov) / 2); return np.stack([size[0] / 2 + fl * x / z, size[1] / 2 - fl * y / z], -1), z

# ---------------------------------------------------------------- camera choreography
class CamPath:
    """C2 spline through (time, eye, centre) keyframes (clamped ends = ease in/out); optional per-key fov"""
    def __init__(self, keys):
        t = np.array([k[0] for k in keys], float); self.cse = CubicSpline(t, np.array([k[1] for k in keys], float), bc_type="clamped"); self.csc = CubicSpline(t, np.array([k[2] for k in keys], float), bc_type="clamped")
        self.t0, self.t1 = t[0], t[-1]; fv = [k[3] if len(k) > 3 else 50.0 for k in keys]; self.fv = PchipInterpolator(t, fv)
    def __call__(self, t): t = np.clip(t, self.t0, self.t1); return self.cse(t), self.csc(t), float(self.fv(t))
def orbit(c, r, el_deg, az0, az1, t0, t1, n=None, dz=0.0, rr_=None):
    n = n or max(int((t1 - t0) / 1.0) + 1, 3); out = []
    for i in range(n):
        a = i / (n - 1); az = np.radians(lerp(az0, az1, a)); el = np.radians(el_deg); rad = r if rr_ is None else lerp(rr_[0], rr_[1], a)
        out.append((lerp(t0, t1, a), np.asarray(c) + rad * np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)]) + [0, 0, dz], np.asarray(c)))
    return out
def timemap(keys):
    """monotone mapping video time -> simulated time through (t_video, t_sim) keys (slow motion = shallow slope)"""
    k = np.array(keys, float); f = PchipInterpolator(k[:, 0], k[:, 1]); return lambda t: float(f(np.clip(t, k[0, 0], k[-1, 0])))

# ---------------------------------------------------------------- overlay toolkit (all coordinates in 1920x1080 units, drawn at 2x)
class Ov:
    def __init__(self, bgr):
        self.im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).convert("RGBA") if bgr.shape[1] == W * Q else Image.fromarray(cv2.cvtColor(cv2.resize(bgr, (W * Q, H * Q), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)).convert("RGBA")
        self.d = ImageDraw.Draw(self.im, "RGBA")
    @staticmethod
    def c(col, a=255): c = (tuple(int(round(255 * v)) for v in to_rgb(col)) if isinstance(col, str) else tuple(int(v) for v in col[:3])); return (*c, int(a))
    def vignette(self, strength=0.45):
        if not hasattr(Ov, "_vig"):
            y, x = np.mgrid[0:H * Q:4, 0:W * Q:4]; r = np.sqrt(((x / (W * Q) - .5) * 1.25) ** 2 + ((y / (H * Q) - .5) * 1.0) ** 2) * 1.5; m = np.clip(1 - strength * np.clip(r - 0.35, 0, 1) ** 1.6 * 2.0, 0.35, 1)
            Ov._vig = Image.fromarray((m * 255).astype(np.uint8)).resize((W * Q, H * Q), Image.BILINEAR)
        a = np.asarray(self.im).astype(np.float32); a[:, :, :3] *= (np.asarray(Ov._vig).astype(np.float32) / 255)[:, :, None]; self.im = Image.fromarray(a.astype(np.uint8)); self.d = ImageDraw.Draw(self.im, "RGBA")
    def _box(self, b): return [int(round(v * Q)) for v in b]
    def card(self, box, radius=18, tint=(9, 12, 22), alpha=150, blur=16, border=(255, 255, 255, 38), shadow=True, a=1.0):
        x0, y0, x1, y1 = self._box(box); R = radius * Q; pad = 40 * Q
        if shadow:
            sh = Image.new("RGBA", (x1 - x0 + 2 * pad, y1 - y0 + 2 * pad), (0, 0, 0, 0)); ImageDraw.Draw(sh).rounded_rectangle([pad, pad + 6 * Q, pad + x1 - x0, pad + y1 - y0 + 6 * Q], R, fill=(0, 0, 0, int(120 * a)))
            sh = sh.filter(ImageFilter.GaussianBlur(14 * Q)); ox, oy = x0 - pad, y0 - pad; cx0, cy0, cx1, cy1 = max(ox, 0), max(oy, 0), min(ox + sh.width, self.im.width), min(oy + sh.height, self.im.height)
            self.im.alpha_composite(sh.crop((cx0 - ox, cy0 - oy, cx1 - ox, cy1 - oy)), (cx0, cy0))
        reg = self.im.crop((x0, y0, x1, y1)).convert("RGB").filter(ImageFilter.GaussianBlur(blur * Q)); reg = Image.blend(reg, Image.new("RGB", reg.size, tint), alpha / 255 * a)
        m = Image.new("L", reg.size, 0); ImageDraw.Draw(m).rounded_rectangle([0, 0, reg.width - 1, reg.height - 1], R, fill=255); self.im.paste(reg, (x0, y0), m)
        if border: self.d.rounded_rectangle([x0, y0, x1, y1], R, outline=(*border[:3], int(border[3] * a)), width=max(Q // 2, 1))
        self.d = ImageDraw.Draw(self.im, "RGBA")
    def pip(self, bgr, box, radius=16, a=1.0, label=None, lab_col=(255, 255, 255)):
        x0, y0, x1, y1 = self._box(box); im = Image.fromarray(cv2.cvtColor(cv2.resize(bgr, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)); self.card(box, radius, tint=(0, 0, 0), alpha=60, border=None, a=a)
        m = Image.new("L", im.size, 0); ImageDraw.Draw(m).rounded_rectangle([0, 0, im.width - 1, im.height - 1], radius * Q, fill=int(255 * a)); self.im.paste(im, (x0, y0), m); self.d = ImageDraw.Draw(self.im, "RGBA")
        self.d.rounded_rectangle([x0, y0, x1, y1], radius * Q, outline=(255, 255, 255, int(70 * a)), width=Q)
        if label: self.text((box[0] + 10, box[3] - 24), label, 12, lab_col, shadow=True)
    def text(self, xy, s, size=15, col="#ffffff", bold=False, anchor="la", shadow=False, a=255):
        c = self.c(col, a); f = font(size, bold); x, y = xy[0] * Q, xy[1] * Q
        if shadow: self.d.text((x + Q, y + Q), s, font=f, fill=(0, 0, 0, int(a * 0.7)), anchor=anchor)
        self.d.text((x, y), s, font=f, fill=c, anchor=anchor)
    def tw(self, s, size=15, bold=False): return self.d.textlength(s, font=font(size, bold)) / Q
    def line(self, pts, col, w=2, a=255, curve=False): self.d.line([(x * Q, y * Q) for x, y in pts], fill=self.c(col, a), width=max(int(w * Q), 1), joint="curve" if curve else None)
    def dot(self, xy, r, col, a=255, ring=None):
        x, y = xy[0] * Q, xy[1] * Q; self.d.ellipse([x - r * Q, y - r * Q, x + r * Q, y + r * Q], fill=self.c(col, a), outline=None if ring is None else self.c(ring, 255), width=Q)
    def rect(self, box, col, a=255, r=0): self.d.rounded_rectangle(self._box(box), r * Q, fill=self.c(col, a))
    def pill(self, xy, s, col, size=11, a=235):
        w = self.tw(s, size, True) + 16; x, y = xy; self.d.rounded_rectangle(self._box([x, y, x + w, y + size + 9]), (size + 9) * Q // 2, fill=(10, 13, 22, 200), outline=self.c(col, a), width=Q); self.text((x + 8, y + 4), s, size, col, True); return w
    def callout(self, anchor, box, lines, col="#ffffff", size=13, title=None, a=1.0):
        """leader line from the projected 3D anchor to a card; lines = list of strings or (string, colour)"""
        x0, y0 = box[0], box[1]; hh = (title is not None) * 20 + len(lines) * (size + 7) + 14; ww = max([self.tw(t if isinstance(t, str) else t[0], size) for t in lines] + [self.tw(title or "", size + 1, True)]) + 24; bx = [x0, y0, x0 + ww, y0 + hh]
        ex = (bx[0] if anchor[0] < bx[0] else bx[2] if anchor[0] > bx[2] else (bx[0] + bx[2]) / 2); ey = bx[1] + hh / 2 if (anchor[0] < bx[0] or anchor[0] > bx[2]) else (bx[1] if anchor[1] < bx[1] else bx[3])
        self.line([anchor, (ex, ey)], col, 1.6, int(220 * a)); self.dot(anchor, 4.5, col, int(255 * a), ring="#000000"); self.card(bx, 10, alpha=170, border=(*[int(255 * v) for v in to_rgb(col)], 140), a=a); yy = y0 + 8
        if title: self.text((x0 + 12, yy), title, size + 1, col, True, a=int(255 * a)); yy += 20
        for t in lines:
            s, c = (t, "#e8ecf4") if isinstance(t, str) else t; self.text((x0 + 12, yy), s, size, c, a=int(255 * a)); yy += size + 7
        return bx
    def title(self, t, title, sub=None, a=1.0, y=380, size=44):
        sl = (1 - smooth(a)) * 28; self.card([W / 2 - 640, y - size * 0.9, W / 2 + 640, y + size * 0.95 + 150], 24, alpha=120, a=a * 0.9); self.text((W / 2, y + sl), title, size, "#ffffff", True, "mm", True, int(255 * a))
        if sub: self.text((W / 2, y + sl + size * 0.95), sub, 18, "#c9d2e3", False, "mm", True, int(235 * a))
    def chapter(self, n, name, a=1.0): self.card([40, 34, 40 + 70 + self.tw(name, 20, True) + 22, 84], 14, a=a); self.text((58, 43), f"{n}", 26, "#56B4E9", True, a=int(255 * a)); self.text((92, 46), name, 20, "#ffffff", True, a=int(255 * a))
    def stamps(self, items, xy=(40, 1034)):
        x = xy[0]
        for s, c in items: x += self.pill((x, xy[1]), s, PROV.get(c, c)) + 8
    def scrubber(self, t, T, events=(), chapters=(), x0=300, x1=1620, y=1040, label=""):
        self.card([x0 - 20, y - 22, x1 + 20, y + 24], 12, alpha=140); self.line([(x0, y), (x1, y)], "#ffffff", 3, 70)
        for (ta, tb, name) in chapters:
            xa, xb = x0 + (x1 - x0) * ta / T, x0 + (x1 - x0) * tb / T; self.line([(xa + 1, y), (xb - 1, y)], "#ffffff", 3, 40); self.text(((xa + xb) / 2, y + 9), name, 9, "#9aa3b2", anchor="ma")
        xp = x0 + (x1 - x0) * np.clip(t / T, 0, 1); self.line([(x0, y), (xp, y)], FULL, 4)
        for (te, name, col) in events: xe = x0 + (x1 - x0) * te / T; self.d.polygon([(xe * Q, (y - 11) * Q), ((xe + 5) * Q, (y - 4) * Q), (xe * Q, (y + 3) * Q), ((xe - 5) * Q, (y - 4) * Q)], fill=self.c(col)); self.text((xe, y - 26), name, 9, col, anchor="ms")
        self.dot((xp, y), 7, "#ffffff", ring=FULL)
    def done(self): return cv2.resize(cv2.cvtColor(np.asarray(self.im.convert("RGB")), cv2.COLOR_RGB2BGR), (W, H), interpolation=cv2.INTER_AREA)

def spark(ov, box, xs, ys, t, col, ylim=None, title=None, ref=None, unit="", fmt="{:.2f}", t_end=None, fill=True, size=11):
    """small line chart inside a card: data drawn up to the cursor t, cursor dot + value"""
    x0, y0, x1, y1 = box; ov.card(box, 12, alpha=165); pl = [x0 + 12, y0 + 30, x1 - 12, y1 - 18]; xs, ys = np.asarray(xs), np.asarray(ys); xe = t_end if t_end is not None else xs[-1]; lo, hi = ylim if ylim else (np.nanmin(ys), np.nanmax(ys) * 1.05)
    X = lambda v: pl[0] + (pl[2] - pl[0]) * (v - xs[0]) / (xe - xs[0]); Y = lambda v: pl[3] - (pl[3] - pl[1]) * (v - lo) / (hi - lo + 1e-9)
    if title: ov.text((x0 + 12, y0 + 8), title, size, "#c9d2e3", True)
    ov.line([(pl[0], pl[3]), (pl[2], pl[3])], "#ffffff", 1, 60)
    if ref is not None: ov.line([(pl[0], Y(ref)), (pl[2], Y(ref))], "#ffffff", 1, 110)
    m = xs <= t; pts = [(X(a), Y(b)) for a, b in zip(xs[m], ys[m])]
    if len(pts) > 1: ov.line(pts, col, 2.2, curve=True)
    if m.any():
        v = float(np.interp(t, xs, ys)); ov.dot((X(min(t, xs[-1])), Y(v)), 4, col, ring="#ffffff"); ov.text((x1 - 12, y0 + 8), fmt.format(v) + unit, size + 1, col, True, "ra")

class Encoder:
    def __init__(self, path, fps=30):
        self.p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", "-g", "30", str(path)], stdin=subprocess.PIPE)
    def write(self, bgr): self.p.stdin.write(np.ascontiguousarray(bgr).tobytes())
    def close(self): self.p.stdin.close(); self.p.wait()
