"""SG-ODOM v2 graphics engine: Open3D filament (offscreen EGL) hero renderer with lit PBR materials, sun + image-based ambient light, ambient occlusion, soft shadows,
supersampled to 1080p from 3840x2160; mesh builders (capsules, tubes, curtains, arrows, rings, schematic kinematic ANYmal); camera choreography; overlay drawing (PIL, 2x supersampled): cards with blurred
translucent backing, callouts with 3D-anchored leader lines, counters, scrubber. No file is downloaded; resources are the ones shipped inside the open3d wheel."""
import os, math
import numpy as np, cv2
import open3d as o3d, open3d.visualization.rendering as rr
from PIL import Image, ImageDraw, ImageFont
import matplotlib; from matplotlib import cm
import sg_v2_data as D
FONT_DIR = os.path.join(matplotlib.get_data_path(), "fonts/ttf")
_FC = {}
def font(sz, bold=False, mono=False):
    k = (int(sz), bold, mono)
    if k not in _FC: _FC[k] = ImageFont.truetype(os.path.join(FONT_DIR, "DejaVuSansMono.ttf" if mono else ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), int(sz))
    return _FC[k]
smooth = lambda x: (lambda u: u * u * (3 - 2 * u))(np.clip(x, 0, 1))
def smoother(x): u = np.clip(x, 0, 1); return u * u * u * (u * (6 * u - 15) + 10)
def lerp(a, b, u): return a + (b - a) * u
def catmull(P, u):
    """Catmull-Rom through the rows of P at parameter u in [0, 1]"""
    P = np.asarray(P, float); n = len(P) - 1; x = np.clip(u, 0, 1) * n; i = int(min(np.floor(x), n - 1)); f = x - i
    p0, p1, p2, p3 = P[max(i - 1, 0)], P[i], P[i + 1], P[min(i + 2, n)]
    return 0.5 * ((2 * p1) + (-p0 + p2) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * f ** 3)
magma = lambda x: np.asarray(cm.magma(np.clip(x, 0, 1)))[..., :3]
viridis = lambda x: np.asarray(cm.viridis(np.clip(x, 0, 1)))[..., :3]

# ================================================================= mesh accumulation
class Mesh:
    def __init__(s): s.V, s.F, s.C, s.n = [], [], [], 0
    def add(s, v, f, c):
        v = np.asarray(v, float); c = np.asarray(c, float); c = np.tile(c, (len(v), 1)) if c.ndim == 1 else c
        s.V.append(v); s.F.append(np.asarray(f, np.int32) + s.n); s.C.append(c); s.n += len(v)
    def empty(s): return s.n == 0
    def o3d(s):
        m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.vstack(s.V)), o3d.utility.Vector3iVector(np.vstack(s.F))); m.vertex_colors = o3d.utility.Vector3dVector(np.clip(np.vstack(s.C), 0, 1)); m.compute_vertex_normals(); return m
    def cyl(s, p0, p1, r, col, n=14, r1=None, cap=True):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float); d = p1 - p0; L = np.linalg.norm(d)
        if L < 1e-7: return
        z = d / L; a = np.array([1., 0, 0]) if abs(z[0]) < .9 else np.array([0, 1., 0]); x = np.cross(z, a); x /= np.linalg.norm(x); y = np.cross(z, x)
        an = np.linspace(0, 2 * np.pi, n, endpoint=False); ring = np.outer(np.cos(an), x) + np.outer(np.sin(an), y); r1 = r if r1 is None else r1
        V = np.vstack([p0 + r * ring, p1 + r1 * ring]); i = np.arange(n); j = (i + 1) % n; F = np.vstack([np.stack([i, n + i, j], 1), np.stack([j, n + i, n + j], 1)])
        if cap: V = np.vstack([V, p0[None], p1[None]]); F = np.vstack([F, np.stack([np.full(n, 2 * n), j, i], 1), np.stack([np.full(n, 2 * n + 1), n + i, n + j], 1)])
        s.add(V, F, col)
    _SPH = {}
    def sphere(s, c, r, col, nu=14, nv=8):
        k = (nu, nv)
        if k not in Mesh._SPH:
            u = np.linspace(0, 2 * np.pi, nu, endpoint=False); v = np.linspace(0, np.pi, nv + 1); P = [[0, 0, 1]]
            for vv in v[1:-1]: P += [[np.sin(vv) * np.cos(uu), np.sin(vv) * np.sin(uu), np.cos(vv)] for uu in u]
            P += [[0, 0, -1]]; P = np.array(P); F = []
            for q in range(nu): F.append([0, 1 + q, 1 + (q + 1) % nu])
            for r_ in range(nv - 2):
                for q in range(nu): a = 1 + r_ * nu + q; b = 1 + r_ * nu + (q + 1) % nu; F += [[a, a + nu, b], [b, a + nu, b + nu]]
            last = len(P) - 1
            for q in range(nu): F.append([last, 1 + (nv - 2) * nu + (q + 1) % nu, 1 + (nv - 2) * nu + q])
            Mesh._SPH[k] = (P, np.array(F))
        P, F = Mesh._SPH[k]; s.add(np.asarray(c, float) + r * P, F, col)
    def capsule(s, p0, p1, r, col, n=12, r1=None):
        s.cyl(p0, p1, r, col, n, r1, cap=False); s.sphere(p0, r, col, n, 6); s.sphere(p1, r if r1 is None else r1, col, n, 6)
    def box(s, c, Rm, h, col):
        sg = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float); V, F = [], []
        for q in ([0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [2, 3, 7, 6], [1, 2, 6, 5], [0, 4, 7, 3]):
            n = len(V); V += [np.asarray(c) + Rm @ (sg[i] * h) for i in q]; F += [[n, n + 1, n + 2], [n, n + 2, n + 3]]
        s.add(np.array(V), np.array(F), col)
    def arrow(s, p0, p1, r, col, head=0.25):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float); d = p1 - p0; L = np.linalg.norm(d)
        if L < 1e-6: return
        hl = min(L * 0.45, head); q = p1 - d / L * hl; s.cyl(p0, q, r, col, 10, cap=False); s.cyl(q, p1, r * 2.6, col, 10, r1=1e-4)
    def disc(s, c, r, col, z=0.0, n=40, r_in=0.0, a0=0.0, a1=2 * np.pi):
        """flat annulus sector (z up) around c"""
        an = np.linspace(a0, a1, max(3, int(n * (a1 - a0) / (2 * np.pi)) + 1)); m = len(an); c = np.asarray(c, float)
        V = np.vstack([c + [r_in * np.cos(a), r_in * np.sin(a), 0] for a in an] + [c + [r * np.cos(a), r * np.sin(a), 0] for a in an]); V[:, 2] = c[2] + z; i = np.arange(m - 1)
        F = np.vstack([np.stack([i, m + i, i + 1], 1), np.stack([i + 1, m + i, m + i + 1], 1)])
        if r_in == 0: V = V[m:]; V = np.vstack([c[None] * [1, 1, 0] + [0, 0, c[2] + z], V]); F = np.stack([np.zeros(m - 1, int), 1 + i, 2 + i], 1)
        s.add(V, F, col); s.add(V, F[:, ::-1], col)
    def tube(s, P, r, cols, n=6, rad=None):
        """tube along polyline P (M,3); cols (M,3) per-point colours; r scalar or (M,)"""
        P = np.asarray(P, float); M = len(P)
        if M < 2: return
        T = np.gradient(P, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9); up = np.array([0, 0, 1.0]); Nn = np.cross(T, up); bad = np.linalg.norm(Nn, axis=1) < 1e-6; Nn[bad] = [1, 0, 0]; Nn /= np.linalg.norm(Nn, axis=1, keepdims=True); B = np.cross(T, Nn)
        r = np.broadcast_to(np.asarray(r, float), (M,)); an = np.linspace(0, 2 * np.pi, n, endpoint=False); ring = np.cos(an)[None, :, None] * Nn[:, None] + np.sin(an)[None, :, None] * B[:, None]
        V = (P[:, None] + r[:, None, None] * ring).reshape(-1, 3); C = np.repeat(np.asarray(cols, float), n, axis=0); i = np.arange(M - 1)[:, None] * n + np.arange(n)[None]; j = np.arange(M - 1)[:, None] * n + (np.arange(n)[None] + 1) % n
        F = np.concatenate([np.stack([i, i + n, j], -1), np.stack([j, i + n, j + n], -1)], 1).reshape(-1, 3); s.add(V, F, C)
    def strip(s, A_, B_, cols):
        """double-sided triangle strip between polylines A_ and B_ (M,3)"""
        M = len(A_)
        if M < 2: return
        V = np.vstack([A_, B_]); C = np.vstack([cols, cols]); i = np.arange(M - 1); F = np.vstack([np.stack([i, M + i, i + 1], 1), np.stack([i + 1, M + i, M + i + 1], 1)]); s.add(V, np.vstack([F, F[:, ::-1]]), C)

# ================================================================= the hero renderer
class Hero:
    """one offscreen filament renderer. W,H = render size (2x of the output). All geometry is named; dynamic names are re-added per frame."""
    def __init__(s, W=3840, H=2160, ibl="nightlights", ibl_int=18000, sun_int=45000, sun_dir=(0.45, 0.35, -0.8), fov=42.0, bg_top=D.HEX["bgtop"], bg_bot=D.HEX["bgbot"]):
        s.W, s.H, s.fov = W, H, fov; s.rd = rr.OffscreenRenderer(W, H); s.sc = s.rd.scene; s.s = s.sc.scene; s.names = set()
        res = os.path.join(os.path.dirname(o3d.__file__), "resources"); s.s.set_indirect_light(os.path.join(res, ibl)); s.s.set_indirect_light_intensity(ibl_int); s.s.enable_indirect_light(True)
        s.s.set_sun_light(list(sun_dir), [1.0, 0.96, 0.9], sun_int); s.s.enable_sun_light(True)
        v = s.sc.view; v.set_ambient_occlusion(True); v.set_shadowing(True, rr.View.ShadowType.PCF); v.set_antialiasing(True, True); v.set_post_processing(True)
        top, bot = np.array(D.rgb(bg_top)), np.array(D.rgb(bg_bot)); g = smooth(np.linspace(0, 1, H) / 0.22)[:, None]; img = (top[None] * (1 - g) + bot[None] * g)[:, None, :].repeat(W, 1).astype(np.uint8)
        s.bg_img = o3d.geometry.Image(np.ascontiguousarray(img)); s.sc.set_background([*(bot / 255.0), 1.0], s.bg_img); s.mats = {}
    def mat(s, kind="lit", rough=0.55, metal=0.0, alpha=1.0, refl=0.5):
        k = (kind, rough, metal, alpha, refl)
        if k not in s.mats:
            m = rr.MaterialRecord(); m.shader = {"lit": "defaultLit", "unlit": "defaultUnlit", "lit_t": "defaultLitTransparency", "unlit_t": "defaultUnlitTransparency"}[kind]
            m.base_color = [1, 1, 1, alpha]; m.base_roughness = rough; m.base_metallic = metal; m.base_reflectance = refl; s.mats[k] = m
        return s.mats[k]
    def put(s, name, mesh, kind="lit", **kw):
        if s.s.has_geometry(name): s.s.remove_geometry(name)
        if mesh is None or (isinstance(mesh, Mesh) and mesh.empty()): s.names.discard(name); return
        if kind == "unlit_t":                                   # defaultUnlitTransparency is broken in this build ('srgbColor' uniform): lit transparent, brighter colours, matte
            kind = "lit_t"; kw = dict(kw, rough=1.0, refl=0.0)
            if isinstance(mesh, Mesh): mesh.C = [np.clip(c * 1.45, 0, 1) for c in mesh.C]
        g = mesh.o3d() if isinstance(mesh, Mesh) else mesh; s.s.add_geometry(name, g, s.mat(kind, **kw)); s.names.add(name)
    def lines(s, name, A_, B_, cols, width=2.0):
        if s.s.has_geometry(name): s.s.remove_geometry(name)
        n = len(A_)
        if n == 0: s.names.discard(name); return
        ls = o3d.geometry.LineSet(o3d.utility.Vector3dVector(np.vstack([A_, B_])), o3d.utility.Vector2iVector(np.stack([np.arange(n), n + np.arange(n)], 1))); ls.colors = o3d.utility.Vector3dVector(np.clip(cols, 0, 1))
        m = rr.MaterialRecord(); m.shader = "unlitLine"; m.line_width = width; s.s.add_geometry(name, ls, m); s.names.add(name)
    def show(s, name, vis): s.s.show_geometry(name, vis)
    def camera(s, eye, ctr, fov=None, up=(0, 0, 1)):
        s.rd.setup_camera(fov or s.fov, np.asarray(ctr, float), np.asarray(eye, float), list(up)); s.eye = np.asarray(eye, float); s.ctr = np.asarray(ctr, float)
        cam = s.sc.camera; cam.set_projection(fov or s.fov, s.W / s.H, 0.05, 700.0, rr.Camera.FovType.Vertical); s.Pm = np.asarray(cam.get_projection_matrix()); s.Vm = np.asarray(cam.get_view_matrix())
    def render(s): return np.asarray(s.rd.render_to_image())
    def project(s, P, size=(1920, 1080)):
        """3D world points (M,3) -> pixel (M,2) in the output frame and a visibility flag (in front of camera)"""
        P = np.atleast_2d(np.asarray(P, float)); h = np.c_[P, np.ones(len(P))] @ (s.Pm @ s.Vm).T; w = h[:, 3]; ndc = h[:, :3] / np.where(np.abs(w) < 1e-9, 1e-9, w)[:, None]
        return np.stack([(ndc[:, 0] * 0.5 + 0.5) * size[0], (1 - (ndc[:, 1] * 0.5 + 0.5)) * size[1]], 1), (w > 0.05)

# ================================================================= scene pieces
ROBOT_BODY = np.array([0.409, 0.135, 0.075]); BODY_C = np.array([0.0, 0.0, 0.05])      # schematic extents; the front / rear faces at +-0.409 m follow /tf_static, width / height are chosen
def robot_mesh(d, feet_cols, tint=1.0, ghost=False, solid=None):
    """schematic kinematic ANYmal: chassis, hip modules, thigh and shank capsules, joint cylinders, from /tf_static link offsets + provided joint angles (legs = (4,4,3) HAA,HFE,KFE,FOOT in base frame)"""
    M = Mesh(); Rm = d["R"]; p = d["pos"]; W_ = lambda x: np.asarray(x) @ Rm.T + p
    if solid is not None: tint = 1.0
    body = np.array([0.42, 0.46, 0.56]) * tint; shell = np.array([0.30, 0.34, 0.42]) * tint; acc = np.array([0.35, 0.70, 0.95]) * tint
    M.box(W_(BODY_C), Rm, ROBOT_BODY, body); M.box(W_(BODY_C + [0, 0, 0.085]), Rm, np.array([0.30, 0.10, 0.025]), shell)
    M.sphere(W_([0.43, 0, 0.07]), 0.05, acc); M.sphere(W_([-0.43, 0, 0.07]), 0.05, acc * 0.6)           # front / rear markers (front is brighter)
    for k in range(4):
        haa, hfe, kfe, ft = d["legs"][k]; ax = Rm[:, 0]; ay = Rm[:, 1]
        M.cyl(W_(haa) - ax * 0.06, W_(haa) + ax * 0.06, 0.062, np.array([0.55, 0.58, 0.66]) * tint, 16)
        M.capsule(W_(haa), W_(hfe), 0.05, np.array([0.62, 0.65, 0.72]) * tint); M.cyl(W_(hfe) - ay * 0.06, W_(hfe) + ay * 0.06, 0.058, np.array([0.45, 0.48, 0.56]) * tint, 16)
        M.capsule(W_(hfe), W_(kfe), 0.042, np.array([0.80, 0.82, 0.88]) * tint, 14, 0.036); M.cyl(W_(kfe) - ay * 0.05, W_(kfe) + ay * 0.05, 0.048, np.array([0.45, 0.48, 0.56]) * tint, 16)
        M.capsule(W_(kfe), W_(ft), 0.036, np.array([0.88, 0.90, 0.95]) * tint, 14, 0.026); M.sphere(W_(ft), 0.040, np.asarray(feet_cols[k]) * (1 if not ghost else 0.8), 16, 8)
    if solid is not None:
        for i in range(len(M.C)): M.C[i] = np.tile(np.asarray(solid) * 0.9, (len(M.C[i]), 1))
    return M
def feet_state_colors(cls, flag, use_flag=False):
    """foot colour: accepted (lime), measured stance not (yet) accepted (amber), swing (slate)"""
    out = []
    for k in range(4):
        if (flag[k] != 0 if use_flag else cls[k]): out.append(D.frgb(D.HEX["accept"]) if (cls[k] and not use_flag) else D.frgb(D.HEX["off"]))
        elif flag[k] != 0: out.append(D.frgb(D.HEX["wait"]))
        else: out.append(D.frgb(D.HEX["swing"]))
    return out
def ground_mesh(c, R=500.0, zc=0.0, col_in=(0.115, 0.135, 0.185), col_out=(0.10, 0.12, 0.18), nr=34, na=72):
    """dynamic ground disc centred on c (gradient to the horizon colour); lit so the robot casts a shadow"""
    r = np.r_[0, np.geomspace(1.2, R, nr)]; a = np.linspace(0, 2 * np.pi, na, endpoint=False); V = [[0, 0, 0]] + [[ri * np.cos(ai), ri * np.sin(ai), 0] for ri in r[1:] for ai in a]; V = np.array(V) + [c[0], c[1], zc]
    f = np.clip(np.linalg.norm(V[:, :2] - np.asarray(c)[:2], axis=1) / R, 0, 1)[:, None] ** 0.35; C = np.array(col_in) * (1 - f) + np.array(col_out) * f
    F = [[0, 1 + q, 1 + (q + 1) % na] for q in range(na)]
    for i in range(nr - 1):
        for q in range(na): a0 = 1 + i * na + q; b0 = 1 + i * na + (q + 1) % na; F += [[a0, a0 + na, b0], [b0, a0 + na, b0 + na]]
    m = Mesh(); m.add(V, np.array(F)[:, ::-1], C); return m
def grid_lines(c, zc, half=22.0, step=1.0, major=5.0, fade=15.0, base=(0.42, 0.50, 0.65)):
    """ground grid as 0.5 m segments whose colour fades into the ground colour with distance from c"""
    g = np.arange(np.floor((c[0] - half) / step) * step, c[0] + half + 1e-6, step); h = np.arange(np.floor((c[1] - half) / step) * step, c[1] + half + 1e-6, step)
    sg = np.arange(c[1] - half, c[1] + half, 0.5); A_, B_, C_ = [], [], []
    def col(P, major_): d = np.linalg.norm(P[:, :2] - np.asarray(c)[:2], axis=1); w = np.clip(1 - d / fade, 0, 1)[:, None] ** 1.5 * (0.26 if major_ else 0.10); return np.array((0.115, 0.135, 0.185)) * (1 - w) + np.array(base) * w
    for x in g:
        a = np.c_[np.full(len(sg), x), sg, np.full(len(sg), zc + 0.004)]; b = a + [0, 0.5, 0]; mj = abs(x / major - round(x / major)) < 1e-6; A_.append(a); B_.append(b); C_.append(col((a + b) / 2, mj))
    sg2 = np.arange(c[0] - half, c[0] + half, 0.5)
    for y in h:
        a = np.c_[sg2, np.full(len(sg2), y), np.full(len(sg2), zc + 0.004)]; b = a + [0.5, 0, 0]; mj = abs(y / major - round(y / major)) < 1e-6; A_.append(a); B_.append(b); C_.append(col((a + b) / 2, mj))
    return np.vstack(A_), np.vstack(B_), np.vstack(C_)

# ================================================================= overlay drawing (PIL at 2x of the 1080p output; coordinates are in 1080p units)
class Ov:
    K = 2
    def __init__(s, frame_rgb):
        s.im = Image.fromarray(frame_rgb); s.d = ImageDraw.Draw(s.im, "RGBA"); s.W = frame_rgb.shape[1] // 2; s.H = frame_rgb.shape[0] // 2
    def k(s, x): return [v * Ov.K for v in x] if hasattr(x, "__len__") else x * Ov.K
    def text(s, xy, t, sz=14, col=(240, 244, 250, 255), bold=False, anchor="la", mono=False, stroke=0):
        s.d.text((xy[0] * 2, xy[1] * 2), t, font=font(sz * 2, bold, mono), fill=col, anchor=anchor, stroke_width=stroke * 2, stroke_fill=(8, 10, 16, 220))
    def tw(s, t, sz=14, bold=False, mono=False): return s.d.textlength(t, font=font(sz * 2, bold, mono)) / 2
    def line(s, pts, col, w=2, joint="curve"): s.d.line([tuple(v * 2 for v in p) for p in pts], fill=col, width=max(1, int(round(w * 2))), joint=joint)
    def poly(s, pts, col): s.d.polygon([tuple(v * 2 for v in p) for p in pts], fill=col)
    def circ(s, c, r, fill=None, outline=None, w=1): s.d.ellipse([(c[0] - r) * 2, (c[1] - r) * 2, (c[0] + r) * 2, (c[1] + r) * 2], fill=fill, outline=outline, width=int(w * 2))
    def rrect(s, x0, y0, x1, y1, r, fill=None, outline=None, w=1): s.d.rounded_rectangle([x0 * 2, y0 * 2, x1 * 2, y1 * 2], r * 2, fill=fill, outline=outline, width=int(w * 2))
    def rect(s, x0, y0, x1, y1, fill): s.d.rectangle([x0 * 2, y0 * 2, x1 * 2, y1 * 2], fill=fill)
    def arrowhead(s, p0, p1, col, sz=7):
        a = math.atan2(p1[1] - p0[1], p1[0] - p0[0]); s.poly([p1, (p1[0] - sz * math.cos(a - .4), p1[1] - sz * math.sin(a - .4)), (p1[0] - sz * math.cos(a + .4), p1[1] - sz * math.sin(a + .4))], col)
    def out(s): return np.asarray(s.im)

def card_backing(frame, x0, y0, x1, y1, radius=14, tint=(10, 14, 24), alpha=0.58, shadow=14, blur=21):
    """in-place on a 4K RGB frame (x,y in 1080p units): drop shadow, then a rounded translucent card over a blurred copy of the region behind it"""
    K = 2; X0, Y0, X1, Y1 = [int(v * K) for v in (x0, y0, x1, y1)]; H, W = frame.shape[:2]; pad = int(shadow * K * 2)
    a0, b0, a1, b1 = max(X0 - pad, 0), max(Y0 - pad, 0), min(X1 + pad, W), min(Y1 + pad, H); reg = frame[b0:b1, a0:a1]
    m = np.zeros(reg.shape[:2], np.uint8); cv2.rectangle(m, (X0 - a0 + radius * K, Y0 - b0 + radius * K), (X1 - a0 - radius * K, Y1 - b0 - radius * K), 255, -1)
    for cx, cy in ((X0 + radius * K, Y0 + radius * K), (X1 - radius * K, Y0 + radius * K), (X0 + radius * K, Y1 - radius * K), (X1 - radius * K, Y1 - radius * K)): cv2.circle(m, (cx - a0, cy - b0), radius * K, 255, -1, cv2.LINE_AA)
    cv2.rectangle(m, (X0 - a0, Y0 - b0 + radius * K), (X1 - a0, Y1 - b0 - radius * K), 255, -1); cv2.rectangle(m, (X0 - a0 + radius * K, Y0 - b0), (X1 - a0 - radius * K, Y1 - b0), 255, -1)
    sh = cv2.GaussianBlur(np.roll(m, shadow * K // 2, 0).astype(np.float32) / 255, (0, 0), shadow * K * 0.6)[..., None] * 0.55; reg[:] = (reg * (1 - sh)).astype(np.uint8)
    small = cv2.resize(reg, None, fx=0.125, fy=0.125, interpolation=cv2.INTER_AREA); small = cv2.GaussianBlur(small, (0, 0), blur / 8 * K); bl = cv2.resize(small, (reg.shape[1], reg.shape[0]), interpolation=cv2.INTER_LINEAR)
    mf = cv2.GaussianBlur(m, (0, 0), 0.8).astype(np.float32)[..., None] / 255; tintv = np.array(tint, np.float32)[None, None]; card = bl.astype(np.float32) * (1 - alpha) + tintv * alpha
    reg[:] = (reg * (1 - mf) + card * mf).astype(np.uint8)
def vignette(W, H, strength=0.5):
    y, x = np.mgrid[0:H, 0:W].astype(np.float32); r = np.sqrt(((x - W / 2) / (W / 2)) ** 2 + ((y - H / 2) / (H / 2)) ** 2) / 1.41; v = 1 - strength * np.clip(r - 0.35, 0, 1) ** 2 * 2.2
    return np.clip(v, 0.35, 1)[..., None].astype(np.float32)
