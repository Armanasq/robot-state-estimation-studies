"""Shared scene/overlay pieces for the four DRS-VPT v2 videos (uses drs_v2_data + drs_v2_engine)."""
import os
from pathlib import Path
import numpy as np, cv2
import drs_v2_data as D, drs_v2_engine as E
from drs_v2_engine import Canvas, smooth, seg

CACHE = Path(os.environ.get("DRS_V2_CACHE", "/tmp/tg_scratch/drs"))
def C255(name): return D.hexc(D.COL[name]) if hasattr(D, "hexc") else E.hexc(D.COL[name])
C01 = lambda name: np.array(D.hex2rgb(D.COL[name]))
PROV = {"PROVIDED": (110, 170, 255), "DERIVED": (180, 140, 255), "ESTIMATED": (255, 170, 60), "UNAVAILABLE": (150, 150, 160)}

def ground_texture(res=1024, extent=60.0, step=2.0):
    """RGBA procedural ground: faint grid + radial fade (display aid, not data)"""
    ax = np.linspace(-extent, extent, res); X, Y = np.meshgrid(ax, ax); r = np.hypot(X, Y); a = np.exp(-(r / (0.55 * extent)) ** 2)
    g = (np.abs(((X + step / 2) % step) - step / 2) < 0.06) | (np.abs(((Y + step / 2) % step) - step / 2) < 0.06); g5 = (np.abs(((X + 5) % 10) - 5) < 0.1) | (np.abs(((Y + 5) % 10) - 5) < 0.1)
    img = np.zeros((res, res, 4), np.uint8); base = np.array([22, 30, 50]); line = np.array([80, 100, 150])
    img[..., :3] = np.where(g[..., None], line, base); img[..., 3] = ((0.18 + 0.40 * g + 0.25 * g5) * a * 255).clip(0, 255).astype(np.uint8); return img

def add_ground(st, z, center=(0, 0), extent=60.0):
    cx, cy = center; Cn = np.array([[cx - extent, cy + extent, z], [cx + extent, cy + extent, z], [cx + extent, cy - extent, z], [cx - extent, cy - extent, z]])
    m, im = E.textured_quad(Cn, ground_texture(extent=extent), double=False, normal=(0, 0, 1)); st.add("ground", m, "defaultLitTransparency", albedo_img=im, base_color=[0.8, 0.85, 1, 1])

class ScanLayer:
    """the LiDAR scan of one Frame as a lit splat cloud; colour modes: depth | conf | image-through-pose (display only)"""
    def __init__(self, st, f, radius=32.0, size=5.0):
        self.st, self.f, self.size = st, f, size; r = np.linalg.norm(f.scan[:, :2], axis=1); self.m = r < radius; self.P = f.scan[self.m]; self.conf = f.conf[self.m]
        pc = E.o3d.geometry.PointCloud(E.o3d.utility.Vector3dVector(self.P)); pc.estimate_normals(E.o3d.geometry.KDTreeSearchParamHybrid(0.8, 24)); pc.orient_normals_towards_camera_location(np.zeros(3)); self.N = np.asarray(pc.normals)
        self.d = np.linalg.norm(self.P, axis=1); self.zg = float(np.percentile(f.scan[r < 15, 2], 1)) - 0.03
        h = np.clip((self.P[:, 2] - self.zg) / 5.0, 0, 1); self.base = (0.25 + 0.75 * D.colormap("viridis", 0.05 + 0.6 * h)) * np.exp(-self.d / 45.0)[:, None] * 0.9 + 0.06
    def colors(self, mode="depth", T=None, mix=1.0):
        if mode == "depth": return np.clip(self.base * 1.3, 0, 1)
        if mode == "conf":
            c = D.colormap("inferno", np.clip(self.conf / 0.6, 0, 1) ** 0.6) * (0.35 + 0.65 * np.clip(self.conf / 0.4, 0, 1))[:, None]; return c
        if mode == "image":
            u, v, z, ok = D.project(self.P, T); col = np.clip(self.base * 1.2, 0, 1).copy(); ui = np.clip(u[ok].astype(int), 0, 639); vi = np.clip(v[ok].astype(int), 0, 639)
            img = self.f.img[vi, ui] / 255.0; img = np.clip(img * 0.85 + 0.05, 0, 1); col[ok] = (1 - mix) * col[ok] + mix * img; return col
    def update(self, mode="depth", T=None, mix=1.0, size=None, glow_conf=False):
        c = self.colors(mode, T, mix); self.st.add_points("scan", self.P, c, size=size or self.size, normals=self.N)

def frustum_geom(T, d=1.4):
    c, R = D.cam_pose(T); ap, cr = E.frustum_pts(c, R, d); A = np.vstack([np.repeat(ap[None], 4, 0), cr]); B = np.vstack([cr, np.roll(cr, -1, 0)]); return c, R, ap, cr, A, B

def draw_frustum(st, name, T, color01, r=0.03, d=1.4, axis=3.0, tex=None, glow=False):
    c, R, ap, cr, A, B = frustum_geom(T, d); st.add(name, E.segments(A, B, r, np.array(color01)), "defaultLit")
    if axis: st.add(name + "_ax", E.segments(c[None], (c + R[:, 2] * axis)[None], r * 0.55, np.array(color01)[None]), "defaultLit")
    if tex is not None: st.add_textured(name + "_img", cr, tex)
    if glow:
        for k, (s, a) in enumerate(((1.0, 0.5), (1.9, 0.2))): st.add(f"{name}_gl{k}", E.segments(A, B, r * 2.2 * s * 1.6, np.array(color01)), "defaultLitTransparency", base_color=[*color01, a * 0.6])
    return c, R, cr

# ------------------------------------------------------------------ inset images
def overlay_image(f, Ts, size=420, dots=("depth",), gt=True, point_r=2, agree=None, dim=0.0):
    """RGB image with the scan projected with pose(s) Ts (list of (T, rgb255 or 'depth')): returns (size,size,3) uint8"""
    img = cv2.resize(f.img, (size, size), interpolation=cv2.INTER_AREA).copy(); sc = size / 640.0
    if dim > 0: img = (img * (1 - dim)).astype(np.uint8)
    for T_, col in Ts:
        u, v, z, ok = D.project(f.scan, T_); ii = np.where(ok)[0]
        if col == "depth": cc = (D.colormap("turbo", np.clip(1 - z[ii] / 14, 0, 1)) * 255).astype(int)
        elif col == "conf": cc = (D.colormap("inferno", np.clip(f.conf[ii] / 0.6, 0, 1)) * 255).astype(int)
        else: cc = np.tile(np.array(col), (len(ii), 1))
        if isinstance(agree, tuple):       # (depth_map, tol) -> green/red agreement
            dz = np.abs(agree[0][np.clip(v[ii].astype(int), 0, 639), np.clip(u[ii].astype(int), 0, 639)] - z[ii]); good = dz < agree[1]; cc = np.where(good[:, None], np.array([0, 158, 115]), np.array([213, 94, 0]))
        order = np.argsort(-z[ii])
        for j in order: cv2.circle(img, (int(u[ii[j]] * sc), int(v[ii[j]] * sc)), point_r, (int(cc[j, 0]), int(cc[j, 1]), int(cc[j, 2])), -1, cv2.LINE_AA)
    return img

def agreement_stats(f, T, tol=0.10):
    u, v, z, ok = D.project(f.scan, T, zmin=1.0); d = f.depth(); ii = np.where(ok)[0]
    if len(ii) < 20: return np.nan
    return float((np.abs(d[np.clip(v[ii].astype(int), 0, 639), np.clip(u[ii].astype(int), 0, 639)] - z[ii]) < tol).mean())

def stamps(cv, x, y, names, gap=8):
    for n in names: w = cv.pill(x, y, n, PROV[n]); x += w + gap

def header(cv, title, sub, t_alpha=1.0):
    cv.text((60, 36), title, 30, bold=True, alpha=t_alpha); cv.text((60, 78), sub, 16, color=(180, 190, 212), alpha=t_alpha)

def footer(cv, note):
    cv.text((60, 984), note, 13, color=(150, 160, 185), shadow=False)

def metrics_card(cv, x, y, w, errs, u, gt_label=True, title="pose error vs ground truth", counters=None):
    """errs: list of (rte, rre) for the 4 stages; u: continuous stage index 0..3 -> animated counters + stage bars"""
    h = 196; cv.card(x, y, w, h, r=16, alpha=0.7)
    i = int(np.clip(np.floor(u), 0, 2)); s = u - i; rte = (1 - s) * errs[i][0] + s * errs[i + 1][0]; rre = (1 - s) * errs[i][1] + s * errs[i + 1][1]
    cv.text((x + 18, y + 12), title, 14, color=(170, 182, 210), shadow=False)
    s1 = f"{rte:.3f}"; w1 = E.font(40, True).getlength(s1); cv.text((x + 18, y + 36), s1, 40, bold=True, color=(255, 255, 255)); cv.text((x + 18 + w1 + 6, y + 58), "m", 16, color=(190, 198, 218))
    s2 = f"{rre:.2f}"; x2 = x + 18 + 215; w2 = E.font(40, True).getlength(s2); cv.text((x2, y + 36), s2, 40, bold=True, color=(255, 255, 255)); cv.text((x2 + w2 + 6, y + 58), "deg", 16, color=(190, 198, 218))
    names = ["transformer", "L0", "L1", "L2"]; cols = [E.hexc(D.COL[c]) for c in ("transformer", "L0", "L1", "final")]; mx = max(e[0] for e in errs) * 1.05 + 1e-9
    bw = (w - 36 - 3 * 10) / 4
    for k in range(4):
        bx = x + 18 + k * (bw + 10); frac = np.clip(errs[k][0] / mx, 0.02, 1); act = np.clip(1 - abs(u - k), 0.0, 1.0)
        cv.card(bx, y + 112, bw, 46, r=6, tint=(30, 36, 54), alpha=0.9, shadow=0, balpha=0)
        bh = int(46 * frac); sub = np.zeros((bh, int(bw), 3), np.uint8); sub[:] = cols[k]; cv.img[y + 112 + 46 - bh:y + 112 + 46, int(bx):int(bx) + int(bw)] = (cv.img[y + 112 + 46 - bh:y + 112 + 46, int(bx):int(bx) + int(bw)] * (0.6 - 0.2 * act) + sub * (0.4 + 0.2 * act)).astype(np.uint8)
        cv.text((bx + bw / 2, y + 163), names[k], 12, color=tuple(int(c) for c in cols[k]), anchor="ma", bold=act > 0.5, shadow=False); cv.text((bx + bw / 2, y + 177), f"{errs[k][0]:.3f} m", 11, color=(200, 206, 224), anchor="ma", shadow=False)

def legend(cv, x, y, items, size=14, gap=22):
    for lab, col in items:
        cv.circle((x + 6, y + 9), 6, col, -1); cv.text((x + 20, y), lab, size, color=(215, 222, 238)); x += 20 + int(E.font(size).getlength(lab)) + gap

# ------------------------------------------------------------------ pose shot (one registration problem in 3D)
class PoseShot:
    """one Frame in the shared Stage3D: scan splats, ground, GT ghost frustum, estimate frusta (tubes + glow), error line"""
    def __init__(self, st): self.st = st; self.f = None
    def load(self, f, radius=24.0):
        self.st.clear(); self.f = f; self.sl = ScanLayer(self.st, f, radius=radius); add_ground(self.st, self.sl.zg, extent=90.0); self.sl.update("depth")
    def gt(self, alpha=1.0, tex=True):
        if alpha <= 0: self.st.remove_prefix("gt"); return
        draw_frustum(self.st, "gt", self.f.P[4], (1, 1, 1), r=0.012, tex=self.f.img if tex else None, axis=3.5)
    def est(self, name, T, color, r=0.035, glow=True, scale=1.0, axis=3.5, line_to_gt=True):
        draw_frustum(self.st, name, T, color, r=r, d=1.4 * scale, axis=axis * scale, glow=glow)
        if line_to_gt:
            c0 = D.cam_pose(self.f.P[4])[0]; c1 = D.cam_pose(T)[0]
            if np.linalg.norm(c1 - c0) > 0.02: self.st.add(name + "_err", E.segments(c0[None], c1[None], 0.02, np.array([[0.84, 0.37, 0.0]])), "defaultLit")
            else: self.st.remove(name + "_err")
    def hide(self, prefix): self.st.remove_prefix(prefix)

def stage_color(u):
    """colour of a continuous stage index (transformer -> L0 -> L1 -> final)"""
    cs = [C01("transformer"), C01("L0"), C01("L1"), C01("final")]; i = int(np.clip(np.floor(u), 0, 2)); s = u - i; return (1 - s) * cs[i] + s * cs[i + 1]

def errs_rte_rre(f): return [(e[1], e[0]) for e in f.err]

# ------------------------------------------------------------------ tile atlas cache
def tiles(size=52, n=295):
    p = CACHE / f"tiles_{size}.npz"
    if p.exists(): z = np.load(p); return z["t"]
    out = np.zeros((n, size, size, 3), np.uint8)
    for i in range(n):
        f = D.Frame(i); img = overlay_image(f, [(f.P[3], "depth")], size * 4, point_r=1); out[i] = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    np.savez_compressed(p, t=out); return out

def world_map():
    """display-only context map: provided scans placed with the provided poses (ENU display frame), voxelised"""
    p = CACHE / "worldmap.npz"
    if p.exists(): z = np.load(p); return z["P"], z["path"]
    import open3d as o3d
    seq, Twb, path = D.world_path(); Twl = G_T_world_lidar(Twb); acc = []
    for k in range(0, len(Twl), 4):
        P = seq.lidar(k).astype(np.float64); r = np.linalg.norm(P[:, :2], axis=1); P = P[r < 30]; Pw = P @ Twl[k][:3, :3].T + Twl[k][:3, 3]; acc.append(np.stack([Pw[:, 1], Pw[:, 0], -Pw[:, 2]], 1))
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.vstack(acc))).voxel_down_sample(0.25); P = np.asarray(pc.points)
    cell = np.floor(P[:, :2]).astype(int); key = cell[:, 0] * 10007 + cell[:, 1]; zmin = {}                                   # drop ground splats (display only): within 0.3 m of the local 1 m-cell minimum
    for k_, z_ in zip(key, P[:, 2]): zmin[k_] = min(zmin.get(k_, 1e9), z_)
    P = P[P[:, 2] > np.array([zmin[k_] for k_ in key]) + 0.3]; np.savez_compressed(p, P=P, path=path); return P, path

def G_T_world_lidar(Twb): return D.G.T_world_lidar(Twb)
