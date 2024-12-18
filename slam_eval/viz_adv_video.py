"""Advanced SLAM visualisation video: real 3D scene (Open3D offscreen) + ORB-SLAM3 feature view + LiDAR->image projection
+ live diagnostics. Needs out_adv/ (adv/orb_dump + run_kiss_dump.py) and out/ (read-only).   python3 viz_adv_video.py
"""
import subprocess, time
import numpy as np, cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import open3d as o3d, open3d.visualization.rendering as rr
from PIL import Image, ImageDraw, ImageFont
import adv_data as A

d = A.load(); n = len(d["gt_vel"]); NAMES, COL = A.NAMES, A.COLORS
W, H = 1920, 1080
R3 = (0, 64, 1100, 656)          # 3D panel x,y,w,h
RC, RL, RS = (1100, 64, 820, 248), (1100, 312, 820, 248), (1100, 560, 820, 160)   # camera, lidar->image, stats
RCH = (0, 720, 1920, 360)        # chart strip
hexrgb = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))
try:
    F = {s: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", s) for s in (13, 15, 18, 24)}
    FB = {s: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", s) for s in (13, 15, 18, 24)}
except OSError:
    F = FB = {s: ImageFont.load_default() for s in (13, 15, 18, 24)}

# ------------------------------------------------------------------ pre-compute world-frame content
gt_p = d["gt_vel"][:, :3, 3]
GROUND_Z = -1.73                                                   # velodyne height above road (KITTI)
Tw_cam = lambda Pv: Pv @ A.Tvc                                     # camera-0 pose in the world (frame-0 velodyne) from a velodyne-frame pose
def frustum(T, s=1.0):
    c = np.array([[0, 0, 0], [-.8, -.5, 1.2], [.8, -.5, 1.2], [.8, .5, 1.2], [-.8, .5, 1.2]]) * s
    w = (T[:3, :3] @ c.T).T + T[:3, 3]
    return w, [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]]
def lineset(pts, lines, color):
    ls = o3d.geometry.LineSet(o3d.utility.Vector3dVector(np.asarray(pts, float)), o3d.utility.Vector2iVector(np.asarray(lines)))
    ls.paint_uniform_color(color); return ls

# ORB map points per frame (ORB world == cam0@frame0 -> velodyne frame-0)
orb_mp, orb_cur_ids = {}, []
orb_first = {}
for f in d["orb"]:
    k = f["kp"]; m = k[k[:, 3] == 1]
    xyz = (A.Tvc[:3, :3] @ m[:, 4:7].T).T + A.Tvc[:3, 3]
    for pid, p in zip(m[:, 7].astype(int), xyz): orb_mp[pid] = p; orb_first.setdefault(pid, f["i"])
    orb_cur_ids.append(m[:, 7].astype(int))
ORB_IDS = np.array(list(orb_mp.keys())); ORB_XYZ = np.array(list(orb_mp.values())).reshape(-1, 3); ORB_FIRST = np.array([orb_first[k] for k in orb_mp])
def orb_known(i):  # map points first seen up to frame i, at their final (end-of-run) positions
    m = ORB_FIRST <= i; return ORB_IDS[m], ORB_XYZ[m]
kf_frame = np.searchsorted(d["t"], d["kf_t"] - 1e-6)               # frame index each keyframe was created at

# accumulated LiDAR map (KISS-ICP poses), 0.25 m voxel dedupe
def vox(p, v=0.25): return p[np.unique(np.floor(p / v).astype(np.int64), axis=0, return_index=True)[1]]
class AccMap:
    """incrementally accumulated, voxel-deduped, distance-pruned map; get(i) must be called with non-decreasing i (cached)"""
    def __init__(self, place, radius=75.0): self.place, self.r, self.i, self.pts = place, radius, -1, np.zeros((0, 3))
    def get(self, i):
        while self.i < i:
            self.i += 1; P = vox(np.vstack([self.pts, self.place(self.i)])); self.pts = P[np.linalg.norm(P[:, :2] - gt_p[self.i, :2], axis=1) < self.r]
        return self.pts
LONG = d["path"] > 30.0                                            # long drive: map follows the vehicle, top-down path panel, orbit around the end
ORB_C = gt_p[-1][:2] + np.array([10.0, 0.0]) if LONG else np.array([4.0, 0.0])
acc = AccMap(lambda i: d["kiss"]["raw"][i])

def zcolor(z, lo=-2.0, hi=5.0):
    c = np.array(matplotlib.colormaps["turbo"](np.clip((z - lo) / (hi - lo), 0, 1)))[:, :3]; return c * 0.62 + 0.04

# ------------------------------------------------------------------ 3D renderer
rd = rr.OffscreenRenderer(R3[2], R3[3]); rd.scene.set_background([0.035, 0.04, 0.055, 1])
M_pt = lambda s: (lambda m: (setattr(m, "shader", "defaultUnlit"), setattr(m, "point_size", s), m)[2])(rr.MaterialRecord())
def M_ln(w):
    m = rr.MaterialRecord(); m.shader = "unlitLine"; m.line_width = w; return m
def M_sph(c):
    m = rr.MaterialRecord(); m.shader = "defaultUnlit"; m.base_color = [*c, 1]; return m

def render3d(i, cam, show_all=False):
    """i: frame index; cam: (eye, center); show_all: finale (full trajectories)"""
    s = rd.scene; s.clear_geometry(); vp = gt_p[i]
    reach = 45 if show_all else 48
    # LiDAR map
    P = acc.get(i); P = P[(np.linalg.norm(P[:, :2] - (ORB_C if show_all else vp[:2]), axis=1) < reach) & (P[:, 2] < 6)]
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)); pc.colors = o3d.utility.Vector3dVector(zcolor(P[:, 2])); s.add_geometry("map", pc, M_pt(2.0))
    # current deskewed scan (bright)
    R_ = d["kiss"]["raw"][i]; R_ = R_[np.linalg.norm(R_[:, :2] - (ORB_C if show_all else vp[:2]), axis=1) < reach]
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(R_)); pc.paint_uniform_color([0.75, 0.95, 1.0]); s.add_geometry("scan", pc, M_pt(2.6))
    # ORB-SLAM3 sparse map (all known so far) + currently tracked
    ids, X = orb_known(i)
    ok = (np.linalg.norm(X[:, :2] - vp[:2], axis=1) < reach + 15) & (X[:, 2] > -3) & (X[:, 2] < 8)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X[ok])); pc.paint_uniform_color([1.0, 0.62, 0.11]); s.add_geometry("orbmap", pc, M_pt(4.0))
    cur = np.isin(ids, orb_cur_ids[i]) & ok
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X[cur])); pc.paint_uniform_color([1.0, 0.95, 0.35]); s.add_geometry("orbcur", pc, M_pt(6.0))
    # ground grid
    cx, cy = tuple(ORB_C) if show_all else (round(vp[0] / 5) * 5, round(vp[1] / 5) * 5); g = np.arange(-60, 61, 5)
    pts = [[cx + a, cy + b, GROUND_Z] for a in (-60, 60) for b in g] + [[cx + b, cy + a, GROUND_Z] for a in (-60, 60) for b in g]
    lines = [[2 * k, 2 * k + 1] for k in range(len(g))] + [[len(g) * 2 + 2 * k, len(g) * 2 + 2 * k + 1] for k in range(len(g))]
    s.add_geometry("grid", lineset(pts, lines, [0.16, 0.17, 0.2]), M_ln(1.0))
    # trajectories (up to i; whole path in finale) + current markers
    j = n if show_all else i + 1
    for k, Pm in d["traj"].items():
        p = Pm[:j, :3, 3]
        if len(p) > 1: s.add_geometry("tr_" + k, lineset(p, [[a, a + 1] for a in range(len(p) - 1)], np.array(hexrgb(COL[k])) / 255), M_ln(7.0 if k == NAMES[0] else 5.0))
        sp = o3d.geometry.TriangleMesh.create_sphere(0.16 if k != NAMES[0] else 0.1); sp.translate(Pm[min(i, n - 1), :3, 3]); s.add_geometry("m_" + k, sp, M_sph(np.array(hexrgb(COL[k])) / 255))
    # frustums: ground truth + ORB-SLAM3 live camera, ORB keyframes so far
    for k, sc in ((NAMES[0], 1.3), ("ORB-SLAM3 stereo", 1.1)):
        w, l = frustum(Tw_cam(d["traj"][k][i]), sc); s.add_geometry("fr_" + k, lineset(w, l, np.array(hexrgb(COL[k])) / 255), M_ln(3.0))
    for q in np.where(kf_frame <= i)[0]:
        w, l = frustum(Tw_cam(d["kf_vel"][q]), 0.55); s.add_geometry(f"kf{q}", lineset(w, l, [1.0, 0.62, 0.11]), M_ln(1.5))
    eye, ctr = cam; rd.setup_camera(52.0, ctr, eye, [0, 0, 1])
    return np.asarray(rd.render_to_image())

def chase_cam(i):
    p = gt_p[i]; return p + np.array([-17.0, -9.0, 9.5]), p + np.array([8.0, 0.0, -1.0])
def orbit_cam(a, elev=32, dist=27):
    if LONG: dist = 48
    c = np.array([ORB_C[0], ORB_C[1], 0.0]) if LONG else gt_p[-1] * 0.5 + np.array([8.0, 0, 0]); az = np.radians(a); el = np.radians(elev)
    return c + dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]), c

# ------------------------------------------------------------------ 2D panels
img_files = sorted((A.DRIVE / "image_00/data").glob("*.png")); vel_files = sorted((A.DRIVE / "velodyne_points/data").glob("*.bin"))
Pm = A.P0[:3, :3]; Tcv = A.T_cam0_velo

def panel_camera(i):
    im = cv2.cvtColor(cv2.imread(str(img_files[i]), 0), cv2.COLOR_GRAY2BGR); im = (im * 0.85).astype(np.uint8)
    f = d["orb"][i]; k = f["kp"]; Xc = (f["Tcw"][:3, :3] @ k[:, 4:7].T).T + f["Tcw"][:3, 3]
    for u, v, o, has, z in zip(k[:, 0], k[:, 1], k[:, 2], k[:, 3], np.where(k[:, 3] == 1, Xc[:, 2], 0)):
        if has == 0: cv2.circle(im, (int(u), int(v)), 1, (110, 110, 110), -1, cv2.LINE_AA)
    cols = A.depth_colors(np.where(k[:, 3] == 1, Xc[:, 2], 0))
    for (u, v, o, has), c in zip(k[:, :4], cols):
        if has == 1: cv2.circle(im, (int(u), int(v)), int(2 + o), (int(c[2]), int(c[1]), int(c[0])), 1, cv2.LINE_AA)
    return cv2.resize(im, (RC[2], RC[3]), interpolation=cv2.INTER_AREA), int((k[:, 3] == 1).sum()), len(k)

def panel_lidar(i):
    im = cv2.cvtColor(cv2.imread(str(img_files[i]), 0), cv2.COLOR_GRAY2BGR); im = (im * 0.55).astype(np.uint8)
    p = np.fromfile(vel_files[A.SCAN_OF_FRAME[i]], np.float32).reshape(-1, 4)[:, :3]; c = (Tcv[:3, :3] @ p.T).T + Tcv[:3, 3]; c = c[c[:, 2] > 1.5]
    uv = (Pm @ c.T).T; uv = uv[:, :2] / uv[:, 2:3]; ok = (uv[:, 0] >= 0) & (uv[:, 0] < im.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < im.shape[0])
    uv, z = uv[ok], c[ok, 2]; col = A.depth_colors(z)
    for (u, v), cc in zip(uv, col): cv2.circle(im, (int(u), int(v)), 2, (int(cc[2]), int(cc[1]), int(cc[0])), -1)
    return cv2.resize(im, (RL[2], RL[3]), interpolation=cv2.INTER_AREA), len(uv)

plt.rcParams.update({"axes.facecolor": "#0d1017", "figure.facecolor": "#0a0c12", "axes.edgecolor": "#444", "text.color": "#ddd", "axes.labelcolor": "#bbb",
                     "xtick.color": "#aaa", "ytick.color": "#aaa", "font.size": 8, "grid.color": "#2a2e38"})
fig = plt.figure(figsize=(RCH[2] / 100, RCH[3] / 100), dpi=100)
axs = [fig.add_axes(r) for r in ((0.035, 0.17, 0.165, 0.68), (0.245, 0.17, 0.165, 0.68), (0.455, 0.17, 0.165, 0.68), (0.665, 0.17, 0.165, 0.68), (0.872, 0.17, 0.085, 0.68))]
tt = d["t"][:n] - d["t"][0]; shortn = {NAMES[0]: "GT", "ORB-SLAM3 stereo": "ORB-SLAM3", "KISS-ICP": "KISS-ICP", "Stereo VO (mine)": "stereo VO", "LiDAR ICP s2submap (mine)": "ICP s2m"}
orb_mp_n = np.array([(f["kp"][:, 3] == 1).sum() for f in d["orb"]]); ymax = max(np.abs(Pm_[:, 1, 3]).max() for Pm_ in d["traj"].values()) * 1.2 + 0.05
def charts(i):
    for a in axs: a.clear(); a.grid(alpha=.5, lw=.5)
    a = axs[0]; a.set_title("top-down path (m)" if LONG else "lateral path y(x) — y exaggerated", fontsize=9)
    for k, Pt in d["traj"].items(): a.plot(Pt[:i + 1, 0, 3], Pt[:i + 1, 1, 3], color=COL[k], lw=2.4 if k == NAMES[0] else 1.5)
    if LONG: a.set_aspect("equal", adjustable="datalim"); a.set_xlim(gt_p[:, 0].min() - 8, gt_p[:, 0].max() + 8); a.set_ylim(gt_p[:, 1].min() - 8, gt_p[:, 1].max() + 8)
    else: a.set_xlim(-0.3, gt_p[:, 0].max() + 0.6); a.set_ylim(-ymax, ymax)
    a.set_xlabel("x forward (m)"); a.set_ylabel("y (m)")
    a = axs[1]; a.set_title("position error vs OXTS (m)", fontsize=9)
    for k, e in d["err"].items(): a.plot(tt[:i + 1], e[:i + 1], color=COL[k], lw=1.6, label=shortn[k])
    a.set_xlim(0, tt[-1]); a.set_ylim(0, max(e.max() for e in d["err"].values()) * 1.05); a.set_xlabel("t (s)"); a.legend(fontsize=7, loc="upper left", facecolor="#161a22", edgecolor="#333")
    a = axs[2]; a.set_title("heading error (deg)", fontsize=9)
    for k, e in d["yaw_err"].items(): a.plot(tt[:i + 1], e[:i + 1], color=COL[k], lw=1.6)
    lim = max(np.abs(e).max() for e in d["yaw_err"].values()) * 1.1; a.set_xlim(0, tt[-1]); a.set_ylim(-lim, lim); a.axhline(0, color="#666", lw=.6); a.set_xlabel("t (s)")
    a = axs[3]; a.set_title("speed (m/s)", fontsize=9)
    for k, s_ in d["speed"].items(): a.plot(tt[1:i + 1], s_[:i], color=COL[k], lw=2.2 if k == NAMES[0] else 1.2)
    a.set_xlim(0, tt[-1]); a.set_ylim(0, max(s_.max() for s_ in d["speed"].values()) * 1.1); a.set_xlabel("t (s)")
    a = axs[4]; a.set_title("internals", fontsize=9); a.plot(tt[:i + 1], d["kiss"]["sigma"][:i + 1], color=COL["KISS-ICP"], lw=1.8); a.set_ylabel("KISS σ (m)", color=COL["KISS-ICP"])
    a.set_xlim(0, tt[-1]); a.set_ylim(0, d["kiss"]["sigma"].max() * 1.1); a.set_xlabel("t (s)"); b = a.twinx(); b.plot(tt[:i + 1], orb_mp_n[:i + 1], color=COL["ORB-SLAM3 stereo"], lw=1.8)
    b.set_ylim(0, orb_mp_n.max() * 1.15); b.set_ylabel("ORB tracked MPs", color=COL["ORB-SLAM3 stereo"]); b.tick_params(colors="#aaa")
    for a in axs[1:4]: a.axvline(tt[i], color="#888", lw=.8, ls="--")
    fig.canvas.draw(); return cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[:, :, :3], cv2.COLOR_RGB2BGR)

# ------------------------------------------------------------------ compose
def put(canvas, im, r): canvas[r[1]:r[1] + r[3], r[0]:r[0] + r[2]] = cv2.resize(im, (r[2], r[3])) if im.shape[:2] != (r[3], r[2]) else im

def compose(i, mode, orbit_a=0):
    cv = np.full((H, W, 3), (14, 12, 10), np.uint8)
    if mode == "seq": img3 = render3d(i, chase_cam(i))
    else: img3 = render3d(n - 1, orbit_cam(orbit_a), True)
    put(cv, cv2.cvtColor(img3, cv2.COLOR_RGB2BGR), R3)
    j = i if mode == "seq" else n - 1
    cam, nm, nk = panel_camera(j); lid, nl = panel_lidar(j)
    put(cv, cam, RC); put(cv, lid, RL)
    if mode != "seq": cv[RS[1]:RS[1] + RS[3], RS[0]:RS[0] + RS[2]] = (14, 12, 10)
    for r in (RC, RL): cv[r[1]:r[1] + 26, r[0]:r[0] + r[2]] = (cv[r[1]:r[1] + 26, r[0]:r[0] + r[2]] * 0.25).astype(np.uint8)  # label backing strip
    cv[RCH[1]:RCH[1] + RCH[3]] = charts(j)
    pil = Image.fromarray(cv[:, :, ::-1]); dr = ImageDraw.Draw(pil)
    dr.rectangle([0, 0, W, 64], fill=(8, 9, 14))
    dr.text((18, 10), "ORB-SLAM3 vs KISS-ICP vs baselines", font=FB[24], fill=(240, 240, 240))
    sp = d["speed"][NAMES[0]][max(j - 1, 0)]
    dr.text((18, 42), f"{d['title']} · {n} frames · frame {j + 1:02d}/{n} · t = {tt[j]:4.1f} s · speed {sp:3.1f} m/s · world = frame-0 LiDAR frame", font=F[13], fill=(160, 165, 175))
    x = W - 14
    for k in reversed(NAMES):
        w_ = dr.textlength(shortn[k], font=F[15]); x -= int(w_) + 34; dr.rectangle([x, 22, x + 20, 30], fill=hexrgb(COL[k])); dr.text((x + 26, 16), shortn[k], font=F[15], fill=(225, 225, 225))
    # 3D-panel legend
    ly = R3[1] + 10
    for txt, c in (("LiDAR map (KISS-ICP poses, colour = height)", (110, 190, 140)), ("current deskewed scan", (190, 240, 255)), ("ORB-SLAM3 map points (tracked now = bright)", (255, 158, 28)), ("ORB keyframes / camera frustum", (255, 158, 28))):
        dr.ellipse([14, ly + 3, 24, ly + 13], fill=c); dr.text((32, ly), txt, font=F[13], fill=(200, 205, 215)); ly += 20
    if True:
        dr.text((RC[0] + 10, RC[1] + 6), f"ORB-SLAM3 · left camera · {nm} matched map points / {nk} ORB keypoints (circle size = pyramid level, colour = depth)", font=F[13], fill=(255, 255, 255))
        dr.text((RL[0] + 10, RL[1] + 6), f"Velodyne scan projected into camera 0 · {nl} points in view (colour = depth 3-45 m)", font=F[13], fill=(255, 255, 255))
        f = d["orb"][j]; kfn = int((kf_frame <= j).sum()); y0 = RS[1] + 8
        rows = [("ORB-SLAM3", COL["ORB-SLAM3 stereo"], f"state {'OK' if f['state'] == 2 else f['state']} · {nk} kps · {nm} matched MPs · {kfn} keyframes · track {1e3 * d['orb_times'][j]:.0f} ms"),
                ("KISS-ICP", COL["KISS-ICP"], f"σ(adaptive) {d['kiss']['sigma'][j]:.2f} m · {d['kiss']['nsrc'][j]} reg. pts · local map {len(d['kiss']['maps'][j]) // 1000}k pts · {1e3 * d['kiss']['times'][j]:.0f} ms")]
        for kk in NAMES[1:]: rows.append(("Δ " + shortn[kk], COL[kk], f"position error {d['err'][kk][j]:.3f} m · heading error {d['yaw_err'][kk][j]:+.2f}°"))
        for lab, c, txt in (rows if mode == "seq" else []):
            dr.rectangle([RS[0] + 12, y0 + 4, RS[0] + 22, y0 + 14], fill=hexrgb(c)); dr.text((RS[0] + 32, y0), f"{lab:10s}", font=FB[13], fill=(235, 235, 235)); dr.text((RS[0] + 150, y0), txt, font=F[13], fill=(190, 195, 205)); y0 += 22
    if mode != "seq":
        y0 = RS[1] + 4; dr.text((RC[0] + 14, y0), f"Final metrics vs OXTS ground truth ({n} frames, {d['path']:.0f} m path)", font=FB[15], fill=(255, 255, 255)); y0 += 24
        cols = [("method", 0), ("ATE al.", 215), ("ATE anc.", 295), ("drift", 385), ("RPE 1 s", 450), ("yaw end", 530), ("ms/fr", 615), ("FPS", 685)]
        for h_, dx in cols: dr.text((RC[0] + 14 + dx, y0), h_, font=FB[13], fill=(150, 160, 175))
        y0 += 26; ms = {"ORB-SLAM3 stereo": 1e3 * d["orb_times"].mean(), "KISS-ICP": 1e3 * d["kiss"]["times"].mean(), "Stereo VO (mine)": d["ms"]["vo"], "LiDAR ICP s2submap (mine)": d["ms"]["icp_s2m"]}
        for k, m in d["metrics"].items():
            dr.rectangle([RC[0] + 6, y0 + 4, RC[0] + 12, y0 + 14], fill=hexrgb(COL[k]))
            vals = [shortn[k], f"{m['ATE_rmse_SE3aligned_m']:.3f}", f"{m['ATE_rmse_anchored_m']:.3f}", f"{m['final_drift_m']:.2f} m", f"{m['RPE10_trans_pct']:.1f}%", f"{d['yaw_err'][k][-1]:+.2f}°", f"{ms[k]:.0f}", f"{1e3 / ms[k]:.0f}"]
            for (h_, dx), v in zip(cols, vals): dr.text((RC[0] + 18 + dx, y0), v, font=F[15], fill=(235, 235, 235));
            y0 += 22
        notes = [f"ATE al. = after SE(3) alignment, ATE anc. = anchored at frame 0 (m); RPE over 1 s windows.", f"OXTS reported position accuracy ~{d['oxts_acc']:.2f} m; single drive of {n} frames / {d['path']:.0f} m: indicative, not a KITTI benchmark.", "ORB-SLAM3 time = tracking thread only; mapping runs in a parallel thread.", d["orb_events_txt"]]
        dr.rectangle([0, R3[1] + R3[3] - 86, 700, R3[1] + R3[3]], fill=(8, 9, 14))
        for q, t_ in enumerate(notes): dr.text((14, R3[1] + R3[3] - 78 + 18 * q), t_, font=F[13], fill=(185, 190, 200))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)

if __name__ == "__main__":
    ORBIT = 72; tmp = A.ADV / "adv_tmp.mp4"; vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H)); t0 = time.time()
    for i in range(n):
        fr = compose(i, "seq"); vw.write(fr)
        if i in (0, n // 2): cv2.imwrite(str(A.ADV / f"adv_frame_{i:02d}.png"), fr)
        if i % 10 == 0: print(f"frame {i}/{n}  {time.time() - t0:.0f}s", flush=True)
    az0 = -62.0
    for k in range(ORBIT):
        fr = compose(n - 1, "orbit", az0 + 360.0 * k / ORBIT); vw.write(fr)
        if k == 0: cv2.imwrite(str(A.ADV / "adv_frame_finale.png"), fr)
    vw.release()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "slow", str(A.ADV / "slam_advanced.mp4")], check=True)
    tmp.unlink(); print("wrote", A.ADV / "slam_advanced.mp4", f"{time.time() - t0:.0f}s")
