"""LAPS method video on TartanGround P0000 (GT LiDAR poses): incremental mesh snapshots written by runs/laps/run_laps_snap.py (LAPS's own mapping loop, repo unmodified,
mesh extracted every SNAP frames). Mesh coloured by accuracy against the proxy GT (depth-derived, front-viewed region). python3 video_laps.py -> videos/laps.mp4"""
import sys, os, glob, json
from pathlib import Path
import numpy as np, cv2
from scipy.spatial import cKDTree
import open3d as o3d
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "common"))
import tg_data as T, tg_geom as G, tg_video as V

seq = T.TartanGroundSeq(); n = int(os.environ.get("TG_N", seq.n)); Twb = G.T_world_body(seq.pose7()); GT = G.rel0(G.T_world_lidar(Twb)); gp = GT[:, :3, 3]
GTC = np.tile(np.eye(4), (seq.n, 1, 1)); GTC[:, :3, :3] = GT[:, :3, :3] @ T.R_CAM_LIDAR.T; GTC[:, :3, 3] = gp; chase = V.ChaseCam(GT)
exp = sorted(glob.glob(str(ROOT / "runs/laps/out/ncd_*")))[-1]; snaps = sorted(glob.glob(exp + "/snapshots/mesh_*.ply")); sidx = np.array([int(Path(f).stem.split("_")[1]) for f in snaps])
final = Path(exp) / "mesh.ply"; proxy = np.load(ROOT / "data/proxy_gt/front_depth_gt.npy"); tree = cKDTree(proxy); EMAX = 0.10; CAP = 0.30
cache = {}; OUT = ROOT / "videos"; OUT.mkdir(exist_ok=True); fig, axs = V.new_strip(5)

def state(i):
    """mesh state shown at frame i: last snapshot with index <= i; the final mesh at the end"""
    key = "final" if (i >= seq.n - 1 and final.exists()) else (int(sidx[sidx <= i].max()) if (sidx <= i).any() else None)
    if key is None: return None
    if key not in cache:
        m = o3d.io.read_triangle_mesh(str(final if key == "final" else snaps[int(np.where(sidx == key)[0][0])])); Vv = np.asarray(m.vertices); Ff = np.asarray(m.triangles)
        d = tree.query(Vv)[0]; col = np.where((d <= CAP)[:, None], V.turbo(np.clip(d / EMAX, 0, 1))[:, :3], 0.28)
        P = np.asarray(m.sample_points_uniformly(150_000).points) if len(Ff) > 100 else Vv; dp = tree.query(P)[0]; last = (seq.n - 1) if key == "final" else key
        near = proxy[(cKDTree(gp[:last + 1]).query(proxy)[0] < 12.0)]; comp = float((cKDTree(P).query(near)[0] < EMAX).mean()) if len(near) else np.nan
        cache[key] = dict(V=Vv, F=Ff, col=col, nV=len(Vv), nF=len(Ff), acc_med=float(np.median(dp[dp < CAP])) if (dp < CAP).any() else np.nan, prec5=float((dp < 0.05).mean()), prec10=float((dp < 0.10).mean()), comp=comp, frame=last)
    return cache[key]
def prog(i):
    s = state(i); return s
allstates = {}
def series():
    xs, a, p5, p10, c, nf = [], [], [], [], [], []
    for k in list(sidx) + (["final"] if final.exists() else []):
        s = state(seq.n - 1 if k == "final" else int(k)); xs.append(s["frame"]); a.append(s["acc_med"]); p5.append(s["prec5"]); p10.append(s["prec10"]); c.append(s["comp"]); nf.append(s["nF"])
    return [np.array(v) for v in (xs, a, p5, p10, c, nf)]
SX, SA, SP5, SP10, SC, SNF = series(); seqn = np.arange(n)

def scene(i, S, final_):
    j = n - 1 if final_ else i; s = state(j if not final_ else seq.n - 1)
    if s is not None: S.mesh("mesh", s["V"], s["F"], s["col"])
    S.path("gt", gp[:j + 1], [1, 1, 1], 7.0); S.sphere("m_gt", gp[j], 0.14, (1, 1, 1)); S.frustum("fr", GTC[j], 1.0, [1, 1, 1]); return chase.get(j)
def panel_b(i):
    s = state(i); im = np.full((V.RB[3], V.RB[2], 3), (20, 17, 14), np.uint8)
    if s is None: return im
    Vv = s["V"]; ppm = 6.0; c = gp[i, :2]; u = ((Vv[:, 0] - c[0]) * ppm + V.RB[2] / 2).astype(int); v = (V.RB[3] / 2 - (Vv[:, 1] - c[1]) * ppm).astype(int); ok = (u >= 0) & (u < V.RB[2]) & (v >= 0) & (v < V.RB[3])
    col = (V.zcolor(Vv[ok, 2], -1.5, 3.0, 1.0) * 255).astype(np.uint8)
    for a, b, cc in zip(u[ok], v[ok], col): cv2.circle(im, (int(a), int(b)), 1, (int(cc[2]), int(cc[1]), int(cc[0])), -1)
    pu = ((gp[:i + 1, 0] - c[0]) * ppm + V.RB[2] / 2).astype(int); pv = (V.RB[3] / 2 - (gp[:i + 1, 1] - c[1]) * ppm).astype(int)
    for a, b in zip(pu, pv):
        if 0 <= a < V.RB[2] and 0 <= b < V.RB[3]: cv2.circle(im, (a, b), 2, (255, 255, 255), -1)
    return im
def charts(i):
    for a in axs: a.clear(); a.grid(alpha=.5, lw=.5)
    m = SX <= i; f = lambda a_, y, ttl, yl=None: (a_.set_title(ttl, fontsize=9), a_.plot(SX[m], y[m], "o-", ms=3, lw=1.6, color="#6cc644"), a_.set_xlim(0, seq.n))
    f(axs[0], SA * 100, "accuracy: median distance, samples ≤30 cm from GT (cm)"); axs[0].set_ylim(0, 12); f(axs[1], SP5 * 100, "precision within 5 cm (%)"); axs[1].set_ylim(0, 100); f(axs[2], SP10 * 100, "precision within 10 cm (%)"); axs[2].set_ylim(0, 100)
    f(axs[3], SC * 100, "coverage: GT within 12 m of the path ≤10 cm (%)"); axs[3].set_ylim(0, 100); f(axs[4], SNF / 1000, "mesh size (k triangles)"); axs[4].set_ylim(0, max(SNF.max() / 1000 * 1.1, 1))
    for a in axs: a.set_xlabel("frame")
    return V.fig_to_bgr(fig)
fin = state(seq.n - 1); AM = json.load(open(ROOT / "runs/laps/metrics.json"))
hooks = dict(scene=scene, orbit_center=lambda: gp.mean(0), charts=charts, panel_a=lambda i: seq.image(i), panel_b=panel_b,
             label_a=lambda i: "left camera (the LiDAR method does not use it; shown for context)", label_b=lambda i: "bird's-eye of the current mesh (height colour) + GT path",
             footer=lambda i: "LAPS mesh at its latest snapshot, coloured by distance to the proxy GT (blue 0 cm → red 10 cm, grey = no GT there) · LiDAR poses = GT",
             rows=lambda i: [f"mesh shown = snapshot at frame {state(i)['frame'] if state(i) else '-'}" + (" (final)" if i >= seq.n - 1 else ""), (f"{state(i)['nV']} vertices · {state(i)['nF']} triangles" if state(i) else "no snapshot yet"),
                             (f"accuracy median {100 * state(i)['acc_med']:.1f} cm · precision@5cm {100 * state(i)['prec5']:.0f}% · @10cm {100 * state(i)['prec10']:.0f}%" if state(i) else ""), "proxy GT: depth-derived, front-viewed region only"],
             card=lambda: [("precision @5 cm / @10 cm", f"{100 * AM['precision_5cm']:.0f} % / {100 * AM['precision_10cm']:.0f} %  (all mesh samples)"), ("recall @10 cm, GT near the mesh", f"{100 * AM['recall_10cm_region']:.0f} %  (covers {100 * AM['gt_in_mesh_region_frac']:.0f} % of the GT)"),
                           ("recall @10 cm, all proxy GT", f"{100 * AM['recall_10cm_allgt']:.0f} %"), ("F-score @10 cm (region / supported)", f"{AM['fscore_10cm_region']:.2f} / {AM['fscore_10cm_supported']:.2f}"),
                           ("accuracy median: all samples", f"{100 * AM['accuracy_median_m']:.1f} cm"), ("accuracy median: samples within 1 m of GT", f"{100 * AM['accuracy_median_supported_m']:.1f} cm"), ("mesh size", f"{AM['n_vertices']} vertices · {AM['n_triangles']} triangles"),
                           ("", ""), ("speed", "mapping 589 scans in ~64 s, 2.7 GB GPU"), ("poses", "ground-truth LiDAR poses (no pose noise)"), ("uncertainty", "not exported by LAPS: not evaluated"), ("", ""), ("caveat", "GT = depth-derived proxy, front-viewed region only"), ("  ", "so 'all samples' accuracy is pessimistic, 'within 1 m' optimistic")])
V.render_video(OUT / "laps.mp4", n, "LAPS — uncertainty-guided incremental neural LiDAR mapping on TartanGround", "hash-grid SDF trained online from LiDAR scans with GT poses; mesh by marching cubes at 0.1 m; accuracy scored against the proxy ground truth", [("ground truth path", V.WHITE), ("mesh error 0-10 cm", "#3b9bd9")], hooks, fps=10.0, orbit=int(os.environ.get("TG_ORBIT", 36)))
