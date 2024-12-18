"""World = the static + per-frame geometry shared by the FoundationVIO v2 videos (reference scan, grown reconstruction, tubes, markers)."""
import numpy as np
from scipy.spatial import cKDTree
import fvio_v2_engine as E
from fvio_v2_engine import *

class World:
    def __init__(self, data, stage, clouds=("slam",), modes=("rgb",), ref_modes=("rgb",), ptsize=6.0, cl_size=7.5):
        self.d, self.s = data, stage; self.clouds = {}; self.K = {}
        ref = np.load(E.CACHE / "ref.npz"); X, C, N = ref["X"], ref["C"], ref["N"]; path = data.Pw * D; dpath = cKDTree(path).query(X)[0]; self.ref_X = X
        fade = smooth((11.5 - dpath) / 3.0)[:, None]; base = np.clip(C ** 1.1 * 0.5, 0, 1); col = E.HORIZON * 0.8 * (1 - fade) + base * fade
        mat = lit("defaultLit", point_size=ptsize)
        for rm in ref_modes:
            if rm == "rgb": c = col
            else:
                heat = np.load(E.CACHE / f"ref_heat_{rm}.npy"); lum = (base @ [0.3, 0.59, 0.11])[:, None]; c = (1 - 0.88 * fade) * col + 0.88 * fade * err_rgb(heat, 1.0) * (0.45 + 0.9 * lum).clip(0, 1.2); c = np.clip(c, 0, 1)
            pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X.astype(float))); pc.colors = o3d.utility.Vector3dVector(c); pc.normals = o3d.utility.Vector3dVector(N.astype(float)); stage.add(f"ref_{rm}", pc, mat); stage.show(f"ref_{rm}", rm == ref_modes[0])
        self.ref_modes = ref_modes; self.cl_size = cl_size
        for run in clouds: self._load_cloud(run, modes)
    def _load_cloud(self, run, modes):
        z = np.load(E.CACHE / f"cloud_{run}.npz"); X, Cc, K, dist = z["X"].astype(float), z["C"], z["K"], z["dist"]
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X)); pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(0.5, 24)); pc.orient_normals_towards_camera_location(X.mean(0) + [0, 0, 8]); Nn = np.asarray(pc.normals)
        self.clouds[run] = dict(X=X, K=K, dist=dist); self.K[run] = np.unique(K); mat = lit("defaultLit", point_size=self.cl_size)
        for md in modes:
            col = np.clip(Cc * 1.05, 0, 1) if md == "rgb" else err_rgb(dist, 0.6) * 0.95
            for k in self.K[run]:
                m = K == k; g = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(X[m])); g.colors = o3d.utility.Vector3dVector(col[m]); g.normals = o3d.utility.Vector3dVector(Nn[m]); self.s.add(f"cl_{run}_{md}_{k}", g, mat); self.s.show(f"cl_{run}_{md}_{k}", False)
        self.shown = {}
    def cloud_upto(self, run, mode, kmax, frac=1.0):
        """show the chunks of `run` with frame index <= kmax in colour mode `mode` (others hidden); returns number of points"""
        for md in set(m for (r, m) in self.shown) | {mode}: pass
        n = 0
        for k in self.K[run]:
            for md in ("rgb", "err"):
                nm = f"cl_{run}_{md}_{k}"
                if nm in self.s.names: self.s.show(nm, md == mode and k <= kmax)
        return int((self.clouds[run]["K"] <= kmax).sum())
    def hide_cloud(self, run):
        for k in self.K[run]:
            for md in ("rgb", "err"): self.s.show(f"cl_{run}_{md}_{k}", False)
    def ref_mode(self, rm):
        for m in self.ref_modes: self.s.show(f"ref_{m}", m == rm)
    def ref_visible(self, v):
        for m in self.ref_modes: self.s.show(f"ref_{m}", False)
        if v: self.s.show(f"ref_{self.ref_modes[0]}", True)
    # ---------------- tubes
    def gt_tube(self, t, r=0.05, name="gt", col=E.GT, glow=True, t0=None):
        tt, P = self.d.gt.dense(t, 12); tt0 = tt >= (t0 if t0 is not None else -1); P, tt = P[tt0], tt[tt0]
        self.s.add(name, tube(P, rgb(col), r), lit("defaultLit"))
        if glow: self.s.add(name + "_g", tube(P, rgb(col), r * 3.2), lit("defaultLitTransparency", base_color=[1, 1, 1, 0.12]))
    def est_tube(self, run, t, r=0.075, name=None, ehi=3.0, glow=True, t0=None, color=None):
        tr = self.d.runs[run]; tt, P = tr.dense(t, 14); k = tt >= (t0 if t0 is not None else -1); tt, P = tt[k], P[k]; name = name or f"est_{run}"
        if len(P) < 2: self.s.remove(name); self.s.remove(name + "_g"); return
        col = rgb(color) if color is not None else err_rgb(np.interp(tt, tr.ts, tr.err), ehi); self.s.add(name, tube(P, col, r), lit("defaultLit"))
        if glow: self.s.add(name + "_g", tube(P, col, r * 3.0), lit("defaultLitTransparency", base_color=[1, 1, 1, 0.14]))
    def marker(self, name, T, col, sc=0.55, glow=True):
        """camera frustum (wireframe via thin tubes) + glow ball at the pose T (display frame, camera looking along +x of the body in display axes -> frustum axis is body x)"""
        Tw = np.eye(4); Tw[:3, :3] = T[:3, :3]; Tw[:3, 3] = T[:3, 3]
        # frustum axes: forward = body x (display), right = -body y(NED right -> display y flipped), up = body -z -> body z in display
        cam = np.array([[0, 0, 1.0], [-1, 0, 0], [0, -1, 0]])            # camera optical (x right, y down, z fwd) in body axes (NED body: x fwd, y right, z down)
        Rc = T[:3, :3] @ cam; c = np.array([[0, 0, 0], [-.8, -.6, 1.2], [.8, -.6, 1.2], [.8, .6, 1.2], [-.8, .6, 1.2]]) * sc; w = c @ Rc.T + T[:3, 3]; idx = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)]
        m = None
        for a, b in idx:
            t_ = tube(np.array([w[a], w[b]]), rgb(col), 0.018, 6); m = t_ if m is None else m + t_
        self.s.add(name, m, lit("defaultUnlit")); self.s.add(name + "_g", ball(T[:3, 3], sc * 0.28, rgb(col)), lit("defaultLitTransparency", base_color=[1, 1, 1, 0.5]))
    def remove(self, *names):
        for n in names: self.s.remove(n)
