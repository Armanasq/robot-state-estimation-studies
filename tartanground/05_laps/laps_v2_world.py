"""LAPS v2 world: the scene content shared by the four cinematic shots (mesh states, trajectory tube, robot, replay-pool cloud, SDF slices, density floor, reference clouds)."""
from laps_v2_engine import *

EARLY_N = 100                                   # early region = reference points / vertices whose nearest pose is among frames 1-100
class World:
    def __init__(s, ss=2, **kw):
        s.D = Data(); s.st = Stage(ss=ss, **kw); s.c = s.D.path[:, :2].mean(0); s.st.ground(s.c); s._mk = {}; s._pool = {}; s._new = {}; s._sl = None; s.rob = robot_glyph(); s.st.put("rob", s.rob, mat_lit(0.5, 0.4)); s.st.show("rob", False)
        s.ctr = np.array([s.c[0], s.c[1], 0.3]); s.tube_key = None
    # ---------------------------------------------------------------- mesh
    def mesh(s, run, fr, mode="err", dim=1.0, cut_z=None, name="mesh", flash=None, alpha=None, hi=0.15, off=(0, 0, 0)):
        """lit surface with vertex colours. mode: err (distance to reference), early (err, early region bright), plain (neutral)"""
        z = s.D.snap(run, fr); V, F = z["V"], z["F"]; key = (name, run, fr, mode, round(dim, 3), cut_z, tuple(off), None if flash is None else round(float(flash[1]), 2), hi)
        if s._mk.get(name) == key: return
        s._mk[name] = key
        if mode == "plain": C = np.tile([0.66, 0.70, 0.80], (len(V), 1))
        else: C = err_rgb(z["dv"], hi)
        if mode == "early": e = s.D.tp.query(V)[1] < EARLY_N; C = np.where(e[:, None], C, C * 0.32 + 0.02)
        if flash is not None and flash[1] > 0.01:                                    # newly mapped geometry (no vertex within 25 cm in the previous snapshot) flashes white, fading
            C = C * (1 - 0.75 * flash[0] * flash[1])[..., None] + 0.75 * (flash[0] * flash[1])[..., None]
        C = C * dim; Fc = F
        if cut_z is not None: Fc = F[(V[F][..., 2].mean(1) < cut_z)]
        m = tri_mesh(V + np.asarray(off, float), Fc, C); mat = mat_lit(0.8, 0.3)
        if alpha is not None and alpha < 0.99: mat = mat_unlit(alpha); mat.shader = "defaultLitTransparency"; mat.base_color = [1, 1, 1, alpha]
        s.st.put(name, m, mat)
    def new_mask(s, run, fr):
        k = (run, fr)
        if k not in s._new:
            i = s.D.frames.index(fr) if fr in s.D.frames else None; V = s.D.snap(run, fr)["V"]
            if i is None or i == 0: s._new[k] = np.ones(len(V), np.float32)
            else:
                Vp = s.D.snap(run, s.D.frames[i - 1])["V"]; s._new[k] = (cKDTree(Vp).query(V)[0] > 0.25).astype(np.float32)
            if len(s._new) > 20: s._new.pop(next(iter(s._new)))
        return s._new[k]
    def hide(s, *names):
        for n in names:
            if s.st.sc.has_geometry(n): s.st.sc.remove_geometry(n)
        for n in names: s._mk.pop(n, None)
    # ---------------------------------------------------------------- trajectory + robot
    def tube(s, f, r=0.12, glow=True, name="traj", off=(0, 0, 0)):
        k = int(np.floor(f)); idx = np.arange(0, k + 1); P = s.D.path[idx] + np.asarray(off, float)
        if f > k and k < s.D.n - 1: P = np.vstack([P, s.D.cs(f) + np.asarray(off, float)])
        if len(P) < 3: s.hide(name, name + "g"); return
        C = age_rgb(np.minimum(np.append(idx, f)[: len(P)], 588)); s.st.put(name, tube(P, C, r, 8), mat_lit(0.35, 0.5))
        if glow: g = tube(P, C, r * 2.6, 8); s.st.put(name + "g", g, mat_unlit(0.16))
        s._mk[name] = None
    def robot(s, f, visible=True):
        s.st.show("rob", visible)
        if visible: p, R = s.D.pose(f); s.st.sc.set_geometry_transform("rob", pose_T(p, R))
    def heading(s, f):
        h = s.D.cs(min(f + 18, 588)) - s.D.cs(max(f - 18, 0)); h[2] = 0; return norm(h)
    # ---------------------------------------------------------------- replay pool
    def pool_view(s, run, fr, n=70_000, rad=11.0):
        k = (run, fr, n)
        if k not in s._pool:
            d = s.D.dump(run, fr); P = d["pool_pos"]; keep = np.where(s.D.tp.query(P)[0] < rad)[0]
            if len(keep) > n: keep = np.sort(np.random.default_rng(0).choice(keep, n, replace=False))
            s._pool[k] = dict(P=P[keep].astype(np.float64), fr=d["pool_frame"][keep], unc=d["pool_unc"][keep], lab=d["pool_label"][keep], w=d["pool_weight"][keep], total=int(d["pool_total"]), n_all=len(d["pool_pos"]), d=d)
            if len(s._pool) > 8: s._pool.pop(next(iter(s._pool)))
        return s._pool[k]
    def pool(s, run, fr, colors, eye, size=3.0, name="pool", near=6.0, far=45.0, keep=None):
        pv = s.pool_view(run, fr); P = pv["P"]; C = colors if keep is None else colors[keep]; P = P if keep is None else P[keep]
        d = np.linalg.norm(P - eye, axis=1); fog = np.clip(1.12 - (d - near) / (far - near) * 0.75, 0.30, 1.12)[:, None]; C = np.clip(C * fog, 0, 1)
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P)); pc.colors = o3d.utility.Vector3dVector(C); s.st.put(name, pc, mat_unlit(point=size * s.st.ss))
    def density(s, P, name="dens", half=17.0, res=384, z=-1.255, gain=1.0):
        """top-down replay-pool density as a glowing floor texture"""
        H_, xe, ye = np.histogram2d(P[:, 0], P[:, 1], bins=res, range=[[s.c[0] - half, s.c[0] + half], [s.c[1] - half, s.c[1] + half]]); H_ = cv2.GaussianBlur(H_.astype(np.float32), (0, 0), 1.6)
        v = np.clip(np.log1p(H_) / np.log1p(max(H_.max(), 1) * 0.5), 0, 1) * gain; rgb = matplotlib.colormaps["magma"](0.12 + 0.85 * v)[..., :3]; a = np.clip(v * 1.6, 0, 0.85)
        tex = (np.dstack([rgb, a]) * 255).astype(np.uint8).transpose(1, 0, 2)[::-1].copy()
        m, mat = quad_mesh([[s.c[0] - half, s.c[1] - half, z], [s.c[0] + half, s.c[1] - half, z], [s.c[0] + half, s.c[1] + half, z], [s.c[0] - half, s.c[1] + half, z]], tex, normal=[0, 0, 1.0]); s.st.put(name, m, mat)
    # ---------------------------------------------------------------- SDF slices
    def slices(s, fr, alpha=0.9):
        if s._sl == fr: return
        s._sl = fr; d = s.D.dump("laps", fr); sp = float(d["slice_h_spacing"]); o = d["slice_h_origin"].astype(float); S = d["slice_h_sdf"]; nx, ny = S.shape
        x0, x1, y0, y1 = o[0], o[0] + (nx - 1) * sp, o[1], o[1] + (ny - 1) * sp; z = o[2]
        m, mat = quad_mesh([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], sdf_texture(S.T[::-1], sp, alpha=alpha), normal=-SUN); s.st.put("slh", m, mat)
        hd = d["heading"].astype(float); Sv = d["slice_v_sdf"]; ov_ = d["slice_v_origin"].astype(float); na, nu = Sv.shape; a0 = ov_[:2]; a1 = ov_[:2] + (na - 1) * sp * hd[:2]; zz = ov_[2] + (nu - 1) * sp
        m, mat = quad_mesh([[a0[0], a0[1], ov_[2]], [a1[0], a1[1], ov_[2]], [a1[0], a1[1], zz], [a0[0], a0[1], zz]], sdf_texture(Sv.T[::-1], sp, alpha=alpha), normal=-SUN); s.st.put("slv", m, mat)
    def zero_anchor(s, fr, dist=(3.0, 6.0)):
        """a point on the horizontal zero level set at 3-6 m from the robot"""
        d = s.D.dump("laps", fr); S = d["slice_h_sdf"]; sp = float(d["slice_h_spacing"]); o = d["slice_h_origin"]; ix, iy = np.where(np.abs(np.nan_to_num(S, nan=9)) < 0.012); X = o[0] + ix * sp; Y = o[1] + iy * sp; r = np.hypot(X - d["robot_pos"][0], Y - d["robot_pos"][1]); ok = (r > dist[0]) & (r < dist[1])
        if not ok.any(): return np.array([d["robot_pos"][0], d["robot_pos"][1], 0.0])
        j = np.where(ok)[0][len(np.where(ok)[0]) // 3]; return np.array([X[j], Y[j], float(o[2])])
    # ---------------------------------------------------------------- reference clouds
    def ref_pts(s, colors, idx, size=2.0, name="ref", off=(0, 0, 0)):
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(s.D.ref[idx].astype(np.float64) + np.asarray(off, float))); pc.colors = o3d.utility.Vector3dVector(colors); s.st.put(name, pc, mat_unlit(point=size * s.st.ss))
    def scan_rings(s, f, name="scan"):
        """one raw LiDAR scan (PROVIDED) in the world frame, coloured by ring (elevation)"""
        i = int(round(f)); P = np.fromfile(RUNS / f"input/scans/{i:06d}.bin", "<f4").reshape(-1, 4)[:, :3].astype(np.float64); r = np.linalg.norm(P, axis=1); P = P[(r > 1.5) & (r < 40)]
        el = np.degrees(np.arctan2(P[:, 2], np.hypot(P[:, 0], P[:, 1]))); ring = np.round((el + 15) / 2).astype(int).clip(0, 15); R = s.D.Rm[i]; W_ = P @ R.T + s.D.path[i]
        C = matplotlib.colormaps["turbo"](0.08 + 0.84 * ring / 15.0)[:, :3]; pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(W_)); pc.colors = o3d.utility.Vector3dVector(C); s.st.put(name, pc, mat_unlit(point=2.6 * s.st.ss)); return W_, ring

def ring_line(world, c, r, z, color, rad=0.035, name="rr", alpha=None):
    pts = circle_pts(c, r, 160, z); world.st.put(name, tube(pts, np.tile(color, (len(pts), 1)), rad, 6), mat_unlit(1.0) if alpha is None else mat_unlit(alpha))
