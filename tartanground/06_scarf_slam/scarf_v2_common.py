"""shared helpers for the v2 ScaRF videos (scene assets, chase camera, 2D depth cards)."""
import sys
from functools import lru_cache
import numpy as np, cv2, open3d as o3d
from scipy.ndimage import gaussian_filter1d
from scarf_v2_engine import *
import scarf_v2_data as S
A = S.A; seq, Tcam, path = S.seq, S.Tcam, S.path
TS = seq.t                                                       # 10 Hz frame times (589)
PI = PoseInterp(TS, Tcam)                                        # display interpolation 10 -> 30 Hz
PD = D3(path)                                                    # trajectory in display coords
SMOOTH = gaussian_filter1d(PD, 6, axis=0, mode="nearest")        # sigma 0.6 s smoothed path for chase cameras
def spath(t): t = np.clip(t, TS[0], TS[-1]); return np.array([np.interp(t, TS, SMOOTH[:, i]) for i in range(3)])
def ppos(t): t = np.clip(t, TS[0], TS[-1]); return np.array([np.interp(t, TS, PD[:, i]) for i in range(3)])
def chase(t, back=3.5, up=2.6, ahead=2.0, look_z=0.2):
    """chase cam on the smoothed path (no yaw jerk even though the robot is omnidirectional): eye on the path `back` s behind, target `ahead` s in front"""
    return spath(t - back) + [0, 0, up], spath(t + ahead) + [0, 0, look_z]
def mesh_disp(albedo=1.0, heat=None):
    m, ii = S.ref_mesh_mats(); m = o3d.geometry.TriangleMesh(m); V = D3(np.asarray(m.vertices)); m.vertices = o3d.utility.Vector3dVector(V); m.vertex_colors = o3d.utility.Vector3dVector(np.clip((S.mesh_fields()["rgb"] if heat is None else heat) * albedo, 0, 1)); m.compute_vertex_normals(); return m
@lru_cache(None)
def buckets(n=31, per=5):
    """display surface split by the keyframe at which each triangle is first seen (bucket 30 = never viewed): returns list of (dim_mesh, heat_mesh) per bucket"""
    m, ii = S.ref_mesh_mats(); F = np.asarray(m.triangles); V = D3(np.asarray(m.vertices)); N = np.asarray(m.vertex_normals) if m.has_vertex_normals() else None; f = S.mesh_fields(); first = np.where(f["vis"], f["first"], 999); tf = first[F].min(1); b = np.where(tf >= 999, n - 1, np.minimum(tf // per, n - 2))
    heat = err_color(f["dC"], 0.20); heat[~f["vis"]] = 0.22; out = []
    for k in range(n):
        T = F[b == k]
        if len(T) == 0: out.append((None, None)); continue
        u, inv = np.unique(T, return_inverse=True); Tn = inv.reshape(-1, 3).astype(np.int32); res = []
        for col in (f["rgb"] * 0.55, heat):
            mm = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V[u]), o3d.utility.Vector3iVector(Tn)); mm.vertex_colors = o3d.utility.Vector3dVector(np.clip(col[u], 0, 1)); mm.compute_vertex_normals(); res.append(mm)
        out.append(tuple(res))
    return out
@lru_cache(128)
def depth_cards(k, run="gt_main", size=336):
    """BGR uint8 cards for frame k: RGB, DA3 x frame scale, PROVIDED depth, relative error (magma 0-0.5)"""
    Pp, Pg, rgb, rel, valid, p, g, row = S.dep_pair(k, run); dc = lambda d: cv2.applyColorMap(np.clip(d / 15 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    vmax = float(np.clip(np.percentile(g[valid], 98), 2.0, 15.0)) if valid.any() else 15.0; dc = lambda d: cv2.applyColorMap(np.clip(d / vmax * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    pc, gc = dc(p), dc(g); pc[~valid] = gc[~valid] = (52, 52, 58); ec = cv2.applyColorMap(np.clip(rel / 0.5 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_MAGMA); ec[~valid] = (52, 52, 58)
    for im_ in (pc, gc): cv2.putText(im_, f"turbo 0-{vmax:.0f} m", (8, 494), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return (rgb[:, :, ::-1] * 255).astype(np.uint8), pc, gc, ec, row
def colorbar(F, x, y, w, label, lo="0", hi="20 cm", a=1.0, h=10):
    g = np.linspace(0, 1, w); col = (err_color(g * 0.2, 0.2)[None] * 255)[:, :, ::-1]; bar = np.repeat(col, h, axis=0).astype(np.float32); roi = F.im[y:y + h, x:x + w]; roi[:] = roi * (1 - a) + bar * a
    F.text(x, y - 20, label, 13, False, (200, 206, 216), a); F.text(x, y + h + 3, lo, 12, False, (170, 176, 188), a); F.text(x + w, y + h + 3, hi, 12, False, (170, 176, 188), a, "ra")
def stat(F, x, y, big, small, a=1.0, col=(245, 246, 250), bw=34):
    F.text(x, y, big, bw, True, col, a); F.text(x, y + bw + 8, small, 13, False, (170, 178, 192), a)
def mat_scaled(vw, name, k): pass
def submap_transform(j, s):
    """scaling about the anchor camera centre (display coords), exactly how ScaRF applies the submap scale (verified to 1.2e-5 m in the report)"""
    ids = S.poses("gt_main")[1]; c = D3(path[ids[5 * j + 3]]); M = np.eye(4); M[:3, :3] *= s; M[:3, 3] = c * (1 - s); return M

def ground_mesh(albedo=0.4, dz=0.35):
    """only the floor part of the display surface (triangles whose vertices are all within dz of the ground): context that does not occlude the map"""
    m = mesh_disp(albedo); V = np.asarray(m.vertices); F = np.asarray(m.triangles); zg = float(PD[:, 2].mean() - 1.2); k = V[F][:, :, 2].max(1) < zg + dz; T = F[k]; u, inv = np.unique(T, return_inverse=True)
    g = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V[u]), o3d.utility.Vector3iVector(inv.reshape(-1, 3).astype(np.int32))); g.vertex_colors = o3d.utility.Vector3dVector(np.asarray(m.vertex_colors)[u]); g.compute_vertex_normals(); return g
