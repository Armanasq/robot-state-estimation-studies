"""Builds deliverables/v2/interactive.html : ONE self-contained offline file (plotly.js inlined, no CDN, no server).
Per-frame data (295 frames): scan randomly downsampled to <=2500 pts (int16 cm, base64), model confidence, depth-agreement flags, 5 poses (w2c 3x4), 320 px image (JPEG).
Everything is in the robot LiDAR frame of each frame (paper-protocol random transform undone)."""
import sys, json, base64, io
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).resolve().parent))
import drs_v2_data as D, drs_v2_scene as S
import plotly
df = D.load_df(); N = len(df); NPTS = 2500
def b64(a): return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
def jpg(img_rgb, q=72): ok, buf = cv2.imencode(".jpg", img_rgb[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, q]); return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()

def frame_blob(i):
    f = D.Frame(i); rng = np.random.default_rng(i); r = np.linalg.norm(f.scan[:, :2], axis=1); idx = np.flatnonzero(r < 30); idx = rng.choice(idx, min(NPTS, len(idx)), replace=False); P = f.scan[idx]; conf = f.conf[idx]
    depth = f.depth(); ag = []
    for T in (f.P[3], f.P[4]):
        u, v, z, ok = D.project(P, T, zmin=1.0); a = np.full(len(P), 2, np.uint8); ii = np.flatnonzero(ok)
        a[ii] = (np.abs(depth[np.clip(v[ii].astype(int), 0, 639), np.clip(u[ii].astype(int), 0, 639)] - z[ii]) < 0.10).astype(np.uint8); ag.append(a)
    img = cv2.resize(f.img, (320, 320), interpolation=cv2.INTER_AREA)
    return dict(k=int(f.k), n=len(P), P=b64(np.round(P * 100).astype(np.int16)), c=b64(np.clip(conf / 0.6 * 255, 0, 255).astype(np.uint8)), aF=b64(ag[0]), aG=b64(ag[1]),
                T=np.round(f.P[:, :3, :].reshape(5, 12), 4).tolist(), img=jpg(img))

def build():
    frames = [frame_blob(i) for i in range(N)]
    tiles = S.tiles(52); tile_uri = [jpg(t, 80) for t in tiles]
    seq, Twb, path = D.world_path(); wm = np.load(S.CACHE / "worldmap.npz")["P"]; rng = np.random.default_rng(1); wm = wm[rng.choice(len(wm), min(7000, len(wm)), replace=False)]
    ST = ["transformer", "L0", "L1", "final"]
    rt = {k: df[f"rte_{k}"].values for k in ST}; rr = {k: df[f"rre_{k}"].values for k in ST}
    thT = np.logspace(np.log10(0.02), np.log10(5), 28); thR = np.logspace(np.log10(0.25), np.log10(30), 28)
    Z = {k: [[float(100 * ((rr[k] < r) & (rt[k] < t)).mean()) for t in thT] for r in thR] for k in ("transformer", "final")}
    meta = dict(frame=df.frame.tolist(), mode=df["mode"].tolist(), regime=df.regime.tolist(), conf=df.mean_conf.round(4).tolist(), rte={k: v.round(4).tolist() for k, v in rt.items()}, rre={k: v.round(3).tolist() for k, v in rr.items()},
                inl_f=df.depth_inlier_final.round(3).fillna(-1).tolist(), inl_t=df.depth_inlier_transformer.round(3).fillna(-1).tolist(), inl_g=df.depth_inlier_gt.round(3).fillna(-1).tolist(),
                sky=df.sky_frac.round(3).tolist(), ground=df.ground_frac.round(3).tolist(), depth=df.median_scene_depth.round(2).tolist(), cover=df.fov_coverage.round(3).tolist(),
                path_all=np.round(path, 2).tolist(), path_eval=np.round(path[df.frame.values], 2).tolist(), wmap=np.round(wm, 2).tolist(), thT=thT.round(4).tolist(), thR=thR.round(3).tolist(), Z=Z,
                outcomes=D.OUTCOMES, outcol=[D.OUT_COL[o] for o in D.OUTCOMES], tiles=tile_uri, K=[320.0, 319.5])
    MJ = D.metrics_json()["summary"]["paper"]; meta["summary"] = MJ
    plotlyjs = (Path(plotly.__file__).parent / "package_data" / "plotly.min.js").read_text()
    tpl = (Path(__file__).parent / "drs_v2_html_template.html").read_text()
    html = tpl.replace("/*PLOTLYJS*/", plotlyjs.replace("</script>", "<\\/script>")).replace("/*META*/", "const META=" + json.dumps(meta, separators=(",", ":")) + ";").replace("/*FRAMES*/", "const FRAMES=" + json.dumps(frames, separators=(",", ":")) + ";")
    out = D.V2 / "interactive.html"; out.write_text(html); print("wrote", out, f"{out.stat().st_size / 1e6:.1f} MB"); return out

if __name__ == "__main__": build()
