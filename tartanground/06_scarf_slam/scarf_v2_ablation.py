"""cinematic_ablation.mp4 (v2): pose source (GT / 0.1 m noise / 0.3 m noise / KISS-ICP) in four synchronized viewports, then the scale-optimisation ablation, same camera, same error colour scale.   python3 scarf_v2_ablation.py [--qc i,j,k]
File mode has NO loop closure and ScaRF never corrects the poses. Maps are the final clouds (random 1.0 M sample of the <=12 m cloud) revealed by nearest estimated keyframe (display approximation). Est. paths are Sim(3)-aligned to GT as in the metrics."""
import sys, os
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from scarf_v2_common import *
from scipy.spatial import cKDTree
qc = None
if "--qc" in sys.argv: qc = set(int(x) for x in sys.argv[sys.argv.index("--qc") + 1].split(","))
VDUR = 46.0; N = int(VDUR * FPS); CHAP = [("pose source", 0, 28), ("scale ablation", 28, 40), ("ranking", 40, 46)]
PROV = "PROVIDED: GT poses, depth, reference   ESTIMATED: KISS-ICP poses, DA3 depth, maps   ESTIMATED (synthetic): noisy poses   DERIVED: error maps"
M = S.met; ids = S.poses("gt_main")[1]; SS = float(os.environ.get("SS", 1.0)); VW, VH = 900, 356
POSE = ["gt_main", "pert_0.1m_1deg", "pert_0.3m_3deg", "kiss"]; SCALE = ["gt_main", "gt_no_submap_scale", "gt_no_scale_opt"]
NM = {"gt_main": "GT poses", "pert_0.1m_1deg": "GT + noise 0.1 m / 1 deg", "pert_0.3m_3deg": "GT + noise 0.3 m / 3 deg", "kiss": "KISS-ICP poses (estimated)", "gt_no_submap_scale": "GT poses, frame scale only", "gt_no_scale_opt": "GT poses, no scale optimisation"}
HOST = {0: ["gt_main"], 1: ["pert_0.1m_1deg", "gt_no_submap_scale"], 2: ["pert_0.3m_3deg", "gt_no_scale_opt"], 3: ["kiss"]}
vps = [View3D(VW, VH, ss=SS, fov=55, ao=False) for _ in range(4)]; GTP = D3(path); rng = np.random.default_rng(0); EST = {}; PE = {}
gtube = tube(GTP[::2], np.tile([0.92, 0.94, 0.98], (len(GTP[::2]), 1)), 0.035, 6); gm = ground_mesh(0.35)
for v, vp in enumerate(vps):
    vp.add("grid", ground_grid(*PD[:, :2].mean(0), z=float(PD[:, 2].mean() - 1.2), half=22, step=2, fadeR=14), lmat(1.0)); vp.add("refg", gm, mmat(True)); vp.add("gtp", gtube, mmat(False))
    for run in HOST[v]:
        d = S.disp(run); sel = rng.choice(len(d["xyz"]), min(1_000_000, len(d["xyz"])), replace=False); X, E_, N_ = d["xyz"][sel].astype(np.float64), d["err"][sel], d["nrm"][sel].astype(np.float64); kk = cKDTree(path).query(X, workers=8)[0] <= 7.0; X, E_, N_ = X[kk], E_[kk], N_[kk]      # display filter: within 7 m of the GT path (metrics are never computed on it)
        _, idr, Ta = S.poses(run); Pe = Ta[:, :3, 3]; bk = np.minimum(cKDTree(Pe).query(X, workers=8)[1] // 5, 29); PE[run] = S.pose_err(run); EST[run] = Pe
        for b in range(30):
            s_ = bk == b
            if s_.any(): vp.add(f"{run}_b{b}", make_pc(D3(X[s_]), err_color(E_[s_], 0.2), N_[s_] * DISP), pmat(5.0, True)); vp.show(f"{run}_b{b}", False)
        if PE[run].max() > 0.05:
            col = np.asarray(matplotlib.colormaps["viridis"](np.clip(PE[run] / 2.0, 0, 1)))[:, :3]; vp.add(f"{run}_est", tube(D3(Pe), col, 0.07, 6), mmat(False)); vp.show(f"{run}_est", False)
def aerial(t, a0, a1, T0, T1, r, z, tgt=None): ctr = PD.mean(0) if tgt is None else tgt; a = np.radians(a0 + (a1 - a0) * np.clip((t - T0) / (T1 - T0), 0, 1)); return ctr + [r * np.cos(a), r * np.sin(a), z], ctr + [0, 0, -1]
def camera(t, tau):
    if t < 28: w = ease(seg(t, 8, 11)) * (1 - ease(seg(t, 17, 20))); e1, c1 = aerial(t, -30, 150, 0, 28, 21 - 3 * seg(t, 0, 28), 12 - 3 * seg(t, 0, 28)); e0, c0 = chase(tau, 4.5, 4.0, 2.0); return e1 * (1 - w) + e0 * w, c1 * (1 - w) + c0 * w
    if t < 40: tg = ANC10; return aerial(t, 20, 150, 28, 40, 9.5, 5.5, tg)
    return aerial(t, 150, 260, 40, 46, 20, 11)
ANC10 = D3(path[ids[5 * 10 + 3]])
def act_of(t): return 0 if t < 28 else (1 if t < 40 else 2)
def set_scene(t):
    tau = float(np.clip((t - 4.5) / 22.0, 0, 1)) * 58.4 if t < 28 else 58.4; k = int(tau / 0.4); act = act_of(t); out = []
    for v, vp in enumerate(vps):
        show = POSE[v] if act != 1 else (SCALE[v] if v < 3 else None)
        for run in HOST[v]:
            on = run == show
            for b in range(30):
                if f"{run}_b{b}" in vp.names: vp.show(f"{run}_b{b}", on and (b * 5 <= k or act != 0))
            if f"{run}_est" in vp.names: vp.show(f"{run}_est", on and act != 1 and t > 3)
        vp.show("gtp", act != 1 or True); e, c = camera(t, tau); vp.camera(e, c); out.append(vp.render() if show is not None else None)
    return out, tau
POS = [(40, 78, "tl"), (974, 78, "tr"), (40, 520, "bl"), (974, 520, "br")]; CW, CH = 906, 430
def overlay_cards(F, t, imgs, tau):
    act = act_of(t); k = int(np.clip(tau / 0.4, 0, 145)); chips = []
    for v in range(4):
        x, y, _ = POS[v]; a = ease(seg(t, 0.4 + 0.3 * v, 1.6 + 0.3 * v)); off = int(26 * (1 - a)); run = POSE[v] if act != 1 else (SCALE[v] if v < 3 else None); yy = y + off
        F.card(x, yy, CW, CH, r=22, alpha=0.5, a=a)
        if imgs[v] is not None:
            F.image(np.clip(imgs[v], 0, 255)[:, :, ::-1], x + 3, yy + 40, VW, VH, 18, a); col = tuple(int(c * 255) for c in rgb01(RUNCOL[run])); F.card(x + 14, yy + 8, 12, 26, r=5, alpha=1.0, tint=col[::-1] if False else col, shadow=False, a=a, border=False)
            F.text(x + 36, yy + 9, NM[run], 18, True, (245, 246, 250), a); r = M.loc[run]
            if act != 1:
                pe = PE[run][min(k, len(PE[run]) - 1)] if run != "gt_main" else 0.0
                F.text(x + CW - 16, yy + 10, f"F1@5 viewed {r.f1_5cm_viewed:.3f}", 17, True, (255, 214, 120), a, "ra"); F.text(x + 16, yy + CH - 30, f"ATE Sim(3) {r.ate_sim3_m:.3f} m   pose error now {pe:.2f} m   depth AbsRel {r.depth_absrel_mean:.3f}   precision@5 {r.precision_5cm:.3f}", 13, False, (205, 210, 222), a)
            else:
                F.text(x + CW - 16, yy + 10, f"F1@5 viewed {r.f1_5cm_viewed:.3f}", 17, True, (255, 214, 120), a, "ra"); F.text(x + 16, yy + CH - 30, f"F1@3 {r.f1_3cm_viewed:.3f}   F1@10 {r.f1_10cm_viewed:.3f}   precision@3 {r.precision_3cm:.3f}   accuracy median {r.accuracy_median_m * 100:.1f} cm", 13, False, (205, 210, 222), a)
        else:
            F.text(x + 16, yy + 10, "F1@5 cm, viewed region", 18, True, (245, 246, 250), a); vals = [("frame + submap scale", M.loc["gt_main", "f1_5cm_viewed"], RUNCOL["gt_main"]), ("frame scale only", M.loc["gt_no_submap_scale", "f1_5cm_viewed"], RUNCOL["gt_no_submap_scale"]), ("no scale optimisation", M.loc["gt_no_scale_opt", "f1_5cm_viewed"], RUNCOL["gt_no_scale_opt"])]; n = ease(seg(t, 29, 33))
            for i, (lb, vv, hc) in enumerate(vals): F.text(x + 24, yy + 70 + i * 90, lb, 15, False, (215, 220, 230), a); F.bar(x + 24, yy + 98 + i * 90, int(560 * vv / 0.7 * n), 26, 1.0, tuple(int(c * 255) for c in rgb01(hc)), (40, 44, 56), a); F.text(x + 24 + int(560 * vv / 0.7 * n) + 10, yy + 98 + i * 90, f"{vv * n:.3f}", 20, True, (245, 246, 250), a)
            F.text(x + 24, yy + 350, "H1 (scale step helps): REFUTED on these data. single run per row, no seeds.", 13, False, (255, 214, 120), a)
def overlay(t, imgs, tau, F):
    act = act_of(t); overlay_cards(F, t, imgs, tau); scrubber(F, t, VDUR, CHAP, [], 1.0); tag_interp(F)
    F.card(50, 968, 960, 52, r=14, alpha=0.6, shadow=False); F.text(64, 972, PROV, 12, False, (190, 196, 208), 0.95, shadow=False); F.text(64, 992, "FILE MODE: use_slam = false, poses are inputs and never change, NO loop closure. Same DA3-BASE depth, same scale steps. Display: map points within 7 m of the path.", 11, False, (190, 196, 208), 0.95, shadow=False)
    title_card(F, t, 0.1, 4.0, "Pose source decides the map", "the same ScaRF pipeline, four pose inputs, one camera")
    if 4.5 < t < 40: chapter_card(F, t, 4.2, 7.2, "1", "Pose source: GT, 0.1 m noise, 0.3 m noise, KISS-ICP", "errors rise with pose error; the pose input is never corrected") if t < 28 else None
    chapter_card(F, t, 28.2, 31.2, "2", "Scale optimisation: on / frame only / off", "GT poses; close-up around submap 10, where the submap step made the median error worse (+8.8 cm)")
    colorbar_ = None
    from scarf_v2_common import colorbar
    colorbar(F, 1100, 992, 360, "map error (magma)", "0", "20 cm", 1.0 if t > 2 else 0, h=8)
    if t >= 40.2:
        a = fade(t, 40.4, 41.6, 45.6, 46); F.card(520, 430, 880, 210, r=24, alpha=0.78, a=a); F.text(W // 2, 446, "F1@5 cm viewed falls with pose error", 24, True, (245, 246, 250), a, "ma")
        for i, run in enumerate(POSE): F.text(560 + i * 210, 500, f"{M.loc[run, 'f1_5cm_viewed']:.3f}", 40, True, tuple(int(c * 255) for c in rgb01(RUNCOL[run])), a); F.text(560 + i * 210, 552, ["GT", "0.1 m / 1 deg", "0.3 m / 3 deg", "KISS-ICP"][i], 14, False, (200, 206, 218), a); F.text(560 + i * 210, 574, f"ATE {M.loc[run, 'ate_sim3_m']:.2f} m", 13, False, (160, 168, 184), a)
        F.text(W // 2, 606, "tracking error dominates mapping error beyond 0.1 m (H3); ScaRF has no pose correction in file mode", 14, False, (255, 214, 120), a, "ma")
outp = rq_out(S.V2 / "cinematic_ablation.mp4"); S.V2.mkdir(exist_ok=True); wr = Writer(outp, qc)
for i in rq_range(N):
    if qc is not None and i not in qc: continue
    t = i / FPS; imgs, tau = set_scene(t); bgv = (BG_TOP * 0.5 + BG_BOT * 0.5)
    ys = np.linspace(0, 1, H)[:, None]; g = (BG_TOP[None] * (1 - ys) + BG_BOT[None] * ys) * 255; base = np.broadcast_to(g[:, None, :], (H, W, 3)).astype(np.float32)
    F = Frame(np.ascontiguousarray(base)); F.vignette(); overlay(t, imgs, tau, F); wr.add(i, F.out(), S.SCR)
wr.close()
