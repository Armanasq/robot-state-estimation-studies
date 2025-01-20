"""SG-ODOM v2 cinematic videos.   python3 -I sg_v2_video.py <demo|gt_comparison|ablation|failure_cases> [--workers N] [--frames a:b] [--preview t0,t1,...]
Each video: 1920x1080 H.264 yuv420p, 30 fps, rendered by Open3D filament at 3840x2160 (EGL) and area-downsampled; chapters with planned camera paths; slow motion at key events.
Display only: the 400 Hz provided state is lerp/slerp-interpolated to 30 fps (stated on screen). Everything quantitative comes from deliverables/evaluation.md / metrics.csv."""
import sys, os, subprocess, time, math, shutil, multiprocessing as mp
from pathlib import Path
import numpy as np, cv2
import sg_v2_data as D, sg_v2_gfx as G, sg_v2_scene as C
from sg_v2_gfx import smooth, smoother, lerp, Ov, card_backing
W, H_ = 1920, 1080; FPS = 30; V2 = D.V2; HX = D.HEX

# ================================================================= timeline
class Seg:
    """a chapter. sim time T(vloc) is constant-rate or slow-motion warped; dur follows from the mapping"""
    def __init__(s, name, t0, t1, rate=1.0, slow=None, dur=None, title="", sub="", cam=None, draw=None, scene=None, trans="cut", hold=False, **kw):
        s.name, s.t0, s.t1, s.title, s.sub, s.cam, s.draw, s.scene, s.trans, s.kw = name, t0, t1, title, sub, cam, draw, scene, trans, kw
        if slow is not None:                                                                    # slow = (tc, width, rmin): rate(T) = rate*(1-(1-rmin)*exp(-((T-tc)/w)^2)) sim-s per video-s
            tc, w, rmin = slow; Tg = np.linspace(t0, t1, 4000); r = rate * (1 - (1 - rmin) * np.exp(-((Tg - tc) / w) ** 2)); v = np.r_[0, np.cumsum(np.diff(Tg) / (0.5 * (r[1:] + r[:-1])))]; s.Tg, s.vg, s.rg = Tg, v, r; s.dur = float(v[-1])
        else: s.dur = (t1 - t0) / rate if dur is None else dur; s.rate = rate; s.Tg = None
        if dur is not None and slow is None: s.rate = (t1 - t0) / dur
    def T(s, vl):
        if s.Tg is not None: return float(np.interp(vl, s.vg, s.Tg))
        return s.t0 + (s.t1 - s.t0) * min(vl / s.dur, 1.0) if s.t1 != s.t0 else s.t0
    def speed(s, T): return float(np.interp(T, s.Tg, s.rg)) if s.Tg is not None else (s.rate if s.t1 != s.t0 else 1.0)

def locate(segs, v):
    a = 0.0
    for i, s in enumerate(segs):
        if v < a + s.dur or i == len(segs) - 1: return i, s, min(v - a, s.dur), a
        a += s.dur
def total_dur(segs): return sum(s.dur for s in segs)

# ================================================================= camera helpers
_AN = None
def anchor(S):
    global _AN
    if _AN is None: _AN = C.Anchor(S)
    return _AN
def follow(S, T, back=2.6, side=1.6, up=1.0, la=0.5, lz=-0.35):
    P, yaw, gz = anchor(S).at(T); f = np.array([math.cos(yaw), math.sin(yaw), 0]); l = np.array([-math.sin(yaw), math.cos(yaw), 0]); return P - back * f + side * l + [0, 0, up], P + la * f + [0, 0, lz]
def orbit(c, az, dist, elev):
    a, e = math.radians(az), math.radians(elev); return np.asarray(c) + dist * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
def blend(c0, c1, u): return tuple(lerp(np.asarray(a), np.asarray(b), u) for a, b in zip(c0, c1))

# ================================================================= per-process state
class Ctx:
    pass
CX = Ctx()
def init(W_=3840, H2=2160, **kw):
    if getattr(CX, "ready", False): return CX
    CX.S = D.sim(); CX.H = G.Hero(W_, H2, **kw); CX.vig = (G.vignette(W_, H2, 0.55) * 256).astype(np.uint16); CX.ready = True; CX.trails = {}; CX.cur = None; return CX
def trails(name, **kw):
    """lazily built trajectory tube sets; only one set is visible at a time"""
    if name not in CX.trails: CX.trails[name] = C.Trails(CX.H, CX.S, name, **kw)
    return CX.trails[name]

def finish_hero(img):
    """vignette (multiplicative, uint16 fixed point) on the 4K frame"""
    return ((img.astype(np.uint16) * CX.vig) >> 8).astype(np.uint8)

STAMPS = ["PROVIDED", "DERIVED", "ESTIMATED"]
def header(ov, S, video, T, speed, extra=""):
    ov.text((60, 38), "SG-ODOM", 20, (240, 244, 250, 255), True, stroke=1); ov.text((60 + ov.tw("SG-ODOM", 20, True) + 10, 43), "stability-gated contact updates  |  TartanGround ANYmal, Downtown / P2000  |  " + video, 12, (203, 213, 225, 255), stroke=1)
    x = 1860
    for t in reversed(STAMPS): w = ov.tw(t, 9, True) + 14; x -= w + 4; C.chip(ov, x, 30, t, 9)
    sp = f"playback {speed:.2f}x" if speed >= 0.995 or speed < 0.995 else ""
    ov.text((1860, 56), f"30 fps display, 400 Hz state lerp/slerp-interpolated  |  {sp}" + extra, 9.5, (203, 213, 225, 235), anchor="ra", stroke=1)
    ov.text((60, 64), "robot = schematic from /tf_static link offsets + joint angles, not a mesh", 9.5, (203, 213, 225, 200), stroke=1)

def chapter_card(ov, seg, vl, idx, nseg):
    """lower-left slide-in title for the first 3.2 s of a chapter"""
    a = smoother(vl / 0.5) * (1 - smoother((vl - 2.7) / 0.5))
    if a <= 0.01 or not seg.title: return
    x = 60 + (1 - smoother(vl / 0.6)) * -40; al = int(255 * a); ov.rrect(x - 8, 118, x + 6, 118 + 66, 3, fill=(163, 230, 53, al)) if False else None
    ov.rect(x, 118, x + 5, 184, (163, 230, 53, al)); ov.text((x + 16, 112), f"CHAPTER {idx + 1} / {nseg}", 10.5, (163, 230, 53, al), True); ov.text((x + 16, 128), seg.title, 30, (250, 252, 255, al), True, stroke=1)
    if seg.sub: ov.text((x + 16, 168), seg.sub, 13, (203, 213, 225, al), stroke=1)

def dip(frame, f_):
    return (frame.astype(np.float32) * f_).astype(np.uint8) if f_ < 0.999 else frame

# ================================================================= counters card (cumulative, from the update events of the two arms)
def counters(ov, S, T, box, title="contact measurements used so far"):
    x0, y0, x1, y1 = box; C.card_title(ov, x0 + 12, y0 + 8, title, "ESTIMATED")
    ron, roff = S.X.on, S.X.off; jn = int(np.searchsorted(ron["ut"], T)); jf = int(np.searchsorted(roff["ut"], T))
    mn = int(ron["cum_meas"][jn - 1]) if jn else 0; mf = int(roff["cum_meas"][jf - 1]) if jf else 0; vn = int(ron["cum_mv"][jn - 1]) if jn else 0; vf = int(roff["cum_mv"][jf - 1]) if jf else 0
    colw = (x1 - x0 - 36) / 2; ov.text((x0 + 14, y0 + 30), "gate ON", 10.5, C.CON, True); ov.text((x0 + 22 + colw, y0 + 30), "gate OFF", 10.5, C.COFF, True)
    C.card_counter_row(ov, x0 + 14, y0 + 48, "foot measurements fed to EKF", f"{mn}", C.CON, sz=22); C.card_counter_row(ov, x0 + 22 + colw, y0 + 48, "foot measurements fed to EKF", f"{mf}", C.COFF, sz=22)
    C.card_counter_row(ov, x0 + 14, y0 + 96, "of which foot > 0.1 m/s", f"{vn}", C.CON, f"({100 * vn / max(mn, 1):.1f} %)", sz=22); C.card_counter_row(ov, x0 + 22 + colw, y0 + 96, "of which foot > 0.1 m/s", f"{vf}", C.COFF, f"({100 * vf / max(mf, 1):.1f} %)", sz=22)
    en, ef = S.err_at("on", T), S.err_at("off", T)
    C.card_counter_row(ov, x0 + 14, y0 + 144, "position error now", f"{en:.2f}" if np.isfinite(en) else "--", C.CON, "m", sz=22); C.card_counter_row(ov, x0 + 22 + colw, y0 + 144, "position error now", f"{ef:.2f}" if np.isfinite(ef) else "--", C.COFF, "m", sz=22)

def result_card(ov, box, m, title="result (config P, one trajectory, deterministic)"):
    x0, y0, x1, y1 = box; C.card_title(ov, x0 + 14, y0 + 10, title, "DERIVED"); on, off = m.loc["F_gate95_zb_ds"], m.loc["E_state_zb_ds"]
    rows = [("ATE SE(3) RMSE", f"{off.ate_se3_rmse_m:.2f} m", f"{on.ate_se3_rmse_m:.2f} m", f"x{on.ate_se3_rmse_m / off.ate_se3_rmse_m:.2f}"), ("final error", f"{off.ate_se3_final_m:.2f} m", f"{on.ate_se3_final_m:.2f} m", ""), ("RPE 1 s", f"{off.rpe_1s_trans_rmse_m:.3f} m", f"{on.rpe_1s_trans_rmse_m:.3f} m", ""),
            ("RPE 5 s", f"{off.rpe_5s_trans_rmse_m:.3f} m", f"{on.rpe_5s_trans_rmse_m:.3f} m", ""), ("path ratio", f"{off.path_ratio:.3f}", f"{on.path_ratio:.3f}", "GT = 1"), ("moving-foot contact samples", f"{off.moving_contact_pct:.2f} %", f"{on.moving_contact_pct:.2f} %", ">0.1 m/s"),
            ("update rate", f"{off.update_rate_hz:.1f} Hz", f"{on.update_rate_hz:.1f} Hz", "-23 %"), ("node CPU / 129 s", f"{off.node_cpu_s:.1f} s", f"{on.node_cpu_s:.1f} s", "single run")]
    ov.text((x0 + 250, y0 + 34), "gate OFF", 10.5, C.COFF, True, anchor="ra"); ov.text((x0 + 340, y0 + 34), "gate ON", 10.5, C.CON, True, anchor="ra"); y = y0 + 54
    for lab, a, b, note in rows:
        ov.text((x0 + 14, y), lab, 12, C.DIM); ov.text((x0 + 250, y - 1), a, 13, C.COFF, True, anchor="ra", mono=True); ov.text((x0 + 340, y - 1), b, 13, C.CON, True, anchor="ra", mono=True); ov.text((x0 + 352, y + 1), note, 9.5, C.MUT); y += 26

# ================================================================= generic frame: hero + cards
def compose(rgb4k, boxes, draw, fade=1.0):
    fr = finish_hero(rgb4k)
    for b in boxes: card_backing(fr, *b)
    ov = Ov(fr); draw(ov); out = ov.out(); out = cv2.cvtColor(cv2.resize(out, (W, H_), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR); return dip(out, fade)

def fade_factor(segs, i, seg, vl):
    """dip-to-black around 'cut' transitions (0.25 s out, 0.25 s in); 'fly' transitions blend the camera instead"""
    f = 1.0
    if seg.trans == "cut" and i > 0: f = min(f, 0.0 + smooth(vl / 0.3))
    if i + 1 < len(segs) and segs[i + 1].trans == "cut": f = min(f, smooth((seg.dur - vl) / 0.3))
    return float(np.clip(f, 0, 1))

def camera_for(segs, i, seg, u, T, vl):
    c = seg.cam(u, T)
    if seg.trans == "fly" and i > 0 and vl < 1.4:
        p = segs[i - 1]; c0 = p.cam(1.0, p.t1); c = blend(c0, c, smoother(vl / 1.4))
    return c

# ================================================================= workers + encoding
def encode_chunk(args):
    name, a, b, fn_name = args; os.environ.setdefault("EGL_PLATFORM", "surfaceless")
    mod = sys.modules["__main__"]; segs, render = mod.build(fn_name); init(**getattr(mod, "HERO_KW", {})); out = V2 / f".{name}_{a:06d}.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H_}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", "-g", "30", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    t0 = time.time()
    for f in range(a, b):
        fr = render(segs, f / FPS); ff.stdin.write(np.ascontiguousarray(fr).tobytes())
        if (f - a) % 50 == 0: print(f"[{name}] frame {f}/{b} {time.time() - t0:.0f}s", flush=True)
    ff.stdin.close(); ff.wait(); return str(out)

def run(name, fn_name=None, workers=4, frames=None, preview=None):
    mod = sys.modules["__main__"]; segs, render = mod.build(fn_name or name); n = int(round(total_dur(segs) * FPS)); print(f"{name}: {total_dur(segs):.1f} s, {n} frames, chapters:", [(s.name, round(s.dur, 1)) for s in segs], flush=True)
    if preview:
        init(**getattr(mod, "HERO_KW", {})); outd = Path(os.environ.get("PREVIEW_DIR", "/tmp")); outd.mkdir(exist_ok=True)
        for p in preview: fr = render(segs, float(p)); cv2.imwrite(str(outd / f"{name}_{float(p):06.2f}.png"), fr); print("preview", p, flush=True)
        return
    a0, b0 = (0, n) if not frames else map(int, frames.split(":")); step = int(math.ceil((b0 - a0) / workers)); jobs = [(name, a, min(a + step, b0), fn_name or name) for a in range(a0, b0, step)]
    def child(j):
        encode_chunk(j); os._exit(0)                                        # Open3D aborts at interpreter teardown with several renderers: leave without teardown
    ps = [mp.get_context("fork").Process(target=child, args=(j,)) for j in jobs]
    for p_ in ps: p_.start()
    for p_ in ps: p_.join()
    parts = [str(V2 / f".{name}_{j[1]:06d}.mp4") for j in jobs]
    lst = V2 / f".{name}_list.txt"; lst.write_text("".join(f"file '{p}'\n" for p in parts)); out = V2 / f"cinematic_{name}.mp4" if not frames else V2 / f"cinematic_{name}_partial.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(out)], check=True)
    for p in parts: os.remove(p)
    os.remove(lst); print("wrote", out, f"{out.stat().st_size / 1e6:.1f} MB", flush=True)

def main():
    a = sys.argv[1:]; name = a[0]; kw = {}
    for x in a[1:]:
        if x.startswith("--workers="): kw["workers"] = int(x.split("=")[1])
        if x.startswith("--frames="): kw["frames"] = x.split("=")[1]
        if x.startswith("--preview="): kw["preview"] = x.split("=")[1].split(",")
    run(name, **kw)
