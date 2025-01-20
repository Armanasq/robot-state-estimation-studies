"""Video engine for the TartanGround method videos (Open3D EGL offscreen 3D + OpenCV/PIL panels + matplotlib diagnostics -> H.264).
World = frame-0 LiDAR frame (x right, y forward, z up), the same frame as the exported LAPS poses and the proxy GT.
A method script supplies hooks; this module owns layout, camera, rendering and encoding.
Layout 1920x1080: 3D scene (left, 1100x656) | panel A (820x248) | panel B (820x248) | stats text (820x160) | diagnostics strip (1920x360)."""
import subprocess, time
from pathlib import Path
import numpy as np, cv2, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import open3d as o3d, open3d.visualization.rendering as rr
from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1080
R3, RA, RB, RS, RC = (0, 64, 1100, 656), (1100, 64, 820, 248), (1100, 312, 820, 248), (1100, 560, 820, 160), (0, 720, 1920, 360)
GROUND_Z = -1.19                                           # sensor height of P0000 (metadata robot_height 1.19 m)
try:
    F = {s: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", s) for s in (13, 15, 18, 24)}
    FB = {s: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", s) for s in (13, 15, 18, 24)}
except OSError:
    F = FB = {s: ImageFont.load_default() for s in (13, 15, 18, 24)}
hexrgb = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))
turbo = matplotlib.colormaps["turbo"]
WHITE = "#ffffff"

def zcolor(z, lo=-1.5, hi=4.0, dim=0.62):
    return np.array(turbo(np.clip((z - lo) / (hi - lo), 0, 1)))[:, :3] * dim + 0.04

def vox(p, v=0.2): return p[np.unique(np.floor(p / v).astype(np.int64), axis=0, return_index=True)[1]]

class AccMap:
    """incremental voxel-deduped, distance-pruned point map; get(i) with non-decreasing i"""
    def __init__(self, place, centers, radius=40.0, v=0.2): self.place, self.c, self.r, self.v, self.i, self.pts = place, centers, radius, v, -1, np.zeros((0, 3))
    def get(self, i):
        while self.i < i:
            self.i += 1; P = vox(np.vstack([self.pts, self.place(self.i)]), self.v); self.pts = P[np.linalg.norm(P[:, :2] - self.c[self.i, :2], axis=1) < self.r]
        return self.pts

class Scene3D:
    def __init__(self):
        self.rd = rr.OffscreenRenderer(R3[2], R3[3]); self.rd.scene.set_background([0.035, 0.04, 0.055, 1])
        self.rd.scene.set_lighting(rr.Open3DScene.LightingProfile.NO_SHADOWS, np.array([0.4, 0.5, -0.8]))
    @staticmethod
    def _pt(s):
        m = rr.MaterialRecord(); m.shader = "defaultUnlit"; m.point_size = s; return m
    @staticmethod
    def _ln(w):
        m = rr.MaterialRecord(); m.shader = "unlitLine"; m.line_width = w; return m
    def clear(self): self.rd.scene.clear_geometry()
    def mesh(self, name, Vv, Ff, colors):
        """lit triangle mesh with per-vertex colours"""
        m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.asarray(Vv, float)), o3d.utility.Vector3iVector(np.asarray(Ff, np.int32)))
        m.vertex_colors = o3d.utility.Vector3dVector(np.asarray(colors, float)); m.compute_vertex_normals(); mat = rr.MaterialRecord(); mat.shader = "defaultLit"; self.rd.scene.add_geometry(name, m, mat)
    def points(self, name, P, color, size=2.0):
        if len(P) == 0: return
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(P, float)))
        c = np.asarray(color, float); pc.colors = o3d.utility.Vector3dVector(np.tile(c, (len(P), 1)) if c.ndim == 1 else c)
        self.rd.scene.add_geometry(name, pc, self._pt(size))
    def path(self, name, P, color, width=6.0):
        if len(P) < 2: return
        ls = o3d.geometry.LineSet(o3d.utility.Vector3dVector(np.asarray(P, float)), o3d.utility.Vector2iVector([[a, a + 1] for a in range(len(P) - 1)]))
        c = np.asarray(color, float); ls.colors = o3d.utility.Vector3dVector(np.tile(c, (len(P) - 1, 1)) if c.ndim == 1 else c); self.rd.scene.add_geometry(name, ls, self._ln(width))
    def lines(self, name, A, B, color, width=3.0):
        n = len(A)
        if n == 0: return
        ls = o3d.geometry.LineSet(o3d.utility.Vector3dVector(np.vstack([A, B])), o3d.utility.Vector2iVector([[i, n + i] for i in range(n)]))
        ls.paint_uniform_color(color); self.rd.scene.add_geometry(name, ls, self._ln(width))
    def sphere(self, name, p, r, color):
        sp = o3d.geometry.TriangleMesh.create_sphere(r); sp.translate(p); m = rr.MaterialRecord(); m.shader = "defaultUnlit"; m.base_color = [*color, 1]; self.rd.scene.add_geometry(name, sp, m)
    def frustum(self, name, Tcw, scale, color, width=3.0):
        """Tcw: 4x4 pose of a camera in the world, camera optical axes (x right, y down, z forward)"""
        c = np.array([[0, 0, 0], [-.8, -.8, 1.2], [.8, -.8, 1.2], [.8, .8, 1.2], [-.8, .8, 1.2]]) * scale; w = c @ Tcw[:3, :3].T + Tcw[:3, 3]
        idx = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)]; self.lines(name, w[[a for a, _ in idx]], w[[b for _, b in idx]], color, width)
    def grid(self, cx, cy, z=GROUND_Z, half=40, step=5):
        g = np.arange(-half, half + 1, step); A = [[cx + a, cy - half, z] for a in g] + [[cx - half, cy + a, z] for a in g]; B = [[cx + a, cy + half, z] for a in g] + [[cx + half, cy + a, z] for a in g]
        self.lines("grid", np.array(A), np.array(B), [0.16, 0.17, 0.2], 1.0)
    def render(self, eye, ctr):
        self.rd.setup_camera(55.0, ctr, eye, [0, 0, 1]); return cv2.cvtColor(np.asarray(self.rd.render_to_image()), cv2.COLOR_RGB2BGR)

class ChaseCam:
    """camera behind and above the robot, following its heading with yaw smoothing (the robot is omnidirectional and may rotate fast)"""
    def __init__(self, T_world_lidar, alpha=0.15, back=9.0, up=6.0, ahead=6.0):
        self.T, self.a, self.back, self.up, self.ahead, self.yaw = T_world_lidar, alpha, back, up, ahead, None
    def get(self, i):
        fwd = self.T[i, :3, 1]; yaw = np.arctan2(fwd[1], fwd[0])             # LiDAR y axis = forward
        if self.yaw is None: self.yaw = yaw
        d = (yaw - self.yaw + np.pi) % (2 * np.pi) - np.pi; self.yaw += self.a * d; f = np.array([np.cos(self.yaw), np.sin(self.yaw), 0.0]); p = self.T[i, :3, 3]
        return p - self.back * f + np.array([0, 0, self.up]), p + self.ahead * f + np.array([0, 0, -0.5])

def orbit_cam(center, a_deg, dist=26.0, elev=32.0):
    az, el = np.radians(a_deg), np.radians(elev); return center + dist * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]), center

def new_strip(n_axes=5):
    plt.rcParams.update({"axes.facecolor": "#0d1017", "figure.facecolor": "#0a0c12", "axes.edgecolor": "#444", "text.color": "#ddd", "axes.labelcolor": "#bbb", "xtick.color": "#aaa", "ytick.color": "#aaa", "font.size": 8, "grid.color": "#2a2e38"})
    fig = plt.figure(figsize=(RC[2] / 100, RC[3] / 100), dpi=100); xs = np.linspace(0.035, 0.80, n_axes) if n_axes > 1 else [0.04]; wd = 0.80 / n_axes * 0.82
    return fig, [fig.add_axes((x, 0.17, wd, 0.68)) for x in np.linspace(0.04, 0.985 - wd - 0.03, n_axes)]

def fig_to_bgr(fig):
    fig.canvas.draw(); return cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[:, :, :3], cv2.COLOR_RGB2BGR)

def put(canvas, im, r):
    if im.shape[:2] != (r[3], r[2]): im = cv2.resize(im, (r[2], r[3]), interpolation=cv2.INTER_AREA)
    canvas[r[1]:r[1] + r[3], r[0]:r[0] + r[2]] = im

def color_for(err, vmax): return turbo(np.clip(np.asarray(err) / vmax, 0, 1))[:, :3]

def render_video(out, n, title, blurb, legend, hooks, fps=10, orbit=36, label_a="", label_b="", log=print):
    """hooks: dict of callables
       scene(i, S, final)->(eye, ctr)   draw the 3D scene of frame i into S (final=True: draw the whole result); returns the chase camera (ignored when final)
       orbit_center()->(3,)             centre for the finale orbit
       panel_a(i)->BGR | None, panel_b(i)->BGR | None, label_a(i)->str, label_b(i)->str
       rows(i)->list[str]               stats lines under the panels
       charts(i)->BGR (1920x360)        diagnostics strip
       card()->list[(label,value)]      result card shown in the finale
       footer(i)->str                   one line at the bottom of the 3D panel"""
    S = Scene3D(); tmp = Path(out).with_suffix(".tmp.mp4"); vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H)); t0 = time.time(); frames_png = {}
    def frame(i, final, az=0.0):
        cv = np.full((H, W, 3), (14, 12, 10), np.uint8); S.clear(); eye, ctr = hooks["scene"](i, S, final)
        if final: eye, ctr = orbit_cam(hooks["orbit_center"](), az)
        put(cv, S.render(eye, ctr), R3)
        for r, key, lab in ((RA, "panel_a", "label_a"), (RB, "panel_b", "label_b")):
            im = hooks[key](i) if key in hooks else None
            if im is not None: put(cv, im, r)
        for r in (RA, RB): cv[r[1]:r[1] + 26, r[0]:r[0] + r[2]] = (cv[r[1]:r[1] + 26, r[0]:r[0] + r[2]] * 0.25).astype(np.uint8)
        cv[RC[1]:RC[1] + RC[3]] = hooks["charts"](i)
        pil = Image.fromarray(cv[:, :, ::-1]); dr = ImageDraw.Draw(pil); dr.rectangle([0, 0, W, 64], fill=(8, 9, 14))
        dr.text((18, 8), title, font=FB[24], fill=(240, 240, 240)); dr.text((18, 42), blurb, font=F[13], fill=(160, 165, 175))
        x = W - 14
        for name, c in reversed(legend):
            x -= int(dr.textlength(name, font=F[15])) + 34; dr.rectangle([x, 22, x + 20, 30], fill=hexrgb(c)); dr.text((x + 26, 16), name, font=F[15], fill=(225, 225, 225))
        for r, key in ((RA, "label_a"), (RB, "label_b")):
            if key in hooks: dr.text((r[0] + 10, r[1] + 6), hooks[key](i), font=F[13], fill=(255, 255, 255))
        dr.rectangle([0, R3[1] + R3[3] - 30, R3[2], R3[1] + R3[3]], fill=(8, 9, 14)); dr.text((14, R3[1] + R3[3] - 24), hooks["footer"](i), font=F[13], fill=(200, 205, 215))
        if not final:
            y = RS[1] + 6; t_s = hooks["time_of"](i) if "time_of" in hooks else i / fps_data; dr.text((RS[0] + 14, y), f"frame {i + 1}/{n} · t = {t_s:.1f} s", font=FB[15], fill=(235, 235, 235)); y += 26
            for t_ in hooks["rows"](i)[:5]: dr.text((RS[0] + 14, y), t_, font=F[13], fill=(200, 205, 215)); y += 24
        else:
            x0, y0 = RA[0], RA[1]; dr.rectangle([x0, y0, W, RC[1]], fill=(12, 14, 20)); dr.text((x0 + 18, y0 + 12), "Result vs ground truth", font=FB[24], fill=(255, 255, 255)); y = y0 + 54
            for a_, b_ in hooks["card"]():
                if a_ == "": y += 8; continue
                dr.text((x0 + 18, y), a_, font=F[15], fill=(150, 160, 175)); dr.text((x0 + 360, y), b_, font=FB[15], fill=(240, 240, 240)); y += 30
        return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
    fps_data = 10.0
    for i in range(n):
        fr = frame(i, False); vw.write(fr)
        if i in (n // 3, n - 1): frames_png[f"{i:03d}"] = fr
        if i % 25 == 0: log(f"frame {i}/{n} {time.time() - t0:.0f}s")
    for k in range(orbit):
        fr = frame(n - 1, True, -62.0 + 360.0 * k / orbit); vw.write(fr)
        if k == 0: frames_png["finale"] = fr
    vw.release(); out = Path(out); subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "slow", str(out)], check=True); tmp.unlink()
    for k, im in frames_png.items(): cv2.imwrite(str(out.with_name(f"{out.stem}_frame_{k}.png")), im)
    log(f"wrote {out} {time.time() - t0:.0f}s"); return out
