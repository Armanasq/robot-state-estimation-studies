#!/usr/bin/env python3
"""Record /spectator and /chase cameras to mp4 (ffmpeg/libx264), paced by sim time, composited side by side.
usage: record_video.py OUT.mp4   (Ctrl-C / SIGTERM to stop and finalise)"""
import signal, subprocess, sys, pathlib
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image

FPS = 15


class Rec(Node):
    def __init__(self, out):
        super().__init__('record_video', parameter_overrides=[rclpy.parameter.Parameter('use_sim_time', value=True)])
        self.out = pathlib.Path(out); self.p = {}; self.n = {}; self.t0 = {}
        for name in ('spectator', 'chase'):
            self.n[name] = 0
            self.create_subscription(Image, f'/{name}/cam/image_raw', lambda m, k=name: self.cb(k, m), 5)

    def cb(self, k, m):
        if k not in self.p:
            raw = self.out.with_name(f'{self.out.stem}_{k}.mp4')
            self.p[k] = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{m.width}x{m.height}',
                                          '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p', str(raw)],
                                         stdin=subprocess.PIPE)
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        self.t0.setdefault(k, t)
        buf = np.frombuffer(m.data, np.uint8).tobytes()
        while self.n[k] <= int((t - self.t0[k]) * FPS):       # repeat the frame so playback speed == sim time
            self.p[k].stdin.write(buf); self.n[k] += 1

    def finish(self):
        for k, p in self.p.items():
            p.stdin.close(); p.wait()
        s, c = (self.out.with_name(f'{self.out.stem}_{k}.mp4') for k in ('spectator', 'chase'))
        if s.exists() and c.exists():
            subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(s), '-i', str(c), '-filter_complex',
                            '[0:v]scale=960:540,drawtext=text=overview:x=12:y=10:fontsize=24:fontcolor=white[a];[1:v]scale=960:540,drawtext=text=chase cam:x=12:y=10:fontsize=24:fontcolor=white[b];[a][b]hstack',
                            '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p', str(self.out)], check=True)
        print('frames', self.n, '->', self.out)


def main():
    rclpy.init(); node = Rec(sys.argv[1])
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt))
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.finish()


if __name__ == '__main__':
    main()
