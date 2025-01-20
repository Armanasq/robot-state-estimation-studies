"""IMU corruption for inertial experiments. The dataset IMU is DERIVED from ground truth (noise-free gyro; spiky accelerometer), so a realistic
sensor model must be injected explicitly. Continuous-time model per axis: z = x + b + n,  n ~ N(0, (density^2 * rate)),  db/dt ~ N(0, rw^2).
Units: density [rad/s/sqrt(Hz)] or [m/s^2/sqrt(Hz)], rw [rad/s^2/sqrt(Hz)] or [m/s^3/sqrt(Hz)] (Kalibr convention). Deterministic given the seed."""
import numpy as np

def corrupt(gyro, acc, rate_hz=100.0, gyro_density=0.0, acc_density=0.0, gyro_rw=0.0, acc_rw=0.0, gyro_bias0=0.0, acc_bias0=0.0, seed=0):
    rng = np.random.default_rng(seed); n = len(gyro); dt = 1.0 / rate_hz
    def one(x, density, rw, b0):
        white = rng.normal(0, density * np.sqrt(rate_hz), x.shape); walk = np.cumsum(rng.normal(0, rw * np.sqrt(dt), x.shape), axis=0)
        return x + b0 + walk + white
    return one(gyro, gyro_density, gyro_rw, gyro_bias0), one(acc, acc_density, acc_rw, acc_bias0)

# Typical consumer/industrial MEMS values, a ladder for sweeps (E2): name -> kwargs
PRESETS = {
    "none": dict(),
    "tactical": dict(gyro_density=1e-4, acc_density=1e-3, gyro_rw=1e-6, acc_rw=1e-5),
    "industrial": dict(gyro_density=2e-4, acc_density=2e-3, gyro_rw=2e-5, acc_rw=3e-4),     # ~ Kalibr defaults for a RealSense/Aria class sensor (assumption)
    "consumer": dict(gyro_density=1e-3, acc_density=1e-2, gyro_rw=1e-4, acc_rw=1e-3),
}
