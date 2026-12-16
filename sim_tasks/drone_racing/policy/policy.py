"""Flight control from the current image, visual memory and issued commands only."""

import json
from math import atan2, cos, sin, sqrt
from pathlib import Path

import cv2
import numpy as np

from geom import DT, START, Z
from line import Line
from observer import Observer


class Policy:
    """One instance per flight. All indices are zero based.

    k counts the images consumed. s is the phase clock, in seconds along
    the spline, slowed down if the estimated vehicle falls behind. stage
    belongs to the controller and is never provided by the race official.
    """

    def __init__(self, obs, info=None, config=None, *, settings=None):
        cv2.setNumThreads(1)
        self.cfg = (
            settings
            if settings is not None
            else json.loads((Path(__file__).parent / "settings.json").read_text())
        )
        self.o = Observer(self.cfg)
        self.path = Line(self.cfg)
        self.wide = None
        self.turn_decided = False
        if self.cfg.get("avoid_trap"):
            options = self.cfg.copy()
            options["outside"] = True
            options["segments"] = list(self.cfg["segments"])
            options["segments"][3] *= 1.39
            # The third obstacle is now passed on the outside.
            options["radii"] = list(self.cfg["radii"])
            options["radii"][3] = 0.0
            self.wide = Line(options)
        self.issued = None
        self.stage = -1
        self.s = 0.0
        self.yaw = 0.0
        self.debug = {}
        self.k = 0
        self.station = START.copy()
        self.station[2] = 0.82
        self.validated = []
        self.preview = self.cfg.get("preview", 0.0)
        if self.preview:
            self.prepare_preview()

    def prepare_preview(self):
        # Future tilts equal the convolution of the next commands plus the
        # unexpired response to old ones. Solve a regularised tracking problem
        # once. At each image only its first command is executed.
        taps = self.o.tilt_taps
        n = 20
        ix = np.arange(n)[:, None] - np.arange(n)[None, :]
        impulse = np.where(ix >= 0, taps[np.maximum(ix, 0)], 0.0)
        old = np.r_[taps, np.zeros(n + 1)][np.add.outer(np.arange(1, n + 1), np.arange(len(taps)))]
        diff = np.eye(n) - np.eye(n, k=-1)
        reg = self.cfg.get("preview_reg", 0.45)
        cost = impulse.T @ impulse + reg * (diff.T @ diff) + 0.018 * np.eye(n)
        first = np.linalg.solve(cost, np.eye(n)[0])
        self.desired = first @ impulse.T
        self.memory = -self.desired @ old
        self.memory[0] += reg * first[0]
        self.steps = DT * np.arange(1, n + 1)
        # Fast yaw command changes are rate limited before the absolute
        # heading servo. Approximate its effect when resolving future tilt.
        a = 1 - np.exp(-2.0 / self.cfg.get("aim_tau", 5.7))
        w = 1.0 - a
        self.input_yaw = np.where(ix >= 0, (ix + 1) * a * a * w**ix, 0.0)
        self.yaw_hold = w ** np.arange(1, n + 1)
        self.yaw_state = self.yaw_hold * a * np.arange(1, n + 1)

    def preview_tilt(self, e, dv):
        o = self.o
        cfg = self.cfg
        h = self.steps
        t = np.minimum(self.s - DT + h, self.path.weights.x[-1])
        velocity = self.path.weights(t, 1) @ self.path.points
        accel = self.path.weights(t, 2) @ self.path.points
        correction = cfg["kp"] * (e + np.minimum(0.12, h[:, None]) * dv) + cfg["kd"] * dv
        force = accel + 9.81 * Z + cfg["drag"] * velocity - o.x[6:9] + np.clip(correction, -4.0, 4.0)
        force[:, 2] = np.maximum(4.0, force[:, 2])
        commands = self.path.yaw(np.minimum(t + cfg["look_lead"] - DT, self.path.clock[-1]))
        commands[0] = self.yaw
        limit = cfg["max_yaw_rate"] * DT
        for j in range(1, len(commands)):
            commands[j] = np.clip(commands[j], commands[j - 1] - limit, commands[j - 1] + limit)
        heading = (
            self.input_yaw @ commands + self.yaw_hold * (o.rpy[2] + o.x[12]) + self.yaw_state * o.dyaw
        )
        c, s = np.cos(heading), np.sin(heading)
        f = c * force[:, 0] + s * force[:, 1]
        lateral = c * force[:, 1] - s * force[:, 0]
        target = np.column_stack(
            (np.arctan2(-lateral, np.hypot(f, force[:, 2])), np.arctan2(f, force[:, 2]))
        )
        return self.desired @ target + self.memory @ o.history[:, :2]

    def launch(self):
        t = self.k * DT
        if t < 0.48:
            self.station[:2] = self.o.x[:2]
        # Look at the two near groups of frames while rising. Rotate sufficiently
        # early that attitude motion is already slowing when entering the first leg.
        dt = self.cfg["survey"]
        psi = np.interp(t / dt, [0.0, 0.22, 0.48, 0.68, 0.93, 1.0], self.cfg["scan"])
        # A smooth climb with a short settling interval for observing thrust/weight.
        duration = self.cfg["rise"]

        def point(t):
            u = min(1.0, max(0.0, t / duration))
            dz = self.cfg.get("height", 0.80)
            f = dz * (u**3) * (10.0 + u * (-15.0 + 6.0 * u))
            v = dz / duration * (30.0 * u * u * (1 - u) ** 2)
            a = dz / (duration * duration) * (60.0 * u * (1.0 - u) * (1 - 2 * u))
            return f + 0.02, v, a

        z, v, _ = point(t)
        a = point(t + 0.078)[2]
        p = self.station.copy()
        p[2] = z
        left = self.cfg["survey"] - t
        early = self.cfg.get("advance", 0.0)
        if 0 < left <= early:
            self.path.start = self.station.copy()
            if self.path.takeoff:
                self.path.start[2], self.path.v0[2], _ = point(self.cfg["survey"])
            self.path.update(self.o)
            acc = self.path.weights(max(0.0, self.cfg["tilt_lead"] - left), 2) @ self.path.points
            acc[2] = a
            return p, Z * v, acc, Z * a, psi
        return p, Z * v, Z * a, Z * a, psi

    def track(self):
        o = self.o
        line = self.path
        if self.wide and not self.turn_decided and self.s >= line.clock[2] + 0.665 * line.duration[2]:
            if o.count[2] >= 3 or self.s > line.clock[3] - 0.25:
                self.turn_decided = True
                x, y = o.gate_R(2)[:2, :2].T @ (o.poles()[2] - o.gates()[2, :2])
                # Reserve a body width on each side. Use a longer arc only
                # if the far pole lies close to the planned side of the exit.
                if o.npole[2] >= 5 and x < 0.385 and y > 0.124:
                    self.wide.start = line.start
                    self.wide.v0 = line.v0
                    self.wide.step = line.step
                    self.wide.extra = line.extra.copy()
                    self.path = line = self.wide
        line.update(o)
        k = self.stage
        p, v, _ = line.at(self.s)
        tff = self.cfg["tilt_lead"]
        ahead = line.weights(self.s + tff, 2) @ line.points
        up = line.weights(self.s + self.cfg["thrust_lead"], 2) @ line.points
        yaw = line.aim(self.s + self.cfg["look_lead"])
        # Stage evidence is the projected signed crossing and proximity to the
        # aperture in the internal map. A missing view leaves the previous map intact.
        if k < 4:
            loc = o.gate_R(k).T @ (o.x[:3] - o.gates()[k])
            if loc[0] >= 0 and np.max(abs(loc[1:])) < 0.24 and self.s > line.clock[k + 1] - 0.42:
                self.validated.append((k, self.k, "estimated"))
                self.stage += 1
            elif self.s > line.clock[k + 1] + 0.35:
                self.validated.append((k, self.k, "uncertain"))
                self.stage += 1
        e = p - o.x[:3]
        # Regulate along-track progress when the aircraft is late.
        along = float(e @ v) / max(0.38, float(v @ v))
        rate = min(1.04, max(0.48, 1.0 - self.cfg["governor"] * max(0.0, along - 0.04)))
        self.s += DT * rate
        self.s = min(line.clock[-1] + 0.30, self.s)
        return p, v, ahead, up, yaw

    def control(self, p, v, a, az, yaw):
        o = self.o
        x = o.x
        cfg = self.cfg
        max_step = DT * cfg["max_yaw_rate"]
        self.yaw = min(1.55, max(-1.55, self.yaw + min(max_step, max(-max_step, yaw - self.yaw))))
        # Predict a short way into the command response. Velocity and position
        # deviations are propagated relative to planned acceleration.
        e = p - x[:3]
        dv = v - x[3:6]
        lead = cfg["predict"]
        dv_future = dv + lead * (0.6 * a + 0.4 * az - o.acc)
        corr = cfg["kp"] * (e + lead * dv) + cfg["kd"] * dv_future
        corr[2] = cfg["kpz"] * e[2] + cfg["kdz"] * dv[2]
        corr = np.clip(corr, [-5.0, -5.0, -4.0], [5.0, 5.0, 5.0])
        f = a + 9.81 * Z + cfg["drag"] * v - x[6:9] + corr
        f[2] = max(f[2], 3.5)
        # Absolute yaw and roll/pitch have comparable lags. Resolve thrust close
        # to the heading that will be attained when the tilt command takes effect.
        psi = self.yaw + 0.53 * o.x[12]
        c, s = cos(psi), sin(psi)
        fwd = c * f[0] + s * f[1]
        left = -s * f[0] + c * f[1]
        r = atan2(-left, sqrt(fwd * fwd + f[2] * f[2]))
        q = atan2(fwd, f[2])
        if self.preview and self.stage >= 0:
            rp = self.preview_tilt(e, dv)
            r += self.preview * (rp[0] - r)
            q += self.preview * (rp[1] - q)
        fz = az[2] + 9.81 + cfg["drag"] * v[2] - x[8] + corr[2]
        scale = 1.0 / max(0.69, 0.48 * o.R[2, 2] + 0.52 * cos(r) * cos(q))
        T = cfg["mass"] * fz * scale / x[9]
        if self.k < 7:
            r = q = 0.0
            T = max(0.54, T)
        elif not o.lifted:
            T = max(0.56, T)
        bound = cfg.get("lean", 0.79)
        return np.array(
            [min(bound, max(-bound, r)), min(bound, max(-bound, q)), self.yaw, min(0.78, max(0.14, T))]
        )

    def compute_control(self, obs, info=None):
        """Consume one RGB frame and return roll, pitch, yaw (rad) and thrust (N)."""
        image = obs["fpv"]
        if self.issued is not None:
            self.o.predict(self.issued)
        # Full-rate by default. For controlled comparisons only, withhold
        # images on the racing line while still running the 50 Hz predictor.
        interval = self.cfg.get("race_image_interval", 1)
        if self.stage >= 0 and (interval == 0 or self.k % interval):
            image = None
        self.o.observe(image, max(0, min(3, self.stage)))
        if self.stage < 0:
            ready = self.k * DT >= self.cfg["survey"] and self.o.count[0] >= 4
            if ready or self.k * DT > self.cfg["survey"] + 0.45:
                self.path.start = self.o.x[:3].copy()
                if self.path.takeoff:
                    self.path.v0 = np.clip(self.o.x[3:6], [-0.6, -0.6, -0.3], [0.8, 0.6, 1.75])
                self.stage = 0
        motion = self.launch() if self.stage < 0 else self.track()
        action = self.control(*motion)
        if not np.isfinite(action).all():
            raise ValueError("non-finite action")
        self.issued = action.copy()
        # Only the four actually issued commands are retained in the motion history.
        self.debug = self.o.info()
        self.debug["inside"] = self.path.inside
        self.debug["wide"] = self.path is self.wide
        self.debug.update(
            step=self.k,
            stage=self.stage,
            clock=round(self.s, 4),
            goal=motion[0].round(4).tolist(),
            wanted_v=motion[1].round(3).tolist(),
            cmd=action.round(5).tolist(),
            passed=self.validated.copy(),
        )
        self.k += 1
        return action

    def debug_state(self):
        """Return the last internally computed estimates, never used to score a lap."""
        return self.debug
