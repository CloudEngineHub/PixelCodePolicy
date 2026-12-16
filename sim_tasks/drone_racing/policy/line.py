"""One continuous race line built from four demonstration-relative moves.

The path is a cubic through a sparse set of points. Gate offsets are blended
between moves, with a short approach/exit straight on both sides. The same
spline basis transports changes in visual estimates to p, v and a.
"""

from math import cos, sin

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from geom import DT, GATES, POLES


class Line:
    def __init__(self, cfg):
        self.cfg = cfg
        demo = np.asarray(cfg["path"])
        # Keep the turn sequence and entry geometry. Reduce lateral accelerations
        # and expose markers that the expert can fly past without looking.
        p0, p1, p2, p3 = GATES
        self.duration = np.array(cfg["segments"]) * cfg["pace"]
        clock = self.clock = np.r_[0, np.cumsum(self.duration)]

        def at(u):
            return np.interp(u, np.arange(5), clock)

        # Phase, nominal anchor and interpolation weights for takeoff and four gates.
        phase = []
        anchor = []
        warp = []

        def add(u, p, g, mix=0.0):
            w = np.zeros(5)
            w[g] = 1.0 - mix
            if mix:
                w[g + 1] = mix
            phase.append(u)
            anchor.append(np.array(p, float))
            warp.append(w)

        add(0, [-1.5, 0.75, 0.82], 0)
        add(0.30, [demo[4, 0] - 0.035, 0.54, 0.84], 0, 0.14)
        add(0.56, [demo[6, 0], 0.32, 0.81], 0, 0.45)
        add(0.77, [demo[8, 0] - 0.02, 0.343, 0.735], 0, 0.86)
        add(0.91, [demo[9, 0] + 0.015, 0.332, 0.706], 1)
        add(1, p0, 1)
        add(1.095, [0.675, 0.119, 0.755], 1)
        add(1.26, [0.92, -0.093, 0.88], 1, 0.29)
        add(1.41, [1.218, -0.085, 0.996], 1, 0.55)
        add(1.55, [1.401, 0.116, 1.086], 1, 0.71)
        add(1.70, [1.395, 0.393, 1.16], 1, 0.88)
        add(1.85, [1.245, 0.605, 1.20], 2)
        add(2, p1, 2)
        add(2.095, [0.845, 0.913, 1.216], 2)
        add(2.25, [0.55, 1.163, 1.228], 2, 0.12)
        add(2.39, [0.067, 1.245, 1.158], 2, 0.35)
        add(2.53, [-0.31, 1.03, 1.02], 2, 0.55)
        add(2.675, [-0.47, 0.45, 0.824], 2, 0.74)
        add(2.77, [-0.53, 0.014, 0.741], 2, 0.9)
        add(2.855, [-0.64, -0.198, 0.705], 3)
        add(2.93, [-0.81, -0.251, 0.691], 3)
        add(3, p2, 3)
        add(3.106, [-1.18, -0.269, 0.729], 3)
        add(3.207, [-1.243, -0.455, 0.81], 3)
        add(3.342, [-1.174, -0.873, 0.935], 3, 0.21)
        add(3.48, [-0.937, -1.113, 1.045], 3, 0.45)
        add(3.61, [-0.635, -1.18, 1.143], 3, 0.61)
        add(3.752, [-0.362, -1.086, 1.188], 3, 0.91)
        add(3.87, [-0.205, -0.902, 1.205], 4)
        add(4, p3, 4)
        add(4.21, [0.415, -0.507, 1.21], 4)
        self.base = np.array(anchor)
        if cfg.get("high", True):
            self.base[6:13, 2] = [0.78, 0.969, 1.118, 1.184, 1.21, 1.21, 1.20]
            self.base[8:12, 0] = [1.152, 1.324, 1.334, 1.209]
            self.base[7:12, 1] = [-0.112, -0.127, 0.083, 0.376, 0.598]
        if cfg.get("finish_turn", True):
            self.base[24:30, :2] = [
                [-1.165, -0.84],
                [-0.927, -1.115],
                [-0.625, -1.129],
                [-0.342, -1.018],
                [-0.173, -0.865],
                [0.0, -0.75],
            ]
        for k, p in cfg.get("points", {}).items():
            self.base[int(k)] = p
        self.warp = np.array(warp)
        self.start = self.base[0].copy()
        self.phase = np.array(phase)
        knots = at(self.phase)
        knots[-1] = clock[-1] + self.duration[-1] * 0.21
        self.weights = CubicSpline(
            knots, np.eye(len(knots)), bc_type=((1, np.zeros(len(knots))), "natural")
        )
        # Plan in one small linear solve. The four passage centres and the start
        # are exact constraints. Free points trade distance to the reference
        # against integrated acceleration and jerk. Precompute the linear map,
        # so each new visual correction costs only a matrix multiplication.
        assert cfg["smooth"] > 0 and len(cfg["radii"]) == 5 and cfg["rolling_start"]
        self.v0 = np.zeros(3)
        self.takeoff = True
        self.trim = np.zeros(len(knots))
        n = len(knots)
        w = np.ones(n)
        w[[4, 6, 11, 13, 20, 22, 23, 28]] = 1.55
        w[-1] = 0.18
        dt = np.diff(knots)[:, None]
        a = self.weights(knots, 2)
        jerk = np.diff(a, axis=0) / dt
        accel = (a[1:] + a[:-1]) * 0.5
        penalty = accel.T @ (dt * accel) + cfg.get("jerk", 0.016) * (jerk.T @ (dt * jerk))
        Q = np.diag(w) + cfg["smooth"] * penalty
        keep = np.flatnonzero(self.phase % 1 == 0)
        free = np.delete(np.arange(n), keep)
        Y = np.diag(w)[free]
        Y[:, keep] -= Q[free[:, None], keep]
        self.smooth = np.eye(n)
        self.smooth[free] = np.linalg.solve(Q[free[:, None], free], Y)
        self.clearance = cfg.get("radii")
        # Compute the cheapest deformation for a unit displacement
        # at any sampled point, with the gate crossings held fixed.
        phases = np.array([[0.33, 0.96], [1.05, 1.91], [2.07, 2.74], [3.05, 3.37], [3.39, 3.96]])
        sample = at(np.linspace(*phases.T, 30).T)
        self.sample = self.weights(sample)
        inverse = np.zeros((n, n))
        inverse[free[:, None], free] = np.linalg.inv(Q[free[:, None], free])
        gain = self.sample @ inverse
        scale = np.sum(gain * self.sample, axis=2)
        self.deform = gain / np.maximum(0.05, scale[:, :, None])
        self.pole_index = [0, 1, 0, 2, 3]
        self.radii = np.array(self.clearance)
        self.nominal_rel = self.sample @ self.base[:, :2] - POLES[self.pole_index, None, :]
        # The quadrature also has a linear term when initial velocity
        # is nonzero. Preserve continuity as the climb joins the race.
        lift = CubicSpline(knots, np.zeros(n), bc_type=((1, 1.0), "natural"))
        a0 = lift(knots, 2)
        j0 = np.diff(a0) / dt[:, 0]
        v0 = 0.5 * (a0[1:] + a0[:-1])
        linear = accel.T @ (dt[:, 0] * v0) + cfg.get("jerk", 0.016) * (jerk.T @ (dt[:, 0] * j0))
        self.trim[free] = -cfg["smooth"] * np.linalg.solve(Q[free[:, None], free], linear[free])
        self.weights = CubicSpline(
            knots, np.c_[np.eye(n), np.zeros(n)], bc_type=((1, np.r_[np.zeros(n), 1.0]), "natural")
        )
        self.sample = self.weights(sample)
        self.yaw = PchipInterpolator(at(np.array(cfg["look"])[:, 0]), np.array(cfg["look"])[:, 1])
        self.turn = np.where((self.phase > 3) & (self.phase < 3.36))[0]
        self.points = self.base.copy()
        self.step = 0
        self.offsets = np.zeros((5, 3))
        self.extra = np.zeros_like(self.base)
        self.inside = None

    def last_corner(self, pts, o):
        # There are two ways around the last pole. If it lies in the line
        # of entry and there is room behind the preceding frame, take the
        # inside line. Commit before the third crossing and do not oscillate.
        g = o.gates()
        pole = o.poles()[3]
        gap = pole - g[3, :2]
        end = g[2, :2] + 0.36 * o.gate_R(2)[:2, 1]
        if self.inside is None and self.step * DT > self.clock[2] + 0.72 * self.duration[2]:
            informed = o.count[2] >= 3 and o.count[3] >= 4 and o.npole[3] >= 4
            tight = gap[1] < -0.095 or (gap[1] < -0.04 and gap[0] > -0.455)
            if self.cfg.get("normal_turn", False):
                # Decide in the frame of the finishing aperture. A large
                # lateral offset near it requires an oblique final entry.
                along, lateral = o.gate_R(3)[:2, :2].T @ gap
                tight = lateral < min(-0.008, 0.185 + 0.51 * along)
            room = pole[0] - end[0] > 0.412 and np.linalg.norm(pole - end) > 0.46
            if informed or self.step * DT > self.clock[3] - 0.04:
                self.inside = bool(informed and tight and room)
        if not self.inside:
            return
        approach = np.clip(o.x[36], -0.2, 0.2)
        dx = pole[0] - end[0]
        pts[24, 1] = end[1] - 0.236
        pts[25, :2] = end + [0.09 * dx, -0.253]
        pts[26, :2] = end + [0.55 * dx, 0.60 * (pole[1] - end[1]) - 0.042]
        pts[27, :2] = pole + [0.018, 0.237]
        pts[28, :2] = g[3, :2] + [0.50 * gap[0], 0.073 - 0.175 * approach]
        pts[29, 1] = g[3, 1] - 0.012
        pts[30, :2] = g[3, :2] + [0.395, -0.062 + 0.26 * approach]

    def outside_corner(self, pts, o):
        # A pole just beyond the third aperture can obstruct the normal exit
        # turn. Fly past it first. X is forward through this gate, Y is left.
        g = o.gates()[2]
        frame = o.gate_R(2)[:2, :2]
        rel = frame.T @ (o.poles()[2] - g[:2])
        depth = np.clip(rel[0], 0.235, 0.40)
        if self.cfg.get("normal_turn"):
            # Allow space for residual lateral motion after banking.
            away = np.clip(0.327 - rel[1], 0.086, 0.165)
            pts[20, :2] -= 0.036 * frame[:, 1]
            pts[21, :2] -= 0.034 * frame[:, 1]
            local = np.array(
                [
                    [0.244, -away],
                    [depth + 0.179, -away * 0.75],
                    [depth + 0.295, 0.309],
                    [depth + 0.19, 0.679],
                ]
            )
        else:
            away = np.clip(0.24 - rel[1], 0.038, 0.14)
            local = np.array(
                [
                    [0.244, -away * 0.87],
                    [depth + 0.179, -away * 0.43],
                    [depth + 0.295, 0.309],
                    [depth + 0.19, 0.679],
                ]
            )
        pts[22:26, :2] = g[:2] + local @ frame.T
        # Untwist the last half of the bend in world coordinates to join
        # the usual finish regardless of the third gate's tilt.
        pts[26, :2] = [g[0] - 0.044, np.clip(g[1] - 0.912, -1.30, -1.056)]

    def bend(self, pts, poles):
        # Use the actual interpolated curve, since the gap at the closest
        # point between knots can be smaller than at either adjacent knot.
        delta = np.zeros_like(self.extra[:, :2])
        path = pts[:, :2].copy()
        for _ in range(3):
            rel = self.sample @ path - poles[self.pole_index, None, :]
            d2 = np.sum(rel**2, axis=2)
            j = d2.argmin(axis=1)
            i = np.nonzero(d2[np.arange(5), j] < (self.radii - 0.001) ** 2)[0]
            if not len(i):
                break
            j = j[i]
            direction = rel[i, j]
            original = self.nominal_rel[i, j]
            crossed = (direction * original).sum(1) <= 0
            if self.inside:
                crossed[i == 4] = False
            direction[crossed] = original[crossed]
            direction /= np.sqrt(np.sum(direction**2, axis=1, keepdims=True) + 1e-9)
            gap = self.radii[i] - (direction * rel[i, j]).sum(1)
            correction = self.deform[i, j].T @ (direction * np.minimum(0.115, gap)[:, None])
            delta += correction
            np.clip(delta, -0.206, 0.206, out=delta)
            path[: len(delta)] = pts[: len(delta), :2] + delta
        self.extra[:, :2] += 0.42 * (delta - self.extra[:, :2])

    def update(self, observer):
        self.offsets[0] = self.start - self.base[0]
        self.offsets[1:] = np.clip(
            observer.gates() - GATES, [-0.255, -0.255, -0.18], [0.255, 0.255, 0.18]
        )
        pts = self.base + self.warp @ self.offsets
        if self.takeoff:
            # The measured liftoff altitude belongs to the first knot only.
            # Its upward velocity will carry the vehicle to the next one.
            pts[1:, 2] -= self.warp[1:, 0] * self.offsets[0, 2]
        if self.cfg.get("align_first", False):
            # Steeper first apertures need a longer diagonal entry. Keep
            # the approach on the inside of the first pole.
            rise = np.clip(0.048 - 0.15 * observer.x[27] - 0.065 * self.offsets[1, 1], 0.017, 0.086)
            pts[2:6, 1] += rise * np.array([0.28, 0.94, 0.90, 0.28])
            pts[5, 2] -= 0.009
        # Bend the immediate exit around the far corner of the third frame.
        angle = np.clip(observer.x[33], -0.225, 0.225)
        c, s = cos(angle), sin(angle)
        pts[self.turn, :2] += (self.base[self.turn, :2] - GATES[2, :2]) @ np.array(
            [[c - 1, s], [-s, c - 1]]
        )
        if self.cfg.get("align_last", False):
            # Approach the final aperture nearer to its measured normal.
            # The penultimate bend still has to skirt the fourth pole.
            dy = np.clip(observer.x[36], -0.20, 0.20)
            pts[27, 1] += 0.045 - 0.20 * dy
            pts[28, 1] += 0.048 - 0.17 * dy
            pts[29, 1] += 0.014
            pts[30, 1] -= 0.168 - 0.24 * dy
        if self.cfg.get("outside", False):
            self.outside_corner(pts, observer)
        if self.cfg.get("choose_turn", False):
            self.last_corner(pts, observer)
        self.step += 1
        self.points = self.smooth @ pts
        self.points = np.vstack((self.points + self.trim[:, None] * self.v0, self.v0))
        if self.step % 3 == 1:
            self.bend(self.points, observer.poles())
        self.points[: len(pts)] += self.extra

    def at(self, t):
        pos = self.weights(t) @ self.points
        vel = self.weights(t, 1) @ self.points
        acc = self.weights(t, 2) @ self.points
        return pos, vel, acc

    def aim(self, t):
        return float(self.yaw(min(t, self.clock[-1])))
