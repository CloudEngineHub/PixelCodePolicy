"""Causal observer for RGB gate racing.

The filter carries cross-covariances between the vehicle, all gates, uprights
and an attitude correction. Camera observations can correct the heading model.
"""

from math import exp, sqrt

import numpy as np

import sight
from geom import (
    BC,
    DT,
    GATES,
    OFFSET,
    POLES,
    START,
    YAW,
    C,
    F,
    Z,
    crossmat,
    expmat,
    rot,
    rz,
    vee,
)

# State layout. All 45 components are estimates. The first 13 propagate
# from the command sent at the preceding image. The remaining 32 describe
# the fixed but initially uncertain geometry, updated from this flight.
# [0:3] vehicle position in the nominal frame, [3:6] velocity, [6:9] bias
# in acceleration, [9] thrust scale, [10:13] small orientation correction,
# [13:25] aperture centres, [25:37] rotation offsets, [37:45] pole centres.
N = 45
I3 = np.eye(3)
G0 = 13
O0 = 25
B0 = 37
DG = [slice(G0 + 3 * i, G0 + 3 * i + 3) for i in range(4)]
DO = [slice(O0 + 3 * i, O0 + 3 * i + 3) for i in range(4)]
DB = [slice(B0 + 2 * i, B0 + 2 * i + 2) for i in range(4)]
NOM = [rz(y) for y in YAW]
POS = slice(0, 3)
VEL = slice(3, 6)
ACC = slice(6, 9)
ANG = slice(10, 13)
H_GATE = np.zeros((4, 6, N))
for i in range(4):
    H_GATE[i, :3, POS] = -I3
    H_GATE[i, :3, DG[i]] = I3
    H_GATE[i, 3:, ANG] = -I3
    H_GATE[i, 3:, DO[i]] = I3


class Observer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.x = np.zeros(N)
        self.x[:3] = START
        self.x[9] = 1.0
        self.x[G0:O0] = GATES.ravel()
        self.x[B0:] = POLES.ravel()
        self.deviation = np.r_[
            0.068,
            0.068,
            0.009,
            0.02,
            0.02,
            0.02,
            0.14,
            0.14,
            0.12,
            0.070,
            0.059,
            0.059,
            0.059,
            np.tile([0.09, 0.09, 0.059], 4),
            np.tile([0.037, 0.068, 0.132], 4),
            np.full(8, 0.09),
        ]
        self.P = np.diag(self.deviation**2)
        self.nominal_mass = cfg["mass"]
        self.thrust = 0.0
        self.acc = np.zeros(3)
        self.tilt_taps = np.array(cfg["tilt"])
        self.history = np.zeros((len(self.tilt_taps), 3))
        self.dyaw = 0.0
        self.psi_pole = 1 - exp(-2.0 / cfg["yaw_tau"])
        self.rpy = np.zeros(3)
        self.base_R = I3.copy()
        self.R = I3.copy()
        self.lifted = False
        self.count = np.zeros(4, int)
        self.last = np.full(4, -10000, int)
        self.npole = np.zeros(4, int)
        self.nedges = np.zeros(4, int)
        self.pending = [None] * 4
        self.recovered = np.zeros(4, int)
        self.lastpole = np.full(4, -10000, int)
        self.k = 0
        self.links = []
        self.visible = 0

    def gates(self):
        return self.x[G0:O0].reshape(4, 3)

    def gate_R(self, i):
        return expmat(self.x[DO[i]]) @ NOM[i]

    def poles(self):
        return self.x[B0:].reshape(4, 2)

    def relative_cov(self, i):
        g = DG[i]
        return self.P[g, g] + self.P[POS, POS] - self.P[g, POS] - self.P[POS, g]

    def predict(self, u):
        """Apply a latent tilt response, heading lag and thrust lag for one step."""
        self.k += 1
        q = self.x
        self.history[1:] = self.history[:-1]
        self.history[0] = u[:3]
        roll, pitch = self.tilt_taps @ self.history[:, :2]
        # Two first-order stages for the slower absolute-heading servo.
        self.dyaw += self.psi_pole * (u[2] - self.dyaw)
        psi = self.rpy[2] + self.psi_pole * (self.dyaw - self.rpy[2])
        tilt_change = abs(roll - self.rpy[0]) + abs(pitch - self.rpy[1])
        yaw_change = abs(psi - self.rpy[2])
        self.rpy[:] = roll, pitch, psi
        self.base_R = rot(roll, pitch, psi)
        fade = np.array([0.82, 0.82, 0.947])
        if self.k < 12:
            fade[:] = 0.87
        q[ANG] *= fade
        R = expmat(q[ANG]) @ self.base_R
        old = self.thrust
        self.thrust += (u[3] - old) * self.cfg["thrust_rate"]
        direction = 0.5 * (self.R[:, 2] + R[:, 2])
        a1 = 0.5 * (self.thrust + old) / self.nominal_mass * direction
        self.R = R
        drag = self.cfg["drag"]
        lift = q[9] * a1
        self.acc = lift + q[ACC] - 9.81 * Z - drag * q[VEL]
        if not self.lifted and self.acc[2] > 0.05:
            self.lifted = True
        A = np.eye(13)
        A[ANG, ANG] = np.diag(fade)
        if self.lifted:
            q[POS] += DT * (q[VEL] + (0.5 * DT) * self.acc)
            q[VEL] += DT * self.acc
            da = np.zeros((3, 13))
            da[:, VEL] = -drag * I3
            da[:, ACC] = I3
            da[:, 9] = a1
            da[:, ANG] = -crossmat(lift)
            A[POS, VEL] = DT * I3
            A[POS] += (0.5 * DT * DT) * da
            A[VEL] += DT * da
        else:
            self.acc[:] = 0
        # Static landmarks keep their covariance block. Only the first thirteen states propagate.
        P = self.P
        P[:13, :] = A @ P[:13, :]
        P[:, :13] = P[:, :13] @ A.T
        an = 0.37 + 0.65 * min(1.0, abs(roll) + abs(pitch))
        o = 0.0028 + 0.080 * tilt_change + 0.026 * yaw_change
        y = 0.0016 + 0.13 * yaw_change + 0.022 * tilt_change
        noise = np.array(
            [0.0001] * 3 + [an * DT, an * DT, 0.8 * an * DT] + [0.012, 0.012, 0.012, 0.0012, o, o, y]
        )
        P[:13, :13].flat[::14] += noise**2
        P[G0:O0, G0:O0].flat[::13] += 0.00032**2
        P[O0:B0, O0:B0].flat[::13] += 0.00065**2
        P[B0:, B0:].flat[::9] += 0.00023**2

    def _update(self, H, residual, V, cutoff):
        """Gate a visual residual by its Mahalanobis distance before correcting the map."""
        U = self.P @ H.T
        S = H @ U + V
        Sinv = np.linalg.inv(S)
        cost = float(residual @ Sinv @ residual)
        if cost > cutoff:
            return cost, False
        if cost > cutoff * 0.36:
            S = S + (cost / (cutoff * 0.36) - 1) * V
            Sinv = np.linalg.inv(S)
        K = U @ Sinv
        if not self.cfg.get("visual_heading", True):
            K[12, :] = 0.0
            # Joseph form when the yaw gain is disabled for the ablation.
            self.P += K @ S @ K.T - U @ K.T
        self.x += K @ residual
        self.P -= K @ U.T
        self.P = 0.5 * (self.P + self.P.T)
        self.x[9] = min(1.16, max(0.855, self.x[9]))
        self.R = expmat(self.x[ANG]) @ self.base_R
        return cost, True

    def gate_update(self, i, hole, fit):
        t, R, P, rms, support, ratio = fit
        cam = self.R @ BC
        measured = cam @ t + self.R @ OFFSET
        expected = self.x[DG[i]] - self.x[POS]
        angle = vee(cam @ R @ self.gate_R(i).T)
        innov = np.concatenate((measured - expected, angle))
        # Bounds by the published layout prior prevent swaps between similar openings.
        if (
            np.max(np.abs(measured + self.x[POS] - GATES[i])) > self.cfg.get("max_map_error", 0.42)
            or np.max(np.abs(angle)) > 0.51
        ):
            return False, 999.0
        d = sqrt(float(t @ t))
        if self.cfg.get("initial_window", False) and self.count[i] < 2:
            # At first sight a nearly edge-on aperture can yield a persuasive
            # fit with an implausible depth. Wait for a less ambiguous view.
            offset = measured + self.x[POS] - GATES[i]
            cosine = 0.063 if i == 2 and self.cfg.get("corners") else 0.18
            if (
                np.max(abs(offset[:2])) > 0.255
                or abs(offset[2]) > 0.195
                or abs(t @ R[:, 0]) < cosine * d
            ):
                return False, 998.0
        V = np.zeros((6, 6))
        V[:3, :3] = V[3:, 3:] = cam
        scale = (
            1 + (0.65 if hole.hidden else 0) + (0.75 if support < 4 else 0) + max(0, rms - 0.45) * 1.6
        )
        V = (V @ P @ V.T) * (1.5 * scale) ** 2
        sl = (0.004 + 0.004 * d) * scale
        sr = (0.005 + 0.008 * d * d) * scale
        V[:3, :3] += I3 * sl**2 + np.outer(measured, measured) * ((sr**2 - sl**2) / (d * d))
        V[3:, 3:] += I3 * ((0.012 + 0.008 * d) * scale) ** 2
        H = H_GATE[i].copy()
        H[:3, ANG] = crossmat(expected)
        # A foreshortened aperture can have an ambiguous normal. In such cases
        # retain the centre and downweight orientation, which is less observable.
        if np.linalg.norm(angle) > 0.20:
            V[3:, 3:] += I3 * 0.14**2
        cost, ok = self._update(H, innov, V, 40.0 if self.count[i] < 3 else 26.0)
        if (
            not ok
            and self.cfg.get("recover", False)
            and self.count[i] >= 2
            and support == 4
            and ratio > 0.79
            and rms < 0.65
            and cost < 170.0
        ):
            # Wait for three successive views of the aperture with approximately
            # the same signed prediction error before overriding old estimates.
            prior = self.pending[i]
            consistent = (
                prior is not None
                and self.k - prior[0] <= 2
                and np.linalg.norm(innov[:3] - prior[1][:3]) < 0.049
                and np.linalg.norm(innov[3:] - prior[1][3:]) < 0.18
            )
            n = prior[2] + 1 if consistent else 1
            self.pending[i] = (self.k, innov, n)
            if n >= 3:
                # If this is the only landmark in sight, allow position
                # and velocity to change together after a blind manoeuvre.
                # Otherwise relax the map of the suspect landmark.
                saved = self.P.copy()
                if self.k - max(self.last) >= 6 and self.count[i] >= 8:
                    gap = self.k - self.last[i]
                    B = np.zeros((N, 3))
                    B[POS] = I3 * min(0.17, 0.056 + 0.003 * gap)
                    B[VEL] = B[POS] * min(2.5, 58.0 / gap)
                    self.P += B @ B.T
                else:
                    self.P[DG[i], DG[i]] += I3 * 0.064**2
                    self.P[DO[i], DO[i]] += I3 * 0.060**2
                cost, ok = self._update(H, innov, V * 1.4, 30.0)
                if ok:
                    self.recovered[i] += 1
                else:
                    self.P = saved
        if ok:
            self.pending[i] = None
            self.count[i] += 1
            self.last[i] = self.k
        return ok, cost

    def pole_updates(self, brown):
        # Bearings triangulate each pole over time. Width supplies a noisy range prior.
        used = set()
        for mid, normal, width, length in sight.upright_lines(brown):
            wc = self.R @ BC
            r = np.array([(mid[0] - C[0]) / F, (mid[1] - C[1]) / F, 1.0])
            ray = wc @ r
            rho = sqrt(float(ray[:2] @ ray[:2]))
            if rho < 0.55:
                continue
            ray /= rho
            side = np.array([-ray[1], ray[0], 0.0])
            # The viewing plane of any true upright contains the world vertical.
            n = wc @ np.array([normal[0], normal[1], -normal @ r[:2]])
            n /= np.linalg.norm(n)
            if abs(n[2]) > 0.085:
                continue
            angular = abs(float(side @ wc[:, :2] @ normal)) / (F * rho)
            radius = 0.03 / max(0.005, angular * width)
            center = self.x[POS] + self.R @ OFFSET
            v = self.poles() - center[:2]
            dist = v @ ray[:2]
            shift = v @ side[:2]
            sig = 0.18 + 1.1 / width
            costs = (shift / (0.065 + 0.035 * np.maximum(0, dist))) ** 2 + (
                (dist - radius) / (0.05 + sig * radius)
            ) ** 2
            costs[dist < 0.08] = 1e4
            i = int(costs.argmin())
            if (
                i in used
                or costs[i] > 7.0
                or abs(shift[i]) > 0.35
                or abs(radius - dist[i]) > 0.35 + 0.42 * dist[i]
            ):
                continue
            # Do not force an identity if the projected supports nearly coincide.
            if np.partition(costs, 1)[1] < costs[i] + 1.4:
                continue
            h = center[2] + dist[i] * ray[2]
            if h < -0.15 or h > 1.74:
                continue
            used.add(i)
            H = np.zeros((2, N))
            H[0, POS] = -side
            H[0, DB[i]] = side[:2]
            H[0, ANG] = side @ crossmat(dist[i] * ray + self.R @ OFFSET)
            H[1, POS] = -ray * np.array([1.0, 1.0, 0.0])
            H[1, DB[i]] = ray[:2]
            H[1, ANG] = ray @ crossmat(self.R @ OFFSET)
            sa = 0.004 + 0.004 * dist[i]
            sb = 0.025 + (0.065 + 0.55 / width) * dist[i]
            V = np.diag([sa**2, sb**2])
            # Angle and width are already used to choose an association. Gate residuals again.
            cost, ok = self._update(H, np.array([-shift[i], radius - dist[i]]), V, 20.0)
            if ok:
                self.npole[i] += 1
                self.lastpole[i] = self.k
            if ok and length >= 65 and abs(n[2]) < 0.05:
                # Even a single vertical line constrains a roll/pitch combination.
                H = np.zeros((1, N))
                H[0, ANG] = [n[1], -n[0], 0.0]
                self._update(H, np.array([-n[2]]), np.array([[(0.004 + 1.2 / length) ** 2]]), 10.0)

    def edge_update(self, panel, i):
        if self.k - self.last[i] <= self.cfg.get("edge_delay", 0) or self.count[i] < 2:
            return
        cam = self.R @ BC
        rel = self.gates()[i] - self.x[POS]
        t = cam.T @ rel - BC.T @ OFFSET
        R = cam.T @ self.gate_R(i)
        result = sight.bar_edges(panel, t, R)
        if result is None:
            return
        J, r, sides = result
        # Displacements use metres at each sample's depth. Camera rotation
        # changes both the direction to the centre and the projected edges.
        linear = H_GATE[i].copy()
        linear[:3, ANG] = crossmat(rel)
        J[:, :3] = J[:, :3] @ cam.T
        J[:, 3:] = J[:, 3:] @ cam.T
        H = J @ linear
        noise = self.cfg.get("edge_noise", 0.010) + 0.004 * t[2]
        cost, ok = self._update(H, r, np.eye(len(r)) * noise**2, 12.0 + 3.0 * len(r))
        if ok:
            self.nedges[i] += 1
        self.links.append((i, "edge" if ok else "outlier", round(float(cost), 2), sides))

    def observe(self, rgb, target=0):
        """Predict camera projections, then use only geometrically consistent sightings."""
        if target >= 2 and self.cfg.get("corner_yaw"):
            self.psi_pole = 1 - exp(-2.0 / self.cfg["corner_yaw"])
        self.links = []
        self.visible = 0
        if rgb is None:
            return
        panel, brown = sight.masks(rgb)
        holes = sight.openings(panel)
        if holes:
            ranks = []
            for i in range(4):
                guess = self.gates()[i] - self.x[POS]
                depth = float(guess @ self.R[:, 0])
                if depth < 0.23:
                    continue
                dist2 = guess @ guess
                rank = dist2 * (0.44 if target == i else 1.0)
                ranks.append((rank, i))
            tries = 0
            for _, i in sorted(ranks):
                cam = self.R @ BC
                rel = self.gates()[i] - self.x[POS]
                t = cam.T @ rel - BC.T @ OFFSET
                R = cam.T @ self.gate_R(i)
                Q = self.relative_cov(i)
                sigma = min(
                    0.26,
                    sqrt(
                        max(0.0002, float(Q.trace()) / 3.0 + (self.P[ANG, ANG].trace() / 3.0) * (t @ t))
                    ),
                )
                pair = sight.associate(holes, t, R, sigma)
                if pair is None:
                    continue
                hole, area = pair
                tries += 1
                self.visible += 1
                if i in self.cfg.get("corners", []) and self.count[i] < 3:
                    pair = sight.first_view(hole, t, R)
                    if pair is not None:
                        t, R = pair
                        area = hole.area
                a = sight.fit_opening(hole, t, R, area)
                if a is None:
                    self.links.append((i, "shape"))
                else:
                    ok, cost = self.gate_update(i, hole, a)
                    self.links.append(
                        (
                            i,
                            "ok" if ok else "innovation",
                            round(float(cost), 2),
                            int(a[4]),
                            round(a[3], 2),
                            [round(float(v), 4) for v in a[0]],
                        )
                    )
                    if ok:
                        hole.claimed = True
                if tries >= self.cfg.get("max_fits", 3):
                    break
        if target in self.cfg.get("edge_gates", []):
            self.edge_update(panel, target)
        if self.cfg.get("poles", True):
            self.pole_updates(brown)

    def info(self):
        state = dict(
            pos=self.x[POS].round(4).tolist(),
            vel=self.x[VEL].round(4).tolist(),
            attitude=(self.rpy + self.x[ANG]).round(4).tolist(),
            corrections=self.x[ANG].round(4).tolist(),
            bias=self.x[ACC].round(3).tolist(),
            mass_ratio=round(float(self.x[9]), 4),
            sigmas=np.sqrt(np.maximum(0, self.P.diagonal()[:13])).round(4).tolist(),
            gates=self.gates().round(4).tolist(),
            fixes=self.count.tolist(),
            meas=self.links,
            poles=self.poles().round(3).tolist(),
            pole_fixes=self.npole.tolist(),
            edges=self.nedges.tolist(),
            gate_rot=self.x[O0:B0].reshape(4, 3).round(4).tolist(),
        )
        if self.cfg.get("recover"):
            state["recovered"] = self.recovered.tolist()
        return state
