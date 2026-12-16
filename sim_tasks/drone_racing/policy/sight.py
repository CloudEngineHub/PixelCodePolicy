"""Geometric camera front end. Fit an opening, including clipped openings, directly in camera axes."""

from math import sqrt

import cv2
import numpy as np

from geom import SQUARE, C, F, expmat, project


# Constant aircraft outline in sensor coordinates, obtained from the repeated silhouettes.
def exclusion():
    out = np.zeros((240, 320), np.uint8)
    for poly in (
        [[0, 49], [72, 46], [87, 47], [92, 57], [90, 81], [70, 85], [0, 84]],
        [[18, 45], [49, 39], [49, 53], [18, 52]],
    ):
        p = np.array(poly, dtype=np.int32)
        cv2.fillPoly(out, [p], 255)
        p[:, 0] = 319 - p[:, 0]
        cv2.fillPoly(out, [p], 255)
    return out


BODY = exclusion()
BAD = cv2.dilate(BODY, np.ones((5, 5), np.uint8))
BAD[:3] = 255
BAD[-3:] = 255
BAD[:, :3] = 255
BAD[:, -3:] = 255
K3 = np.ones((3, 3), np.uint8)
K5 = np.ones((5, 5), np.uint8)
NEXT = [1, 2, 3, 0]
INTRINSIC = np.array([[F, 0.0, C[0]], [0.0, F, C[1]], [0.0, 0.0, 1.0]])


def masks(rgb):
    r, g, b = cv2.split(rgb)
    green = cv2.bitwise_and(
        cv2.compare(cv2.subtract(g, b), 25, cv2.CMP_GT), cv2.compare(cv2.subtract(g, r), 7, cv2.CMP_GT)
    )
    brown = cv2.bitwise_and(
        cv2.compare(cv2.subtract(r, g), 9, cv2.CMP_GT), cv2.compare(cv2.subtract(g, b), 8, cv2.CMP_GT)
    )
    # The cylindrical obstacles have g/r about .905, the rectangular supports about .83.
    chroma = cv2.absdiff(g, cv2.convertScaleAbs(r, alpha=0.905))
    brown = cv2.bitwise_and(brown, cv2.compare(chroma, 5, cv2.CMP_LE))
    # White logos on the banner belong to its material. Avoid connecting a nearby pole to it.
    white = cv2.inRange(rgb, (141, 141, 130), (255, 255, 255))
    light = cv2.bitwise_and(white, cv2.compare(cv2.subtract(r, b), 18, cv2.CMP_LT))
    panel = cv2.bitwise_or(green, cv2.bitwise_and(light, cv2.dilate(green, K5)))
    panel = cv2.morphologyEx(panel, cv2.MORPH_CLOSE, K3)
    return panel, brown


def upright_lines(brown):
    """Centre, unit line normal and apparent width of unobscured vertical segments."""
    out = []
    for cnt in cv2.findContours(brown, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        if len(cnt) < 52:
            continue
        pts = cnt.reshape(-1, 2).astype(float)
        c, axes, var = cv2.PCACompute2(pts, mean=None)
        along, side = ((pts - c) @ axes.T).T
        length = np.ptp(along)
        if length < 27 or length < 4.6 * np.ptp(side):
            continue
        inside = (along > along.min() + 3) & (along < along.max() - 3)
        if inside.sum() < 30:
            continue
        side = side[inside]
        left = side[side < 0]
        right = side[side >= 0]
        if min(len(left), len(right)) < 8:
            continue
        width = right.mean() - left.mean() + max(abs(axes[0]))
        if width < 1.3 or max(left.std(), right.std()) > max(0.92, 0.17 * width):
            continue
        mid = c[0] + 0.5 * (left.mean() + right.mean()) * axes[1]
        if not (3 < mid[0] < 316 and 3 < mid[1] < 236):
            continue
        out.append((mid, axes[1], width, length))
    return out


class Opening:
    __slots__ = ("area", "bound", "claimed", "hidden", "idx", "mu", "xy")

    def __init__(self, xy, mu, area, hidden, bound, idx):
        self.xy = xy
        self.mu = mu
        self.area = area
        self.hidden = hidden
        self.bound = bound
        self.claimed = False
        self.idx = idx


def openings(panel):
    # Close apertures against the known imager/vehicle occluders. Samples on those artificial
    # boundaries are deleted before fitting. No texture, floor features or pixel patches kept.
    m = cv2.bitwise_or(panel, BODY)
    m[:1] = 255
    m[-1:] = 255
    m[:, :1] = 255
    m[:, -1:] = 255
    out = []
    for contour in cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
        if len(contour) < 36:
            continue
        area = cv2.contourArea(contour, oriented=True)
        if area < 130 or area > 49000:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if min(w, h) < 6 or area < 0.2 * w * h:
            continue
        p = contour[:, 0, :]
        use = BAD[p[:, 1], p[:, 0]] == 0
        if use.sum() < 28:
            continue
        # A hole contour follows the first solid pixels. Move it half a pixel into the aperture.
        q = p.astype(float)
        tangent = np.roll(q, -3, axis=0) - np.roll(q, 3, axis=0)
        normal = tangent[:, ::-1] * [-1.0, 1.0]
        q += normal * (0.5 / np.sqrt((normal * normal).sum(1) + 1e-8))[:, None]
        vis = q[use]
        if len(vis) > 172:
            vis = vis[np.linspace(0, len(vis) - 1, 172).astype(int)]
        mm = cv2.moments(contour)
        mu = np.array([mm["m10"], mm["m01"]]) / mm["m00"]
        out.append(Opening(vis, mu, area, not use.all(), (x, y, w, h), len(out)))
    return out


def projected_square(t, R):
    q = SQUARE @ R.T + t
    if q[:, 2].min() < 0.09:
        return None
    u = project(q)
    if u[:, 0].max() < 0 or u[:, 0].min() > 319 or u[:, 1].max() < 0 or u[:, 1].min() > 239:
        return None
    area = 0.5 * abs(
        (u[2, 0] - u[0, 0]) * (u[3, 1] - u[1, 1]) - (u[2, 1] - u[0, 1]) * (u[3, 0] - u[1, 0])
    )
    if area < 66:
        return None
    return u, area


def associate(holes, t, R, sigma):
    guess = projected_square(t, R)
    if guess is None:
        return None
    uv, area = guess
    center = uv.mean(0)
    visible_center = np.clip(uv, [1.0, 1.0], [318.0, 238.0]).mean(0)
    best = 14.0
    pair = None
    for q in holes:
        if q.claimed or q.area > area * 4.8 or q.area < area * 0.075:
            continue
        dc = q.mu - (visible_center if q.hidden else center)
        width = 3.0 + F * (0.034 + sigma) / t[2] + (0.11 * sqrt(area) if q.hidden else 0)
        scale = np.log(q.area / area)
        score = (dc @ dc) / (width * width) + (scale / (0.97 if q.hidden else 0.53)) ** 2
        if score < best:
            best = score
            pair = q, area
    return pair


def first_view(hole, t, R):
    """Start a foreshortened opening from its corners.

    A narrow image can indicate either range or viewing angle. The near and
    far vertical sides have unequal projected lengths, resolving much of that
    ambiguity before the point-to-edge fit. The projected nominal square
    supplies corner order and the tie-breaker between planar solutions.
    """
    if hole.hidden or min(hole.bound[2:]) < 9:
        return None
    expected = project(t + SQUARE @ R.T)
    contour = hole.xy.astype(np.float32)
    for tol in (1.05, 1.45, 1.95, 2.65, 3.4, 4.1):
        p = cv2.approxPolyDP(contour, tol, True)[:, 0, :]
        if len(p) < 4:
            return None
        if len(p) == 4:
            break
    if len(p) != 4 or not cv2.isContourConvex(p):
        return None
    seq = np.arange(4)
    shifts = seq[:, None] + seq
    choices = p[np.vstack((shifts, shifts[:, ::-1])) % 4]
    corners = choices[np.sum((choices - expected) ** 2, axis=(1, 2)).argmin()]
    _, rr, tt, errors = cv2.solvePnPGeneric(
        SQUARE, corners.astype(float), INTRINSIC, None, flags=cv2.SOLVEPNP_IPPE
    )
    best = 0.52
    pair = None
    for k, vector in enumerate(rr):
        Q = cv2.Rodrigues(vector)[0]
        guess = tt[k].ravel()
        score = np.linalg.norm(guess - t) + 0.21 * np.linalg.norm(Q - R) + 0.024 * float(errors[k, 0])
        if score < best and guess[2] > 0.15:
            pair = guess, Q
            best = score
    return pair


def fit_opening(hole, t0, R0, area, iterations=5):
    """Robust metric rectangular fit. Derivatives are analytic for each line's normal displacement."""
    x = hole.xy
    t = t0.copy()
    if not hole.hidden:
        scale = min(1.35, max(0.68, sqrt(area / hole.area)))
        t *= scale
        bias = project(SQUARE @ R0.T + t).mean(0) - project(t)
        t[:2] = (hole.mu - C - bias) * t[2] / F
    R = R0
    angles = np.zeros(3)
    # Small orientation prior prevents the two near-fronto-parallel solutions from exchanging.
    prior = np.array([2.0, 2.0, 1.0, 32.0, 32.0, 32.0])
    for it in range(iterations):
        offset = SQUARE @ R.T
        q = offset + t
        if q[:, 2].min() < 0.10:
            return None
        fac = F / q[:, 2]
        uv = q[:, :2] * fac[:, None] + C
        edge = uv[NEXT] - uv
        norm2 = (edge * edge).sum(1) + 1e-6
        # Distances to the finite edges, grouped by the closest segment.
        n = edge[:, ::-1] * np.array([-1.0, 1.0]) / np.sqrt(norm2[:, None])
        off = (uv * n).sum(1)
        d = x @ n.T - off
        r = (x @ edge.T - (uv * edge).sum(1)) / norm2
        dist2 = d * d + np.maximum(np.abs(r - 0.5) - 0.5, 0) ** 2 * norm2
        j = np.argmin(dist2, axis=1)
        ii = np.arange(len(j))
        f = np.clip(r[ii, j], 0, 1)[:, None]
        b = d[ii, j]
        # The distance derivative is a perspective-weighted blend of the endpoint derivatives.
        a = (1 - f) * fac[j, None]
        c = f * fac[NEXT][j, None]
        dp = n[j] * (a + c)
        dz = -((a * (off[j, None] - n[j] @ C[:, None])) + c * (off[j, None] - n[j] @ C[:, None])) / F
        dt = np.column_stack((dp, dz))
        woff = (a * offset[j] + c * offset[NEXT][j]) / (a + c)
        dr = np.cross(woff, dt)
        J = np.column_stack((dt, dr))
        s = 3.5 if it < 2 else 1.3
        robust = 1.0 / (1.0 + dist2[ii, j] / (s * s))
        WJ = J.T * robust
        M = WJ @ J
        rhs = WJ @ b
        M.flat[::7] += prior
        rhs[3:] -= prior[3:] * angles
        try:
            step = np.linalg.solve(M, rhs)
        except np.linalg.LinAlgError:
            return None
        t += np.clip(step[:3], -0.16, 0.16)
        change = np.clip(step[3:], -0.14, 0.14)
        angles += change
        R = expmat(change) @ R
        if it >= 2 and step @ step < 1e-7:
            break
    threshold = max(1.6, 0.012 * sqrt(area))
    good = dist2[ii, j] < threshold**2
    sides = np.bincount(j[good], minlength=4)
    support = (sides >= 4).sum()
    if support < 3 or good.sum() < 0.59 * len(x):
        return None
    rms = sqrt((b[good] @ b[good]) / good.sum())
    if rms > 0.9 or np.linalg.norm(angles) > 0.59 or t[2] < 0.18:
        return None
    if support == 3 and (not hole.hidden or good.sum() < 42):
        return None
    # Report fit covariance in camera coordinates for the fusion stage.
    P = np.linalg.inv(M)
    return t, R, P, rms, int(support), float(good.mean())


# Cross-sections of the coloured face. The 0.30 m outer half-width refers to
# the visible green material rather than the mechanical extent of the frame.
_face = np.concatenate((SQUARE, SQUARE * 1.5))
_along = np.concatenate((SQUARE[NEXT] - SQUARE, (SQUARE[NEXT] - SQUARE) * 1.5))
_samples = 18
_frac = np.linspace(0.075, 0.925, _samples)[None, :, None]
_test = (_face[:, None, :] + _frac * _along[:, None, :]).reshape(-1, 3)
_offsets = np.arange(-42, 43, dtype=np.float32)
_sign = np.repeat([-1.0] * 4 + [1.0] * 4, _samples)


def bar_edges(panel, t, R):
    """Local edge displacement when a complete aperture cannot be recovered.

    Look for an entering green transition on predicted edge normals. Each
    visible line contributes at most two independent scalar constraints.
    """
    face = float(t @ R[:, 0])
    if abs(face) < 0.14 or t[2] < 0.19 or t[2] > 1.45:
        return None
    arm = _test @ R.T
    q = arm + t
    uv0 = q[:, :2] / np.maximum(0.11, q[:, 2:3])
    uv = uv0 * F + C
    visible = (
        (q[:, 2] > 0.15) & (uv[:, 0] > -15) & (uv[:, 0] < 335) & (uv[:, 1] > -15) & (uv[:, 1] < 255)
    )
    ix = np.flatnonzero(visible)
    if len(ix) < 10:
        return None
    line = ix // _samples
    tangent = (_along @ R.T)[line]
    v = tangent[:, :2] - tangent[:, 2:3] * uv0[ix]
    n = np.column_stack((-v[:, 1], v[:, 0]))
    n *= ((_sign[ix] if face > 0 else -_sign[ix]) / np.sqrt((n * n).sum(1) + 1e-9))[:, None]
    # Sampling along the normal gives a signed subpixel displacement.
    grid = (
        uv[ix, None, :].astype(np.float32) + n[:, None, :].astype(np.float32) * _offsets[None, :, None]
    )
    stripes = cv2.remap(panel, grid, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    event = (
        (stripes[:, 2:-3] < 128)
        & (stripes[:, 3:-2] >= 128)
        & (stripes[:, :-5] < 48)
        & (stripes[:, 5:] > 207)
    )
    a, b = np.nonzero(event)
    if len(a) < 10:
        return None
    b += 2
    # Exclude transitions into the fixed guard silhouette or the image border.
    xy = np.rint(grid[a, b]).astype(np.int32)
    ok = BAD[np.clip(xy[:, 1], 0, 239), np.clip(xy[:, 0], 0, 319)] == 0
    a, b = a[ok], b[ok]
    lower = stripes[a, b].astype(float)
    d = _offsets[b] + (127.5 - lower) / (stripes[a, b + 1] - lower)
    # One transition per normal, the closest with the requested colour ordering.
    best = np.full(len(ix), 100.0)
    np.minimum.at(best, a, abs(d))
    take = (abs(d) == best[a]) & (abs(d) * q[ix[a], 2] < F * 0.129)
    a, d = a[take], d[take]
    if len(a) < 10:
        return None
    p = ix[a]
    sections = line[a]
    y = d * q[p, 2] / F
    Jt = np.column_stack((n[a], -(n[a] * uv0[p]).sum(1)))
    J = np.column_stack((Jt, np.cross(arm[p], Jt)))
    rows = []
    groups = []
    for side in np.unique(sections):
        sel = np.flatnonzero(sections == side)
        if len(sel) < 5:
            continue
        # A small orientation error produces a slope along a segment. Reject
        # isolated responses before making one or two local constraints.
        x = (p[sel] % _samples) / _samples
        dx = x - x.mean()
        slope = np.clip(dx @ y[sel] / max(0.03, dx @ dx), -0.115, 0.115)
        r = y[sel] - slope * dx
        keep = sel[abs(r - np.median(r)) < 0.013]
        if len(keep) < 5 or np.ptp(p[keep]) < 4:
            continue
        groups.append(int(side))
        for block in [keep] if len(keep) < 12 else np.array_split(keep, 2):
            rows.append((np.mean(J[block], axis=0), float(np.mean(y[block]))))
    if len(groups) < 2:
        return None
    return np.array([a for a, _ in rows]), np.array([b for _, b in rows]), groups
