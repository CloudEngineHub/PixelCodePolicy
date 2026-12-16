"""Public race geometry. Coordinates are metres in a map with an uncertain origin."""

from math import cos, sin, sqrt

import numpy as np

DT = 0.02
F = 171.378
C = np.array([159.5, 119.5])
# World from camera = world from body times this matrix
BC = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
OFFSET = np.array([0.03, 0.0, 0.0])
GATES = np.array([[0.50, 0.25, 0.70], [1.05, 0.75, 1.2], [-1.0, -0.25, 0.70], [0.0, -0.75, 1.20]])
YAW = np.array([-0.78, 2.35, 3.14, 0.0])
POLES = np.array([[0.0, 0.75], [1.0, 0.25], [-1.5, -0.25], [-0.5, -0.75]])
START = np.array([-1.5, 0.75, 0.02])
SQUARE = np.array([[0.0, 0.2, 0.2], [0.0, -0.2, 0.2], [0.0, -0.2, -0.2], [0.0, 0.2, -0.2]])
Z = np.array([0.0, 0.0, 1.0])


def rot(a, b, c):
    u, v = sin(a), cos(a)
    s, t = sin(b), cos(b)
    y, x = sin(c), cos(c)
    return np.array(
        [
            [x * t, x * s * u - y * v, x * s * v + y * u],
            [y * t, y * s * u + x * v, y * s * v - x * u],
            [-s, t * u, t * v],
        ]
    )


def rz(a):
    c, s = cos(a), sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def crossmat(a):
    x, y, z = a
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def expmat(w):
    x, y, z = w
    a = sqrt(x * x + y * y + z * z)
    A = crossmat(w)
    if a < 1e-5:
        return np.eye(3) + A + 0.5 * (A @ A)
    return np.eye(3) + (sin(a) / a) * A + ((1 - cos(a)) / (a * a)) * (A @ A)


def vee(A):
    return 0.5 * np.array([A[2, 1] - A[1, 2], A[0, 2] - A[2, 0], A[1, 0] - A[0, 1]])


def project(points):
    return C + F * points[..., :2] / np.maximum(points[..., 2:3], 0.03)
