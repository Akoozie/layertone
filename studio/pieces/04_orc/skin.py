"""Vertex-colour multipliers painted on the skin (1 = base skin colour from the shader)."""
import numpy as np

from pose import J


def _g(P, c, r):
    return np.exp(-np.sum((P - np.asarray(c)) ** 2, 1) / (r * r))


def _tint(w, col):
    return 1 - w[:, None] * (1 - np.asarray(col)[None, :])


def head_colors(P):
    L = P - J["head"]
    C = np.ones((len(P), 3))
    lips = _g(L * (1, 1.6, 2.2), (0, -0.124 * 1.6, -0.106 * 2.2), 0.05) + 0.6 * _g(L * (1, 1.6, 2.6), (0, -0.117 * 1.6, -0.093 * 2.6), 0.05)
    C *= _tint(np.clip(lips, 0, 0.75), (0.85, 0.62, 0.52))
    for s in (-1, 1):
        C *= _tint(0.35 * _g(L, (s * 0.037, -0.1, -0.02), 0.02), (0.6, 0.55, 0.5))       # around the eyes
        C *= _tint(0.25 * _g(L, (s * 0.04, -0.105, 0.012), 0.022), (0.55, 0.55, 0.45))   # brow shadow / sparse brows
        C *= _tint(0.25 * _g(L, (s * 0.06, -0.08, -0.05), 0.03), (1.05, 0.9, 0.8))       # a little warmth in cheeks
    C *= _tint(0.35 * _g(L, (0, -0.14, -0.06), 0.025), (1.08, 0.88, 0.75))               # warmer nose
    for s in (-1, 1):
        C *= _tint(0.4 * _g(L, (s * 0.11, 0.03, 0.0), 0.04), (1.08, 0.88, 0.74))         # ears
    az = np.degrees(np.arctan2(np.abs(L[:, 0]), -L[:, 1]))
    hz = np.interp(az, [0, 35, 60, 90, 130, 180], [0.066, 0.058, 0.03, 0.006, -0.045, -0.075])
    scalp = np.clip((L[:, 2] - hz + 0.006) / 0.012, 0, 1)
    C *= _tint(0.75 * scalp, (0.25, 0.25, 0.22))
    zb = np.interp(az, [0, 22, 40, 70, 88, 100], [-0.118, -0.098, -0.074, -0.035, 0.0, 0.0])
    beard = np.clip((zb - L[:, 2] + 0.004) / 0.01, 0, 1) * (az < 100)
    C *= _tint(0.6 * beard, (0.35, 0.33, 0.3))
    return C


def torso_colors(P):
    C = np.ones((len(P), 3))
    for s in (-1, 1):
        C *= _tint(0.6 * _g(P, (s * 0.078, -0.153, 1.43), 0.012), (0.7, 0.55, 0.5))       # nipples
        C *= _tint(0.25 * _g(P, (s * 0.2, -0.02, 1.47), 0.05), (0.85, 0.85, 0.8))         # armpits
    C *= _tint(0.2 * _g(P, (0, -0.1, 1.66), 0.06), (0.8, 0.82, 0.75))                    # under the beard
    return C


def hand_colors(P, nails=()):
    C = np.ones((len(P), 3))
    for n in nails:
        C *= _tint(0.75 * _g(P, n, 0.012), (1.25, 1.05, 0.85))
        C *= _tint(0.35 * _g(P, n, 0.05), (1.06, 0.9, 0.78))                             # warmer fingers
    return C
