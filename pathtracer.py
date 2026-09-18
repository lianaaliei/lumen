#!/usr/bin/env python3
"""
Vectorized Monte Carlo path tracer -- numpy + PIL only.

Features: global illumination, soft shadows, glass (Fresnel + refraction +
Beer-Lambert tint), fuzzy metals, emissive area lights, depth of field,
sub-pixel anti-aliasing, ACES tone mapping, bloom, vignette.

Usage:
    python pathtracer.py --width 960 --spp 128 --out render.png
"""
import argparse
import time

import numpy as np
from PIL import Image, ImageFilter

EPS = 2e-3
DIFFUSE, METAL, GLASS, EMIT = 0, 1, 2, 3
MAX_BOUNCES = 8
CLAMP = 24.0  # firefly clamp per sample


def norm(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def dot(a, b):
    return np.einsum('ij,ij->i', a, b)


# --------------------------------------------------------------------------
# Scene
# --------------------------------------------------------------------------
def build_scene(seed):
    rng = np.random.default_rng(seed)
    items = []

    def add(c, r, mat, alb=(1, 1, 1), par=0.0, em=(0, 0, 0)):
        items.append((c, r, mat, alb, par, em))

    # hero objects
    add((0, 1, 0), 1.0, GLASS, alb=(0.03, 0.10, 0.05))          # glass ball
    add((-2.3, 0.8, 0.5), 0.8, METAL, alb=(1.0, 0.72, 0.35), par=0.03)  # gold
    add((2.2, 0.7, 0.3), 0.7, DIFFUSE, alb=(0.85, 0.12, 0.10))  # red
    add((0.9, 0.4, 2.1), 0.4, METAL, alb=(0.95, 0.95, 0.97))     # mirror
    add((-1.0, 0.3, 2.3), 0.3, DIFFUSE, alb=(0.15, 0.35, 0.90))  # blue
    add((1.9, 0.25, 2.4), 0.25, EMIT, em=(0.6, 4.5, 4.0))        # teal glow
    # lights (big = soft shadows)
    add((-5, 6, 4), 2.0, EMIT, em=(13, 11, 8.5))                 # warm key
    add((6, 4, -2), 1.2, EMIT, em=(2.5, 5, 10))                  # cool rim
