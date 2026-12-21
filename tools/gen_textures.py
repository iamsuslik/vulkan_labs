#!/usr/bin/env python3
"""Генератор бесшовных текстур для лабораторной №3.

Создаёт в assets/textures/ набор PNG:
  <name>_albedo.png    — основной цвет (sRGB)
  <name>_specular.png  — карта блеска (чем светлее, тем сильнее блик)
  <name>_emissive.png  — карта свечения (шум Перлина), только у части материалов

Все текстуры тайлятся (бесшовно повторяются): шум Перлина строится на
решётке с периодом, кратным размеру изображения.

Запуск:  python3 tools/gen_textures.py   (нужны numpy и Pillow)
"""

import os
import numpy as np
from PIL import Image

SIZE = 512
OUT = os.path.join(os.path.dirname(__file__), "..", "assets", "textures")
rng = np.random.default_rng(9)



def perlin(size, period, seed):
    """Периодический градиентный шум Перлина, значения примерно в [-1, 1]."""
    r = np.random.default_rng(seed)
    angles = r.uniform(0, 2 * np.pi, (period + 1, period + 1))
    angles[-1, :] = angles[0, :]
    angles[:, -1] = angles[:, 0]
    gx, gy = np.cos(angles), np.sin(angles)

    coords = np.arange(size) * period / size
    x, y = np.meshgrid(coords, coords)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = x - x0, y - y0

    def dot(ix, iy, dx, dy):
        return gx[iy, ix] * dx + gy[iy, ix] * dy

    n00 = dot(x0, y0, fx, fy)
    n10 = dot(x0 + 1, y0, fx - 1, fy)
    n01 = dot(x0, y0 + 1, fx, fy - 1)
    n11 = dot(x0 + 1, y0 + 1, fx - 1, fy - 1)

    fade = lambda t: t * t * t * (t * (t * 6 - 15) + 10)   # 6t^5 - 15t^4 + 10t^3
    u, v = fade(fx), fade(fy)
    return (n00 * (1 - u) + n10 * u) * (1 - v) + (n01 * (1 - u) + n11 * u) * v


def fbm(size, base_period, octaves, seed, gain=0.5):
    """Фрактальный шум: сумма октав Перлина с удвоением частоты."""
    total = np.zeros((size, size))
    amp, norm = 1.0, 0.0
    for o in range(octaves):
        total += amp * perlin(size, base_period * 2 ** o, seed + o)
        norm += amp
        amp *= gain
    return total / norm


def save(name, arr):
    arr = np.clip(arr, 0.0, 1.0)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    Image.fromarray((arr * 255 + 0.5).astype(np.uint8), "RGB").save(os.path.join(OUT, name))
    print("  ", name)


def lerp(a, b, t):
    t = t[..., None] if np.ndim(t) == 2 else t
    return np.asarray(a) * (1 - t) + np.asarray(b) * t


yy, xx = np.mgrid[0:SIZE, 0:SIZE] / SIZE




def bricks():
    rows, cols, mortar = 8, 4, 0.06
    row = np.floor(yy * rows)
    shift = (row % 2) * 0.5
    bx = (xx * cols + shift) % 1.0
    by = (yy * rows) % 1.0
    brick_id = np.floor(xx * cols + shift) + row * 31
    is_mortar = (bx < mortar / 2 * rows / cols * 2) | (by < mortar * 2)

    n = fbm(SIZE, 8, 4, 1)
    tint = (np.sin(brick_id * 12.9898) * 43758.5453) % 1.0
    brick = lerp([0.55, 0.2, 0.13], [0.72, 0.33, 0.2], tint)
    brick = brick * (0.85 + 0.25 * n[..., None])
    mortar_c = np.array([0.6, 0.58, 0.55]) * (0.9 + 0.1 * n[..., None])
    albedo = np.where(is_mortar[..., None], mortar_c, brick)
    save("bricks_albedo.png", albedo)
    # кирпич слегка блестит, шов — матовый
    spec = np.where(is_mortar, 0.02, 0.25 + 0.15 * n)
    save("bricks_specular.png", spec)




def wood():
    planks = 6
    pid = np.floor(xx * planks)
    px = (xx * planks) % 1.0
    offset = (np.sin(pid * 78.233) * 43758.5453) % 1.0
    v = (yy + offset) % 1.0
    grain = fbm(SIZE, 4, 5, 7)
    rings = np.sin((px * 3.0 + grain * 2.5 + v * 0.7) * 2 * np.pi * 3.0) * 0.5 + 0.5
    base = lerp([0.36, 0.2, 0.09], [0.6, 0.38, 0.18], rings * 0.6 + 0.4 * (grain * 0.5 + 0.5))
    tone = 0.8 + 0.3 * ((np.sin(pid * 3.7) * 1000) % 1.0)
    seam = (px < 0.015) | (px > 0.985) | (np.abs(v - 0.5) < 0.004)
    albedo = base * tone[..., None]
    albedo[seam] *= 0.35
    save("wood_albedo.png", albedo)
    
    spec = np.where(seam, 0.0, 0.35 + 0.1 * rings)
    save("wood_specular.png", spec)




def lava():
    n = fbm(SIZE, 4, 6, 21)
    cracks = 1.0 - np.abs(fbm(SIZE, 3, 5, 33)) * 4.0
    cracks = np.clip(cracks, 0, 1) ** 6
    rock = lerp([0.07, 0.06, 0.06], [0.22, 0.2, 0.19], n * 0.5 + 0.5)
    albedo = lerp(rock, [0.35, 0.12, 0.04], cracks)
    save("lava_albedo.png", albedo)
    save("lava_specular.png", 0.15 * (1 - cracks) * (n * 0.5 + 0.5))

    heat = cracks * (0.7 + 0.3 * fbm(SIZE, 8, 3, 44))
    emissive = lerp([0.0, 0.0, 0.0], [1.0, 0.25, 0.02], np.clip(heat * 1.5, 0, 1))
    emissive = emissive + np.clip(heat - 0.6, 0, 1)[..., None] * np.array([0.0, 1.2, 0.4])
    save("lava_emissive.png", emissive)




def scifi():
    cells = 4
    cx, cy = (xx * cells) % 1.0, (yy * cells) % 1.0
    cid = np.floor(xx * cells) + np.floor(yy * cells) * cells
    edge = np.minimum(np.minimum(cx, 1 - cx), np.minimum(cy, 1 - cy))
    seam = edge < 0.02
    n = fbm(SIZE, 16, 3, 55)
    shade = 0.45 + 0.15 * ((np.sin(cid * 91.7) * 1000) % 1.0)
    albedo = np.stack([shade * 0.9, shade * 0.95, shade], -1) * (0.92 + 0.08 * n[..., None])
    albedo[seam] = [0.05, 0.05, 0.06]
    
    for ox, oy in [(0.08, 0.08), (0.92, 0.08), (0.08, 0.92), (0.92, 0.92)]:
        d = np.hypot(cx - ox, cy - oy)
        albedo[d < 0.025] = [0.75, 0.75, 0.78]
    save("scifi_albedo.png", albedo)
    spec = np.where(seam, 0.0, 0.8 * (0.8 + 0.2 * n))
    save("scifi_specular.png", spec)
    
    glow_panel = ((np.sin(cid * 17.3) * 1000) % 1.0) > 0.5
    stripe = (np.abs(cy - 0.5) < 0.03) & (cx > 0.2) & (cx < 0.8) & glow_panel
    emissive = np.zeros((SIZE, SIZE, 3))
    emissive[stripe] = [0.1, 0.8, 1.0]
    emissive[seam] = [0.0, 0.25, 0.35]
    save("scifi_emissive.png", emissive)




def uv_checker():
    n = 8
    check = ((np.floor(xx * n) + np.floor(yy * n)) % 2)
    albedo = np.stack([xx, yy, 1 - xx * 0.5], -1) * (0.35 + 0.65 * check[..., None])
    grid = ((xx * n) % 1.0 < 0.01) | ((yy * n) % 1.0 < 0.01)
    albedo[grid] = [1, 1, 1]
    save("checker_albedo.png", albedo)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    print("Generating textures into", os.path.normpath(OUT))
    bricks()
    wood()
    lava()
    scifi()
    uv_checker()
