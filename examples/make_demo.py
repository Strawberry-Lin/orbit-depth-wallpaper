"""Generate the procedural demo scene and an optional offline preview. Requires no model weights."""

import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = 360, 640
COLS, ROWS = 65, 113
PIVOT = (.5, .5, .64)
GAIN, ZOOM, FX = .8, 1.14, 1.46


def plates():
    rng = np.random.default_rng(42)
    top = np.array([10, 19, 46])
    bottom = np.array([100, 86, 147])
    sky = np.linspace(top, bottom, HEIGHT)[:, None, :] + rng.normal(0, .9, (HEIGHT, WIDTH, 1))
    background = Image.fromarray(np.uint8(sky.clip(0, 255))).convert("RGBA")
    draw = ImageDraw.Draw(background)
    for _ in range(103):
        x, y = rng.uniform([0, 0], [WIDTH, 430])
        glow = int(rng.integers(115, 225))
        draw.ellipse((x, y, x + 1.6, y + 1.6), fill=(glow, glow, min(255, glow + 24)))
    draw.ellipse((242, 100, 300, 158), fill="#ffd1ac")
    ridge_colors = ["#625d8b", "#484970", "#2d395c", "#1a2948", "#111d39"]
    for index, color in enumerate(ridge_colors):
        ridge_x = np.linspace(-30, WIDTH + 30, 23)
        ridge_y = (401 + index * 46 + (42 - index * 5) * np.sin(ridge_x / (36 + 14 * index) + index)
                   + rng.integers(-20, 20, len(ridge_x)))
        draw.polygon([*zip(ridge_x, ridge_y), (WIDTH, HEIGHT), (0, HEIGHT)], fill=color)

    foreground = Image.new("RGBA", (WIDTH * 2, HEIGHT * 2))
    draw = ImageDraw.Draw(foreground)
    stem = [(376, 474), (290, 426), (234, 362), (193, 302), (147, 246), (102, 205)]
    forks = [((290, 426), (290, 346), (320, 301)), ((234, 362), (170, 343), (132, 299)),
             ((193, 302), (205, 246), (242, 204)), ((147, 246), (151, 186), (138, 153)),
             ((102, 205), (72, 218), (47, 197))]
    for path, weight in [(stem, 11), *((path, 5) for path in forks)]:
        draw.line([(2 * x, 2 * y) for x, y in path], fill="#33213f", width=weight, joint="curve")
    for path in [stem, *forks]:
        for x, y in path[1:]:
            for _ in range(4):
                center = np.array([2 * x, 2 * y]) + rng.uniform(-20, 20, 2)
                radius = rng.uniform(4, 10)
                for angle in np.arange(5) * math.tau / 5:
                    petal_x, petal_y = center + radius * np.array([np.cos(angle), np.sin(angle)])
                    color = rng.choice(["#d88196", "#ef9fac", "#ffc1bb", "#ffd2bb"])
                    draw.ellipse((petal_x-radius, petal_y-radius, petal_x+radius, petal_y+radius), fill=color)
                draw.ellipse((center[0]-3, center[1]-3, center[0]+3, center[1]+3), fill="#ffdcab")
    return background, foreground.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)


def warp(plate, grid, pose):
    """Inverse sampling for the preview using the same continuous orbit as Android."""
    u, v = np.meshgrid(np.linspace(0, 1, WIDTH, dtype="float32"), np.linspace(0, 1, HEIGHT, dtype="float32"))
    target_x, target_y = (u - .5) / ZOOM + .5, (v - .5) / ZOOM + .5
    source_x, source_y = target_x.copy(), target_y.copy()
    fy = FX * WIDTH / HEIGHT
    pu, pv, pq = PIVOT
    ay = -math.atan(.085 * pq * pose[0] * GAIN / FX)
    ax = math.atan(.085 * pq * pose[1] * GAIN / FX)
    cy, sy, cx, sx = math.cos(ay), math.sin(ay), math.cos(ax), math.sin(ax)
    origin = np.array([(pu-.5)/(FX*pq), (.5-pv)/(fy*pq), -1/pq])
    rotation = np.array([[cy, 0, -sy], [sx*sy, cx, sx*cy], [cx*sy, -sx, cx*cy]])
    kx, ky, kz = origin - rotation @ origin
    for _ in range(7):
        depth = cv2.remap(grid, source_x * (COLS-1), source_y * (ROWS-1), cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
        a, b = (source_x-.5)/FX, (.5-source_y)/fy
        t = sy*a-cy
        den = sx*b-cx*t-kz*depth
        x = .5 + FX*(cy*a+sy+kx*depth)/den
        y = .5 - fy*(cx*b+sx*t+ky*depth)/den
        source_x += target_x-x
        source_y += target_y-y
    pixels = cv2.remap(np.asarray(plate), source_x*(WIDTH-1), source_y*(HEIGHT-1), cv2.INTER_LINEAR)
    return Image.fromarray(pixels)


def main():
    background, foreground = plates()
    grid_x, grid_y = np.meshgrid(np.linspace(0, 1, COLS), np.linspace(0, 1, ROWS))
    depth = np.stack([.17 + .10*grid_y, .52 + .26*grid_x + .22*grid_y]).astype("<f4")
    destination = ROOT / "android/app/src/main/assets/scene"
    destination.mkdir(parents=True, exist_ok=True)
    background.save(destination / "layer0.png", optimize=True)
    foreground.save(destination / "layer1.png", optimize=True)
    depth.tofile(destination / "orbit.f32")
    manifest = dict(version=1, width=WIDTH, height=HEIGHT, cols=COLS, rows=ROWS, count=2, split=1,
                    fx=FX, pivot=PIVOT, gain=GAIN, zoom=ZOOM)
    (destination / "scene.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    docs = ROOT / "output/preview"
    docs.mkdir(parents=True, exist_ok=True)
    frames = []
    for angle in np.arange(28) * math.tau / 28:
        pose = (.98 * math.sin(angle), .55 * math.sin(2 * angle))
        frame = warp(background, depth[0], pose)
        ImageDraw.Draw(frame).text((WIDTH/2, HEIGHT*.36), "09:41", anchor="mm", fill="#fff6ec",
                                   font=ImageFont.load_default(size=72))
        frame.alpha_composite(warp(foreground, depth[1], pose))
        frames.append(frame.convert("RGB"))
    frames[3].save(docs / "blue-hour.png", optimize=True)
    frames[0].save(docs / "blue-hour.gif", save_all=True, append_images=frames[1:], duration=80, loop=0)
    disparity = cv2.resize(depth[1], (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
    Image.fromarray(np.uint8(disparity * 255 + .5)).save(ROOT / "examples/blue-hour-disparity.png")


if __name__ == "__main__":
    main()
