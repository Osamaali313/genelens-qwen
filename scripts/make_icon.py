"""Generate the GeneLens app icon (512x512 PNG): an emerald disc with a DNA double helix, in the app's own palette.

Deterministic, no external assets. Writes desktop/build/icon.png (installer icon, found by electron-builder) and
desktop/resources/icon.png (runtime window/taskbar icon).
    python scripts/make_icon.py
"""
import math
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
S = 4                       # supersampling for smooth edges
N = 512 * S
EMERALD = (29, 233, 165, 255)     # matches the app's emerald-brand
DEEP = (4, 40, 28, 255)           # the app's dark-green text colour
WHITE = (255, 255, 255, 255)
RUNG = (4, 40, 28, 150)

img = Image.new("RGBA", (N, N), (0, 0, 0, 0))
d = ImageDraw.Draw(img)
pad = 8 * S
d.ellipse([pad, pad, N - pad, N - pad], fill=EMERALD)

# Double helix: two sine strands half a turn apart, rungs between them, painted back-to-front by depth.
cx, top, bottom = N / 2, N * 0.16, N * 0.84
amp, turns = N * 0.15, 1.25
steps = 1600
r = N * 0.026                    # strand radius
t_of = lambda i: i / steps

def pos(i, phase):
    t = t_of(i)
    return (cx + amp * math.sin(2 * math.pi * turns * t + phase), top + (bottom - top) * t)

def depth(i, phase):
    return math.cos(2 * math.pi * turns * t_of(i) + phase)

# rungs (behind everything), one every ~1/9 of a turn
for i in range(0, steps + 1, int(steps / (turns * 9))):
    a, b = pos(i, 0.0), pos(i, math.pi)
    d.line([a, b], fill=RUNG, width=int(r * 1.1))

# strand dots sorted by depth so the front strand overlaps the back one at every crossing
dots = []
for i in range(steps + 1):
    dots.append((depth(i, 0.0), pos(i, 0.0), WHITE))
    dots.append((depth(i, math.pi), pos(i, math.pi), DEEP))
dots.sort(key=lambda x: x[0])
for _, (x, y), colour in dots:
    d.ellipse([x - r, y - r, x + r, y + r], fill=colour)

out = img.resize((512, 512), Image.LANCZOS)
for rel in ("desktop/build/icon.png", "desktop/resources/icon.png"):
    p = ROOT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    out.save(p)
    print("wrote", p)
