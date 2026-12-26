"""clevr_scenes.py - the synthetic Sort-of-CLEVR scenes and the answer reader of the Phase 3 VLM checks (unchanged)."""
import numpy as np

COLORS = {"red": (220, 30, 30), "green": (30, 170, 60), "blue": (40, 70, 220), "yellow": (240, 210, 20),
          "orange": (245, 130, 20), "purple": (140, 50, 170)}


def scenes(n=100, size=224, seed=777):
    from PIL import Image, ImageDraw
    rng = np.random.default_rng(seed)
    names = list(COLORS)
    out = []
    for _ in range(n):
        img = Image.new("RGB", (size, size), (255, 255, 255))
        dr = ImageDraw.Draw(img)
        pos = []
        while len(pos) < 6:
            p = rng.uniform(24, size - 24, 2)
            if all(np.hypot(*(p - q)) > 44 for q in pos):
                pos.append(p)
        shapes = rng.choice(["circle", "square"], 6)
        for c, p, s in zip(names, pos, shapes):
            box = [p[0] - 14, p[1] - 14, p[0] + 14, p[1] + 14]
            (dr.ellipse if s == "circle" else dr.rectangle)(box, fill=COLORS[c])
        i = int(rng.integers(6))
        d = [np.hypot(*(pos[i] - pos[j])) if j != i else 1e9 for j in range(6)]
        near = names[int(np.argmin(d))]
        q1 = (f"What is the shape of the {names[i]} object? Answer with one word: circle or square.",
              ["circle", "square"], shapes[i])
        q2 = (f"Which color is the object closest to the {names[i]} object? Answer with one word from: "
              + ", ".join(n_ for n_ in names if n_ != names[i]) + ".", [n_ for n_ in names if n_ != names[i]], near)
        out.append((img, [q1, q2]))
    return out


def pick(reply, options):
    r = reply.split("</think>")[-1].lower()
    hits = [(r.find(o), o) for o in options if o in r]
    return min(hits)[1] if hits else None
