"""Random "natural" rough terrain made of steps (26/11/2026).

Instead of a few separate staircases, the whole area is a random landscape of
terraces: hills, hollows, ridges and single stones, built only from steps.
Every step is at most --height high (default 10 cm), and neighbouring ground
(also diagonally) never differs by more than ONE step, so the robot always
meets a single step, from any direction and at any angle.

How it is built
1. A smooth random height field (random hills / pits of random size).
2. Quantised to levels of one step height (random per terrain, in
   [height/2, height]) on a grid of square cells (random 0.35-0.6 m).
3. Neighbouring cells limited to +-1 level (cells are lowered until true).
4. Stored as stacked boxes: for every level k, the region "ground >= k" is
   cut into rectangles, each a box one step high. At most --num_objects boxes
   (the training scene has 100 placeholders); otherwise the terrain is drawn
   again.
The .npy has the same layout as terrains/levelXX.npy: (envs, objects, 10) =
position (3), quaternion (4), half-size (3) per box; unused rows far away.

  python terrain/nature_terrain.py --height 0.10 --out terrains/nature10.npy --preview nature10.png
  python terrain/nature_terrain.py --height 0.07 --out terrains/nature07.npy
"""
import argparse

import numpy as np


def height_field(rng, n, cell):
    """Smooth random field (in metres of 'landscape'), >= 0."""
    xs = (np.arange(n) + 0.5) * cell
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    f = np.zeros((n, n))
    L = n * cell
    for _ in range(rng.integers(12, 24)):
        cx, cy = rng.uniform(0, L, 2)
        sx, sy = rng.uniform(0.4, 1.4, 2)                 # hill size (m)
        a = rng.uniform(-0.25, 0.4) if rng.random() < 0.8 else rng.uniform(0.3, 0.6)
        th = rng.uniform(0, np.pi)
        dx, dy = X - cx, Y - cy
        u = np.cos(th) * dx + np.sin(th) * dy
        v = -np.sin(th) * dx + np.cos(th) * dy
        f += a * np.exp(-0.5 * ((u / sx) ** 2 + (v / sy) ** 2))
    f += rng.normal(0, 0.03, f.shape)                     # small "stones"
    return np.maximum(f - np.percentile(f, rng.uniform(5, 20)), 0.0)


def limit_neighbours(lv):
    """Lower cells until every 8-neighbour differs by at most one level."""
    lv = lv.copy()
    n = lv.shape[0]
    while True:
        pad = np.pad(lv, 1, constant_values=0)            # the outside is floor (level 0)
        nb = np.min([pad[1 + dx:1 + dx + n, 1 + dy:1 + dy + n]
                     for dx in (-1, 0, 1) for dy in (-1, 0, 1)], axis=0)
        new = np.minimum(lv, nb + 1)
        if np.array_equal(new, lv):
            return lv
        lv = new


def rectangles(mask, max_cells=None):
    """Greedy cover of a boolean grid with maximal rectangles (at most
    max_cells x max_cells: the training scene's placeholder boxes are 1x1x1 m
    half-size, and MJX culls collisions with the placeholder's bounding sphere,
    so no box may be bigger than that)."""
    mask = mask.copy()
    out = []
    n0, n1 = mask.shape
    while mask.any():
        i, j = np.argwhere(mask)[0]
        j2 = j
        while j2 + 1 < n1 and mask[i, j2 + 1] and (max_cells is None or j2 + 1 - j < max_cells):
            j2 += 1
        i2 = i
        while i2 + 1 < n0 and mask[i2 + 1, j:j2 + 1].all() and (max_cells is None or i2 + 1 - i < max_cells):
            i2 += 1
        out.append((i, i2, j, j2))
        mask[i:i2 + 1, j:j2 + 1] = False
    return out


def make_env(rng, height, size, num_objects, max_levels=4):
    for _ in range(200):
        step = rng.uniform(height / 2, height)
        cell = rng.uniform(0.35, 0.6)
        n = int(round(size / cell))
        f = height_field(rng, n, cell)
        lv = np.minimum(np.floor(f / np.percentile(f, 97) * (max_levels + 0.99) * rng.uniform(0.8, 1.2)), max_levels).astype(int)
        lv = limit_neighbours(lv)
        boxes = []
        off = -n * cell / 2
        for k in range(1, lv.max() + 1):
            for i, i2, j, j2 in rectangles(lv >= k, max_cells=int(1.9 // cell)):   # side <= 1.9 m
                cx = off + (i + i2 + 1) / 2 * cell
                cy = off + (j + j2 + 1) / 2 * cell
                hx, hy = (i2 - i + 1) * cell / 2, (j2 - j + 1) * cell / 2
                boxes.append([cx, cy, (k - 0.5) * step, 1, 0, 0, 0, hx, hy, step / 2])
        if 0 < len(boxes) <= num_objects and lv.max() >= 3 and np.mean(lv > 0) > 0.55:
            return np.array(boxes, np.float32), lv, step, cell
    raise RuntimeError("could not fit the terrain in num_objects boxes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--height", type=float, default=0.10, help="max step height (m)")
    ap.add_argument("--num_envs", type=int, default=100)
    ap.add_argument("--num_objects", type=int, default=100, help="placeholder boxes in the training scene")
    ap.add_argument("--size", type=float, default=6.4, help="side of the rough area (m), centred at 0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="terrains/nature10.npy")
    ap.add_argument("--preview", default=None, help="png with the first 8 terrains seen from above")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    res = np.zeros((args.num_envs, args.num_objects, 10), np.float32)
    k = np.arange(100, 100 + args.num_envs * args.num_objects, dtype=np.float32).reshape(args.num_envs, args.num_objects)
    res[..., 0] = res[..., 1] = res[..., 2] = k            # unused rows: far away (as in levelXX.npy)
    res[..., 3] = 1.0
    res[..., 7:] = 1.0
    info, previews = [], []
    for e in range(args.num_envs):
        b, lv, step, cell = make_env(rng, args.height, args.size, args.num_objects)
        res[e, :len(b)] = b
        info.append((len(b), step, cell, lv.max()))
        if args.preview and e < 8:
            previews.append((lv, step))
    np.save(args.out, res)
    nb, st, ce, ml = map(np.array, zip(*info))
    print(f"saved {args.out}: {args.num_envs} terrains, boxes {nb.min()}-{nb.max()} (mean {nb.mean():.0f}), "
          f"step {100 * st.min():.1f}-{100 * st.max():.1f} cm, cell {ce.min():.2f}-{ce.max():.2f} m, "
          f"highest point {100 * (st * ml).max():.0f} cm")
    if args.preview:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 4, figsize=(14, 7))
        for a, (lv, step) in zip(ax.ravel(), previews):
            im = a.imshow(lv.T * step * 100, origin="lower", cmap="terrain", vmin=0, vmax=4 * args.height * 100)
            a.set_xticks([]); a.set_yticks([])
            a.set_title(f"step {100 * step:.1f} cm")
        fig.colorbar(im, ax=ax, shrink=0.8, label="height (cm)")
        fig.savefig(args.preview, dpi=90)


if __name__ == "__main__":
    main()
