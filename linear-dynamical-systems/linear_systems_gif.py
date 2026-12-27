"""GIF at the top of the post "A Unifying Theory of Linear Dynamical Systems".

Left, A x = b: two equations in three unknowns, that is, two planes, which meet in the line
    x = (1, 0, 0) + l (1, 1, 1),          l a free number.
Right, A(D) x = b: the same matrix with D in the place of the 1's of the diagonal.  The
solutions are the trajectories
    x = (0, -1, 0) + (l, Dl, D^2 l),      l a free signal,
and the particle follows one of them, for a periodic l, so that the GIF loops.

    python linear_systems_gif.py                  # writes linear_systems.gif
    python linear_systems_gif.py --still out.png  # one frame only
"""
import argparse
import os
import subprocess
import tempfile
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")          # the frames are the parallel part
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from PIL import Image

INK, GREY, PANE, GRID = "#191919", "#8a8a8a", "#f6f6f6", "#e2e2e2"
PLANES = ["#257de0", "#f47230"]
SOLUTION, PATH = "#191919", "#cfcfcf"
SHAPE = 0.17, 0.9                 # second harmonic of l: size and phase
FRAMES, MS = 120, 60              # 7.2 s
WIDTH = 1200                      # px
VIEW = 24, -22                    # elevation and azimuth of the camera, for both plots

plt.rcParams["mathtext.fontset"] = "cm"

A = np.array([[1, -1, 0], [0, 1, -1]])
b = np.array([1, 0])

HEADER = r"""\documentclass[border=4pt]{standalone}
\usepackage{amsmath,xcolor}
\definecolor{ink}{HTML}{%s}\definecolor{pa}{HTML}{%s}\definecolor{pb}{HTML}{%s}
\newcommand{\sw}[1]{\textcolor{#1}{\rule[-.1ex]{1.5ex}{1.5ex}}}
\newcommand{\vecs}{\begin{bmatrix}x_1\\x_2\\x_3\end{bmatrix}=\begin{bmatrix}1\\0\end{bmatrix}}
\begin{document}\color{ink}
\begin{tabular}{@{}p{6.8cm}@{}p{6.8cm}@{}}
\centering\LARGE $A\,x=b$ & \centering\LARGE $A(D)\,x=b$ \tabularnewline[6pt]
\centering $\begin{matrix}\sw{pa}\\\sw{pb}\end{matrix}\;
  \begin{bmatrix}1&-1&0\\0&1&-1\end{bmatrix}\vecs$ &
\centering $\begin{bmatrix}D&-1&0\\0&D&-1\end{bmatrix}\vecs$ \tabularnewline
\end{tabular}
\end{document}
""" % tuple(c[1:] for c in (INK, *PLANES))


@lru_cache
def header(width):
    """The equations above the two plots, as an image with the given width"""
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "h.tex").write_text(HEADER)
        subprocess.run(["pdflatex", "-interaction=batchmode", "-halt-on-error", "h.tex"],
                       cwd=d, check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["pdftoppm", "-png", "-singlefile", "-scale-to-x", str(2 * width),
                        "-scale-to-y", "-1", "h.pdf", "h"], cwd=d, check=True)
        img = Image.open(Path(d) / "h.png").convert("RGB")
    return img.resize((width, round(img.height * width / img.width)), Image.LANCZOS)


def signal(t):
    """l and its first two derivatives"""
    a, f = SHAPE
    return np.array([np.sin(t) + a * np.sin(2 * t + f),
                     np.cos(t) + 2 * a * np.cos(2 * t + f),
                     -np.sin(t) - 4 * a * np.sin(2 * t + f)])


def trajectory(t):
    l0, l1, l2 = signal(t)
    return np.array([l0, l1 - 1, l2])


def halves(normal, centre, length, width):
    """A rectangle in the plane of the given normal, cut along the line of solutions, its axis:
    with one polygon on each side of the line, sorting by depth is right."""
    u = np.ones(3) / np.sqrt(3)
    w = np.cross(normal, u)
    w = w / np.linalg.norm(w)
    return [centre + np.array([-length * u, length * u, length * u + s * width * w,
                               -length * u + s * width * w]) for s in (1, -1)]


def style(ax, lim):
    for axis, (lo, hi) in zip((ax.xaxis, ax.yaxis, ax.zaxis), lim):
        axis.set_pane_color(PANE)
        axis.line.set_color(GREY)
        axis.line.set_linewidth(1)
        axis.set_ticks(np.linspace(lo, hi, 6)[1:-1])
        axis.set_ticklabels([])
        axis.set_rotate_label(False)
        axis._axinfo["grid"].update(color=GRID, linewidth=0.8)
        axis._axinfo["tick"].update(inward_factor=0, outward_factor=0)
    ax.set_xlim(*lim[0]); ax.set_ylim(*lim[1]); ax.set_zlim(*lim[2])
    kw = dict(fontsize=19, color=INK, labelpad=-8, rotation=0)
    ax.set_xlabel("$x_1$", **kw); ax.set_ylabel("$x_2$", **kw)
    ax.set_zlabel("$x_3$", **kw)
    ax.set_box_aspect((1, 1, 1), zoom=1.0)
    ax.view_init(*VIEW)


def frame(k):
    fig = plt.figure(figsize=(12, 7), dpi=WIDTH / 12, facecolor="white")
    # left: the planes and their intersection
    ax = fig.add_axes([0.01, 0.0, 0.48, 0.74], projection="3d", computed_zorder=False)
    r, centre = 1.9, np.array([0.5, -0.5, -0.5])            # a point of the line
    assert np.allclose(A @ centre, b)
    style(ax, [(c - r, c + r) for c in centre])
    polys, cols = [], []
    for n, col in zip(A, PLANES):
        for p in halves(n, centre, 1.9, 1.35):
            polys.append(p); cols.append(col)
    ax.add_collection3d(Poly3DCollection(polys, facecolors=cols, alpha=0.55, linewidths=0, zorder=2))
    ends = centre + np.outer([-1, 1], np.ones(3)) * 1.9 / np.sqrt(3)
    ax.plot(*ends.T, color=SOLUTION, lw=3.5, solid_capstyle="round", zorder=4)

    # right: one trajectory, its recent past and the particle
    ax = fig.add_axes([0.51, 0.0, 0.48, 0.74], projection="3d", computed_zorder=False)
    full = trajectory(np.linspace(0, 2 * np.pi, 600))
    lo, hi = full.min(1), full.max(1)
    pad = 0.12 * (hi - lo)
    style(ax, list(zip(lo - pad, hi + pad)))
    ax.plot(*full, color=PATH, lw=1.5, zorder=2)
    now = 2 * np.pi * k / FRAMES
    tail = trajectory(np.linspace(now - 0.6 * 2 * np.pi, now, 180)).T
    fade = np.linspace(0, 1, 179)[:, None] ** 1.3           # opaque: the segments overlap
    rgb = (1 - fade) * matplotlib.colors.to_rgb(PATH) + fade * matplotlib.colors.to_rgb(SOLUTION)
    ax.add_collection3d(Line3DCollection(np.stack([tail[:-1], tail[1:]], 1), colors=rgb, linewidths=3.5,
                                         capstyle="round", zorder=3))
    ax.plot(*tail[-1:].T, "o", ms=13, color=SOLUTION, mec="white", mew=2, zorder=4)

    fig.canvas.draw()
    img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    img.paste(header(img.width), (0, 8))
    return img


def to_palette(img, palette):
    """The nearest colour of the palette for each pixel (Pillow rounds the colours before it
    searches, which turns the white background grey)"""
    a = np.asarray(img).astype(np.int32)
    codes, where = np.unique(a[..., 0] << 16 | a[..., 1] << 8 | a[..., 2], return_inverse=True)
    rgb = np.stack([codes >> 16, codes >> 8 & 255, codes & 255], 1)
    near = ((rgb[:, None] - palette[None]) ** 2).sum(-1).argmin(1).astype(np.uint8)
    out = Image.fromarray(near[where].reshape(a.shape[:2]), "P")
    out.putpalette(palette.astype(np.uint8).tobytes())
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--still")
    ap.add_argument("-k", type=int, default=0)
    ap.add_argument("--out", default="linear_systems.gif")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.still:
        frame(args.k).save(args.still)
    else:
        header(WIDTH)                                       # once, before the workers start
        with Pool(args.workers) as pool:
            imgs = pool.map(frame, range(FRAMES), chunksize=5)
            # one palette for all the frames, so that the colours do not flicker, with the exact
            # colours of the background, the text and the planes, and some neutral greys
            w, h = imgs[0].size
            sheet = Image.new("RGB", (w, 6 * h))
            for i in range(6):
                sheet.paste(imgs[i * FRAMES // 6], (0, i * h))
            exact = [matplotlib.colors.to_rgb(c) for c in ("white", PANE, GRID, INK, *PLANES)]
            exact += [(g, g, g) for g in np.linspace(0.12, 0.96, 16)]
            found = sheet.quantize(42, method=Image.Quantize.MEDIANCUT).getpalette()[:42 * 3]
            palette = np.vstack([np.round(255 * np.array(exact)), np.reshape(found, (-1, 3))]).astype(int)
            imgs = pool.starmap(to_palette, [(im, palette) for im in imgs], chunksize=5)
        imgs[0].save(args.out, save_all=True, append_images=imgs[1:], duration=MS, loop=0,
                     optimize=False, disposal=1)
