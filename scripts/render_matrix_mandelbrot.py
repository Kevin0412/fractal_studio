"""Spectral visualization of Z[n+1] = Z[n]^2 + C for real 2x2 matrices.

Finite-iteration approximation. Repeated defective eigenvalues need the
additional condition that the scalar orbit derivative remains bounded.
The spectral images deliberately do not claim to resolve that measure-zero locus.
"""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from skimage.measure import marching_cubes
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def escape(c: np.ndarray, iterations: int) -> np.ndarray:
    """First scalar escape step, or iterations+1 if not yet escaped."""
    c = np.asarray(c, dtype=np.complex128)
    z = np.zeros_like(c)
    steps = np.full(c.shape, iterations + 1, dtype=np.int32)
    for i in range(1, iterations + 1):
        active = steps == iterations + 1
        if not np.any(active):
            break
        z[active] = z[active] ** 2 + c[active]
        steps[active & (np.abs(z) > 2)] = i
    return steps


def spectral(t: np.ndarray, q: np.ndarray, iterations: int) -> np.ndarray:
    """Minimum scalar escape time for eigenvalues t +/- sqrt(q)."""
    t, q = np.broadcast_arrays(t, q)
    root = np.sqrt(q.astype(np.complex128))
    return np.minimum(escape(t + root, iterations), escape(t - root, iterations))


def entries(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray,
            iterations: int) -> np.ndarray:
    return spectral((a + d) / 2, ((a - d) / 2) ** 2 + b * c, iterations)


def colors(steps: np.ndarray, iterations: int) -> np.ndarray:
    cmap = plt.get_cmap("magma")
    rgb = cmap(np.clip(np.log1p(steps) / np.log1p(iterations), 0, 1))[..., :3]
    rgb[steps > iterations] = (0.015, 0.025, 0.045)
    return rgb


def save_slices(out: Path, size: int, iterations: int) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), layout="constrained")
    axis = np.linspace(-2.5, 2.5, size)
    u, v = np.meshgrid(axis, axis)
    slices = [
        (u, -v, v, u, "Complex embedding", "a = d", "c = -b"),
        (u, 0, 0, v, "Diagonal matrices", "a", "d"),
        (u, v, v, u, "Symmetric matrices", "a = d", "b = c"),
        (-0.4, u, v, -0.4, "Off-diagonal plane (a = d = -0.4)", "b", "c"),
        (u, v, -1, -0.5, "Raw matrix entries (c = -1, d = -0.5)", "a", "b"),
        (u, v, 0, -0.5, "Triangular plane (c = 0, d = -0.5)", "a", "b"),
    ]
    for ax, (a, b, c, d, title, xlabel, ylabel) in zip(axes.flat, slices):
        ax.imshow(colors(entries(a, b, c, d, iterations), iterations),
                  origin="lower", extent=[-2.5, 2.5, -2.5, 2.5])
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    fig.suptitle("2 x 2 real matrix Mandelbrot set | spectral escape-time slices")
    fig.savefig(out / "matrix-slices.png", dpi=150)
    plt.close(fig)


def meridian(t: float, limit: float, size: int, iterations: int) -> np.ndarray:
    """Symmetric meridional plane y=0, x horizontal and z vertical."""
    x, z = np.meshgrid(np.linspace(-limit, limit, size),
                       np.linspace(-limit, limit, size))
    return spectral(t, x*x - z*z, iterations)


def save_sweep(out: Path, iterations: int) -> None:
    frames = []
    for t in np.linspace(-2, 0.25, 46):
        fig, ax = plt.subplots(figsize=(5.2, 5.2), dpi=100)
        ax.imshow(colors(meridian(float(t), 2.5, 400, iterations), iterations),
                  origin="lower", extent=[-2.5, 2.5, -2.5, 2.5])
        ax.set(xlabel="x (y = 0)", ylabel="z",
               title=f"Fixed trace = {2*t:+.2f}   |   t = {t:+.2f}")
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
        plt.close(fig)
    frames[0].save(out / "trace-sweep.gif", save_all=True,
                   append_images=frames[1:], duration=130, loop=0)


def save_meshes(out: Path, resolution: int, iterations: int) -> None:
    limit = 2.5
    axis = np.linspace(-limit, limit, resolution)
    # Array axis order is (x, y, z). Eigenvalues depend only on q.
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij", sparse=True)
    q = x*x + y*y - z*z
    # Evaluate the 1D spectral field once per t, then interpolate escape membership
    # by lookup on q. This is a sampled approximation; narrow filaments can be lost.
    q_axis = np.linspace(q.min(), q.max(), 30001)
    indices = np.rint((q-q_axis[0]) / (q_axis[1]-q_axis[0])).astype(np.int32)
    indices = np.clip(indices, 0, q_axis.size-1)
    ts = [-0.75, -0.15]
    fig = make_subplots(rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "scene"}]],
                        subplot_titles=[f"t = {t}" for t in ts])
    preview = plt.figure(figsize=(12, 6), layout="constrained")
    for i, t in enumerate(ts, 1):
        inside = (spectral(t, q_axis, iterations) > iterations)[indices]
        vertices, faces, _, _ = marching_cubes(inside.astype(np.float32), 0.5,
                                                 spacing=(axis[1]-axis[0],)*3)
        vertices -= limit
        fig.add_trace(go.Mesh3d(x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
                               i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                               color="#649bcc", opacity=0.8, flatshading=False,
                               name=f"t={t}", showscale=False), row=1, col=i)
        ax = preview.add_subplot(1, 2, i, projection="3d")
        ax.plot_trisurf(vertices[:, 0], vertices[:, 1], vertices[:, 2],
                        triangles=faces, linewidth=0, color="#649bcc", shade=True)
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), zlim=(-limit, limit),
               xlabel="x", ylabel="y", zlabel="z", title=f"t = {t}")
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=18, azim=36)
    for scene in ("scene", "scene2"):
        fig.update_layout(**{scene: dict(aspectmode="cube",
            xaxis=dict(range=[-limit, limit]), yaxis=dict(range=[-limit, limit]),
            zaxis=dict(range=[-limit, limit]))})
    fig.update_layout(title="Matrix Mandelbrot | spectral boundary, clipped to [-2.5, 2.5]^3")
    fig.write_html(str(out / "matrix-3d.html"), include_plotlyjs=True)
    preview.suptitle("Fixed-trace 3D spectral boundary (clipped; open ends are intentional)")
    preview.savefig(out / "matrix-3d.png", dpi=150)
    plt.close(preview)


def self_test() -> None:
    a = np.array([-2., -1., 0., 0.25, 1.])
    b = np.array([0., 0.2, 1., 0.5, 0.1])
    n = 128
    np.testing.assert_array_equal(entries(a, -b, b, a, n), escape(a+1j*b, n))
    np.testing.assert_array_equal(entries(a, 0, 0, b, n),
                                  np.minimum(escape(a, n), escape(b, n)))
    assert entries(0., 1e6, 0., 0., n) > n
    # A large nilpotent matrix is bounded despite a huge matrix norm.
    c = np.array([[0., 1e6], [0., 0.]])
    np.testing.assert_array_equal(c @ c + c, c)
    # Repeated eigenvalue -2 is scalar-bounded but its Jordan derivative diverges.
    z, derivative = 0., 0.
    for _ in range(16):
        z, derivative = z*z-2, 2*z*derivative+1
    assert abs(z) <= 2 and abs(derivative) > 1e6


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("docs/generated/matrix-mandelbrot"))
    parser.add_argument("--size", type=int, default=800)
    parser.add_argument("--resolution", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=200)
    args = parser.parse_args()
    self_test()
    args.output.mkdir(parents=True, exist_ok=True)
    save_slices(args.output, args.size, args.iterations)
    save_meshes(args.output, args.resolution, args.iterations)
    save_sweep(args.output, args.iterations)


if __name__ == "__main__":
    main()
