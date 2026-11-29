"""Render finite-iteration slices of (z0,c) in C^2; no quaternion arithmetic."""
from pathlib import Path
import argparse
import numpy as np
from numpy.typing import NDArray
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.animation import FuncAnimation, PillowWriter
from skimage.measure import marching_cubes
import plotly.graph_objects as go

OUT = Path("docs/generated/mandelbrot-4d")
LABELS = ("Re z0", "Im z0", "Re c", "Im c")

def escape(z: NDArray, c: NDArray, iterations: int) -> NDArray:
    """First escape index (including n=0); iterations+1 means unresolved."""
    z, c = np.broadcast_arrays(z, c)
    shape = z.shape
    z = z.astype(np.complex128).ravel().copy()
    c = c.astype(np.complex128).ravel()
    radius = np.maximum(2.0, np.abs(c))
    count = np.full(z.size, iterations + 1, dtype=np.int32)
    live = np.arange(z.size)
    for n in range(iterations + 1):
        mask = np.abs(z[live]) > radius[live]
        count[live[mask]] = n
        live = live[~mask]
        if not live.size or n == iterations:
            break
        z[live] = z[live] ** 2 + c[live]
    return count.reshape(shape)

def slice_field(a: int, b: int, fixed: tuple[float, ...], size: int, iterations: int,
                span: float = 2.0) -> NDArray:
    q = np.linspace(-span, span, size)
    xx, yy = np.meshgrid(q, q)
    p = list(fixed)
    p[a], p[b] = xx, yy
    return escape(p[0]+1j*p[1], p[2]+1j*p[3], iterations)

def palette(iterations: int):
    cmap = plt.get_cmap("inferno").copy()
    cmap.set_over("#050912")
    return cmap

def slices(size: int, iterations: int) -> None:
    cases = [(2,3,(0,0,0,0),"Mandelbrot: z0 = 0"),
             (0,1,(0,0,-0.8,0.156),"Julia: c = -0.8 + 0.156i"),
             (0,2,(0,0,0,0),"Im z0 = Im c = 0"),
             (0,3,(0,0,-0.5,0),"Im z0 = 0, Re c = -0.5"),
             (1,2,(0,0,0,0),"Re z0 = Im c = 0"),
             (1,3,(0,0,-0.5,0),"Re z0 = 0, Re c = -0.5")]
    fig, axes = plt.subplots(2, 3, figsize=(15,10), layout="constrained")
    for ax, (a,b,p,title) in zip(axes.flat,cases):
        field = slice_field(a,b,p,size,iterations)
        ax.imshow(field, origin="lower", extent=(-2,2,-2,2), cmap=palette(iterations),
                  vmin=0, vmax=iterations, interpolation="nearest")
        ax.set(xlabel=LABELS[a], ylabel=LABELS[b], title=title, aspect="equal")
    fig.suptitle("Quadratic dynamics in four real dimensions | six coordinate planes", fontsize=18)
    fig.savefig(OUT/"coordinate-slices.png", dpi=145)
    plt.close(fig)

def volume(size: int, iterations: int) -> None:
    # (x,y,u) axes, v=0; boundedness is approximated by survival to N.
    bounds = ((-2.,2.),(-2.,2.),(-2.2,0.7))
    axes = [np.linspace(lo,hi,size) for lo,hi in bounds]
    x,y,u = np.meshgrid(*axes,indexing="ij",sparse=True)
    f = escape(x+1j*y,u+0j,iterations)
    inside = (f > iterations).astype(np.float32)
    # Padding produces explicitly clipped caps on the finite sampling box.
    step = tuple(a[1]-a[0] for a in axes)
    vertices, faces, _, _ = marching_cubes(np.pad(inside,1), 0.5, spacing=step,
                                           step_size=1, allow_degenerate=False)
    vertices += np.array([lo for lo,_ in bounds])-np.array(step)
    mesh = go.Mesh3d(x=vertices[:,0],y=vertices[:,1],z=vertices[:,2],
                    i=faces[:,0],j=faces[:,1],k=faces[:,2],
                    intensity=vertices[:,2],colorscale="Viridis",flatshading=True,
                    colorbar=dict(title="Re c"))
    fig = go.Figure(mesh)
    fig.update_layout(title=f"Im c = 0 | {size}³ samples, N={iterations} | clipped sampling box",
                      scene=dict(xaxis_title=LABELS[0],yaxis_title=LABELS[1],zaxis_title=LABELS[2],
                                 aspectmode="data"))
    fig.write_html(OUT/"volume-interactive.html",include_plotlyjs=True)
    tri = vertices[faces]
    normals = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    normals /= np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
    light = np.array([0.4,-0.6,0.7]); light /= np.linalg.norm(light)
    colors = plt.get_cmap("viridis")((tri[:,:,2].mean(axis=1)-bounds[2][0])/(bounds[2][1]-bounds[2][0]))
    colors[:,:3] *= (0.48+0.52*np.abs(normals@light))[:,None]
    fig = plt.figure(figsize=(12,6),layout="constrained")
    for idx, az in enumerate((35,125),1):
        ax = fig.add_subplot(1,2,idx,projection="3d")
        ax.add_collection3d(Poly3DCollection(tri,facecolors=colors,edgecolors="none"))
        ax.set(xlim=bounds[0],ylim=bounds[1],zlim=bounds[2],
               xlabel=LABELS[0],ylabel=LABELS[1],zlabel=LABELS[2])
        ax.set_box_aspect([hi-lo for lo,hi in bounds]); ax.view_init(22,az)
    fig.suptitle(f"3D section: Im c = 0 | {size}³ grid, N={iterations} (finite box)")
    fig.savefig(OUT/"volume.png",dpi=130)
    plt.close(fig)

def rotation(size: int, iterations: int) -> None:
    # Rotate the coordinate plane simultaneously in (x,u) and (y,v).
    # Shift along an orthogonal normal to preserve the Mandelbrot endpoint
    # and end at Julia(c*).
    q = np.linspace(-2,2,size)
    a,b = np.meshgrid(q,q)
    cstar = -0.8+0.156j
    fig,ax = plt.subplots(figsize=(5.8,5.8),layout="constrained")
    image = ax.imshow(np.zeros_like(a),origin="lower",extent=(-2,2,-2,2),
                      cmap=palette(iterations),vmin=0,vmax=iterations)
    ax.set(xlabel="Plane coordinate A",ylabel="Plane coordinate B",aspect="equal")
    def update(frame: int):
        theta = np.pi/2*frame/32
        s,t = np.sin(theta),np.cos(theta)
        w = a+1j*b
        z = s*w - s*t*cstar
        c = t*w + s*s*cstar
        image.set_data(escape(z,c,iterations))
        ax.set_title(f"4D plane rotation | {theta*180/np.pi:.1f} degrees")
        return image,
    anim = FuncAnimation(fig,update,frames=list(range(33))+list(range(31,0,-1)),blit=False)
    anim.save(OUT/"rotation.gif",writer=PillowWriter(fps=12),dpi=80)
    plt.close(fig)

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--size",type=int,default=700)
    p.add_argument("--volume-size",type=int,default=144)
    p.add_argument("--animation-size",type=int,default=420)
    p.add_argument("--iterations",type=int,default=180)
    a = p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    # Fixed point with |z|>2 must not be rejected using the Mandelbrot radius.
    assert escape(np.array([3+0j]),np.array([-6+0j]),10)[0] == 11
    assert escape(np.array([0j]),np.array([3+0j]),10)[0] <= 10
    assert escape(np.array([0j]),np.array([0j]),10)[0] == 11
    slices(a.size,a.iterations)
    volume(a.volume_size,a.iterations)
    rotation(a.animation_size,min(a.iterations,120))

if __name__ == "__main__":
    main()
