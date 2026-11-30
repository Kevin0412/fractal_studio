"""Render native Fractal Studio demonstration artifacts on a CPU runner."""
import argparse
import json
import math
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

BASE = "http://127.0.0.1:18080"


def request(path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(BASE + path, data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1200) as res:
        return json.load(res)


def wait_backend() -> None:
    for _ in range(120):
        try:
            with urllib.request.urlopen(BASE + "/api/system/check", timeout=2):
                return
        except OSError:
            time.sleep(1)
    raise RuntimeError("Backend did not start")


def artifact(url: str, target: Path) -> None:
    with urllib.request.urlopen(BASE + url, timeout=120) as response:
        target.write_bytes(response.read())
    if not target.stat().st_size:
        raise RuntimeError(f"Empty artifact: {target}")


def completed(path: str, payload: dict[str, Any], out: Path) -> dict[str, Any]:
    result = request(path, payload)
    (out / "response.json").write_text(json.dumps(result, indent=2))
    if result.get("status") != "completed":
        raise RuntimeError(result)
    return result


def ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args],
                   check=True)


def validate_video(path: Path) -> None:
    probe = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,nb_frames,duration",
        "-of", "json", str(path)], text=True)
    streams = json.loads(probe)["streams"]
    if not streams or int(streams[0].get("nb_frames", "0")) < 2:
        raise RuntimeError(f"Invalid video: {path}")
    path.with_suffix(".probe.json").write_text(probe)


def encode_frames(directory: Path, target: Path, fps: int) -> None:
    ffmpeg("-framerate", str(fps), "-i", str(directory / "%06d.png"),
           "-c:v", "libx264", "-preset", "fast", "-crf", "18",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target))
    validate_video(target)


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)


def explain_ln_map(out: Path, result: dict[str, Any], fps: int, depth: float) -> None:
    """Use the actual backend strip and MP4, with a geometric sampling overlay."""
    source = out / "mandelbrot-zoom.mp4"
    decoded = out / "_decoded"
    frames = out / "_explanation"
    decoded.mkdir()
    frames.mkdir()
    ffmpeg("-i", str(source), "-start_number", "0", str(decoded / "%06d.png"))
    files = sorted(decoded.glob("*.png"))
    if len(files) < 2:
        raise RuntimeError("No decoded zoom frames")
    strip = Image.open(out / "ln_map.png").convert("RGB")
    sw, sh = strip.size
    display = strip.resize((420, 510), Image.Resampling.LANCZOS)
    final = Image.open(out / "final_frame.png").convert("RGB")
    final.thumbnail((240, 135))
    small, medium, large = font(16), font(22), font(32)
    aspect = result["width"] / result["height"]
    width_s = result["actualWidthS"]
    k_start = math.log(4) - math.log(math.sqrt(aspect * aspect + 1))
    for i, file in enumerate(files):
        progress = i / (len(files) - 1)
        octaves = progress * depth
        k = k_start - octaves * math.log(2)
        canvas = Image.new("RGB", (1280, 720), "#0d1220")
        draw = ImageDraw.Draw(canvas)
        draw.text((24, 16), "One log-polar map, many zoom frames", font=large, fill="white")
        draw.text((24, 62), "theta = 2*pi*x/S    |    r = 4*exp(-2*pi*y/S)", font=medium, fill="#a7c7e6")
        draw.text((24, 99), "Native ln-map strip / angular axis", font=small, fill="white")
        canvas.paste(display, (24, 126))
        # The log-polar image of the rectangular viewport boundary.
        # The exact angle seam is periodic. Interior pixels sample deeper rows.
        points: list[tuple[float, float]] = []
        for x in range(420):
            theta = 2 * math.pi * x / 419
            r = math.exp(k) * min(aspect / max(abs(math.cos(theta)), 1e-12),
                                  1 / max(abs(math.sin(theta)), 1e-12))
            row = (math.log(4) - math.log(r)) * width_s / (2 * math.pi)
            y = 126 + row / max(sh - 1, 1) * 509
            points.append((24 + x, y))
        for a, b in zip(points, points[1:]):
            if 126 <= a[1] <= 635 and 126 <= b[1] <= 635:
                draw.line([a, b], fill="#ffffff", width=3)
        draw.text((24, 646), "White curve: viewport boundary in log radius", font=small, fill="white")
        draw.text((24, 670), "Deeper rows -> closer to zoom center", font=small, fill="#a7c7e6")
        draw.text((470, 99), "Actual backend warp / video frame", font=small, fill="white")
        with Image.open(file) as frame:
            canvas.paste(frame.convert("RGB").resize((784, 441), Image.Resampling.LANCZOS), (470, 126))
        draw.text((470, 578), f"Zoom: 2^{octaves:.2f}   |   frame {i+1}/{len(files)}", font=medium, fill="white")
        draw.text((470, 612), "Sample strip; use final frame for the", font=small, fill="#a7c7e6")
        draw.text((470, 638), "central region beyond strip coverage.", font=small, fill="#a7c7e6")
        final_small = final.copy()
        final_small.thumbnail((150, 84))
        canvas.paste(final_small, (1104, 592))
        draw.text((1104, 682), "Final frame", font=small, fill="white")
        canvas.save(frames / f"{i:06d}.png")
    encode_frames(frames, out / "ln-map-explained.mp4", fps)
    import shutil
    shutil.rmtree(decoded)
    shutil.rmtree(frames)


def zoom(out: Path) -> None:
    fps, depth = 24, 18.0
    result = completed("/api/video/export", {
        "variant": "mandelbrot", "centerRe": -0.743643887037151,
        "centerIm": 0.13182590420533, "depthOctaves": depth,
        "secondsPerOctave": 0.65, "fps": fps, "width": 960, "height": 540,
        "iterations": 768, "colorMap": "ember_blue", "lnMapColorMode": "escape",
        "widthS": 2048, "lnMapMode": "standard", "lnMapEngine": "openmp",
        "lnMapScalar": "fp64", "videoEncoder": "software", "cudaWarp": False,
        "truncateOnInterior": False, "background": False,
    }, out)
    artifact(result["videoDownloadUrl"], out / "mandelbrot-zoom.mp4")
    for key, name in [("lnMapDownloadUrl", "ln_map.png"),
                      ("finalFrameDownloadUrl", "final_frame.png"),
                      ("startFrameDownloadUrl", "start_frame.png"),
                      ("endFrameDownloadUrl", "end_frame.png"),
                      ("reportDownloadUrl", "video_export.json")]:
        artifact(result[key], out / name)
    validate_video(out / "mandelbrot-zoom.mp4")
    explain_ln_map(out, result, fps, depth)


def transition(out: Path) -> None:
    result = completed("/api/video/transition", {
        "transitionFrom": "mandelbrot", "transitionTo": "burning_ship",
        "animationMode": "rotation", "thetaStartDeg": 0, "thetaEndDeg": 90,
        "centerRe": -0.5, "centerIm": 0.0, "scale": 3.1,
        "width": 768, "height": 432, "iterations": 256,
        "fps": 24, "durationSec": 6, "colorMap": "ember_blue",
        "engine": "auto", "scalarType": "fp64", "background": False,
        "videoEncoder": "software",
    }, out)
    artifact(result["videoDownloadUrl"], out / "mandelbrot-to-burning-ship.mp4")
    artifact(result["startFrameDownloadUrl"], out / "mandelbrot.png")
    artifact(result["endFrameDownloadUrl"], out / "burning_ship.png")
    artifact(result["reportDownloadUrl"], out / "transition_export.json")
    validate_video(out / "mandelbrot-to-burning-ship.mp4")


def mesh(out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import trimesh
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    result = completed("/api/transition/mesh", {
        "transitionFrom": "mandelbrot", "transitionTo": "burning_ship",
        "centerX": -0.5, "centerY": 0.0, "centerZ": 0.0, "extent": 2.2,
        "resolution": 96, "iterations": 128, "iso": 0.5,
        "engine": "auto", "scalarType": "fp32",
    }, out)
    artifact(result["glbUrl"], out / "transition_mesh.glb")
    artifact(result["stlUrl"], out / "transition_mesh.stl")
    model = trimesh.load(out / "transition_mesh.stl", force="mesh")
    if model.is_empty or not len(model.faces):
        raise RuntimeError("Empty transition mesh")
    triangles = model.vertices[model.faces]
    frames = out / "_turntable"
    frames.mkdir()
    fig = plt.figure(figsize=(9.6, 5.4), dpi=100, facecolor="#0d1220")
    ax = fig.add_axes([0.02, 0.03, 0.96, 0.87], projection="3d", facecolor="#0d1220")
    bounds = model.bounds
    center = bounds.mean(axis=0)
    half = max(bounds[1] - bounds[0]) * 0.58
    ax.set_xlim(center[0] - half, center[0] + half)
    ax.set_ylim(center[1] - half, center[1] + half)
    ax.set_zlim(center[2] - half, center[2] + half)
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()
    # Fixed world-space illumination preserves geometry across camera rotation.
    light = np.array([0.4, -0.7, 0.6])
    light /= np.linalg.norm(light)
    intensity = 0.25 + 0.75 * np.abs(model.face_normals @ light)
    rgb = intensity[:, None] * np.array([0.35, 0.8, 1.0])
    ax.add_collection3d(Poly3DCollection(triangles, facecolors=rgb, linewidths=0))
    fig.text(0.04, 0.95, "Mandelbrot / Burning Ship transition volume",
             color="white", fontsize=19)
    fig.text(0.04, 0.90, f"Native marching cubes  |  96^3 samples  |  {len(model.faces):,} triangles",
             color="#a7c7e6", fontsize=11)
    for i in range(96):
        ax.view_init(elev=23 + 10 * math.sin(2 * math.pi * i / 96), azim=360 * i / 96)
        fig.savefig(frames / f"{i:06d}.png", dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)
    encode_frames(frames, out / "transition-volume-turntable.mp4", 24)
    import shutil
    shutil.copyfile(frames / "000020.png", out / "transition-volume.png")
    shutil.rmtree(frames)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demo", choices=["zoom", "transition", "mesh"])
    args = parser.parse_args()
    out = Path("showcase-output") / args.demo
    out.mkdir(parents=True, exist_ok=True)
    wait_backend()
    {"zoom": zoom, "transition": transition, "mesh": mesh}[args.demo](out)


if __name__ == "__main__":
    main()
