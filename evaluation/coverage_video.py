"""Add measured Cov10 to one clean replay or a synchronized 2 by 2 grid."""

import argparse
from bisect import bisect_right
from functools import lru_cache
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from evaluate import sha256
from replay import capture_frames, encode, load


def captions(meta, series):
    """Validate the recording and assign readings only to real map frames."""
    if not meta["clean"] or len(meta["panels"]) != 1:
        raise ValueError("Render each input separately with replay.py --clean")
    panel = meta["panels"][0]
    if any(series[k] != meta[k] for k in ("scene", "views")) or any(
        series[k] != panel[k] for k in ("mode", "seed")
    ):
        raise ValueError("Clip and coverage refer to different recordings")
    rows = series["measurements"]
    if [r["O"] for r in rows] != meta["anchors"] or not rows or rows[-1]["O"] != meta["views"]:
        raise ValueError("The saved checkpoints must match the coverage sequence")
    if rows[-1]["model_sha256"] != panel["model_sha256"]:
        raise ValueError("Final map mismatch")
    previous = None
    frames = []
    keys = capture_frames(meta["views"], round(meta["seconds"] * meta["fps"]))
    for row in rows:
        key = f"O{row['O']:04d}"
        if "model_hashes" in panel and panel["model_hashes"][key] != row["model_sha256"]:
            raise ValueError(f"Map mismatch at {key}")
        frame = meta["anchor_frames"][key]
        if frame != keys[row["O"] - 1] or (frames and frame <= frames[-1]):
            raise ValueError(f"Incorrect frame for {key}")
        value = row["cov10_pct"]
        delta = None if previous is None else value - previous
        if not 0 <= value <= 100 or row["delta_pp"] != delta:
            raise ValueError(f"Invalid Cov10 measurement for {key}")
        previous = value
        frames.append(frame)
    return [
        rows[i - 1] if i else None for i in (bisect_right(frames, f) for f in range(meta["frames"]))
    ]


@lru_cache(None)
def font(size, bold):
    import matplotlib

    family = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / family
    return ImageFont.truetype(str(path), size)


@lru_cache(maxsize=64)
def reading(width, value=None, change=None):
    """Keep the frame clear of scene names, capture counters and controls."""
    height = 2 * round(width * 0.026)
    image = Image.new("RGB", (width, height), "white")
    if value is None:
        return np.asarray(image)
    draw = ImageDraw.Draw(image)
    x = width - round(width * 0.022)
    y = round(height * 0.55)
    if change is not None:
        precision = 3 if 0 < abs(change) < 0.005 else 2
        text = f"Δ {change:+.{precision}f} pp"
        face = font(round(width * 0.021), False)
        tint = "#a94a22" if change < 0 else "#087971"
        draw.text((x, y), text, font=face, fill=tint, anchor="rm")
        x -= round(face.getlength(text) + width * 0.018)
    draw.text(
        (x, y),
        f"Cov10  {value:.2f}%",
        font=font(round(width * 0.023), True),
        fill="#102a3b",
        anchor="rm",
    )
    return np.asarray(image)


def compose(videos, metadata, readings):
    grid = len(videos) == 4
    columns = 2 if grid else 1
    width = 960 if grid else 1440
    panel_h = 2 * round(width * 0.44)
    strip_h = reading(width).shape[0]
    height = panel_h + strip_h
    out = np.empty((columns * height, columns * width, 3), np.uint8)
    for frame in range(metadata[0]["frames"]):
        for i, video in enumerate(videos):
            ok, image = video.read()
            if not ok:
                raise ValueError(f"Truncated video {i + 1} at frame {frame}")
            x, y = (i % columns) * width, (i // columns) * height
            row = readings[i][frame]
            values = (row["cov10_pct"], row["delta_pp"]) if row else ()
            out[y : y + strip_h, x : x + width] = reading(width, *values)
            panel = cv2.resize(image, (width, panel_h), interpolation=cv2.INTER_AREA)
            out[y + strip_h : y + height, x : x + width] = cv2.cvtColor(panel, cv2.COLOR_BGR2RGB)
        yield out


def render(clips, coverage, output):
    sidecar = output.with_suffix(".json")
    if output.suffix.lower() != ".mp4" or output.exists() or sidecar.exists():
        raise ValueError("Choose an unused .mp4 path and matching .json sidecar")
    if len(clips) not in (1, 4) or len(coverage) != len(clips):
        raise ValueError("Pair one or four clean clips with their measurements in the same order")
    metadata = [load(path.with_suffix(".json")) for path in clips]
    series = [load(path) for path in coverage]
    readings = [captions(m, s) for m, s in zip(metadata, series)]
    meta = metadata[0]
    timing = ("fps", "frames", "seconds", "hold", "views")
    cv2.setNumThreads(1)
    videos = []
    try:
        for clip, m in zip(clips, metadata):
            if any(m[k] != meta[k] for k in timing):
                raise ValueError("Render all inputs with the same timing and budget")
            if "video_sha256" in m and sha256(clip) != m["video_sha256"]:
                raise ValueError(f"Video checksum mismatch for {clip}")
            stream = cv2.VideoCapture(str(clip))
            videos.append(stream)
            if (
                not stream.isOpened()
                or int(stream.get(cv2.CAP_PROP_FRAME_COUNT)) != m["frames"]
                or (abs(stream.get(cv2.CAP_PROP_FPS) - m["fps"]) > 0.001)
            ):
                raise ValueError(f"Missing video or inconsistent frame rate/count for {clip}")
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
            path = Path(tmp) / output.name
            size = encode(compose(videos, metadata, readings), path, meta["fps"])
            report = dict(
                size=size,
                video_sha256=sha256(path),
                **{k: meta[k] for k in timing},
                panels=series,
                anchor_frames=[m["anchor_frames"] for m in metadata],
            )
            path.replace(output)
            sidecar.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    finally:
        for stream in videos:
            stream.release()
    print(f"Wrote {output} and {sidecar}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clips", type=Path, nargs="+", required=True)
    parser.add_argument("--coverage", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    render(**vars(parser.parse_args()))
