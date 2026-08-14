#!/usr/bin/env python3
"""Overlay YOLO pose labels on dataset images for visual inspection.

Writes PNGs when Pillow is installed (`pip install pillow`), otherwise self-contained HTML.

Example:
  python3 vis_labels.py --dataset output
  python3 vis_labels.py --dataset output-scale-test --limit 10
"""

from __future__ import annotations

import argparse
import base64
import html
import json
from pathlib import Path

from common import DEFAULT_KEYPOINTS_PATH

try:
    from PIL import Image, ImageDraw
except ImportError:
    Image = None  # type: ignore[assignment,misc]
    ImageDraw = None  # type: ignore[assignment,misc]

KEYPOINT_COLORS = (
    "#ff4040",
    "#ffc840",
    "#40c8ff",
    "#c840ff",
    "#40ff80",
    "#ff80c8",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Dataset root with images/{train,val} and labels/{train,val}",
    )
    parser.add_argument("--images", type=Path, default=None)
    parser.add_argument("--labels", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--keypoints",
        type=Path,
        default=DEFAULT_KEYPOINTS_PATH,
        help="Used only for keypoint names in overlays",
    )
    parser.add_argument("--split", choices=("train", "val", "both"), default="both")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args(argv)


def load_keypoint_names(path: Path) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [item["name"] for item in data["keypoints"]]


def parse_yolo_pose_line(line: str) -> tuple[tuple[float, float, float, float], list[tuple[float, float, int]]]:
    parts = line.strip().split()
    if len(parts) < 5 or (len(parts) - 5) % 3 != 0:
        raise ValueError(f"Invalid YOLO pose label: {line!r}")
    bbox = tuple(float(parts[i]) for i in range(1, 5))
    keypoints: list[tuple[float, float, int]] = []
    for index in range(5, len(parts), 3):
        keypoints.append((float(parts[index]), float(parts[index + 1]), int(float(parts[index + 2]))))
    return bbox, keypoints


def bbox_to_xyxy(
    bbox: tuple[float, float, float, float],
    width: int,
    height: int,
) -> tuple[float, float, float, float]:
    cx, cy, bw, bh = bbox
    x0 = (cx - bw / 2.0) * width
    y0 = (cy - bh / 2.0) * height
    x1 = (cx + bw / 2.0) * width
    y1 = (cy + bh / 2.0) * height
    return x0, y0, x1, y1


def parse_label_file(label_path: Path) -> list[tuple[tuple[float, float, float, float], list[tuple[float, float, int]]]]:
    lines = [line for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"Empty label file: {label_path}")
    return [parse_yolo_pose_line(line) for line in lines]


def vis_png(
    image_path: Path,
    annotations: list[tuple[tuple[float, float, float, float], list[tuple[float, float, int]]]],
    output_path: Path,
    names: list[str],
) -> None:
    assert Image is not None and ImageDraw is not None
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    width, height = image.size
    rgb_colors = tuple(tuple(int(c[i : i + 2], 16) for i in (1, 3, 5)) for c in KEYPOINT_COLORS)

    for bbox, keypoints in annotations:
        x0, y0, x1, y1 = bbox_to_xyxy(bbox, width, height)
        draw.rectangle((x0, y0, x1, y1), outline=(0, 255, 0), width=2)
        for index, (kx, ky, visibility) in enumerate(keypoints):
            if visibility == 0:
                continue
            px = kx * width
            py = ky * height
            color = rgb_colors[index % len(rgb_colors)]
            radius = 5
            draw.ellipse(
                (px - radius, py - radius, px + radius, py + radius),
                fill=color,
                outline=(0, 0, 0),
                width=1,
            )
            name = names[index] if index < len(names) else str(index)
            draw.text((px + 6, py - 6), name, fill=color)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def vis_html(
    image_path: Path,
    annotations: list[tuple[tuple[float, float, float, float], list[tuple[float, float, int]]]],
    output_path: Path,
    names: list[str],
) -> None:
    mime = "image/jpeg" if image_path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    payload = []
    for bbox, keypoints in annotations:
        payload.append(
            {
                "bbox": bbox,
                "keypoints": [
                    {
                        "x": kx,
                        "y": ky,
                        "v": visibility,
                        "name": names[index] if index < len(names) else str(index),
                        "color": KEYPOINT_COLORS[index % len(KEYPOINT_COLORS)],
                    }
                    for index, (kx, ky, visibility) in enumerate(keypoints)
                ],
            }
        )

    page = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{html.escape(image_path.name)}</title>
<style>body{{margin:0;background:#111;color:#eee;font-family:sans-serif}} canvas{{display:block;max-width:100%}}</style>
</head><body>
<canvas id="c"></canvas>
<script>
const img = new Image();
const data = {json.dumps(payload)};
img.onload = () => {{
  const c = document.getElementById('c');
  c.width = img.width; c.height = img.height;
  const ctx = c.getContext('2d');
  ctx.drawImage(img, 0, 0);
  for (const ann of data) {{
    const [cx, cy, bw, bh] = ann.bbox;
    const x0 = (cx - bw / 2) * img.width;
    const y0 = (cy - bh / 2) * img.height;
    const x1 = (cx + bw / 2) * img.width;
    const y1 = (cy + bh / 2) * img.height;
    ctx.strokeStyle = '#00ff00'; ctx.lineWidth = 2;
    ctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
    for (const kpt of ann.keypoints) {{
      if (kpt.v === 0) continue;
      const px = kpt.x * img.width, py = kpt.y * img.height;
      ctx.fillStyle = kpt.color; ctx.strokeStyle = '#000'; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.arc(px, py, 5, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.fillStyle = kpt.color; ctx.font = '14px sans-serif';
      ctx.fillText(kpt.name, px + 6, py - 6);
    }}
  }}
}};
img.src = 'data:{mime};base64,{encoded}';
</script></body></html>"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(page, encoding="utf-8")


def vis_pair(
    image_path: Path,
    label_path: Path,
    output_path: Path,
    names: list[str],
    use_png: bool,
) -> None:
    annotations = parse_label_file(label_path)
    if use_png:
        vis_png(image_path, annotations, output_path, names)
    else:
        vis_html(image_path, annotations, output_path.with_suffix(".html"), names)


def iter_jobs(
    images_dir: Path,
    labels_dir: Path,
    output_dir: Path,
    limit: int | None,
) -> list[tuple[Path, Path, Path]]:
    jobs: list[tuple[Path, Path, Path]] = []
    for image_path in sorted(images_dir.glob("*")):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        label_path = labels_dir / f"{image_path.stem}.txt"
        if not label_path.is_file():
            continue
        jobs.append((image_path, label_path, output_dir / image_path.name))
        if limit is not None and len(jobs) >= limit:
            break
    return jobs


def run_split(
    images_dir: Path,
    labels_dir: Path,
    output_dir: Path,
    names: list[str],
    limit: int | None,
    use_png: bool,
) -> int:
    jobs = iter_jobs(images_dir, labels_dir, output_dir, limit)
    for image_path, label_path, output_path in jobs:
        vis_pair(image_path, label_path, output_path, names, use_png)
    return len(jobs)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    names = load_keypoint_names(args.keypoints.resolve())
    use_png = Image is not None
    if not use_png:
        print("Pillow not installed; writing HTML previews instead (pip install pillow for PNG output)")

    if args.dataset is not None:
        dataset = args.dataset.resolve()
        splits = ("train", "val") if args.split == "both" else (args.split,)
        total = 0
        for split in splits:
            count = run_split(
                dataset / "images" / split,
                dataset / "labels" / split,
                (args.output or dataset / "vis") / split,
                names,
                args.limit,
                use_png,
            )
            total += count
            ext = "PNG" if use_png else "HTML"
            print(f"{split}: wrote {count} {ext} files to {(args.output or dataset / 'vis') / split}")
        if total == 0:
            raise SystemExit("No image/label pairs found")
        return 0

    if args.images is None or args.labels is None:
        raise SystemExit("Provide --dataset or both --images and --labels")
    output_dir = args.output or (args.images.parent / "vis" / args.images.name)
    count = run_split(args.images.resolve(), args.labels.resolve(), output_dir.resolve(), names, args.limit, use_png)
    if count == 0:
        raise SystemExit("No image/label pairs found")
    ext = "PNG" if use_png else "HTML"
    print(f"Wrote {count} {ext} files to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
