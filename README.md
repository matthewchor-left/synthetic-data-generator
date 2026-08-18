# Synthetic nexplayground pose dataset generator

Blender-based generator that composites one `model/nexplayground.glb` instance over random
backgrounds from `bg/` and writes YOLO pose labels.

## Invocation

```bash
blender --background --python generate.py -- --count 1000
```

On macOS when `blender` is not on `PATH`, use the app bundle binary:

```bash
/Applications/Blender.app/Contents/MacOS/Blender --background --python generate.py -- --count 1000
```

Common options:

```bash
blender --background --python generate.py -- \
  --count 1000 \
  --seed 42 \
  --val-fraction 0.2 \
  --scale-min 0.10 \
  --scale-max 0.40 \
  --light-energy-min 0.5 \
  --light-energy-max 3.0 \
  --exposure-min -1.0 \
  --exposure-max 1.0 \
  --light-temperature-min 3000 \
  --light-temperature-max 7500 \
  --bg-dir bg \
  --model model/nexplayground.glb \
  --output output \
  --overwrite
```

Run stdlib checks (no Blender required):

```bash
python3 check.py
```

Visualize object-local axes and GLB landmarks in Blender (same import path as generation):

```bash
blender --python visualize_model.py
blender --background --python visualize_model.py -- \
  --output model/viz.png \
  --save-blend model/viz.blend
```

Overlay YOLO pose labels on generated images (requires `pip install pillow`):

```bash
python3 vis_labels.py --dataset output
python3 vis_labels.py --dataset output-scale-test --limit 10
```

The script parents RGB axis arrows to the imported nexplayground object origin and marks
each GLB landmark with a colored sphere.

## Output layout

```text
output/
  images/{train,val}/*.jpg
  labels/{train,val}/*.txt
  data.yaml
```

`data.yaml` is Ultralytics/YOLO pose compatible:

```yaml
path: /absolute/path/to/output
train: images/train
val: images/val
names:
  0: nexplayground
kpt_shape: [17, 3]
```

Each label line is:

```text
0 x_center y_center width height x1 y1 2 x2 y2 2 ... x17 y17 2
```

BBox values are normalized to image width/height and come from the rendered alpha
mask. Landmarks use the same normalization. Visibility is always `2`.

## Coordinate conventions

- Blender camera is fixed at the origin with zero rotation. A Blender camera looks
  along its local **-Z** axis, so world camera forward is `(0, 0, -1)`.
- The nexplayground is placed in front of the camera at negative world Z.
- Each sample uses a uniformly random 3D orientation (uniform quaternion on SO(3)).
- Landmarks are EMPTY objects embedded in `model/nexplayground.glb`. After import,
  all meshes are joined and landmarks are parented to the joined mesh. Landmark
  order in labels is alphabetical by empty name (17 landmarks total).
- YOLO class name is `nexplayground` (class id 0).

## Scale (`--scale-min` / `--scale-max`)

Values are **fractions of the shorter image side**, not Blender `object.scale` directly.

For `--scale-min 0.1 --scale-max 0.1`, each sample's longest projected bounding-box side
is ~10% of `min(image_width, image_height)` (e.g. ~37 px on a 500×368 background).

The generator binary-searches Blender object scale to hit that screen size.

## Rendering

- Background images are sampled uniformly with replacement from `bg/**/*.jpg|jpeg|png`.
- Background resolution and aspect ratio are preserved; composited output is JPEG
  quality 95.
- The GLB keeps its Principled/material shaders. Each sample adds one SUN light
  with a uniformly random direction over the full sphere, energy
  (`--light-energy-min` / `--light-energy-max`, default 0.5–3.0), color temperature
  (`--light-temperature-min` / `--light-temperature-max`, default 3000–7500 K), and
  scene exposure (`--exposure-min` / `--exposure-max`, default -1.0–1.0). Cast shadows
  stay disabled; there is no ground/receiving plane.
- Exposure is applied only during the Blender foreground render. Background photos
  are composited afterward and are not exposure-adjusted.
- The nexplayground is rendered with a transparent film (PNG/RGBA) and alpha-composited over the
  background. Blender 5.2 background mode writes the foreground to a temporary PNG because the
  `Render Result` pixel buffer stays empty. Final composited images are saved as JPEG quality 95.

## Safety checks

Generation fails clearly when:

- no backgrounds are found
- the model is missing or has no landmark EMPTY objects
- `--count`, `--val-fraction`, scale bounds, or lighting bounds are invalid
- output already contains generated data and `--overwrite` is not set
- placement cannot keep the full mesh and all landmarks inside the frame
