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
mask. Landmarks use the same normalization. Visibility is always `2` (visible / labeled
in YOLO pose terms).

### Landmark index (`kpt` id)

Each label file has one line per object. After the class id and bbox (5 values), landmarks
appear as triplets `(x, y, visibility)` in **alphabetical order by GLB EMPTY name**.
Index `k` (0–16) is landmark `k` in the table below — the `k`th triplet in the line.

| Index | GLB EMPTY name | Label triplet position (1-based field #) |
|------:|----------------|------------------------------------------|
| 0 | `back-center` | fields 6–8 (`x`, `y`, `v`) |
| 1 | `back-left-center` | fields 9–11 |
| 2 | `back-right-center` | fields 12–14 |
| 3 | `front-center` | fields 15–17 |
| 4 | `front-left-center` | fields 18–20 |
| 5 | `front-right-center` | fields 21–23 |
| 6 | `left-center` | fields 24–26 |
| 7 | `right-center` | fields 27–29 |
| 8 | `top-back-center` | fields 30–32 |
| 9 | `top-back-left` | fields 33–35 |
| 10 | `top-back-right` | fields 36–38 |
| 11 | `top-center` | fields 39–41 |
| 12 | `top-front-center` | fields 42–44 |
| 13 | `top-front-left` | fields 45–47 |
| 14 | `top-front-right` | fields 48–50 |
| 15 | `top-left-center` | fields 51–53 |
| 16 | `top-right-center` | fields 54–56 |

For zero-based parsing: landmark index `k` starts at token `5 + 3*k` (`x`), then `y`, then
`visibility`.

Example (truncated) — index 0 is `back-center` at `(x1, y1)`, index 3 is `front-center`
at `(x4, y4)`:

```text
0 0.50 0.50 0.20 0.30  x1 y1 2  ...  x4 y4 2  ...
  ^class  ^bbox (cx cy w h)  ^kpt0      ^kpt3
```

The canonical name list is `NEXPLAYGROUND_LANDMARK_NAMES` in `common.py` and must match
the EMPTY objects in `model/nexplayground.glb`.

## Coordinate conventions

- Blender camera is fixed at the origin with zero rotation. A Blender camera looks
  along its local **-Z** axis, so world camera forward is `(0, 0, -1)`.
- The nexplayground is placed in front of the camera at negative world Z.
- Each sample uses a uniformly random 3D orientation (uniform quaternion on SO(3)).
- Landmarks are EMPTY objects embedded in `model/nexplayground.glb`. After import,
  all meshes are joined and landmarks are parented to the joined mesh. Label order is
  alphabetical by empty name; see **Landmark index** above for the id → name mapping.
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
- The GLB keeps its Principled/material shaders by default. Each sample adds one SUN light
  with a uniformly random direction over the full sphere, energy
  (`--light-energy-min` / `--light-energy-max`, default 0.5–3.0), color temperature
  (`--light-temperature-min` / `--light-temperature-max`, default 3000–7500 K), and
  scene exposure (`--exposure-min` / `--exposure-max`, default -1.0–1.0). Cast shadows
  stay disabled; there is no ground/receiving plane.
- Pass `--unlit` for the legacy render path: Principled materials are converted to
  emission shaders (base color drives emitted color) and no SUN light is added.
- Pass `--mixed` to render each sample twice (lit + unlit foreground) and blend the
  two passes 50/50 before compositing over the background. Mutually exclusive with
  `--unlit`.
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
