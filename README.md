# Keystone

**Keystone: Proper Refinement Matters More Than Accurate SfM Initialization**<br>
Sithu Aung, Viktor Kocur, Yaqing Ding, Torsten Sattler, Zuzana Kukelova

[Paper](https://arxiv.org/abs/2611.39121) | [Project page](https://keystone-refine.github.io/)

Keystone refines the cameras of a reconstruction. It takes initial poses and intrinsics from any source
(a feed-forward model such as Pi3X, VGGT-μ or DVLT, a calibration tool, or the COLMAP model of another
method), matches the images, and runs rounds of triangulation and bundle adjustment. Only the cameras of the
initialization are used, not its depth or points.

This package is the method as a library and a command. The code that reproduces the paper's benchmarks is
on the [`main` branch](https://github.com/sithu31296/keystone/tree/main).

## Installation

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # a CUDA build of torch
pip install keystone_sfm
```

The package is imported as `keystone_sfm` and installs the command `keystone`. The default matcher (LoMa) needs a GPU; the refinement runs on the
GPU when there is one and on the CPU otherwise (see [GPU backend](#gpu-backend)). For the matchers of [vismatch](https://github.com/gmberton/vismatch): `pip install keystone_sfm[vismatch]`.

## Python

Keystone has four pieces:

| | |
|---|---|
| `keystone_sfm.Cameras` | the initial cameras: a pose and intrinsics per image |
| `keystone_sfm.Matches` | keypoints of every image and matches between image pairs |
| `keystone_sfm.refine(cameras, matches, ...)` | verifies the matches, refines the cameras, returns a `Result` |
| `keystone_sfm.Result` | the refined cameras, the COLMAP model and a report |

`keystone_sfm.reconstruct` runs everything in one call: it makes the initial cameras, matches the images and
refines.

```python
import keystone_sfm

result = keystone_sfm.reconstruct("path/to/images", init="path/to/sparse/0")   # init: see "Initial cameras"
result.write("out/sparse")                                                      # a COLMAP model
```

The same, step by step:

```python
cameras = keystone_sfm.Cameras.from_colmap("path/to/sparse/0")   # initial cameras
matches = keystone_sfm.match_images(image_paths)                 # LoMa keypoints and matches of all pairs
result = keystone_sfm.refine(cameras, matches, camera_model="SIMPLE_RADIAL", camera_sharing="size")
result.write("out/sparse")
```

### Initial cameras: `keystone_sfm.Cameras`

```python
keystone_sfm.Cameras(image_names, cam_from_world=None, world_from_cam=None, K=None, cameras=None,
                     fixed=False, axes="opencv")
```

| Argument | |
|---|---|
| `image_names` | one name per image; the same names as in the `Matches` (file names, or paths relative to the image folder) |
| `cam_from_world` | (N, 3, 4) or (N, 4, 4) world-to-camera poses, as COLMAP, VGGT and VGGT-μ give them |
| `world_from_cam` | camera-to-world poses instead, as Pi3, DUSt3R and DVLT give them |
| `axes` | `"opencv"` (x right, y down, z forward; COLMAP and most models) or `"opengl"` (NeRF-style poses) |
| `K` | (N, 3, 3) or (3, 3) intrinsics in pixels of the original images; the cameras are `PINHOLE` |
| `cameras` | instead of `K`: one `pycolmap.Camera` per image (any COLMAP model, with distortion), or one for all |
| `fixed` | `True`: keep all intrinsics fixed (known calibration); `False`: refine them |

Give one of the two pose arguments and one of `K` and `cameras`. An image with a NaN pose (or a NaN `K`, or a
`None` camera) has no initial value: images without a pose are registered during the refinement, and unknown
intrinsics take the median of the others.

Other sources:

```python
cameras = keystone_sfm.Cameras.from_colmap("path/to/sparse/0")   # a COLMAP model (folder or pycolmap.Reconstruction)
cameras = keystone_sfm.Cameras.load("cameras.h5")               # saved with cameras.save("cameras.h5")
```

**From a feed-forward model.** Write a function that returns the `Cameras` of a list of image paths and give
it to `reconstruct` as `init`:

```python
def predict(image_paths):
    world_from_cam, K = my_model(image_paths)     # K in original image pixels
    return keystone_sfm.Cameras(image_paths, world_from_cam=world_from_cam, K=K)

result = keystone_sfm.reconstruct("path/to/images", init=predict)
```

When a scene has more images than the model takes at once (`chunking.chunk_size`, 60 by default), Keystone
calls the function on overlapping chunks and places them in one frame (`keystone_sfm.predict_in_chunks`).
`examples/` has such functions for [Pi3X](https://github.com/yyfz/Pi3),
[VGGT-μ](https://www.davnords.com/vggt-mu), [VGGT-Ω](https://github.com/facebookresearch/vggt-omega) and
[DVLT](https://github.com/nv-tlabs/dvlt), each a short script:
`python examples/pi3x.py path/to/images path/to/output`. Install the model first (see the header of each
file). The model's intrinsics are usually in the pixels of its resized input: bring them back to the
original images (the examples show how).

**From an SfM pipeline.** `examples/colmap.py` runs COLMAP (through pycolmap) and refines its model;
`examples/gluemap.py` runs [GLUEMAP](https://github.com/colmap/gluemap) up to its global mapping and refines
the coarse model in place of GLUEMAP's own refinement.

**Distorted images.** Feed-forward models expect undistorted images. With a calibration (e.g. from
[LiteCalib](https://github.com/kocurvik/litecalib)), `keystone_sfm.undistort_images` writes undistorted copies
and their pinhole cameras; run the model on those, and give Keystone the original images with the calibrated
cameras: undistortion keeps the camera frame, so the poses carry over. `examples/litecalib_vggt_mu.py` does this.

### Chunking

When `init` is a predict function and a scene has more images than `chunk_size`, Keystone predicts
overlapping chunks and places them in one frame by similarity transformations estimated from the cameras they
share. Other kinds of `init` (a COLMAP model, saved cameras) are not chunked. The options are in
`config["chunking"]`:

| Option | Default | Meaning |
|---|---|---|
| `chunk_size` | 60 | images per call of the predict function: as many as the model fits in GPU memory |
| `layout` | `"retrieval"` | how the chunks are formed: `"retrieval"` (unordered photos, grouped by image retrieval with MegaLoc), `"sequence"` (one video, frames in name order) or `"sessions"` (several videos, images named `<session>_<timestamp>.<ext>`) |

The `video` preset sets `layout="sequence"`. To get or save the cameras before refining, call it directly:

```python
cameras = keystone_sfm.predict_in_chunks(predict, image_paths, {"chunk_size": 40, "layout": "sequence"})
cameras.save("cameras.h5")
```

### Matches: `keystone_sfm.Matches`

```python
matches = keystone_sfm.match_images(image_paths)                    # LoMa, all pairs
matches = keystone_sfm.match_images(image_paths, pairs, matcher)    # chosen pairs, another matcher
```

`pairs` is a list of image index pairs (default: all). For large scenes `keystone_sfm.select_pairs(image_paths)`
picks them by retrieval or by sequence order.

**Another matcher** is any object with one of two interfaces:

```python
class MyMatcher:                                  # extracts once per image (like LoMa)
    def extract(self, path):                      # -> keypoints (K, 2), and anything match() needs
        ...
    def match(self, features1, features2):        # -> matched keypoint indices (M, 2)
        ...

class MyPairMatcher:                              # matches pairs directly (dense matchers, vismatch)
    def match_pair(self, path1, path2):           # -> matched coordinates (M, 2) in each image
        ...
```

A pair matcher's coordinates are merged into keypoints per image (within `matching.merge_radius` pixels).
`keystone_sfm.VismatchMatcher(name)` wraps the matchers of vismatch; in options, `matcher: "vismatch:<name>"`.

**Your own matches:**

```python
matches = keystone_sfm.Matches(image_names, image_sizes, keypoints, pairs)
#   image_sizes: (N, 2) height and width;  keypoints: per image (K, 2) xy;
#   pairs: {(i, j): (M, 2) indices into keypoints[i] and keypoints[j]}
matches = keystone_sfm.Matches.from_named({name: keypoints}, {(name1, name2): indices}, image_sizes="path/to/images")
```

Keypoints are in pixels of the original images, with (0, 0) at the top-left corner of the image (COLMAP's
convention: the center of the top-left pixel is (0.5, 0.5)). The matches need not be verified; `refine`
verifies them. `matches.save("matches.h5")` and `keystone_sfm.Matches.load` keep them.

### Refinement: `keystone_sfm.refine`

```python
result = keystone_sfm.refine(cameras, matches, options=None, **overrides)
```

`options` is a `keystone_sfm.RefinementOptions`, a dict of its fields, or `None`; keyword arguments override
single fields. The ones you are most likely to set:

| Option | Default | |
|---|---|---|
| `camera_model` | that of the initial cameras | the COLMAP camera model to refine (see [Camera models](#camera-models)) |
| `camera_sharing` | `"image"` | which images share a camera: `"image"` (each its own), `"size"` (one per image size), `"single"`, `"exif"` (one per camera body, lens and focal length), a list with a camera id per image, or a list of groups of image names or indices |
| `refine_focal_length`, `refine_extra_params` | `True` | refine the focal lengths and the distortion (of cameras that are not fixed) |
| `refine_principal_point` | `None` | `None`: refined for shared cameras, fixed for one camera per image |
| `verification` | `"auto"` | `"fundamental"`, `"relative_pose"` (5-point with the initial cameras: for calibrated cameras, also when they are refined), or `"auto"` (relative pose for fixed cameras) |
| `backend` | `"auto"` | where the rounds run: `"gpu"`, `"cpu"`, or `"auto"` (the GPU when CUDA is available); see [GPU backend](#gpu-backend) |
| `batched_triangulation` | `True` | GPU backend: triangulate all images in one step (several times faster, nearly the same points) or, with `False`, image by image as COLMAP |
| `num_rounds` | 5 | rounds of triangulation and bundle adjustment |
| `ba_function_tolerance` | `1e-6` | bundle adjustment stops when an iteration lowers the cost by less than this fraction; `1e-4` or `1e-3` is several times faster with nearly the same result |

The rest (RANSAC and filtering thresholds, iterations, threads) are listed by `keystone --print-config`.

### Result

| | |
|---|---|
| `result.cameras` | the refined `keystone_sfm.Cameras` (with `pycolmap` cameras) |
| `result.reconstruction` | the `pycolmap.Reconstruction`: cameras, images and 3D points |
| `result.write(path, text=False)` | write the COLMAP model |
| `result.refined` | `False` if no 3D points remained (too few verified matches, or initial cameras too far off); the result then holds the initial cameras |
| `result.report` | numbers of pairs, verified pairs, points and observations, mean reprojection error, timings, implausible intrinsics, the backend used (`"cpu"` or `"gpu"`), and the options used |

### Options and config files

`reconstruct` takes a `keystone_sfm.Config`: the options of the refinement, the matching and the chunking.

```python
config = keystone_sfm.Config.from_dict({"refinement": {"camera_model": "OPENCV"}, "chunking": {"layout": "sequence"}})
config = keystone_sfm.Config.load("my.yaml", preset="video")    # .yaml, .toml or .json
config.save("my.yaml")
result = keystone_sfm.reconstruct("path/to/images", init, config)   # or the dict or the file path directly
result = keystone_sfm.refine(cameras, matches, config.refinement)
```

Presets: `photos` (the defaults) and `video` (one camera, principal point fixed, frames chunked in name
order). Unknown keys are errors, with the closest valid name.

## Command line

```bash
keystone --images path/to/images --init path/to/sparse/0 --output out          # cameras of a COLMAP model
keystone --images path/to/images --init examples/pi3x.py:predict --output out  # cameras of a feed-forward model
```

`--init` is a COLMAP model, a `cameras.h5` file, or `file.py:function` / `module:function` naming a predict
function as above. The refined COLMAP model is written to `out/sparse`; the initial cameras (`cameras.h5`),
the matches (`matches.h5`), the options (`config.yaml`) and the report (`report.json`) are kept in `out`, and
the cameras and matches are reused when the command runs again.

| Option | Meaning |
|---|---|
| `--camera-model` | COLMAP camera model to refine |
| `--camera-sharing` | `image`, `size`, `single` or `exif` |
| `--fixed-intrinsics` | keep the intrinsics of the COLMAP model in `--init` fixed |
| `--preset` | `photos` (default) or `video` |
| `--backend` | where the refinement runs: `auto` (default; the GPU when there is one), `cpu` or `gpu` |
| `--matcher` | `loma` (default) or `vismatch:<name>` |
| `--layout` | how more than 60 images are split into feed-forward chunks: `retrieval`, `sequence` or `sessions` |
| `--config` | a YAML, TOML or JSON file with options; `keystone --print-config` prints all of them |
| `--set` | any option, e.g. `--set refinement.num_rounds=3` |

## Camera models

All COLMAP camera models except `EQUIRECTANGULAR` can be refined (`keystone_sfm.CAMERA_MODELS`). Initial
cameras are converted to the chosen model: a pinhole camera becomes the model with zero distortion, and
fisheye models start from a fit to the initial camera over the image.

**Choose a model that can describe the lens.** Feed-forward models give pinhole cameras, and by default
Keystone keeps the model of the initial cameras. For images with strong distortion set `camera_model`:
`SIMPLE_RADIAL` or `RADIAL` for mild lens distortion, `SIMPLE_DIVISION` or `OPENCV_FISHEYE` for fisheye
lenses. On Zip-NeRF fisheye scenes with Pi3X cameras, refining `PINHOLE` cameras failed, while
`SIMPLE_DIVISION` from the same pinhole start gave nearly the poses of a LiteCalib initialization. Share cameras (`camera_sharing="size"` or `"exif"`) when the images come from one
camera: distortion is better constrained by many images.

Models with tangential or thin-prism terms (`OPENCV`, `FULL_OPENCV`, `THIN_PRISM_FISHEYE`,
`RAD_TAN_THIN_PRISM_FISHEYE`) trade these terms off against the principal point and the rotations when the
scene constrains them weakly; keep the principal point fixed (`refine_principal_point=False`) when it is
known to be near the image center.

## GPU backend

With a CUDA GPU the refinement rounds run on it by default (`backend="auto"`). They do the same steps as
the CPU backend (COLMAP's triangulation, track completion and merging, retriangulation and filtering, and
bundle adjustment), batched in PyTorch, with its own Levenberg-Marquardt bundle adjustment in place of
Ceres. The results are nearly the same, not identical: decisions COLMAP takes one keypoint at a time are
taken for all keypoints at once, in a way that reproduces COLMAP's order (`batched_triangulation=False`
triangulates image by image instead: slower, with nearly the same points), and new points are triangulated
from two-view hypotheses with a least-squares refit instead of COLMAP's estimator. The differences are
listed in [`keystone_sfm/gpu/rounds.py`](keystone_sfm/gpu/rounds.py).

The CPU backend runs instead, also with `backend="gpu"`, for scenes the GPU backend does not support: images
without an initial pose (they are registered by COLMAP), several groups of images with no verified matches
between them, and cameras of different models. It also takes over when the GPU runs out of memory.
`result.report["backend"]` says which one ran; `backend="cpu"` always uses the CPU.

On the seven ETH3D scenes we tested (10 to 30 images; VGGT-mu initial cameras, LoMa matches,
`SIMPLE_PINHOLE` cameras shared per image size), verification and refinement together took:

| Scene | Images | CPU | GPU | AUC@5 CPU / GPU |
|---|---|---|---|---|
| botanical_garden | 30 | 60.8 s | 17.2 s | 97.9 / 97.8 |
| boulders | 26 | 73.2 s | 15.0 s | 97.7 / 97.7 |
| lecture_room | 23 | 62.6 s | 14.4 s | 97.0 / 96.8 |
| lounge | 10 | 21.1 s | 9.8 s | 93.5 / 93.4 |
| observatory | 27 | 80.9 s | 18.2 s | 90.6 / 90.7 |
| statue | 11 | 29.5 s | 10.5 s | 99.1 / 99.2 |
| terrace_2 | 13 | 35.1 s | 10.1 s | 97.4 / 97.4 |

(NVIDIA RTX A4000 Laptop GPU, Intel i7-11800H.) The first GPU refinement in a process takes about a second
longer, while CUDA loads its kernels.

## How it works

1. **Verification.** Every matched pair is verified with RANSAC (PoseLib), and the inliers are linked
   into tracks.
2. **Refinement.** Five rounds triangulate the tracks at the current cameras and run bundle adjustment
   with outlier filtering (COLMAP's steps, on the CPU or the [GPU](#gpu-backend)). Images without an initial
   camera are registered against the 3D points after the first round.
3. **Chunks.** A scene too large for one feed-forward pass is predicted in overlapping chunks from two or
   three partitions of its images. The chunks are placed in one frame by similarity transformations
   estimated jointly from the cameras they share.

The [paper](https://arxiv.org/abs/2611.39121) gives the details and the results.

## Citation

```bibtex
@article{aung2026keystone,
  title   = {Keystone: Proper Refinement Matters More Than Accurate SfM Initialization},
  author  = {Sithu Aung and Viktor Kocur and Yaqing Ding and Torsten Sattler and Zuzana Kukelova},
  journal = {arXiv preprint arXiv:2611.39121},
  year    = {2026}
}
```

## License

The code is released under the [MIT license](LICENSE). The models in `examples/` have their own licenses;
the weights of Pi3X, DVLT and VGGT-Ω are for non-commercial use only.

Keystone builds on [COLMAP](https://github.com/colmap/colmap), [PoseLib](https://github.com/PoseLib/PoseLib),
[LoMa](https://github.com/davnords/LoMa) and [MegaLoc](https://github.com/gmberton/MegaLoc).
