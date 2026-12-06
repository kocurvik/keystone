# Keystone: usage and options

This is the full reference of the `keystone_sfm` package; the [README](README.md) has the quick start.

- [Overview](#overview)
- [Initial cameras](#initial-cameras): [from a feed-forward model](#from-a-feed-forward-model),
  [from an SfM pipeline](#from-an-sfm-pipeline), [distorted images](#distorted-images)
- [Chunking](#chunking)
- [Matches](#matches): [another matcher](#another-matcher), [your own matches](#your-own-matches)
- [Refinement](#refinement) and its [result](#result)
- [Options and config files](#options-and-config-files): [refinement](#refinement-options),
  [matching](#matching-options), [chunking](#chunking-options)
- [Command line](#command-line)
- [Camera models](#camera-models)
- [GPU backend](#gpu-backend)
- [How it works](#how-it-works)

## Overview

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

result = keystone_sfm.reconstruct("path/to/images", init="path/to/sparse/0")
result.write("out/sparse")                                                     # a COLMAP model
```

```python
keystone_sfm.reconstruct(images, init, config=None, matches=None, matcher=None, cache_dir=None, fixed=False)
```

| Argument | |
|---|---|
| `images` | a folder (all images in it and its subfolders) or a list of image paths |
| `init` | the initial cameras: `Cameras`, a COLMAP model (folder or `pycolmap.Reconstruction`), a `cameras.h5` file, a function of a list of image paths returning their `Cameras` (see [below](#from-a-feed-forward-model)), or `"file.py:function"` naming one |
| `config` | a `Config`, a dict, or the path of a YAML / TOML / JSON file (see [options](#options-and-config-files)) |
| `matches` | `Matches` to use instead of matching the images |
| `matcher` | a matcher instead of the configured one (see [another matcher](#another-matcher)) |
| `cache_dir` | keep the initial cameras and the matches there (`cameras.h5`, `matches.h5`) and reuse them |
| `fixed` | keep the intrinsics of a COLMAP model given as `init` fixed |

The same, step by step:

```python
cameras = keystone_sfm.Cameras.from_colmap("path/to/sparse/0")   # initial cameras
matches = keystone_sfm.match_images(image_paths)                 # LoMa keypoints and matches of all pairs
result = keystone_sfm.refine(cameras, matches, camera_model="SIMPLE_RADIAL", camera_sharing="size")
result.write("out/sparse")
```

## Initial cameras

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

Other sources and methods:

```python
cameras = keystone_sfm.Cameras.from_colmap("path/to/sparse/0")   # a COLMAP model (folder or pycolmap.Reconstruction)
cameras = keystone_sfm.Cameras.from_colmap(model, image_names, fixed=True)  # chosen images, known intrinsics
cameras = keystone_sfm.Cameras.load("cameras.h5")               # saved with cameras.save("cameras.h5")
cameras = cameras.select(image_names)                            # a subset, in this order
```

`from_colmap` treats cameras with a focal length below 0.1 or above 10 image diagonals as unknown; images the
model does not register have no pose.

### From a feed-forward model

Write a function that returns the `Cameras` of a list of image paths and give it to `reconstruct` as
`init`:

```python
def predict(image_paths):
    world_from_cam, K = my_model(image_paths)     # K in original image pixels
    return keystone_sfm.Cameras(image_paths, world_from_cam=world_from_cam, K=K)

result = keystone_sfm.reconstruct("path/to/images", init=predict)
```

When a scene has more images than the model takes at once (`chunking.chunk_size`, 60 by default), Keystone
calls the function on overlapping chunks and places them in one frame (see [Chunking](#chunking)).
The model's intrinsics are usually in the pixels of its resized input: bring them back to the original images.

The feed-forward models of the paper are built in: `init="pi3x"` (or `dvlt`, `vggt_omega`, `vggt_mu`, `solv3r`,
`solv3r_streaming`), or `keystone_sfm.models.predictor(name)` for the predict function itself. Install the
model's package first with `keystone-models install pi3x` (`keystone-models list` shows the
models). Their intrinsics start with the principal point at the image center.
`examples/feed_forward.py` runs one: `python examples/feed_forward.py pi3x path/to/images path/to/output`.

### From an SfM pipeline

`examples/colmap.py` runs COLMAP (through pycolmap) and refines its model; `examples/gluemap.py` runs
[GLUEMAP](https://github.com/colmap/gluemap) up to its global mapping and refines the coarse model in place of
GLUEMAP's own refinement.

### Distorted images

Feed-forward models expect undistorted images. With a calibration (e.g. from
[LiteCalib](https://github.com/kocurvik/litecalib)), `keystone_sfm.undistort_images` writes undistorted
copies and their pinhole cameras; run the model on those, and give Keystone the original images with the
calibrated cameras: undistortion keeps the camera frame, so the poses carry over.
`examples/litecalib_vggt_mu.py` does this.

```python
paths, pinholes = keystone_sfm.undistort_images(image_paths, cameras, "undistorted/", scale=1.0)
image, pinhole = keystone_sfm.undistort_image(array, camera)    # one image (H, W[, C] array)
camera = keystone_sfm.convert_camera(camera, "OPENCV_FISHEYE")   # another model, fitted over the image
```

## Chunking

When `init` is a predict function and a scene has more images than `chunk_size`, Keystone predicts
overlapping chunks and places them in one frame by similarity transformations estimated from the cameras they
share. Other kinds of `init` (a COLMAP model, saved cameras) are not chunked. The options are in
`config["chunking"]` (see [chunking options](#chunking-options)); the `video` preset sets
`layout="sequence"`. To get or save the cameras before refining, call it directly:

```python
cameras = keystone_sfm.predict_in_chunks(predict, image_paths, {"chunk_size": 40, "layout": "sequence"})
cameras.save("cameras.h5")
```

`predict_in_chunks(predict, image_paths, options=None, image_names=None, descriptors=None)`: `image_names` are
the names of the returned cameras (default the file names); `descriptors` are MegaLoc descriptors of the images
for the `retrieval` and `sessions` layouts (`keystone_sfm.compute_descriptors(image_paths)`), computed when not
given.

## Matches

```python
matches = keystone_sfm.match_images(image_paths)                    # LoMa, all pairs
matches = keystone_sfm.match_images(image_paths, pairs, matcher)    # chosen pairs, another matcher
```

`match_images(image_paths, pairs=None, matcher=None, image_names=None, options=None)`: `pairs` is a list of
image index pairs (default all); `options` are [matching options](#matching-options). For large scenes
`keystone_sfm.select_pairs(image_paths, matching=None, chunking=None)` picks the pairs by
`matching.pairs`: `"auto"` (all pairs up to `chunk_size` images, else the pairs inside each feed-forward chunk
plus every image's `retrieval_neighbors` most similar images), `"exhaustive"`, `"retrieval"` or `"sequence"`
(every image with the next `sequence_window` images in name order).

### Another matcher

Any object with one of two interfaces:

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

(`keystone_sfm.FeatureMatcher` and `keystone_sfm.PairMatcher` are these protocols.) A pair matcher's
coordinates are merged into keypoints per image (within `matching.merge_radius` pixels).

**vismatch.** `pip install keystone_sfm[vismatch]`;
`keystone_sfm.VismatchMatcher(name, device="cuda", resize=None, max_num_keypoints=4096)` wraps the matchers
of [vismatch](https://github.com/gmberton/vismatch) (e.g. `"superpoint-lightglue"`, `"roma"`); in options,
`matcher: "vismatch:<name>"`.

### Your own matches

```python
matches = keystone_sfm.Matches(image_names, image_sizes, keypoints, pairs)
#   image_sizes: (N, 2) height and width;  keypoints: per image (K, 2) xy;
#   pairs: {(i, j): (M, 2) indices into keypoints[i] and keypoints[j]}
matches = keystone_sfm.Matches.from_named({name: keypoints}, {(name1, name2): indices}, image_sizes="path/to/images")
```

Keypoints are in pixels of the original images, with (0, 0) at the top-left corner of the image (COLMAP's
convention: the center of the top-left pixel is (0.5, 0.5)). The matches need not be verified; `refine`
verifies them. `matches.save("matches.h5")` and `keystone_sfm.Matches.load` keep them.

## Refinement

```python
result = keystone_sfm.refine(cameras, matches, options=None, images=None, **overrides)
```

`options` is a `keystone_sfm.RefinementOptions`, a dict of its fields, or `None`; keyword arguments override
single fields (all of them are in [refinement options](#refinement-options)). `images` (a folder, or paths in
the order of `matches.image_names`) is needed only for `camera_sharing="exif"` when the matches do not know
the image files.

### Result

| | |
|---|---|
| `result.cameras` | the refined `keystone_sfm.Cameras` (with `pycolmap` cameras) |
| `result.reconstruction` | the `pycolmap.Reconstruction`: cameras, images and 3D points |
| `result.write(path, text=False)` | write the COLMAP model |
| `result.refined` | `False` if no 3D points remained (too few verified matches, or initial cameras too far off); the result then holds the initial cameras |
| `result.report` | numbers of pairs, verified pairs, points and observations, mean reprojection error, timings, implausible intrinsics, the backend used (`"cpu"` or `"gpu"`), and the options used |

## Options and config files

`reconstruct` takes a `keystone_sfm.Config`: the options of the refinement, the matching and the chunking.

```python
config = keystone_sfm.Config.from_dict({"refinement": {"camera_model": "OPENCV"}, "chunking": {"layout": "sequence"}})
config = keystone_sfm.Config.load("my.yaml", preset="video")    # .yaml, .toml or .json
config = config.updated({"refinement": {"num_rounds": 3}})      # a changed copy
config.save("my.yaml")
result = keystone_sfm.reconstruct("path/to/images", init, config)   # or the dict or the file path directly
result = keystone_sfm.refine(cameras, matches, config.refinement)
```

Presets (`keystone_sfm.PRESETS`): `photos` (the defaults) and `video` (one camera per image size, principal
point fixed, frames chunked in name order). Unknown keys are errors, with the closest valid name, and values
are converted to the type of the option. `keystone --print-config` prints all options.

### Refinement options

`config.refinement`, `keystone_sfm.RefinementOptions`, or keyword arguments of `refine`.

| Option | Default | |
|---|---|---|
| `camera_model` | `None` | the COLMAP camera model to refine (see [Camera models](#camera-models)); `None` keeps that of the initial cameras |
| `camera_sharing` | `"image"` | which images share a camera: `"image"` (each its own), `"size"` (one per image size), `"single"`, `"exif"` (one per camera body, lens, focal length and image size), a list with a camera id per image, or a list of groups of image names or indices (other images get their own camera) |
| `refine_focal_length` | `True` | refine the focal lengths of cameras that are not fixed |
| `refine_principal_point` | `None` | `None`: refined for shared cameras, fixed for one camera per image |
| `refine_extra_params` | `True` | refine the distortion parameters of cameras that are not fixed |
| `backend` | `"auto"` | where the rounds run: `"gpu"`, `"cpu"`, or `"auto"` (the GPU when CUDA is available); see [GPU backend](#gpu-backend) |
| `num_rounds` | `5` | rounds of triangulation and bundle adjustment |
| `num_inner_iterations` | `5` | iterations of a round's inner loop (bundle adjustment, track completion and merging, filtering) |
| `min_observation_change` | `0.001` | the inner loop stops below this fraction of changed observations |
| `ba_max_iterations` | `100` | iterations of one bundle adjustment |
| `ba_function_tolerance` | `1e-6` | bundle adjustment stops when an iteration lowers the cost by less than this fraction; `1e-4` or `1e-3` is several times faster with nearly the same result |
| `verification` | `"auto"` | `"fundamental"`, `"relative_pose"` (5-point with the initial cameras: for calibrated cameras, also when they are refined), or `"auto"` (relative pose for fixed cameras) |
| `verification_max_error` | `4.0` | RANSAC threshold of the verification, in pixels |
| `min_num_inliers` | `15` | verified matches a pair needs |
| `planar_inlier_ratio` | `0.9` | ratio of homography to epipolar inliers from which a pair counts as planar |
| `max_angle_error` | `2.0` | degrees between a viewing ray and its triangulated point |
| `max_reprojection_error` | `4.0` | pixels, for track completion, merging and filtering |
| `min_triangulation_angle` | `1.5` | degrees |
| `num_threads` | `None` | threads of the verification; `None`: all cores |

### Matching options

`config.matching`, `keystone_sfm.MatchingOptions`, or `options` of `match_images`.

| Option | Default | |
|---|---|---|
| `matcher` | `"loma"` | `"loma"`, or `"vismatch:<name>"` for a matcher of vismatch |
| `num_keypoints` | `4096` | keypoints per image |
| `resize` | `None` | vismatch: long side of the images given to the matcher; `None`: original size |
| `merge_radius` | `1.0` | vismatch: pixels within which matched keypoints of an image are merged |
| `pairs` | `"auto"` | which pairs to match: `"auto"`, `"exhaustive"`, `"retrieval"` or `"sequence"` (see [Matches](#matches)) |
| `retrieval_neighbors` | `20` | MegaLoc neighbors matched with every image |
| `sequence_window` | `10` | following images matched with every image, for `pairs="sequence"` |

### Chunking options

`config.chunking`, `keystone_sfm.ChunkingOptions`, or `options` of `predict_in_chunks`.

| Option | Default | |
|---|---|---|
| `chunk_size` | `60` | images per call of the predict function: as many as the model fits in GPU memory |
| `layout` | `"retrieval"` | how the chunks are formed: `"retrieval"` (unordered photos, grouped by image retrieval with MegaLoc), `"sequence"` (one video, frames in name order) or `"sessions"` (several videos, images named `<session>_<timestamp>.<ext>`) |

## Command line

```bash
keystone --images path/to/images --init path/to/sparse/0 --output out          # cameras of a COLMAP model
keystone --images path/to/images --init pi3x --output out                     # cameras of Pi3X
```

`--init` is a COLMAP model, a `cameras.h5` file, a feed-forward model of the paper (`pi3x`, `dvlt`,
`vggt_omega`, `vggt_mu`, `solv3r`, `solv3r_streaming`), or `file.py:function` / `module:function` naming a
predict function as above. The refined COLMAP model is written to `out/sparse`; the initial cameras (`cameras.h5`),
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
| `--config` | a YAML, TOML or JSON file with options |
| `--set` | any option, e.g. `--set refinement.num_rounds=3` (repeatable) |
| `--text` | write the COLMAP model as text files |
| `--print-config` | print all options (with `--config`, `--preset` and `--set` applied) |

## Camera models

All COLMAP camera models except `EQUIRECTANGULAR` can be refined (`keystone_sfm.CAMERA_MODELS`). Initial
cameras are converted to the chosen model: a pinhole camera becomes the model with zero distortion, and
fisheye models start from a fit to the initial camera over the image.

**Choose a model that can describe the lens.** Feed-forward models give pinhole cameras, and by default
Keystone keeps the model of the initial cameras. For images with strong distortion set `camera_model`:
`SIMPLE_RADIAL` or `RADIAL` for mild lens distortion, `SIMPLE_DIVISION` or `OPENCV_FISHEYE` for fisheye
lenses. On Zip-NeRF fisheye scenes with Pi3X cameras, refining `PINHOLE` cameras failed, while
`SIMPLE_DIVISION` from the same pinhole start gave nearly the poses of a LiteCalib initialization. Share
cameras (`camera_sharing="size"` or `"exif"`) when the images come from one camera: distortion is better
constrained by many images.

Models with tangential or thin-prism terms (`OPENCV`, `FULL_OPENCV`, `THIN_PRISM_FISHEYE`,
`RAD_TAN_THIN_PRISM_FISHEYE`) trade these terms off against the principal point and the rotations when the
scene constrains them weakly; keep the principal point fixed (`refine_principal_point=False`) when it is
known to be near the image center.

## GPU backend

With a CUDA GPU the refinement rounds run on it by default (`backend="auto"`). They do the same steps as
the CPU backend (COLMAP's triangulation, track completion and merging, retriangulation, filtering and
bundle adjustment, and the registration of images without an initial pose), batched in PyTorch in float64,
with its own Levenberg-Marquardt bundle adjustment in place of Ceres. Bundle adjustment eliminates the points
(Schur complement) and solves the reduced camera system densely while it fits in GPU memory (about 25,000
camera parameters on 40 GB), and by preconditioned conjugate gradients above that. The results are nearly the
same as on the CPU, not identical: COLMAP takes points one at a time, the GPU backend in batches. GPU runs
are not bit-for-bit repeatable either (sums run in parallel), so a long video can differ by a few AUC points
at the tightest threshold from one run to the next. The steps are listed in
[`keystone_sfm/gpu/refinement.py`](keystone_sfm/gpu/refinement.py).

All camera models of the CPU backend are supported. The CPU backend runs instead, also with
`backend="gpu"`, for cameras of different models in one scene, and for images without an initial pose when
the camera model is not one PoseLib registers (`SIMPLE_PINHOLE`, `PINHOLE`, `RADIAL`). It also takes over
when the GPU runs out of memory. `result.report["backend"]` says which one ran; `backend="cpu"` always uses
the CPU.

Refinement time summed over the scenes of each dataset, on 16 CPU cores and on one 40 GB A100 (Pi3X initial
cameras, LoMa matches, verification included):

| Dataset | CPU | GPU | AUC CPU / GPU |
|---|---|---|---|
| ETH3D (25 scenes) | 27 min | 3 min | 90.4 / 90.5 (@3°) |
| SMERF (100 scenes) | 3.1 h | 17 min | 78.0 / 78.0 (@5°) |
| ETH3D-SLAM (55 videos) | 9.7 h | 70 min | 71.2 / 71.2 (@3°) |
| Aachen sequences (9 videos) | 5.3 h | 11 min | 84.3 / 84.8 (@10°) |
| Aachen DB (4,324 images) | 5.5 h | 61 min | 43.8 / 43.8 (@10°) |

On small scenes the GPU gains less: the IMC2021 bags of 10 and 25 images take about a quarter of the CPU
time. The first GPU refinement in a process takes about a second longer, while CUDA loads its kernels.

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
