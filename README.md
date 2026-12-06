# Keystone

**Keystone: Proper Refinement Matters More Than Accurate SfM Initialization**<br>
Sithu Aung, Viktor Kocur, Yaqing Ding, Torsten Sattler, Zuzana Kukelova<br>
[Paper](https://arxiv.org/abs/2611.39121) | [Project page](https://keystone-refine.github.io/) | [Quick start](#quick-start) | [Documentation](API.md)<br>
<p align="center"><img alt="Overview of Keystone: initial cameras from a feed-forward network (in two interleaved partitions of chunks for large scenes, aligned by similarity averaging) or from SfM or a hybrid method, then rounds of triangulation, bundle adjustment and track updates" src="assets/overview.png"></p>

Keystone refines the cameras of an existing reconstruction. It takes initial poses and intrinsics from
any source:
- feed-forward models: [Pi3X](https://github.com/yyfz/Pi3), [DVLT](https://github.com/nv-tlabs/dvlt),
  [VGGT-Ω](https://github.com/facebookresearch/vggt-omega), [VGGT-μ](https://github.com/davnords/vggt-mu),
  [Solv3R](https://github.com/ubc-vision/solv3r) (run by this code);
- feed-forward SLAM: [VGGT-Long](https://github.com/DengKaiCQ/VGGT-Long);
- hybrid methods: [GlueMap](https://github.com/colmap/gluemap), [GGPT](https://github.com/ChenYutongTHU/GGPT),
  [MERG3R](https://github.com/LeoChengKX/MERG3R);
- classical SfM: [COLMAP](https://github.com/colmap/colmap), [GLOMAP](https://github.com/colmap/glomap);
- SfM with learned priors: [DGSfM](https://github.com/sithu31296/DGSfM), [VidMap](https://github.com/cvg/vidmap).

The other methods' results are read as COLMAP models. Keystone matches the images and runs rounds of
triangulation and bundle adjustment. Only the cameras of the initialization are used, not its depth or
points. Videos and large image collections are predicted in overlapping chunks, which are aligned before the
refinement.

This repository holds the method as a Python package, `keystone_sfm`, with the command `keystone`
([quick start](#quick-start), [API.md](API.md)), and the code that reproduces the paper
([Reproducing the paper](#reproducing-the-paper)).

## News

- **2026-12-06** The `keystone_sfm` package: a Python API and the `keystone` command, all COLMAP camera
  models, other matchers, config files ([API.md](API.md)). The GPU refinement is about twice as fast as before.
- **2026-12-05** GPU refinement with `--device cuda`: nearly the same results, 2 to 22 times faster
  ([CPU or GPU](#cpu-or-gpu)).
- **2026-12-04** Predicted principal points now start at the image center, which fixes DVLT and Solv3R on
  RD-Bench (AUC@3° 57.1 → 81.9 and 63.5 → 82.6).
- **2026-12-03** [Solv3R](https://github.com/ubc-vision/solv3r) as a feed-forward model (`solv3r`, and
  `solv3r_streaming` for whole videos).
- **2026-12-02** [VGGT-μ](https://github.com/davnords/vggt-mu) as a feed-forward model (`vggt_mu`), and the
  `*_one_pass` configs that predict each video in one pass instead of in chunks.
- **2026-12-01** Code release.

## Installation

```bash
conda create -n keystone python=3.12
conda activate keystone
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install keystone_sfm
```

This installs the `keystone_sfm` package (the refinement and the matcher) and the `keystone` command. To
reproduce the paper, or to change the code, install from a clone of this repository instead:

```bash
git clone https://github.com/sithu31296/keystone.git && cd keystone
pip install -e .
```

Add the feed-forward models you want to start from. They are not on PyPI; `keystone-models` installs them
from GitHub without touching torch or the other packages of the environment (pip `--no-deps`):

```bash
keystone-models install pi3x dvlt    # pi3x, dvlt, vggt_omega, vggt_mu, solv3r, or all
keystone-models list                 # which models are installed
```

All weights download on first use, except VGGT-Ω: request access on its
[model page](https://huggingface.co/facebook/VGGT-Omega) and save `vggt_omega_1b_512.pt` in `checkpoints/`.
The models and the matching need a GPU. The package refines on the GPU when there is one and on the CPU
otherwise; the reproduction script `paper/run_refinement.py` uses the CPU unless given `--device cuda`.

## Quick start

Refine the cameras of a COLMAP model (from any method) of a folder of images:

```python
import keystone_sfm

result = keystone_sfm.reconstruct("path/to/images", init="path/to/sparse/0")
result.write("out/sparse")                                    # the refined COLMAP model
```

Start from one of the feed-forward models of the paper (`pi3x`, `dvlt`, `vggt_omega`, `vggt_mu`, `solv3r`,
`solv3r_streaming`; install its package first, see [Installation](#installation)), or from any other model
through a function that returns the cameras of a list of images. Large scenes are predicted in chunks
automatically.

```python
result = keystone_sfm.reconstruct("path/to/images", init="pi3x", config={"refinement": {"camera_sharing": "size"}})

def predict(image_paths):
    world_from_cam, K = my_model(image_paths)                 # K in pixels of the original images
    return keystone_sfm.Cameras(image_paths, world_from_cam=world_from_cam, K=K)

result = keystone_sfm.reconstruct("path/to/images", init=predict)
```

`examples/` has scripts for these models, for COLMAP and GLUEMAP, and for distorted images with LiteCalib:

```bash
python examples/feed_forward.py pi3x path/to/images path/to/output
```

Step by step, with your own cameras and matches:

```python
cameras = keystone_sfm.Cameras(image_names, cam_from_world=poses, K=K)   # or Cameras.from_colmap(...)
matches = keystone_sfm.match_images(image_paths)                          # or keystone_sfm.Matches(...)
result = keystone_sfm.refine(cameras, matches, camera_model="SIMPLE_RADIAL", camera_sharing="size")
print(result.report["mean_reprojection_error"], result.report["num_points"])
```

From the command line:

```bash
keystone --images path/to/images --init path/to/sparse/0 --output out
keystone --images path/to/images --init pi3x --output out --preset video
```

### Features

[API.md](API.md) has the details, more examples and all options of each:

- **Initial cameras from anywhere**: COLMAP models, saved cameras, poses and intrinsics from any
  feed-forward model (either pose convention, OpenCV or OpenGL axes), with unknown poses or intrinsics
  allowed. See [Initial cameras](API.md#initial-cameras).
- **Large scenes** from feed-forward models are predicted in overlapping chunks and aligned: unordered
  photos, a video, or several videos. See [Chunking](API.md#chunking).
- **Any matcher**: LoMa by default, the matchers of [vismatch](https://github.com/gmberton/vismatch)
  (`pip install keystone_sfm[vismatch]`), your own matcher, or your own matches, with automatic pair
  selection for large scenes. See [Matches](API.md#matches).
- **All COLMAP camera models** but `EQUIRECTANGULAR`, including fisheye and division models, with cameras
  shared per image, per image size, per camera body (EXIF) or in your own groups, and fixed or refined
  intrinsics. See [Camera models](API.md#camera-models) and [refinement options](API.md#refinement-options).
- **Distorted images** for feed-forward models: undistort with a known calibration, predict, and refine
  the original images. See [Distorted images](API.md#distorted-images).
- **GPU refinement**: the rounds run on the GPU when there is one, 2 to 40 times faster than on the CPU
  with nearly the same results. See [CPU or GPU](#cpu-or-gpu) and [GPU backend](API.md#gpu-backend).
- **Config files** (YAML, TOML, JSON) and presets for photos and videos. See
  [Options and config files](API.md#options-and-config-files) and the [command line](API.md#command-line).

## Results

Pose AUC of this code for each initial model, before (hollow) and after (filled) Keystone, as the mean over
the scenes of a dataset at the threshold under its name ([Reproducing the paper](#reproducing-the-paper) has
the commands):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/gain_dark.png">
  <img alt="Pose AUC before and after Keystone for Pi3X, DVLT, VGGT-Ω, VGGT-μ and Solv3R on each dataset" src="assets/gain_light.png">
</picture>

Runs differ slightly between GPUs and library versions, most at the tightest thresholds. The chunk
alignment can leave some images without an initial camera (on ETH3D-SLAM up to 6%); the refinement registers
them, and the initial scores count them as failures.

<details>
<summary>All thresholds</summary>

| Dataset | Metric | Cameras | Pi3X | DVLT | VGGT-Ω | VGGT-μ | Solv3R |
|---|---|---|---|---|---|---|---|
| ETH3D | AUC@1°/3°/5° | initial | 15.8 / 44.3 / 57.1 | 17.1 / 50.9 / 65.6 | 21.4 / 54.9 / 68.7 | 8.3 / 34.0 / 48.4 | 21.9 / 58.6 / 72.5 |
|  |  | + Keystone | 78.7 / 90.4 / 93.1 | 80.5 / 92.5 / 95.4 | 80.4 / 92.6 / 95.5 | 79.7 / 92.1 / 95.0 | 81.0 / 92.7 / 95.5 |
| ETH3D, distorted | AUC@1°/3°/5° | initial | 3.9 / 26.1 / 41.9 | 5.2 / 29.8 / 47.3 | 5.9 / 33.4 / 51.3 | 3.1 / 23.0 / 38.8 | 6.6 / 33.6 / 51.1 |
|  |  | + Keystone | 77.3 / 89.9 / 92.7 | 79.5 / 92.4 / 95.3 | 78.9 / 92.1 / 95.1 | 79.1 / 92.1 / 95.0 | 79.5 / 92.4 / 95.2 |
| RD-Bench | AUC@1°/3°/5° | initial | 0.2 / 6.4 / 24.0 | 0.8 / 10.6 / 27.0 | 0.0 / 1.9 / 8.4 | 0.6 / 18.7 / 42.6 | 0.1 / 6.5 / 24.2 |
|  |  | + Keystone | 54.1 / 83.0 / 89.5 | 51.3 / 81.9 / 88.8 | 56.3 / 83.6 / 89.9 | 55.4 / 83.2 / 89.6 | 53.1 / 82.6 / 89.2 |
| IMC2021, 5 images | AUC@3°/5°/10° | initial | 41.0 / 55.4 / 71.7 | 27.7 / 42.8 / 62.0 | 34.3 / 49.0 / 66.9 | 21.6 / 35.0 / 53.8 | 24.9 / 40.1 / 60.3 |
|  |  | + Keystone | 49.4 / 62.5 / 76.8 | 49.4 / 62.5 / 76.8 | 49.4 / 62.5 / 76.8 | 49.2 / 62.4 / 76.7 | 49.3 / 62.5 / 76.8 |
| IMC2021, 10 images | AUC@3°/5°/10° | initial | 42.1 / 56.6 / 72.4 | 31.9 / 46.9 / 65.1 | 35.0 / 50.0 / 67.5 | 20.2 / 33.1 / 51.6 | 27.8 / 43.4 / 63.0 |
|  |  | + Keystone | 59.4 / 71.0 / 82.5 | 59.3 / 70.9 / 82.5 | 59.4 / 70.9 / 82.5 | 59.4 / 71.0 / 82.6 | 59.2 / 70.8 / 82.5 |
| IMC2021, 25 images | AUC@3°/5°/10° | initial | 43.8 / 58.0 / 73.5 | 35.4 / 50.2 / 67.8 | 35.4 / 50.5 / 68.1 | 20.9 / 34.3 / 53.2 | 31.7 / 47.2 / 66.0 |
|  |  | + Keystone | 66.1 / 75.8 / 85.5 | 66.1 / 75.8 / 85.5 | 66.1 / 75.7 / 85.4 | 66.1 / 75.8 / 85.5 | 66.2 / 75.9 / 85.5 |
| SMERF, minimal | AUC@1°/5°/20° | initial | 0.7 / 21.5 / 57.0 | 0.3 / 20.0 / 61.4 | 0.6 / 23.7 / 65.8 | 0.4 / 12.5 / 32.4 | 0.5 / 21.2 / 60.1 |
|  |  | + Keystone | 22.6 / 50.2 / 68.0 | 24.5 / 53.0 / 71.5 | 25.7 / 55.1 / 74.8 | 15.0 / 29.2 / 40.0 | 24.2 / 50.4 / 69.4 |
| SMERF, low | AUC@1°/5°/20° | initial | 0.5 / 23.8 / 64.5 | 0.7 / 31.9 / 74.6 | 1.2 / 33.3 / 74.2 | 0.4 / 11.4 / 32.4 | 1.3 / 35.5 / 76.7 |
|  |  | + Keystone | 57.6 / 81.5 / 88.3 | 58.9 / 86.3 / 93.4 | 60.9 / 87.1 / 93.8 | 27.8 / 41.2 / 48.1 | 62.2 / 89.0 / 95.6 |
| SMERF, medium | AUC@1°/5°/20° | initial | 0.7 / 27.6 / 69.1 | 1.2 / 38.2 / 79.2 | 1.7 / 38.5 / 78.9 | 0.7 / 15.4 / 34.9 | 2.3 / 45.4 / 83.0 |
|  |  | + Keystone | 68.1 / 87.0 / 92.1 | 71.6 / 92.4 / 97.1 | 69.8 / 92.5 / 97.7 | 33.1 / 43.9 / 49.1 | 73.1 / 93.9 / 98.4 |
| SMERF, high | AUC@1°/5°/20° | initial | 0.9 / 31.3 / 72.7 | 1.9 / 43.4 / 82.4 | 2.1 / 41.3 / 79.1 | 1.3 / 21.8 / 44.9 | 4.1 / 54.0 / 87.1 |
|  |  | + Keystone | 79.0 / 93.4 / 96.5 | 79.7 / 95.2 / 98.5 | 78.6 / 92.7 / 95.7 | 49.8 / 60.4 / 63.1 | 80.9 / 96.1 / 99.0 |
| ETH3D-SLAM | AUC@1°/3°/5° | initial | 0.2 / 6.3 / 18.2 | 0.3 / 7.3 / 20.5 | 0.4 / 10.1 / 24.3 | 0.1 / 3.3 / 10.6 | 0.3 / 8.6 / 23.7 |
|  |  | + Keystone | 47.0 / 71.2 / 78.3 | 49.0 / 73.7 / 81.0 | 48.1 / 71.8 / 79.0 | 40.1 / 63.4 / 70.3 | 48.5 / 73.0 / 80.3 |
| Aachen sequences | AUC@3°/10°/30° | initial | 40.3 / 70.7 / 87.1 | 32.2 / 66.0 / 85.5 | 39.9 / 70.6 / 88.0 | 26.6 / 56.9 / 77.9 | 33.8 / 64.9 / 84.7 |
|  |  | + Keystone | 67.1 / 84.3 / 92.7 | 68.4 / 84.8 / 91.4 | 67.2 / 82.6 / 90.2 | 60.4 / 77.5 / 87.9 | 67.9 / 84.2 / 91.9 |

</details>

### CPU or GPU

`paper/run_refinement.py --device cuda` runs the same refinement in PyTorch. Below, the difference in pose AUC at
the middle threshold (GPU − CPU; the gray band is ±0.5) and how many times faster the GPU is, from the
refinement time summed over the scenes on 16 CPU cores and on one 40 GB A100:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/gpu_dark.png">
  <img alt="AUC difference and speed-up of the GPU over the CPU refinement for Pi3X and DVLT on each dataset" src="assets/gpu_light.png">
</picture>

<details>
<summary>Numbers</summary>

| Dataset | AUC | Pi3X | DVLT | Time, Pi3X | Time, DVLT |
|---|---|---|---|---|---|
| ETH3D | @3° | 90.4 → 90.5 | 92.5 → 92.5 | 27 min → 3 min | 24 min → 3 min |
| ETH3D distorted | @3° | 89.9 → 90.0 | 92.4 → 92.4 | 28 min → 3 min | 27 min → 3 min |
| RD-Bench | @3° | 83.0 → 81.5 | 81.9 → 82.3 | 2 min → 15 s | 88 s → 15 s |
| IMC2021, 5 images | @5° | 62.5 → 62.5 | 62.5 → 62.5 | 59 min → 33 min | 59 min → 32 min |
| IMC2021, 10 images | @5° | 71.0 → 71.0 | 70.9 → 70.9 | 67 min → 18 min | 67 min → 18 min |
| IMC2021, 25 images | @5° | 75.8 → 75.8 | 75.8 → 75.9 | 89 min → 19 min | 89 min → 19 min |
| SMERF | @5° | 78.0 → 78.0 | 81.7 → 81.7 | 3.1 h → 17 min | 3.0 h → 16 min |
| ETH3D-SLAM | @3° | 71.2 → 71.2 | 73.7 → 73.6 | 9.7 h → 70 min | 7.6 h → 68 min |
| Aachen sequences | @10° | 84.3 → 84.8 | 84.8 → 87.1 | 5.3 h → 11 min | 7.0 h → 11 min |
| Aachen DB | @10° | 43.8 → 43.8 | 35.7 → 34.5 | 5.5 h → 61 min | 5.9 h → 61 min |

</details>

The GPU version processes points in batches where COLMAP takes them one at a time, so the two are not
identical. Bundle adjustment solves the reduced camera system densely as long as it fits in GPU
memory (about 25,000 camera parameters on 40 GB) and iteratively above that.

### Videos in chunks or in one pass

The videos above are predicted in chunks of 60 frames. Predicting each whole video in one pass instead
(Solv3R in its streaming mode, `solv3r_streaming`), and refining with the same matches, gives (before, hollow,
and after, filled, Keystone):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/one_pass_dark.png">
  <img alt="Pose AUC before and after Keystone for videos predicted in chunks of 60 or in one pass" src="assets/one_pass_light.png">
</picture>

<details>
<summary>All thresholds</summary>

| Dataset | Metric | Model | Cameras | Chunks of 60 | One pass |
|---|---|---|---|---|---|
| ETH3D-SLAM | AUC@1°/3°/5° | DVLT | initial | 0.3 / 7.3 / 20.5 | 0.3 / 8.6 / 22.9 |
|  |  |  | + Keystone | 49.0 / 73.7 / 81.0 | 49.7 / 75.4 / 82.8 |
|  |  | VGGT-Ω | initial | 0.4 / 10.1 / 24.3 | 0.5 / 11.6 / 26.5 |
|  |  |  | + Keystone | 48.1 / 71.8 / 79.0 | 47.5 / 73.2 / 81.4 |
|  |  | VGGT-μ | initial | 0.1 / 3.3 / 10.6 | 0.1 / 4.3 / 12.9 |
|  |  |  | + Keystone | 40.1 / 63.4 / 70.3 | 39.9 / 61.3 / 67.8 |
|  |  | Solv3R | initial | 0.3 / 8.6 / 23.7 | 0.1 / 5.4 / 16.9 |
|  |  |  | + Keystone | 48.5 / 73.0 / 80.3 | 44.6 / 68.8 / 76.4 |
| Aachen sequences | AUC@3°/10°/30° | DVLT | initial | 32.2 / 66.0 / 85.5 | 24.0 / 47.8 / 66.1 |
|  |  |  | + Keystone | 68.4 / 84.8 / 91.4 | 54.5 / 66.8 / 76.4 |
|  |  | VGGT-Ω | initial | 39.9 / 70.6 / 88.0 | 28.6 / 50.8 / 67.5 |
|  |  |  | + Keystone | 67.2 / 82.6 / 90.2 | 54.3 / 67.1 / 77.9 |
|  |  | VGGT-μ | initial | 26.6 / 56.9 / 77.9 | 22.4 / 44.8 / 59.8 |
|  |  |  | + Keystone | 60.4 / 77.5 / 87.9 | 50.9 / 61.5 / 67.4 |
|  |  | Solv3R | initial | 33.8 / 64.9 / 84.7 | 12.5 / 31.4 / 50.1 |
|  |  |  | + Keystone | 67.9 / 84.2 / 91.9 | 46.9 / 58.1 / 67.5 |

</details>

One pass is about as good on ETH3D-SLAM, where most videos have fewer than 200 frames, but falls behind on long videos: on the Aachen videos of
203, 494 and 1,044 frames the refined AUC@3° of DVLT and VGGT-Ω drops by 18 to 58 points, and on the
ETH3D-SLAM videos of 400 frames or more it is lower too. Pi3X fails in one pass on videos of about 900
frames or more, so it has no row.

## Reproducing the paper

<details>
<summary>Data, commands and configs</summary>

Everything for the paper's experiments is in `paper/`: the scripts `run_matching.py`, `run_ff.py`,
`run_refinement.py`, `evaluate.py` and `reproduce.sh`, their helpers (datasets, result files, metrics) in
`paper/benchmark/`, one config per dataset in `paper/configs/`, and the dataset scripts in `paper/preprocess/`.
They need the clone of this repository with `pip install -e .` (see [Installation](#installation)). Run them
from the repository root: the configs read the datasets from `data/` and write the results to `results/`.

#### 1. Data

A dataset is a folder of scenes, each with its images and a COLMAP model of the ground-truth cameras:

```
data/eth3d/<scene>/images/
data/eth3d/<scene>/colmap_gt/
```

The scripts in `paper/preprocess/` build these folders from the public downloads. The header of each script
names the archives to download and the command to run, for example

```bash
python paper/preprocess/eth3d.py --input /path/to/eth3d_undistorted --output data/eth3d
```

| Dataset | Configs | Download | Script |
|---|---|---|---|
| ETH3D | `eth3d`, `eth3d_distorted` | [eth3d.net](https://www.eth3d.net/datasets), high-res multi-view, undistorted and distorted JPG images | `eth3d.py` |
| IMC2021 | `imc2021_5`, `imc2021_10`, `imc2021_25` | [IMC 2021](https://www.cs.ubc.ca/research/image-matching-challenge/2021/data/), Phototourism validation set | `imc2021.py` |
| SMERF | `smerf` | [SMERF](https://smerf-3d.github.io), Zip-NeRF (undistorted) scenes | `smerf.py` |
| RD-Bench | `rd_bench` | RD Benchmark linked from [rdnet](https://github.com/kocurvik/rdnet), Rotunda scene | `rd_bench.py` |
| ETH3D-SLAM | `eth3d_slam2` | [eth3d.net](https://www.eth3d.net/slam_datasets), training sequences (mono) | `eth3d_slam2.py` |
| Aachen | `aachen_db`, `aachen_seq` | [Aachen Day-Night v1.1](https://www.visuallocalization.net/datasets/) | `aachen.py` |
| LaMAR | `lamar` | [LaMAR](https://lamar.ethz.ch/lamar/), scenes HGE and LIN (access on request) | `lamar.py` |

#### 2. Run

```bash
bash paper/reproduce.sh eth3d pi3x pi3x_calib dvlt vggt_omega vggt_mu solv3r
```

runs all stages of one dataset (a config in `paper/configs/`) for the given initializations and prints the
scores before and after the refinement. `pi3x_calib` is Pi3X conditioned on the ground-truth intrinsics,
which the refinement then keeps fixed. The stages can also be run one by one; finished scenes are skipped.

```bash
python paper/run_matching.py   -c paper/configs/eth3d.yaml                # LoMa matches, once per dataset
python paper/run_ff.py         -c paper/configs/eth3d.yaml --model pi3x   # initial cameras
python paper/run_refinement.py -c paper/configs/eth3d.yaml --model pi3x   # Keystone (--device cuda: on the GPU)
python paper/evaluate.py       -c paper/configs/eth3d.yaml --model pi3x --refined  # without --refined: the initial cameras
```

To refine the reconstructions of another method, convert its COLMAP models (`<models>/<scene>/sparse/<k>`)
and use the chosen name as the model:

```bash
python paper/convert_colmap_model.py -c paper/configs/eth3d.yaml --models /path/to/models --name colmap
python paper/run_refinement.py       -c paper/configs/eth3d.yaml --model colmap
```

#### 3. Videos in one pass

The configs `eth3d_slam2_one_pass` and `aachen_seq_one_pass` run one pass. They reuse the matches of the
chunked run, so run the chunked config first and link its matches into the one-pass folder; without the
link, the matching would cover all pairs of every video instead:

```bash
mkdir -p results/aachen_seq_one_pass
ln -s ../aachen_seq/aachen_seq_matches.h5 results/aachen_seq_one_pass/
bash paper/reproduce.sh aachen_seq_one_pass dvlt vggt_omega vggt_mu solv3r_streaming
```

#### 4. Benchmark configs

Each dataset has one YAML file in `paper/configs/` (the options of the package are in [API.md](API.md#options-and-config-files)):

| Key | Meaning |
|---|---|
| `root`, `output` | dataset folder and folder for the results |
| `scenes` | list of scenes to run; `null` for all |
| `camera_model` | `PINHOLE`, `SIMPLE_PINHOLE` or `RADIAL` |
| `shared_camera` | `true`: one camera per image size in a scene; `false`: one camera per image |
| `refine_principal_point` | optional; by default the principal point is refined for a shared camera and fixed otherwise |
| `chunk_layout` | how scenes with more than `chunk_size` images are split: `sequence` (one video), `sessions` (several recordings, images named `<session>_<timestamp>.<ext>`) or `retrieval` (unordered images) |
| `chunk_size` | images per feed-forward pass |
| `retrieval_neighbors` | retrieved images matched with every image, in addition to the pairs inside a chunk |
| `auc_thresholds`, `absolute_thresholds` | evaluation thresholds: degrees, and (meters, degrees) pairs |

The results of a dataset are written to its `output` folder:

| File | Content |
|---|---|
| `<dataset>_<model>.h5` | initial cameras |
| `<dataset>_matches.h5` | keypoints and matches |
| `<dataset>_retrieval.h5` | MegaLoc descriptors (chunked scenes only) |
| `<dataset>_<model>_refined.h5` | refined cameras |
| `<dataset>_<model>_refined/<scene>/` | refined COLMAP model (cameras, images, points) |

`paper/benchmark/io.py` describes the HDF5 files.

</details>

## How it works

1. **Verification.** Every matched pair is verified with RANSAC (PoseLib), and the inliers are linked
   into tracks.
2. **Refinement.** Five rounds triangulate the tracks at the current cameras and run bundle adjustment
   with outlier filtering (COLMAP's steps through pycolmap on the CPU, or batched in PyTorch on the GPU).
   Images without an initial camera are registered against the 3D points after the first round.
3. **Chunks.** A scene too large for one feed-forward pass is predicted in overlapping chunks from two or
   three partitions of its images. The chunks are placed in one frame by similarity transformations
   estimated jointly from the cameras they share.

The method is in `keystone_sfm/refinement.py` (the GPU backend in `keystone_sfm/gpu/`), with its settings in
`keystone_sfm/options.py`; the chunks are in `keystone_sfm/chunking.py` and `keystone_sfm/alignment.py`. The [paper](https://arxiv.org/abs/2611.39121) gives the details.

## Citation

```bibtex
@article{aung2026keystone,
  title   = {Keystone: Proper Refinement Matters More Than Accurate SfM Initialization},
  author  = {Aung, Sithu and Kocur, Viktor and Ding, Yaqing and Sattler, Torsten and Kukelova, Zuzana},
  journal = {arXiv preprint arXiv:2611.39121},
  year    = {2026}
}
```

## License

The code is released under the [MIT license](LICENSE). The models it runs have their own licenses; the
weights of [Pi3X](https://github.com/yyfz/Pi3), [DVLT](https://github.com/nv-tlabs/dvlt) and
[VGGT-Ω](https://github.com/facebookresearch/vggt-omega) are for non-commercial use only;
[VGGT-μ](https://github.com/davnords/vggt-mu) is released under the MIT license;
[Solv3R](https://github.com/ubc-vision/solv3r)'s code is under Apache-2.0 and its weights under NVIDIA's
non-commercial license. The SMERF image collections in
`paper/preprocess/smerf_collections` come from [MP-SfM](https://github.com/cvg/mpsfm) (Apache-2.0).

Keystone builds on [COLMAP](https://github.com/colmap/colmap), [PoseLib](https://github.com/PoseLib/PoseLib),
[LoMa](https://github.com/davnords/LoMa) and [MegaLoc](https://github.com/gmberton/MegaLoc).
