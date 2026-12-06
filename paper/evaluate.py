"""Evaluate the camera poses of a result file against the COLMAP ground truth of each scene."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from benchmark.config import load_config
from benchmark.datasets import load_scenes, read_ground_truth
from benchmark.metrics import evaluate_poses, mpsfm_auc


def read_poses(path, config):
    """Ground-truth and predicted poses per scene; scenes or images missing from the file are NaN."""
    poses = {}
    with h5py.File(path, "r") as file:
        for scene in load_scenes(config.root, config.scenes):
            names, gt = read_ground_truth(config.root, scene.name)
            predicted = np.full_like(gt, np.nan)
            if scene.name in file["scenes"]:
                group = file["scenes"][scene.name]
                rows = {name: row for row, name in enumerate(group["image_names"].asstr()[:])}
                saved = np.asarray(group["cam_poses"], dtype=np.float64)
                for index, name in enumerate(names):
                    if name in rows:
                        predicted[index] = saved[rows[name]]
            poses[scene.name] = gt, predicted
    return poses


def evaluate_smerf(path, config):
    """SMERF: AUC over the pooled pairs of a scene's collections per overlap level, averaged over scenes."""
    pools = {}
    for name, (gt, predicted) in read_poses(path, config).items():
        scene, level, _ = name.split("__")
        pools.setdefault(level, {}).setdefault(scene, []).append((gt, predicted))
    results = {}
    for level, scenes in pools.items():
        aucs = [mpsfm_auc(*zip(*collections), config.auc_thresholds) for collections in scenes.values()]
        registered = np.concatenate([np.isfinite(p).all(axis=(1, 2)) for c in scenes.values() for _, p in c])
        results[level] = dict(registration=float(registered.mean() * 100), auc=np.mean(aucs, axis=0).tolist())
    return dict(file=str(path), scenes=results, average=None)


def evaluate_file(path, config):
    """Metrics per scene and their unweighted mean."""
    if config.dataset == "smerf":
        return evaluate_smerf(path, config)
    results = {name: evaluate_poses(gt, predicted, config.auc_thresholds, config.absolute_thresholds)
               for name, (gt, predicted) in read_poses(path, config).items()}
    average = {key: np.mean([result[key] for result in results.values()], axis=0).tolist()
               for key in next(iter(results.values()))}
    return dict(file=str(path), scenes=results, average=average)


def print_report(report, config):
    headers = ["scene", "reg"] + [f"AUC@{t:g}" for t in config.auc_thresholds]
    headers += [f"{d * 100:g}cm/{a:g}deg" for d, a in config.absolute_thresholds or []]
    print("  ".join(f"{header:>14}" for header in headers))
    rows = [*report["scenes"].items()] + ([("average", report["average"])] if report["average"] else [])
    for name, result in rows:
        values = [result["registration"], *result["auc"], *result.get("absolute_recall", [])]
        print("  ".join([f"{name:>14}"] + [f"{value:14.2f}" for value in values]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", required=True, help="Dataset YAML, e.g. paper/configs/eth3d.yaml")
    parser.add_argument("--model", required=True, help="Initialization, e.g. pi3x")
    parser.add_argument("--refined", action="store_true", help="Evaluate the refined cameras of the model")
    parser.add_argument("-o", "--output", type=Path, help="Write the report to this JSON file")
    args = parser.parse_args()
    config = load_config(args.config)
    report = evaluate_file(config.refined_path(args.model) if args.refined else config.ff_path(args.model), config)
    print_report(report, config)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
