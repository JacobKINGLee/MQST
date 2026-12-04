"""Replay the locked generator and report the DWT-only control. No training."""
from pathlib import Path
import argparse
import ast
import hashlib
import json
import platform

import numpy as np
import pywt


def load_generator(path):
    source = path.read_bytes()
    module = ast.parse(source)
    selected = [
        item for item in module.body
        if (isinstance(item, ast.Assign) and
            any(isinstance(target, ast.Name) and target.id == "SPEC" for target in item.targets))
        or (isinstance(item, ast.FunctionDef) and item.name == "factors")
    ]
    assert len(selected) == 2
    namespace = {"np": np}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["SPEC"], namespace["factors"], hashlib.sha256(source).hexdigest()


def bands(windows, spec):
    approximation, detail = pywt.wavedec(
        windows, spec["wave"], level=spec["level"], mode="symmetric", axis=1
    )
    components = ((approximation, np.zeros_like(detail)), (np.zeros_like(approximation), detail))
    return np.stack([
        pywt.waverec(coefficients, spec["wave"], mode="symmetric", axis=1)[:, :spec["history"]]
        for coefficients in components
    ], axis=-1)


def rms(values):
    return np.sqrt(np.mean(np.square(values, dtype=np.float64), axis=(0, 1, 2)))


def ridge_fit(features, truth, penalty):
    design = np.column_stack([features, np.ones(len(features))])
    return np.linalg.solve(design.T @ design + np.diag([penalty, 0]), design.T @ truth)


def ridge_r2(features, truth, weights):
    design = np.column_stack([features, np.ones(len(features))])
    residual = truth - design @ weights
    return 1 - np.sum(residual ** 2, axis=0) / np.maximum(np.sum((truth - truth.mean(0)) ** 2, axis=0), 1e-12)


def analyze(seed, spec, factors):
    n, nodes, history, horizon = (spec[key] for key in ("length", "nodes", "history", "horizon"))
    a, b = n - 2 * int(.2 * n), n - int(.2 * n)
    train = np.arange(0, a - history - horizon + 1, spec["probe_stride"])
    all_factors = factors(seed, spec["local_coverage"], spec["rho"], n, nodes)
    rng = np.random.default_rng(seed + 10000)
    raw = all_factors.sum(axis=1) + spec["noise_std"] * rng.standard_normal((n, nodes))
    mu = np.float32(raw[:a].mean())
    sigma = np.float32(raw[:a].std())

    def windows(values, origins):
        return ((values[origins[:, None] + np.arange(history)] - mu) / sigma).astype(np.float32)

    def targets(origins):
        return all_factors[origins + history - 1].transpose(0, 2, 1).reshape(-1, 4).astype(np.float64)

    # Match the generator's initial cast and train-prefix inverse transform before diagnostic re-normalization.
    train_float = ((raw.astype(np.float32) - mu) / sigma).astype(np.float32)
    reconstructed_train_input = train_float * np.float32(sigma) + np.float32(mu)
    train_values = bands(windows(reconstructed_train_input, train), spec)
    fit = [
        ridge_fit(train_values[:, -1, :, band].reshape(-1), targets(train), spec["probe_ridge_alpha"])
        for band in range(2)
    ]
    results = {}
    expected = np.array([0, 0, 1, 1])
    for key, start in (("recorded_test_grid", b), ("even_aligned_grid", b + b % 2)):
        origins = np.arange(start, n - history - horizon + 1, spec["probe_stride"])
        packed = windows(raw, origins)
        reference = bands(packed, spec)
        np.testing.assert_allclose(reference.sum(axis=-1), packed, rtol=1e-5, atol=2e-6)
        increments = np.stack([
            rms(bands(windows(raw + (spec["perturbation_multiplier"] - 1) * all_factors[:, k], origins), spec) - reference)
            for k in range(4)
        ])
        response = increments / (rms(reference) + 1e-8)
        results[key] = {
            "origins": origins.tolist(),
            "relative_rms_by_factor_band": response.tolist(),
            "absolute_rms_by_factor_band": increments.tolist(),
            "same_frequency_relative_share": (response[np.arange(4), expected] / response.sum(axis=1)).tolist(),
            "same_frequency_absolute_share": (increments[np.arange(4), expected] / increments.sum(axis=1)).tolist(),
            "probe_r2_by_band_factor": [
                ridge_r2(reference[:, -1, :, band].reshape(-1), targets(origins), fit[band]).tolist()
                for band in range(2)
            ],
        }
    return {"seed": seed, "train_origins": train.tolist(), "grids": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generator", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    spec, factors, digest = load_generator(args.generator)
    results = [analyze(seed, spec, factors) for seed in spec["seeds"]]
    summary = {}
    for grid in results[0]["grids"]:
        summary[grid] = {}
        for statistic in results[0]["grids"][grid]:
            if statistic == "origins":
                continue
            values = np.array([result["grids"][grid][statistic] for result in results])
            summary[grid][statistic] = {
                "mean": values.mean(axis=0).tolist(),
                "sample_sd": values.std(axis=0, ddof=1).tolist(),
            }
    record = {
        "generator_sha256": digest, "factors": ["LL", "LG", "HL", "HG"], "bands": ["low", "high"],
        "python": platform.python_version(), "numpy": np.__version__, "pywavelets": pywt.__version__,
        "spec": spec, "results": results, "summary": summary,
    }
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, allow_nan=False)
        handle.write("\n")
    for grid, summary_stats in summary.items():
        print(grid, "origins", results[0]["grids"][grid]["origins"][:2])
        for key in ("same_frequency_relative_share", "same_frequency_absolute_share"):
            print(key, np.round(summary_stats[key]["mean"], 6), np.round(summary_stats[key]["sample_sd"], 6))


if __name__ == "__main__":
    main()
