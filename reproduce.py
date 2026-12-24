"""Build displays or recompute the experiments in an isolated working directory."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def compare(reference, generated):
    """Verify dimensions, row order, labels and numerical agreement."""
    files = sorted(reference.glob("*.csv"))
    if not files:
        raise FileNotFoundError(reference)
    for f in files:
        a, b = pd.read_csv(f), pd.read_csv(generated / f.name)
        if a.shape != b.shape or list(a) != list(b):
            raise ValueError(f"Unexpected schema for {f.name}")
        for col in a:
            if pd.api.types.is_numeric_dtype(a[col]):
                # The objective is nearly flat around these scalar optima.
                atol = 5e-5 if col in ("k_fisher", "k_power") else 1e-8
                if col.endswith("_pp"):
                    # Percentage points use 100 times the probability unit.
                    atol = 1e-6
                np.testing.assert_allclose(
                    a[col],
                    b[col],
                    atol=atol,
                    rtol=1e-7,
                    err_msg=f"{f.name} column {col}",
                )
            else:
                pd.testing.assert_series_equal(a[col], b[col], check_dtype=False)
    print(f"Checked {len(files)} reference tables in {reference.relative_to(ROOT)}.")


def build(stage, full):
    def run(*cmd):
        print("Running", *cmd, flush=True)
        subprocess.run([sys.executable, *cmd], cwd=stage, check=True)

    for folder in ("code", "extensions"):
        shutil.copytree(
            ROOT / folder,
            stage / folder,
            ignore=shutil.ignore_patterns("__pycache__", "results", "*.pyc"),
        )
    if full:
        (stage / "data").mkdir()
        run("code/backend/compute.py", "--mc", "--draws", "1000000")
        run("code/backend/multicenter_extensions.py")
        run(
            "code/backend/power_mse_extensions.py", "--part", "all", "--draws", "500000"
        )
        run("code/verify_theory.py")
        run("code/check_power_approximations.py")
        compare(ROOT / "data", stage / "data")
        run("extensions/thresholds.py")
        run("extensions/power.py")
        run("extensions/check.py")
        compare(ROOT / "extensions/results", stage / "extensions/results")
        run(
            str(ROOT / "estimation/estimate.py"),
            "--simulate",
            "--output",
            "estimation/results",
        )
        compare(ROOT / "estimation/results", stage / "estimation/results")
    else:
        shutil.copytree(ROOT / "data", stage / "data")
    run("code/make_tables.py")
    run("code/make_figures.py")
    expected = ["fig1_partition", "fig2_weights"] + [
        f"figS{i}" for i in range(1, 11)
    ]
    out = ROOT / "outputs"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    for name in expected:
        path = stage / "figures" / (name + ".pdf")
        shutil.copy2(path, out / "figures" / path.name)
    folders = ["tables"]
    if full:
        folders.extend(
            ["data", "validation", "extensions/results", "estimation/results"]
        )
    for folder in folders:
        shutil.copytree(stage / folder, out / folder, dirs_exist_ok=True)
    print(
        f"Wrote {len(expected)} figure PDFs and the eight original numerical tables "
        "under outputs/."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Recompute and check all reference CSVs, including Monte Carlo",
    )
    args = parser.parse_args()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        raise RuntimeError("Run with assertions enabled")
    with TemporaryDirectory() as tmp:
        build(Path(tmp), args.full)
