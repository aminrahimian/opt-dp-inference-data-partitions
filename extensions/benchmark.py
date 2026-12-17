"""Time matched FFT calibrations. Run as a script in a fresh Python process."""

import os
import platform
import sys
from pathlib import Path
from time import perf_counter

# Set native thread limits before importing numerical libraries.
for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "backend"))

import numpy as np  # noqa: E402
import scipy  # noqa: E402
from numerics import huber_k, release, vector_power  # noqa: E402


def timings(m, repeats=24):
    n = 200 // m
    k = huber_k(n * 0.25)

    def run(statistic):
        # Symmetry provides the null law by reflection of the alternative.
        law = release(n, k, 0.5, 0.1, 2048)
        return vector_power(law, m, 32768, transform=statistic)["power"]

    names = ["llr", "capped"]
    times = {name: [] for name in names}
    power = {name: run(name) for name in names}
    for i in range(repeats):
        for name in names if i % 2 == 0 else names[::-1]:
            start = perf_counter()
            run(name)
            times[name].append((perf_counter() - start) * 1000)
    return power, {name: np.median(times[name]) for name in names}


if __name__ == "__main__":
    print(
        "Python",
        platform.python_version(),
        "NumPy",
        np.__version__,
        "SciPy",
        scipy.__version__,
        platform.system(),
        platform.machine(),
        platform.processor(),
    )
    print("m,lrt,clipped,gain_pp,lrt_median_ms,clipped_median_ms")
    for m in [10, 20, 50]:
        p, t = timings(m)
        print(
            f"{m},{p['llr']:.10f},{p['capped']:.10f},{100 * (p['llr'] - p['capped']):.6f},{t['llr']:.3f},{t['capped']:.3f}"
        )
