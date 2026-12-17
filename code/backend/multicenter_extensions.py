"""Additional computations for explicit local/center-level/central comparisons.

Add the local endpoint to the balanced comparison and evaluate the mean risks.
"""

import json
from pathlib import Path

import pandas as pd
from compute import evaluate

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"


def compute_extensions(recompute=False):
    target = DATA / "multicenter_power.csv"
    if recompute or not target.exists():
        old = pd.read_csv(DATA / "partition_power.csv")
        old_ref = pd.read_csv(DATA / "convolution_refinement.csv")
        added = []
        for M, Q in [(512, 8192), (1024, 16384), (2048, 32768)]:
            for m in (100, 200):
                added.append(evaluate(m, M, Q))
            print(f"Local-endpoint refinement: M={M}, Q={Q}", flush=True)
        add = pd.DataFrame(added)
        pd.concat([old_ref, add], ignore_index=True).sort_values(["M", "m"]).to_csv(
            DATA / "multicenter_power_refinement.csv", index=False
        )
        final = add[add.M == 2048].copy()
        pooled = float(old.pooled_power.iloc[0])
        final["pooled_power"] = pooled
        final["partition_gap"] = pooled - final.vector_power
        final["aggregation_gap"] = final.vector_power - final.sum_power
        final["cap_fraction_recovered"] = (
            final.capped_power - final.sum_power
        ) / final.aggregation_gap
        final["nonprivate_power"] = float(old.nonprivate_power.iloc[0])
        allp = pd.concat([old, final], ignore_index=True).sort_values("m")
        allp["setting"] = "center-level privacy"
        allp.loc[allp.m == 1, "setting"] = "central-privacy endpoint"
        allp.loc[allp.m == 200, "setting"] = "local-privacy endpoint"
        allp.to_csv(target, index=False)
        lo = add[add.M == 1024].set_index("m")
        hi = add[add.M == 2048].set_index("m")
        summary = {
            "new_m": [100, 200],
            "numerical_method": "FFT convolution with Laplace-mixture CDF",
            "additional_Monte_Carlo_draws": 0,
            "max_final_refinement_difference": {
                c: float((hi[c] - lo[c]).abs().max())
                for c in ["vector_power", "sum_power", "capped_power"]
            },
            "local_endpoint_vector_power": float(
                final[final.m == 200].vector_power.iloc[0]
            ),
            "local_endpoint_sum_power": float(final[final.m == 200].sum_power.iloc[0]),
        }
        (DATA / "multicenter_extension_results.json").write_text(
            json.dumps(summary, indent=2)
        )
    old = pd.read_csv(DATA / "partition_risk.csv")
    N = old.N.to_numpy(float)
    m = old.m.to_numpy(float)
    e = old.epsilon.to_numpy(float)
    d = pd.DataFrame(
        {
            "m": m.astype(int),
            "N": N.astype(int),
            "n_i": (N / m).astype(int),
            "epsilon": e,
            "central_MSE": 0.25 / N + 2 / (N**2 * e**2),
            "center_MSE": 0.25 / N + 2 * m / (N**2 * e**2),
            "local_MSE": 0.25 / N + 2 / (N * e**2),
            "nonprivate_MSE": 0.25 / N,
            "constant_half_MSE": 0.25,
        }
    )
    assert abs(d.center_MSE.iloc[0] - d.central_MSE.iloc[0]) < 1e-14
    assert abs(d.center_MSE.iloc[-1] - d.local_MSE.iloc[-1]) < 1e-14
    d.to_csv(DATA / "privacy_settings_mean_risk.csv", index=False)
    return pd.read_csv(target)


if __name__ == "__main__":
    compute_extensions(recompute=True)
