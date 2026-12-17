"""Short checks of the numerical engine and the reference CSV tables."""

from pathlib import Path

import numpy as np
import pandas as pd
from dp_engine import kstar, make_release, np_calibrate
from numpy.testing import assert_allclose
from thresholds import fisher_center, power


def check_engine():
    # Verify the density derivative against a centered difference at zero.
    k = kstar(1.0)
    step = 1.0e-5
    base = make_release(4, k, 0.5, 0.0, 512)
    left, right = [
        make_release(4, k, 0.5, mu, 512, deriv=False) for mu in (-step, step)
    ]
    assert_allclose(base.df, (right.f - left.f) / (2 * step), atol=1.0e-8)
    assert_allclose(base.mass.sum(), 1.0)
    assert_allclose(base.mass, base.mass[::-1], atol=1.0e-12)
    assert_allclose(
        np_calibrate(np.array([0.6, 0.4]), np.array([0.1, 0.9]), 0.2)["power"], 0.45
    )
    assert_allclose(fisher_center(4, k, 0.5) * 50, 19.36524, atol=0.0001)
    assert_allclose(power(4, 50, k, 0.5), 0.221626, atol=1.0e-6)
    assert_allclose(power(4, 50, 0.19147, 0.5), 0.222054, atol=1.0e-6)


def check_tables():
    def read(name, count):
        rows = pd.read_csv(
            Path(__file__).resolve().parent / "results" / (name + ".csv")
        )
        assert len(rows) == count and not rows.isna().any().any(), name
        return rows

    d = read("thresholds", 15)
    assert d.rank_agrees.all() and d.information_retained.min() >= 0.995
    assert d.gain_pp.max() < 0.1
    sign = read("sign", 9).set_index("q")
    assert sign.loc[1, "relative_linear_efficacy_sign"] >= 0.997
    assert sign.loc[5, "relative_linear_efficacy_sign"] >= 0.967
    gauss = read("gaussian", 7)
    assert gauss.lrt_minus_sum_pp.between(-1.0e-5, 0.004).all()
    assert_allclose(read("counterexample", 2).lr, [1.876, 2.735], atol=0.0005)
    assert_allclose(
        read("large", 3).lrt_minus_clipped_pp, [0.27, 3.51, 8.00], atol=0.005
    )
    assert read("heterogeneous", 28).lrt_minus_clipped_pp.between(0.51, 2.55).all()
    one = read("one_sided", 10)
    assert one.oracle_minus_fixed_pp.between(-1e-6, 0.24).all()
    assert (one.fixed_lrt > one[["sum", "clipped"]].max(axis=1)).all()
    mc = read("simulation", 12)
    assert ((mc.numerical - mc.empirical).abs() < 4 * mc.mc_se).all()


if __name__ == "__main__":
    check_engine()
    check_tables()
    print("Testing checks passed.")
