import math

import numpy as np
import pytest

from uvmodel.inactivation import (
    J_M2_PER_MJ_CM2,
    d90_from_k,
    dose_for_log_reduction,
    k_from_d90,
    load_susceptibility,
    lookup_k,
    survival_fraction,
)

# 1 cm^2/mJ = 0.1 m^2/J
M2_J_PER_CM2_MJ = 0.1


def test_k_and_d90_are_exact_inverses():
    d90 = np.array([0.1, 0.56, 3.7, 20.0, 113.0])
    assert np.allclose(d90_from_k(k_from_d90(d90)), d90, rtol=1e-12)
    k = np.array([0.01, 0.0623, 0.41, 5.0])
    assert np.allclose(k_from_d90(d90_from_k(k)), k, rtol=1e-12)


def test_d90_3_7_mj_cm2():
    k = k_from_d90(3.7)
    assert k == pytest.approx(math.log(10) / 37, rel=1e-12)
    assert k == pytest.approx(0.0623, abs=1e-4)


def test_survival_at_d90_and_zero_dose():
    k = k_from_d90(3.7)
    assert survival_fraction(3.7 * J_M2_PER_MJ_CM2, k) == pytest.approx(0.1, rel=1e-12)
    assert survival_fraction(0.0, k) == 1.0


def test_survival_decreases_monotonically():
    k = k_from_d90(3.7)
    s = survival_fraction(np.linspace(0, 200, 101), k)
    assert np.all(np.diff(s) < 0)


# (k in cm^2/mJ, reduction factor, published dose in mJ/cm^2, tolerance).
# D90 is a 10-fold reduction -> ln(10)/k; D95 is 20-fold -> ln(20)/k.
#
# H1N1 needs 5 %: Welch 2018 reports k = 1.8 cm^2/mJ and D95 = 1.6 mJ/cm^2,
# both rounded to two significant figures. ln(20)/1.8 = 1.664, and
# D95 = 1.6 would imply k = 1.872. The rounding alone accounts for 4 %, so
# a 2 % round-trip is not achievable. 229E and OC43 do round-trip within 2 %.
@pytest.mark.parametrize(
    "k_cm2_mj, reduction_factor, published_mj_cm2, rel_tol",
    [
        pytest.param(4.1, 10, 0.56, 0.02, id="HCoV-229E D90, Buonanno 2020"),
        pytest.param(5.9, 10, 0.39, 0.02, id="HCoV-OC43 D90, Buonanno 2020"),
        pytest.param(1.8, 20, 1.6, 0.05, id="H1N1 D95, Welch 2018"),
    ],
)
def test_published_round_trips(k_cm2_mj, reduction_factor, published_mj_cm2, rel_tol):
    k = k_cm2_mj * M2_J_PER_CM2_MJ
    d_j_m2 = dose_for_log_reduction(math.log10(reduction_factor), k)
    assert d_j_m2 / J_M2_PER_MJ_CM2 == pytest.approx(published_mj_cm2, rel=rel_tol)


def test_lookup_k_unknown_organism_raises():
    df = load_susceptibility()
    with pytest.raises(KeyError, match="no-such-organism"):
        lookup_k(df, "no-such-organism", 222)
