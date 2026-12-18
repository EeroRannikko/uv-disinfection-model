import math

import pytest

from uvmodel.inactivation import load_susceptibility, lookup_k
from uvmodel.presets import EADIE_CHAMBER, PARK_CLASSROOM, W_M2_PER_UW_CM2
from uvmodel.room import (
    ach,
    equivalent_ach,
    no_uv_steady_state,
    one_zone_steady_state,
    reduction_percent,
    time_to_steady_state,
    two_zone_steady_state,
    uv_equivalent_airflow,
)

P = PARK_CLASSROOM
E = 1.0  # emission rate, arbitrary units: it cancels in every ratio below
Q_LOW, QRE_LOW = P.ventilation_m3_h[0], P.q_recirc_m3_h[0]  # the 1.1 ACH case


def park_two_zone_reduction(fluence_w_m2, q=Q_LOW, q_re=QRE_LOW):
    c_occ, _ = two_zone_steady_state(E, q, q_re, P.k_m2_per_J, fluence_w_m2, P.uv_volume_m3)
    return reduction_percent(E / q, c_occ)


# --- presets agree with themselves and with data/ ------------------------------

def test_park_preset_is_consistent():
    for nominal_ach, q in zip(P.ventilation_ach, P.ventilation_m3_h):
        assert ach(q, P.volume_m3) == pytest.approx(nominal_ach, rel=0.02)
    assert P.uv_volume_m3 / P.volume_m3 == pytest.approx(0.30, rel=0.01)


def test_eadie_preset_is_consistent():
    assert ach(EADIE_CHAMBER.ventilation_m3_h, EADIE_CHAMBER.volume_m3) == pytest.approx(
        EADIE_CHAMBER.ventilation_ach, rel=0.02
    )


def test_no_uv_baseline_matches_both_models_with_uv_off():
    q, q_re = Q_LOW, QRE_LOW
    baseline = no_uv_steady_state(E, q)
    assert one_zone_steady_state(E, q, P.k_m2_per_J, 0.0, P.uv_volume_m3) == pytest.approx(baseline)
    assert two_zone_steady_state(E, q, q_re, P.k_m2_per_J, 0.0, P.uv_volume_m3)[0] == pytest.approx(baseline)


def test_park_k_matches_susceptibility_file():
    k = lookup_k(load_susceptibility(), "SARS-CoV-2", 254)
    assert P.k_m2_per_J == pytest.approx(k, rel=1e-9)


# --- Park et al. 2022, upper-room, 1.1 ACH ---------------------------------

def test_park_kiv_is_100_to_200_times_ventilation():
    kiv = uv_equivalent_airflow(P.k_m2_per_J, P.mean_fluence_w_m2, P.uv_volume_m3)
    assert kiv == pytest.approx(29000, rel=0.02)
    assert 100 <= kiv / Q_LOW <= 200


def test_park_two_zone_reduction_about_95_percent():
    # Park reports 95.4 % (two-zone model) and 96 % (CFD)
    assert park_two_zone_reduction(P.mean_fluence_w_m2) == pytest.approx(95.4, abs=3)


def test_park_one_zone_overestimates_at_low_ventilation():
    c_one = one_zone_steady_state(E, Q_LOW, P.k_m2_per_J, P.mean_fluence_w_m2, P.uv_volume_m3)
    one_zone = reduction_percent(E / Q_LOW, c_one)
    assert one_zone > 99
    assert one_zone > park_two_zone_reduction(P.mean_fluence_w_m2)


def test_park_no_uv_ventilation_1_1_to_5_ach():
    # Park (CFD): about 77 % lower concentration at 5 ACH than at 1.1 ACH
    c_low = one_zone_steady_state(E, P.ventilation_m3_h[0], P.k_m2_per_J, 0.0, P.uv_volume_m3)
    c_high = one_zone_steady_state(E, P.ventilation_m3_h[2], P.k_m2_per_J, 0.0, P.uv_volume_m3)
    assert reduction_percent(c_low, c_high) == pytest.approx(77, abs=5)


# --- Eadie et al. 2022, eACH --------------------------------------------------

@pytest.mark.parametrize(
    "c_with_uv, expected_each",
    [
        pytest.param(0.08, 34.5, id="92.0% reduction"),
        pytest.param(0.016, 184.5, id="98.4% reduction"),
    ],
)
def test_eadie_equivalent_ach(c_with_uv, expected_each):
    assert equivalent_ach(1.0, c_with_uv, EADIE_CHAMBER.ventilation_ach) == pytest.approx(
        expected_each, abs=1
    )


# --- limiting behaviour -------------------------------------------------------

def test_two_zone_tends_to_one_zone_as_mixing_grows():
    args = (P.k_m2_per_J, P.mean_fluence_w_m2, P.uv_volume_m3)
    c_one = one_zone_steady_state(E, Q_LOW, *args)
    gaps = [two_zone_steady_state(E, Q_LOW, q_re, *args)[0] - c_one for q_re in (1e3, 1e5, 1e7, 1e9)]
    assert all(g > 0 for g in gaps)
    assert gaps == sorted(gaps, reverse=True)
    assert gaps[-1] / c_one < 1e-4


def test_fluence_has_diminishing_returns_with_fixed_mixing():
    at_25 = park_two_zone_reduction(25 * W_M2_PER_UW_CM2)
    at_50 = park_two_zone_reduction(50 * W_M2_PER_UW_CM2)
    assert 0 < at_50 - at_25 < 20  # Park's main result
    # however strong the lamps, mixing caps removal at 1 - Q / (Q + Q_re)
    cap = reduction_percent(E / Q_LOW, E / (Q_LOW + QRE_LOW))
    assert all(park_two_zone_reduction(f * W_M2_PER_UW_CM2) < cap for f in (25, 50, 1e3, 1e6))


def test_time_to_steady_state():
    no_uv = time_to_steady_state(P.volume_m3, Q_LOW, P.k_m2_per_J, 0.0, P.uv_volume_m3)
    with_uv = time_to_steady_state(P.volume_m3, Q_LOW, P.k_m2_per_J, P.mean_fluence_w_m2, P.uv_volume_m3)
    assert no_uv[0] == pytest.approx(P.volume_m3 / Q_LOW)
    assert no_uv[1] == pytest.approx(math.log(20) * no_uv[0])
    assert with_uv[0] < no_uv[0]
