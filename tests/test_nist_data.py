import numpy as np
import pytest

from uvmodel.nist_data import load_nist_pairs, ratio_222_over_254


@pytest.fixture(scope="module")
def pairs():
    return load_nist_pairs()


def test_rows_with_gf_are_corrected(pairs):
    with_gf = pairs[pairs["germicidal_factor"].notna()]
    assert len(with_gf) > 0
    assert (with_gf["d1_raw_mj_cm2"] != with_gf["d1_mj_cm2"]).all()


def test_rows_without_gf_are_unchanged(pairs):
    no_gf = pairs[pairs["germicidal_factor"].isna()]
    assert (no_gf["d1_raw_mj_cm2"] == no_gf["d1_mj_cm2"]).all()


def test_pseudomonas_ref85_raw_dose(pairs):
    row = pairs[
        (pairs["organism"] == "Pseudomonas aeruginosa")
        & (pairs["strain"] == "ATCC 27853")
        & (pairs["ref_no"] == 85)
        & (pairs["wavelength_nm"] == 222)
    ]
    assert len(row) == 1
    r = row.iloc[0]
    assert r["d1_mj_cm2"] == pytest.approx(2.1)
    assert r["germicidal_factor"] == pytest.approx(0.683)
    assert r["d1_raw_mj_cm2"] == pytest.approx(3.07, rel=0.02)


def test_ratio_has_34_pairs(pairs):
    assert len(ratio_222_over_254(pairs)) == 34


def test_ratios_positive_and_finite(pairs):
    ratios = ratio_222_over_254(pairs)
    for col in ("ratio_raw", "ratio_gfcorr"):
        assert np.isfinite(ratios[col]).all()
        assert (ratios[col] > 0).all()
