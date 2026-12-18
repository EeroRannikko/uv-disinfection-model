import pandas as pd
import pytest

from uvmodel._paths import DATA_DIR
from uvmodel.safety import (
    exposure_limit,
    load_action_spectrum,
    load_exposure_limits,
    max_mean_irradiance,
    s_lambda,
    s_lambda_formula,
)

_spectrum = load_action_spectrum()
_germicidal = _spectrum[_spectrum["wavelength_nm"].between(210, 300)]
_uvb_uva = _spectrum[_spectrum["wavelength_nm"].between(300, 400)]
_expected = pd.read_csv(DATA_DIR / "expected" / "icnirp2004_derived_limits.csv")


def test_tabulated_values_are_exact():
    assert s_lambda(254) == 0.500
    assert s_lambda(270) == 1.000


def test_222_nm():
    assert s_lambda(222) == pytest.approx(0.134, abs=5e-4)
    assert exposure_limit(222) == pytest.approx(224, rel=2e-3)  # 22.4 mJ/cm^2


def test_254_nm_limit():
    assert exposure_limit(254) == 60.0  # 6.0 mJ/cm^2


# 210-300 nm, the germicidal region the project works in. The worst case is
# 295 nm at -10.9 % (297 nm: -10.6 %, 210 nm: +8.2 %), hence 12 %.
@pytest.mark.parametrize(
    "wavelength_nm, s_table",
    list(zip(_germicidal["wavelength_nm"], _germicidal["s_lambda"])),
)
def test_formula_matches_table_in_germicidal_region(wavelength_nm, s_table):
    assert s_lambda_formula(wavelength_nm) == pytest.approx(s_table, rel=0.12)


def test_formula_deviation_above_300_nm_is_bounded():
    # The formula is not a good fit in the 315-330 nm transition region:
    # the worst case is 323 nm at +48.8 % (322 nm: +37.0 %). Record the
    # maximum and only guard against it getting worse.
    deviations = [
        abs(s_lambda_formula(wl) / s - 1)
        for wl, s in zip(_uvb_uva["wavelength_nm"], _uvb_uva["s_lambda"])
    ]
    assert max(deviations) < 0.50


@pytest.mark.parametrize(
    "row", [r for _, r in _expected.iterrows()], ids=lambda r: f"{r.wavelength_nm:.0f}nm"
)
def test_reproduces_expected_derived_limits(row):
    wl = row["wavelength_nm"]
    assert s_lambda(wl) == pytest.approx(row["s_lambda"], rel=0.01)
    assert exposure_limit(wl) == pytest.approx(row["el_8h_j_m2"], rel=0.01)
    assert max_mean_irradiance(wl) == pytest.approx(row["max_mean_irradiance_w_m2"], rel=0.01)
    # The mJ/cm^2 and uW/cm^2 columns are rounded to 1 and 2 decimals, too
    # coarse for 1 % (e.g. 0.1 uW/cm^2 listed vs 0.104 at 270 nm), so check
    # that the computed value rounds to the listed one instead.
    assert exposure_limit(wl) / 10 == pytest.approx(row["el_8h_mj_cm2"], abs=0.05)
    assert max_mean_irradiance(wl) * 100 == pytest.approx(
        row["max_mean_irradiance_uw_cm2"], abs=0.005
    )


@pytest.mark.parametrize(
    "row",
    [r for _, r in load_exposure_limits().iterrows() if r.guideline == "icnirp2004"],
    ids=lambda r: f"{r.wavelength_nm:.0f}nm",
)
def test_computed_icnirp_limits_match_exposure_limits_file(row):
    # The icnirp2004 rows are a cross-check, not a second source of truth:
    # exposure_limit computes these values from the action spectrum.
    assert exposure_limit(row["wavelength_nm"]) / 10 == pytest.approx(
        row["limit_8h_mj_cm2"], rel=0.01
    )


def test_acgih_limits_come_from_exposure_limits_file():
    table = load_exposure_limits()
    for _, row in table[table["guideline"] == "acgih2022"].iterrows():
        limit = exposure_limit(row["wavelength_nm"], guideline="acgih2022", tissue=row["tissue"])
        assert limit == pytest.approx(row["limit_8h_mj_cm2"] * 10)


def test_acgih_skin_222_is_about_21x_icnirp():
    ratio = max_mean_irradiance(222, guideline="acgih2022", tissue="skin") / max_mean_irradiance(222)
    assert ratio == pytest.approx(21, rel=0.05)


def test_acgih_other_wavelengths_not_implemented():
    with pytest.raises(NotImplementedError):
        exposure_limit(254, guideline="acgih2022", tissue="eye")
