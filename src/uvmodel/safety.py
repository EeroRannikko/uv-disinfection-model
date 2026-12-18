"""Occupational UV exposure limits: ICNIRP 2004, and ACGIH 2022 at 222 nm.

Units: wavelength nm, irradiance W/m^2, radiant exposure J/m^2, time s.
1 mJ/cm^2 = 10 J/m^2.

ICNIRP 2004 (Health Physics 87(2):171-186)
------------------------------------------
ICNIRP sets ONE limit for both eye and skin. Within an 8-hour period the
spectrally weighted radiant exposure must not exceed the limit H_ref that
applies at the peak of the action spectrum (S = 1). For monochromatic
radiation at wavelength L the limit is therefore H_ref / S(L).

Both S(lambda) and H_ref are read from data/icnirp2004_action_spectrum.csv
(ICNIRP 2004 Table 1); H_ref is the el_j_m2 entry of the row with S = 1,
i.e. 30 J/m^2 at 270 nm. Wavelengths that are not tabulated are
interpolated with the ICNIRP published approximations (s_lambda_formula).
The icnirp2004 rows of data/exposure_limits.csv are not used here; they
are a cross-check of these computed values (see tests/test_safety.py).

Not implemented here:
    * the additional unweighted limit of 1e4 J/m^2 for 315-400 nm
    * the dose-rate cap of 1e4 W/m^2
A source with significant output in those ranges must be checked against
them separately.

ACGIH 2022
----------
Read from the acgih2022 rows of data/exposure_limits.csv, which give
separate limits for eye and skin. The file only has 222 nm (values as
reported in Eadie et al. 2022, doi:10.1038/s41598-022-08462-z). Any
wavelength without a row raises NotImplementedError rather than guessing.
"""
import math
from functools import lru_cache

import numpy as np
import pandas as pd

from uvmodel._paths import DATA_DIR
from uvmodel.inactivation import J_M2_PER_MJ_CM2, dose

ACTION_SPECTRUM_PATH = DATA_DIR / "icnirp2004_action_spectrum.csv"
EXPOSURE_LIMITS_PATH = DATA_DIR / "exposure_limits.csv"
SECONDS_PER_HOUR = 3600.0


@lru_cache(maxsize=None)
def _action_spectrum():
    """(table, {wavelength: S}, H_ref in J/m^2), read once from the CSV."""
    df = pd.read_csv(ACTION_SPECTRUM_PATH)
    s_by_wl = dict(zip(df["wavelength_nm"].astype(float), df["s_lambda"].astype(float)))
    peak = df.loc[df["s_lambda"] == 1.0, "el_j_m2"]
    if len(peak) != 1:
        raise ValueError("action spectrum must have exactly one row with S = 1")
    return df, s_by_wl, float(peak.iloc[0])


def load_action_spectrum():
    """The ICNIRP 2004 action spectrum table as a DataFrame (a copy)."""
    return _action_spectrum()[0].copy()


def reference_limit():
    """H_ref (J/m^2): the 8-hour limit where S = 1, read from the table."""
    return _action_spectrum()[2]


@lru_cache(maxsize=None)
def _exposure_limits():
    return pd.read_csv(EXPOSURE_LIMITS_PATH)


def load_exposure_limits():
    """Tabulated 8-hour limits from data/exposure_limits.csv (a copy).

    limit_8h_mj_cm2 is in mJ/cm^2 (x 10 for J/m^2). The acgih2022 rows are
    the source for exposure_limit(guideline="acgih2022"); the icnirp2004
    rows are only a cross-check of the values computed from the spectrum.
    """
    return _exposure_limits().copy()


def s_lambda_formula(wavelength_nm):
    """S(lambda) from the ICNIRP published approximations (210-400 nm).

        210 <= L < 270 : S = 0.959 ** (270 - L)
        270 <= L < 300 : S = 1 - 0.36 * ((L - 270) / 20) ** 1.64
        300 <= L <= 400: S = 0.3 * 0.736 ** (L - 300) + 10 ** (2 - 0.0163 * L)

    Source of the formulas, their coefficients and range boundaries:
    ICNIRP 2004, Health Physics 87(2):171-186. They are part of the
    published formula's definition and so live in the code, not in data/.

    These are approximations. Against the tabulated values they differ by
    more than 10 % at 295-297 nm and at 315-328 nm.
    """
    L = float(wavelength_nm)
    if 210 <= L < 270:
        return 0.959 ** (270 - L)
    if 270 <= L < 300:
        return 1 - 0.36 * ((L - 270) / 20) ** 1.64
    if 300 <= L <= 400:
        return 0.3 * 0.736 ** (L - 300) + 10 ** (2 - 0.0163 * L)
    raise ValueError(f"{L} nm is outside the 210-400 nm range of the ICNIRP formulas")


def s_lambda(wavelength_nm):
    """Relative spectral effectiveness S(lambda), dimensionless.

    Returns the exact tabulated value when the wavelength is in the table.
    Otherwise the value is INTERPOLATED with s_lambda_formula, which only
    covers 210-400 nm; untabulated wavelengths outside it raise ValueError.

    The ICNIRP interpolation formulas diverge from the tabulated values by
    up to about 49 % (323 nm) in the 315-330 nm transition region, and by
    about 11 % at 295-297 nm, so the tabulated value must always be preferred
    where one exists. Of the project's own wavelengths, 254 nm is tabulated
    and the formula agrees with it to within 2.4 %; 222 nm is not tabulated,
    so its value comes from the formula.
    """
    L = float(wavelength_nm)
    tabulated = _action_spectrum()[1]
    if L in tabulated:
        return tabulated[L]
    return s_lambda_formula(L)


def effective_irradiance(spectrum, delta_lambda_nm=None):
    """Effective (S-weighted) irradiance in W/m^2.

        Eeff = sum(E_lambda * S(lambda) * delta_lambda)

    spectrum        : sequence of (wavelength_nm, E_lambda) pairs, with
                      E_lambda the spectral irradiance in W/(m^2 nm)
    delta_lambda_nm : band width of each sample. If omitted, the wavelengths
                      must be evenly spaced and their spacing is used.
    """
    arr = np.asarray(spectrum, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("spectrum must be a sequence of (wavelength_nm, E_lambda) pairs")
    wl, e_lambda = arr[:, 0], arr[:, 1]
    if delta_lambda_nm is None:
        steps = np.diff(wl)
        if len(steps) == 0 or steps[0] <= 0 or not np.allclose(steps, steps[0]):
            raise ValueError(
                "pass delta_lambda_nm unless the wavelengths are evenly spaced and increasing"
            )
        delta_lambda_nm = steps[0]
    s = np.array([s_lambda(w) for w in wl])
    return float(np.sum(e_lambda * s * delta_lambda_nm))


def exposure_limit(wavelength_nm, guideline="icnirp2004", tissue=None):
    """8-hour exposure limit (J/m^2) for monochromatic radiation.

    icnirp2004 : H_ref / S(lambda), computed from the action spectrum; the
                 same for eye and skin, so tissue may be None, "eye" or "skin".
    acgih2022  : read from data/exposure_limits.csv (limit_8h_mj_cm2 x 10).
                 Separate eye and skin limits, so tissue must name one of
                 them. Wavelengths without a row raise NotImplementedError.
    """
    if guideline == "icnirp2004":
        if tissue not in (None, "eye", "skin"):
            raise ValueError(f"unknown tissue {tissue!r}")
        return reference_limit() / s_lambda(wavelength_nm)
    if guideline == "acgih2022":
        table = _exposure_limits()
        acgih = table[table["guideline"] == "acgih2022"]
        rows = acgih[acgih["wavelength_nm"] == float(wavelength_nm)]
        if rows.empty:
            raise NotImplementedError(
                f"no acgih2022 limit at {wavelength_nm} nm in {EXPOSURE_LIMITS_PATH.name}; "
                f"available: {sorted(acgih['wavelength_nm'].unique().tolist())} nm"
            )
        match = rows[rows["tissue"] == tissue]
        if len(match) != 1:
            raise ValueError(
                f"acgih2022 has separate limits at {wavelength_nm} nm: "
                f"tissue must be one of {sorted(rows['tissue'])}"
            )
        return float(match["limit_8h_mj_cm2"].iloc[0]) * J_M2_PER_MJ_CM2
    raise ValueError(f"unknown guideline {guideline!r}")


def max_mean_irradiance(wavelength_nm, hours=8, guideline="icnirp2004", tissue=None):
    """Constant irradiance (W/m^2) that reaches the exposure limit in `hours`.

    The limits apply to an 8-hour working day; for hours > 8 the result
    spreads that daily limit over the longer period.
    """
    if hours <= 0:
        raise ValueError("hours must be positive")
    return exposure_limit(wavelength_nm, guideline, tissue) / (hours * SECONDS_PER_HOUR)


def permissible_time(eff_irradiance_w_m2):
    """Time (s) until the ICNIRP limit is reached: H_ref / Eeff.

    eff_irradiance_w_m2 is the S-weighted irradiance (effective_irradiance).
    Zero irradiance gives infinite time.
    """
    if eff_irradiance_w_m2 < 0:
        raise ValueError("effective irradiance cannot be negative")
    if eff_irradiance_w_m2 == 0:
        return math.inf
    return reference_limit() / eff_irradiance_w_m2


def is_within_limit(irradiance_w_m2, seconds, wavelength_nm,
                    guideline="icnirp2004", tissue=None):
    """Check a monochromatic exposure against the limit.

    Returns (within, margin), where margin = limit / exposure: the factor by
    which the exposure could grow before reaching the limit. margin >= 1
    means within the limit; zero exposure gives an infinite margin.
    """
    limit = exposure_limit(wavelength_nm, guideline, tissue)
    exposure = float(dose(irradiance_w_m2, seconds))
    margin = limit / exposure if exposure > 0 else math.inf
    return exposure <= limit, margin
