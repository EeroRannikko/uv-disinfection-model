"""UV inactivation of microorganisms with single-hit (first-order) kinetics.

The surviving fraction after a UV dose D is

    S = N / N0 = exp(-k * D)

where k is the organism's UV susceptibility constant. The dose for n log10
reductions is n * ln(10) / k, so the one-log (90 %) dose is D90 = ln(10) / k
and the 95 % dose is D95 = ln(20) / k.

Single-hit kinetics ignores the shoulder and tailing of real survival
curves, so it is only trustworthy within the dose range k was fitted on.

Units
-----
SI is used internally:
    irradiance   W/m^2
    dose         J/m^2  (= W*s/m^2)
    k            m^2/J

Literature values come in other units. Conversions:
    1 mJ/cm^2       = 10 J/m^2
    1 cm^2/mJ       = 0.1 m^2/J
    1 cm^2/(uW*s)   = 100 m^2/J

The only exceptions to SI are k_from_d90, which takes D90 in mJ/cm^2 (the
unit of the literature tables), and d90_from_k, which returns mJ/cm^2.
"""
import math

import numpy as np
import pandas as pd

from uvmodel._paths import DATA_DIR

# Unit conversion: 1 mJ/cm^2 = 1e-3 J / 1e-4 m^2 = 10 J/m^2
J_M2_PER_MJ_CM2 = 10.0

LN10 = math.log(10)

SUSCEPTIBILITY_PATH = DATA_DIR / "uv_susceptibility.csv"


def dose(irradiance_w_m2, seconds):
    """UV dose (J/m^2) from a constant irradiance (W/m^2) over `seconds` s."""
    return np.multiply(irradiance_w_m2, seconds)


def survival_fraction(dose_j_m2, k_m2_per_J):
    """Surviving fraction exp(-k * D). Dose in J/m^2, k in m^2/J."""
    return np.exp(-np.multiply(k_m2_per_J, dose_j_m2))


def log_reduction(dose_j_m2, k_m2_per_J):
    """Log10 reduction -log10(S) = k * D / ln(10). Dose in J/m^2, k in m^2/J."""
    return np.multiply(k_m2_per_J, dose_j_m2) / LN10


def k_from_d90(d90_mj_cm2):
    """Susceptibility k (m^2/J) from the one-log dose D90 given in mJ/cm^2.

    Two steps:
        1. D90 [J/m^2] = 10 * D90 [mJ/cm^2]
        2. k = ln(10) / D90 [J/m^2]

    Example: D90 = 3.7 mJ/cm^2 -> 37 J/m^2 -> k = ln(10) / 37 = 0.0622 m^2/J.
    """
    return LN10 / (np.multiply(d90_mj_cm2, J_M2_PER_MJ_CM2))


def d90_from_k(k_m2_per_J):
    """One-log dose D90 in mJ/cm^2 from k in m^2/J. Inverse of k_from_d90.

    D90 [J/m^2] = ln(10) / k, then divide by 10 to get mJ/cm^2.
    """
    return LN10 / np.asarray(k_m2_per_J) / J_M2_PER_MJ_CM2


def dose_for_log_reduction(n_log, k_m2_per_J):
    """Dose (J/m^2) for `n_log` log10 reductions: n_log * ln(10) / k.

    For a 95 % reduction pass n_log = log10(20), which gives ln(20) / k.
    """
    return np.multiply(n_log, LN10) / np.asarray(k_m2_per_J)


def load_susceptibility(path=SUSCEPTIBILITY_PATH):
    """Read the susceptibility table (default data/uv_susceptibility.csv).

    Columns: organism, wavelength_nm, k_m2_per_J, k_ci_low, k_ci_high,
    d90_mj_cm2, medium, note, source_doi.
    """
    return pd.read_csv(path)


def lookup_k(df, organism, wavelength_nm, medium="aerosol"):
    """k (m^2/J) for one organism, wavelength and medium.

    Raises KeyError naming the combination if no row matches, and ValueError
    if more than one does (the table should hold one k per combination).
    """
    rows = df[
        (df["organism"] == organism)
        & (df["wavelength_nm"] == wavelength_nm)
        & (df["medium"] == medium)
    ]
    combo = f"organism={organism!r}, wavelength_nm={wavelength_nm}, medium={medium!r}"
    if rows.empty:
        raise KeyError(f"no susceptibility constant for {combo}")
    if len(rows) > 1:
        raise ValueError(f"{len(rows)} rows match {combo}; expected exactly one")
    return float(rows["k_m2_per_J"].iloc[0])
