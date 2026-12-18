"""Loader for the NIST compilation of UV dose-response data, 222 nm vs 254 nm.

data/nist_222_vs_254.csv holds one row per measurement. d1_mj_cm2 ...
d6_mj_cm2 are the doses (mJ/cm^2) for 1 ... 6 log10 reductions. Rows that
share a pair_id are the same organism measured at 222 nm and at 254 nm.
Citations for ref_no are in data/nist_references.csv.

Germicidal factor correction
----------------------------
The compilation does not list the 222 nm doses as measured. They have been
multiplied by a germicidal factor (GF) so that they are comparable to a
254 nm lamp. The measured dose is therefore

    d1_raw = d1_table / GF

load_nist_pairs adds this as d1_raw_mj_cm2. Where germicidal_factor is
empty (for example the airborne measurements) d1_raw_mj_cm2 equals
d1_mj_cm2.

Comparing the raw table columns of 222 nm and 254 nm directly would be
circular reasoning: the GF already encodes an assumption about how
effective 222 nm is relative to 254 nm, so the ratio would partly reproduce
that assumption instead of the measurement. Use d1_raw_mj_cm2 for any
comparison between wavelengths.
"""
import pandas as pd

from uvmodel._paths import DATA_DIR
from uvmodel.inactivation import k_from_d90

PAIRS_PATH = DATA_DIR / "nist_222_vs_254.csv"


def load_nist_pairs(path=PAIRS_PATH):
    """Read the NIST table and add the GF-corrected columns.

    Added columns:
        d1_raw_mj_cm2 : measured one-log dose, d1_mj_cm2 / germicidal_factor
                        where a GF is given, else d1_mj_cm2
        k_m2_per_J    : single-hit k from d1_raw_mj_cm2 (k_from_d90)
    """
    df = pd.read_csv(path)
    gf = df["germicidal_factor"]
    if (gf <= 0).any():
        raise ValueError("germicidal_factor must be positive where given")
    df["d1_raw_mj_cm2"] = df["d1_mj_cm2"].where(gf.isna(), df["d1_mj_cm2"] / gf)
    df["k_m2_per_J"] = k_from_d90(df["d1_raw_mj_cm2"])
    return df


def ratio_222_over_254(df):
    """One row per pair_id with the 222 nm / 254 nm one-log dose ratio.

    df is the output of load_nist_pairs. Rows without a pair_id are ignored.
    Each pair_id must have exactly one 222 nm and one 254 nm row.

    Columns:
        pair_id, organism, category
        d1_222_raw   : measured 222 nm D1 (mJ/cm^2), GF removed
        d1_254       : 254 nm D1 (mJ/cm^2)
        ratio_raw    : d1_222_raw / d1_254, the measured ratio
        ratio_gfcorr : same ratio from the table values as published
                       (222 nm still multiplied by GF), for comparison only

    A ratio below 1 means 222 nm needed less dose than 254 nm.
    """
    paired = df.dropna(subset=["pair_id"])
    w222 = paired[paired["wavelength_nm"] == 222].set_index("pair_id")
    w254 = paired[paired["wavelength_nm"] == 254].set_index("pair_id")

    for nm, part in ((222, w222), (254, w254)):
        dup = part.index[part.index.duplicated()].unique()
        if len(dup):
            raise ValueError(f"pair_id(s) with more than one {nm} nm row: {list(dup)}")
    unmatched = w222.index.symmetric_difference(w254.index)
    if len(unmatched):
        raise ValueError(
            f"pair_id(s) without both a 222 nm and a 254 nm row: {list(unmatched)}"
        )

    out = pd.DataFrame(
        {
            "organism": w222["organism"],
            "category": w222["category"],
            "d1_222_raw": w222["d1_raw_mj_cm2"],
            "d1_254": w254["d1_raw_mj_cm2"],
        }
    )
    out["ratio_raw"] = out["d1_222_raw"] / out["d1_254"]
    out["ratio_gfcorr"] = w222["d1_mj_cm2"] / w254["d1_mj_cm2"]
    return out.rename_axis("pair_id").reset_index()
