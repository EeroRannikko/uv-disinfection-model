# UV disinfection model

Portfolio project modelling and comparing two UV air disinfection
technologies in indoor spaces: Far-UVC (222 nm, whole room irradiated) and
upper-room UVGI (254 nm, only a zone near the ceiling irradiated).
Based on the author's 2025 bachelor's thesis.

## Conventions

- Python 3.12, numpy / scipy / matplotlib / pandas / statsmodels.
- Library code in `src/uvmodel/`, tests in `tests/`, notebooks in
  `notebooks/`. Notebooks only call the library and plot — no physics in
  notebooks.
- Code, comments and docstrings in English. Every public function has a
  docstring stating its units and its assumptions.
- Run tests with `pytest` from the project root.
- Figures are saved to `figures/`.

## Units

Work in SI internally: irradiance W/m^2, dose J/m^2, susceptibility
constant k in m^2/J. The literature almost always reports mJ/cm^2 and
cm^2/mJ, so convert at the boundary and state the conversion in a comment.

    1 mJ/cm^2      = 10 J/m^2
    1 cm^2/mJ      = 0.1 m^2/J
    1 cm^2/(uW*s)  = 100 m^2/J

First-order inactivation: S = exp(-k*D), so D90 = ln(10)/k and
D95 = ln(20)/k.

## Hard rules

- NEVER invent a physical constant, susceptibility value or exposure limit.
  Every number must be read from `data/` or passed in as a function
  argument. If a value is missing, raise an error or leave a TODO — do not
  guess a plausible one.
- Never add rows to any file in `data/`. Those files are transcribed from
  published sources and are the project's evidence base.
- Every literature-derived value carries a `source_doi` or a `ref_no` that
  resolves through `data/nist_references.csv`.
- Preset parameters in `presets.py` carry a source comment naming the paper.
- Keep models simple and documented. State assumptions and known
  limitations in the docstring rather than silently working around them.

## Data files

- `data/uv_susceptibility.csv` — susceptibility constants measured in air.
  Used by the room model.
- `data/nist_222_vs_254.csv` — paired 222 nm vs 254 nm log-reduction doses
  from Masjoudi, Mohseni & Bolton 2021 (doi 10.6028/jres.126.021).
  IMPORTANT: the published values at wavelengths other than 254 nm have
  already been multiplied by a germicidal factor (GF) to make them
  comparable to a 254 nm lamp. The measured value is `table_value / GF`.
  Comparing the raw 222 and 254 columns directly is circular reasoning.
- `data/nist_airborne.csv` — the few NIST measurements made in air.
- `data/nist_references.csv` — `ref_no` to full citation and DOI.
- `data/icnirp2004_action_spectrum.csv` — ICNIRP 2004 Table 1, the spectral
  weighting function S(lambda) and the exposure limits.
- `data/expected/` — expected values used as test fixtures, not inputs.

## Key references

- Park, Mistrick & Rim 2022, doi 10.1016/j.scs.2022.104048 — upper-room
  UVGI in a classroom; one-zone and two-zone mass balance models.
- Eadie et al. 2022, doi 10.1038/s41598-022-08462-z — Far-UVC in a
  room-sized chamber; equivalent air change rates.
- ICNIRP 2004, Health Physics 87(2):171-186 — UV exposure limits.
- ACGIH 2022 TLVs — raised the 222 nm limits; values reported in Eadie 2022.
