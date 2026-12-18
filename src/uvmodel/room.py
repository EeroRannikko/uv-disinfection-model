"""Steady-state room air models for airborne UV disinfection.

Far-UVC irradiates the whole occupied volume, so the room is one well-mixed
zone. Upper-room UVGI irradiates only a zone near the ceiling, so the room
is two well-mixed zones joined by an interzonal airflow. Beam direction and
shielding are not modelled; the upper zone is described by three numbers
only: its volume, its mean fluence rate and the interzonal airflow.

UV removal as an equivalent airflow
-----------------------------------
A UV zone of volume V_uv with mean fluence rate I removes an organism of
susceptibility k at the rate k * I * V_uv * C. The units of k * I * V are

    m^2/J * W/m^2 * m^3 = m^3/s

i.e. a volumetric airflow: the UV acts like an extra stream of clean air.
That is why it can be added directly to the ventilation airflow Q. Q is
given in m^3/h here, so kIV is converted to m^3/h (x 3600 s/h).

Units: airflow m^3/h, volume m^3, k m^2/J, fluence rate W/m^2.
Concentrations come back in the units of emission_rate per (m^3/h), e.g.
emission in quanta/h gives quanta/m^3. In ratios the emission rate cancels.
"""
import math

SECONDS_PER_HOUR = 3600.0


def uv_equivalent_airflow(k_m2_per_J, mean_fluence_w_m2, uv_volume_m3):
    """kIV = k * I * V_uv in m^3/h: the UV removal as an equivalent airflow."""
    return k_m2_per_J * mean_fluence_w_m2 * uv_volume_m3 * SECONDS_PER_HOUR


def ach(q_m3_h, volume_m3):
    """Air changes per hour (1/h): airflow Q (m^3/h) over room volume (m^3)."""
    return q_m3_h / volume_m3


def no_uv_steady_state(emission_rate, q_m3_h):
    """Steady-state concentration with ventilation only, C = E / Q.

    The baseline that UV results are compared against. Same for the one-
    and two-zone models, since without UV the upper zone has nothing to
    remove. Units: emission_rate per (m^3/h).
    """
    return emission_rate / q_m3_h


def one_zone_steady_state(emission_rate, q_m3_h, k_m2_per_J, mean_fluence_w_m2,
                          uv_volume_m3):
    """Steady-state concentration in a single well-mixed zone.

        C = E / (Q + k * I * V_uv)

    Ventilation Q and UV (kIV, see module docstring) are parallel removal
    paths with the same units, m^3/h. With no UV this is E / Q.
    """
    kiv = uv_equivalent_airflow(k_m2_per_J, mean_fluence_w_m2, uv_volume_m3)
    return emission_rate / (q_m3_h + kiv)


def two_zone_steady_state(emission_rate, q_m3_h, q_recirc_m3_h, k_m2_per_J,
                          mean_fluence_w_m2, uv_volume_m3):
    """Steady-state concentrations in the occupied and the upper (UV) zone.

    Returns (C_occ, C_uv).

    Derivation. The source E and the supply/exhaust airflow Q are in the
    occupied zone; the upper zone exchanges Q_re with it in each direction
    and has UV removal kIV = k * I * V_uv. At steady state:

        occupied:  0 = E - Q C_occ - Q_re C_occ + Q_re C_uv
        upper:     0 = Q_re C_occ - Q_re C_uv - kIV C_uv

    The upper-zone balance gives

        C_uv = C_occ * Q_re / (Q_re + kIV)

    and substituting into the occupied-zone balance:

        E = C_occ [Q + Q_re (1 - Q_re / (Q_re + kIV))]
          = C_occ [Q + Q_re kIV / (Q_re + kIV)]

        C_occ = E / (Q + Q_re * kIV / (Q_re + kIV))

    The UV term Q_re kIV / (Q_re + kIV) is the two airflows in series, like
    resistors in parallel: it is always less than both Q_re and kIV.

    Limits:
      * Q_re -> infinity: the term tends to kIV and this collapses to the
        one-zone result E / (Q + kIV).
      * Poor mixing (small Q_re): however strong the lamps (kIV -> infinity)
        the term cannot exceed Q_re, so C_occ >= E / (Q + Q_re). Interzonal
        mixing, not lamp output, then caps the achievable removal.
    """
    kiv = uv_equivalent_airflow(k_m2_per_J, mean_fluence_w_m2, uv_volume_m3)
    if q_recirc_m3_h + kiv > 0:
        uv_term = q_recirc_m3_h * kiv / (q_recirc_m3_h + kiv)
        c_occ = emission_rate / (q_m3_h + uv_term)
        c_uv = c_occ * q_recirc_m3_h / (q_recirc_m3_h + kiv)
    else:
        # no exchange and no UV: the upper zone is cut off and undetermined
        c_occ = emission_rate / q_m3_h
        c_uv = math.nan
    return c_occ, c_uv


def equivalent_ach(c_no_uv, c_with_uv, ventilation_ach):
    """Equivalent air changes per hour (eACH) added by the UV.

    From Eadie et al. 2022 (doi:10.1038/s41598-022-08462-z): in a well-mixed
    room C / C_uv = (N + N_uv) / N, with N the ventilation rate in ACH, so

        N_uv = N * (C / C_uv - 1)
    """
    return ventilation_ach * (c_no_uv / c_with_uv - 1)


def reduction_percent(c_no_uv, c_with_uv):
    """Concentration reduction by the UV, in percent: 100 * (1 - C_uv / C)."""
    return 100.0 * (1 - c_with_uv / c_no_uv)


def time_to_steady_state(volume_m3, q_m3_h, k_m2_per_J, mean_fluence_w_m2,
                         uv_volume_m3):
    """Time constant and 95 % settling time of a well-mixed zone, in hours.

        tau = V / (Q + kIV)

    After a step change the concentration approaches the new steady state
    as 1 - exp(-t / tau), so 95 % is reached at t95 = ln(20) * tau.
    Returns (tau_h, t95_h).
    """
    kiv = uv_equivalent_airflow(k_m2_per_J, mean_fluence_w_m2, uv_volume_m3)
    tau = volume_m3 / (q_m3_h + kiv)
    return tau, math.log(20) * tau
