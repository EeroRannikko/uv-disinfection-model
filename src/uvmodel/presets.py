"""Room presets from published studies. Every value carries its source.

Values are stored in the units the paper uses; properties convert to the
SI units uvmodel.room expects (m^3/h airflow, W/m^2, m^2/J).
"""
from dataclasses import dataclass

# Unit conversions (not physical constants):
#   1 uW/cm^2       = 1e-6 W / 1e-4 m^2      = 0.01 W/m^2
#   1 cm^2/(uW*s)   = 1e-4 m^2 / 1e-6 J      = 100 m^2/J
W_M2_PER_UW_CM2 = 0.01
M2_J_PER_CM2_UWS = 100.0
SECONDS_PER_HOUR = 3600.0


@dataclass(frozen=True)
class ParkClassroom:
    """Upper-room UVGI classroom, Park et al. 2022, Sustain Cities Soc,
    doi:10.1016/j.scs.2022.104048. Compared a two-zone model with CFD."""

    # Room dimensions, m (Park et al. 2022)
    length_m: float = 7.62
    width_m: float = 7.62
    height_m: float = 3.05
    # Ventilation cases (Park et al. 2022): nominal ACH and airflow in m^3/h
    ventilation_ach: tuple = (1.1, 3.0, 5.0)
    ventilation_m3_h: tuple = (195.0, 532.0, 886.0)
    # Interzonal airflow Q_re for the three ventilation cases, m^3/h (Park et al. 2022)
    q_recirc_m3_h: tuple = (4270.0, 5056.0, 6209.0)
    # Upper UV zone: 30 % of room volume, 53.4 m^3 (Park et al. 2022)
    uv_volume_m3: float = 53.4
    # Mean fluence rate in the UV zone, uW/cm^2 (Park et al. 2022)
    mean_fluence_uw_cm2: float = 40.0
    # SARS-CoV-2 susceptibility at 254 nm, cm^2/(uW*s): Walker & Ko 2007
    # (doi:10.1021/es070056u) as used by Park et al. 2022
    k_cm2_per_uws: float = 3.77e-3
    organism: str = "SARS-CoV-2"
    wavelength_nm: float = 254.0

    @property
    def volume_m3(self):
        """Room volume, m^3 (length x width x height)."""
        return self.length_m * self.width_m * self.height_m

    @property
    def mean_fluence_w_m2(self):
        """Mean fluence rate in the UV zone, W/m^2 (1 uW/cm^2 = 0.01 W/m^2)."""
        return self.mean_fluence_uw_cm2 * W_M2_PER_UW_CM2

    @property
    def k_m2_per_J(self):
        """Susceptibility k, m^2/J (1 cm^2/(uW*s) = 100 m^2/J)."""
        return self.k_cm2_per_uws * M2_J_PER_CM2_UWS


@dataclass(frozen=True)
class EadieChamber:
    """Far-UVC test chamber, Eadie et al. 2022, Sci Rep,
    doi:10.1038/s41598-022-08462-z."""

    # Chamber dimensions, m (Eadie et al. 2022)
    length_m: float = 4.26
    width_m: float = 3.35
    height_m: float = 2.26
    # Ventilation 0.027 m^3/s, i.e. 3 ACH (Eadie et al. 2022)
    ventilation_m3_s: float = 0.027
    ventilation_ach: float = 3.0
    # Five filtered KrCl lamps at 2.12 m height in a quincunx layout (Eadie et al. 2022)
    n_lamps: int = 5
    lamp_height_m: float = 2.12
    lamp_layout: str = "quincunx"
    # Test organism, aerosolised (Eadie et al. 2022)
    organism: str = "Staphylococcus aureus"
    wavelength_nm: float = 222.0

    @property
    def volume_m3(self):
        """Room volume, m^3 (length x width x height)."""
        return self.length_m * self.width_m * self.height_m

    @property
    def ventilation_m3_h(self):
        """Ventilation airflow, m^3/h (x 3600 s/h)."""
        return self.ventilation_m3_s * SECONDS_PER_HOUR


PARK_CLASSROOM = ParkClassroom()
EADIE_CHAMBER = EadieChamber()
