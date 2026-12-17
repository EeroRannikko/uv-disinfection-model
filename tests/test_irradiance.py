import numpy as np
from uvmodel.irradiance import point_source_irradiance, multi_lamp_irradiance


def test_known_value():
    # 1 W at 2 m  ->  E = 1 / (4 * pi * 4) = 1 / (16 * pi)
    E = point_source_irradiance(1.0, (0, 0, 0), [(2, 0, 0)])
    assert np.isclose(E[0], 1 / (16 * np.pi))


def test_inverse_square_law():
    # doubling the distance quarters the irradiance
    E1 = point_source_irradiance(1.0, (0, 0, 0), [(1, 0, 0)])
    E2 = point_source_irradiance(1.0, (0, 0, 0), [(2, 0, 0)])
    assert np.isclose(E1[0] / E2[0], 4)


def test_two_lamps_add_up():
    # two identical lamps, equidistant from the point -> double the value
    lamps = [(1.0, (-1, 0, 0)), (1.0, (1, 0, 0))]
    single = point_source_irradiance(1.0, (-1, 0, 0), [(0, 0, 0)])
    both = multi_lamp_irradiance(lamps, [(0, 0, 0)])
    assert np.isclose(both[0], 2 * single[0])