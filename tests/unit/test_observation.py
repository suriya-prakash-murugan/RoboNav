import numpy as np
import pytest

from robonav.geometry import RelativeGoal
from robonav.perception.observation import (
    InvalidScan,
    build_observation,
    clean_scan,
    sector_minimums,
)

EMPTY = np.full(360, 3.5)
AHEAD = RelativeGoal(forward=2.0, left=0.0)
NO_ACTION = np.zeros(2)


def test_observation_has_31_values_in_range():
    obs = build_observation(EMPTY, AHEAD, 0.22, -1.5, NO_ACTION)
    assert obs.shape == (31,)
    assert obs.dtype == np.float32
    assert obs.min() >= -1 and obs.max() <= 1


@pytest.mark.parametrize("beam, sector", [(0, 0), (358, 0), (90, 6), (270, 18)])
def test_close_beam_lands_in_the_right_sector(beam, sector):
    scan = EMPTY.copy()
    scan[beam] = 0.7
    assert int(np.argmin(sector_minimums(scan))) == sector


def test_goal_values():
    obs = build_observation(EMPTY, RelativeGoal(forward=0.0, left=3.5), 0, 0, NO_ACTION)
    assert obs[24:27] == pytest.approx([0.5, 1.0, 0.0], abs=1e-6)


def test_no_return_beams_become_max_range():
    scan = EMPTY.copy()
    scan[0], scan[1] = np.inf, 0.0
    assert clean_scan(scan)[:2] == pytest.approx([3.5, 3.5])


def test_nan_scan_is_rejected():
    scan = EMPTY.copy()
    scan[10] = np.nan
    with pytest.raises(InvalidScan):
        clean_scan(scan)

def test_nan_position_is_rejected():
    with pytest.raises(InvalidScan):
        build_observation(EMPTY, RelativeGoal(forward=np.nan, left=0.0), 0, 0, NO_ACTION)