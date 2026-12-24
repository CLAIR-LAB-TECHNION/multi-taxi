import pytest

from multi_taxi.utils.stochastic_action_function import StochasticActionFunction


@pytest.mark.parametrize('probs', [
    {'north': 0.7, 'east': 0.2, 'west': 0.1},  # adds up to just below 1
    {'north': 0.05, 'south': 0.55, 'east': 0.3, 'west': 0.1},  # adds up to just above 1
])
def test_sum_off_by_rounding_can_be_sampled(probs):
    assert StochasticActionFunction({'north': probs})('north') in probs


@pytest.mark.parametrize('east', [0.2, 0.3000001])  # np.isclose allows the second, but rng.choice raises on it
def test_wrong_sum_is_rejected(east):
    with pytest.raises(ValueError, match='sum of probabilities is not 1'):
        StochasticActionFunction({'north': {'north': 0.7, 'east': east}})
