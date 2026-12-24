import numpy as np
import pytest

from multi_taxi.utils.stochastic_action_function import StochasticActionFunction

VALID = [
    {'north': 0.7, 'east': 0.2, 'west': 0.1},
    {'north': 0.6, 'east': 0.3, 'west': 0.1},
    {'north': 0.4, 'east': 0.3, 'west': 0.2, 'south': 0.1},
    {'north': 0.7, 'east': 0.1, 'west': 0.1, 'south': 0.1},
]

INVALID = [
    {'north': 0.7, 'east': 0.2},
    {'north': 0.7, 'east': 0.4},
]


@pytest.mark.parametrize('probs', VALID)
def test_valid_distribution_samples(probs):
    saf = StochasticActionFunction({'action': probs})
    rng = np.random.default_rng(42)
    for _ in range(10):
        assert saf('action', rng) in probs


@pytest.mark.parametrize('probs', INVALID)
def test_invalid_distribution_rejected(probs):
    with pytest.raises(ValueError, match='probabilities must sum to 1'):
        StochasticActionFunction({'action': probs})
