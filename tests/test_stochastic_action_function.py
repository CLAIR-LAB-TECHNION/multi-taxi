import numpy as np
import pytest

from multi_taxi.utils.stochastic_action_function import StochasticActionFunction


VALID_DISTRIBUTIONS = [
    {"north": 0.7, "east": 0.2, "west": 0.1},
    {"north": 0.6, "east": 0.3, "west": 0.1},
    {"north": 0.4, "east": 0.3, "west": 0.2, "south": 0.1},
    {"north": 0.7, "east": 0.1, "west": 0.1, "south": 0.1},
    {"north": 0.5, "south": 0.5},
    {"north": 1.0},
]

INVALID_DISTRIBUTIONS = [
    ({"north": 0.7, "east": 0.2}, "under"),
    ({"north": 0.7, "east": 0.4}, "over"),
    ({"north": 0.5}, "under"),
]


@pytest.fixture()
def rng():
    return np.random.default_rng(42)


@pytest.mark.parametrize("probs", VALID_DISTRIBUTIONS)
def test_valid_distribution_accepted(probs):
    StochasticActionFunction({"action": probs})


@pytest.mark.parametrize("probs", VALID_DISTRIBUTIONS)
def test_valid_distribution_samples(probs, rng):
    saf = StochasticActionFunction({"action": probs})
    for _ in range(10):
        result = saf("action", rng)
        assert result in probs


@pytest.mark.parametrize("probs,_direction", INVALID_DISTRIBUTIONS)
def test_invalid_distribution_rejected(probs, _direction):
    with pytest.raises(ValueError, match="probabilities must sum to 1"):
        StochasticActionFunction({"action": probs})
