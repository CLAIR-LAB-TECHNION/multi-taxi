import re

import numpy as np
import pytest

from multi_taxi import multi_taxi_v0
from multi_taxi.env import config


@pytest.mark.parametrize('parameter, value, expected', [
    ('has_standby_action', np.bool_(True), [True, True]),
    ('max_fuel', np.float64('inf'), [float('inf'), float('inf')]),
    ('max_fuel', [None, np.int64(5)], [float('inf'), 5]),
])
def test_accepted_config_values(parameter, value, expected):
    env = multi_taxi_v0.parallel_env(num_taxis=2, **{parameter: value})
    values = getattr(env, parameter).values()
    assert [(type(v), v) for v in values] == [(type(v), v) for v in expected]


@pytest.mark.parametrize('parameter, value, error', [
    ('pickup_only', 0, TypeError),  # equal to the default
    ('num_taxis', 1.0, TypeError),  # a float equal to the default
    ('num_taxis', True, TypeError),
    ('num_taxis', float('inf'), TypeError),  # the default is finite
    ('max_fuel', 5.0, TypeError),  # only an infinite float is valid
    ('max_capacity', 5.0, TypeError),  # checked even though pickup_only ignores it
    ('pickup_order', (0,), TypeError),
    ('fuel_type', 'X', ValueError),
    ('render_side_panel', 'yes', TypeError),  # has no effect without a pygame render mode
    ('render_mode', 0, TypeError),
    ('domain_map', (), TypeError),
])
def test_rejected_config_values(parameter, value, error):
    with pytest.raises(error, match=re.escape(repr(value))):
        multi_taxi_v0.parallel_env(**{'pickup_only': True, parameter: value})


def test_default_pickup_only_rewards(monkeypatch):
    rewards = multi_taxi_v0.parallel_env(pickup_only=True).unwrapped.reward_table
    monkeypatch.setattr(config, 'DEFAULT_PICKUP_ONLY', True)
    assert multi_taxi_v0.parallel_env().unwrapped.reward_table == rewards


def test_empty_domain_map_is_rejected():
    with pytest.raises(AssertionError, match='domain map'):
        multi_taxi_v0.parallel_env(domain_map=[])


def test_numpy_initial_seed():
    env = multi_taxi_v0.parallel_env(num_passengers=5, initial_seed=np.int64(42))
    env.reset()
    state = env.state()
    env.reset(seed=42)
    assert env.state() == state
