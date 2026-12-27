import json
import re

import numpy as np
import pytest

from multi_taxi import multi_taxi_v0, Event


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
    ('num_taxis', float('inf'), TypeError),  # the default is finite
    ('max_fuel', 5.0, TypeError),  # only an infinite float is valid
    ('pickup_order', (0,), TypeError),
    ('fuel_type', 'X', ValueError),
])
def test_rejected_config_values(parameter, value, error):
    with pytest.raises(error, match=re.escape(repr(value))):
        multi_taxi_v0.parallel_env(**{parameter: value})


def test_numpy_initial_seed():
    env = multi_taxi_v0.parallel_env(num_passengers=5, initial_seed=np.int64(42))
    env.reset()
    state = env.state()
    env.reset(seed=42)
    assert env.state() == state


@pytest.mark.parametrize('parameter', ['pickup_order', 'dropoff_order'])
@pytest.mark.parametrize('use_default', [False, True])
def test_order_lists_are_copied(parameter, use_default):
    order = None if use_default else []
    env = multi_taxi_v0.parallel_env(**{parameter: order})
    if use_default:
        order = getattr(multi_taxi_v0.parallel_env(), parameter)
    order.append(0)
    assert env.reset()[0]['taxi_0'] in env.observation_space('taxi_0')


def test_numpy_reward():
    env = multi_taxi_v0.parallel_env(num_taxis=2, reward_table=[{Event.STEP: np.float32(-2)}, None])
    env.reset()
    rewards = env.step({'taxi_0': 0, 'taxi_1': 0})[1]
    assert json.dumps(rewards) == '{"taxi_0": -2.0, "taxi_1": -1}'
