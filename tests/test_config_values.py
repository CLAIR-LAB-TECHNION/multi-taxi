import json
import re

import numpy as np
import pytest

from multi_taxi import multi_taxi_v0, Event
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
    ('reward_table', {'STEP': 5}, TypeError),
    ('reward_table', {Event.STEP: np.array([-1])}, TypeError),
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


@pytest.mark.parametrize('domain_map', [
    ['+ +', '| |', '+-+'],  # top barrier
    ['+-+', '| |', '+ +'],  # bottom barrier
    ['--+', '| |', '+-+'],  # corners
    ['++', '||', '++'],  # no cells
    ['+-+', ': |', '+-+'],  # left barrier
    ['+-+', '| :', '+-+'],  # right barrier
    ['+-+', '| : |', '+-+'],  # rows of different lengths
    ['+-+', '|?|', '+-+'],  # cell
    ['+---+', '| ? |', '+---+'],  # separator
])
def test_malformed_domain_map_is_rejected(domain_map):
    with pytest.raises(AssertionError):
        multi_taxi_v0.parallel_env(domain_map=domain_map)


@pytest.mark.parametrize('config, message', [
    ({'num_taxis': 0}, '`num_taxis` must be at least 1'),
    ({'num_taxis': -100, 'render_mode': 'rgb_array', 'render_side_panel': True}, '`num_taxis` must be at least 1'),
    ({'num_passengers': -1}, '`num_passengers` cannot be negative'),
    ({'max_steps': -1}, '`max_steps` cannot be negative'),
    ({'max_capacity': -1}, '`max_capacity` cannot be negative'),
    ({'max_fuel': [5, -1], 'num_taxis': 2}, '`max_fuel` cannot be negative'),
    ({'field_of_view': -1, 'observation_type': 'image'}, '`field_of_view` cannot be negative'),
])
def test_rejected_int_values(config, message):
    with pytest.raises(ValueError, match=message):
        multi_taxi_v0.parallel_env(**config)


def test_accepted_zeros():
    multi_taxi_v0.parallel_env(num_passengers=0, max_steps=0, max_capacity=0, max_fuel=0, field_of_view=0,
                               observation_type='image')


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
    reward_table = {Event.STEP: np.float32(-2), Event.BAD_DROPOFF: -float('inf')}  # no dropoffs with pickup_only
    env = multi_taxi_v0.parallel_env(num_taxis=2, pickup_only=True, reward_table=[reward_table, None])
    env.reset()
    rewards = env.step({'taxi_0': 0, 'taxi_1': 0})[1]
    assert json.dumps(rewards) == '{"taxi_0": -2.0, "taxi_1": -1}'
