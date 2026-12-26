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
    ('max_capacity', -1, ValueError),
    ('render_side_panel', 'yes', TypeError),  # has no effect without a pygame render mode
    ('render_mode', 0, TypeError),
    ('domain_map', (), TypeError),
])
def test_rejected_config_values(parameter, value, error):
    with pytest.raises(error, match=re.escape(repr(value))):
        multi_taxi_v0.parallel_env(**{parameter: value})


def test_empty_domain_map_is_rejected():
    with pytest.raises(AssertionError, match='domain map'):
        multi_taxi_v0.parallel_env(domain_map=[])


def test_numpy_scalars_inside_arguments():
    env = multi_taxi_v0.parallel_env(pickup_order=[np.int64(0)], reward_table={Event.STEP: np.float32(-1)},
                                     stochastic_actions={'north': {np.str_('south'): 1.0}})
    [outcome] = env.stochastic_action_function['taxi_0'].probs_dict['north']
    assert type(env.pickup_order[0]) is int
    assert type(env.reward_table['taxi_0'][Event.STEP]) is float
    assert type(outcome) is str


def test_changing_arguments_after_construction_has_no_effect():
    order, probs = [0], {'north': {'south': 1.0}}
    env = multi_taxi_v0.parallel_env(pickup_order=order, stochastic_actions=probs)
    order.append(1)
    probs['north']['east'] = 1.0
    assert env.pickup_order == [0]
    assert env.stochastic_action_function['taxi_0'].probs_dict == {'north': {'south': 1.0}}


def test_numpy_initial_seed():
    env = multi_taxi_v0.parallel_env(num_passengers=5, initial_seed=np.int64(42))
    env.reset()
    state = env.state()
    env.reset(seed=42)
    assert env.state() == state
