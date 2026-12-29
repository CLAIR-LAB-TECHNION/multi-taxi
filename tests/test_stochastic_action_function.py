import numpy as np
import pytest

from multi_taxi import multi_taxi_v0, Action
from multi_taxi.utils.stochastic_action_function import JointStochasticActionFunction, StochasticActionFunction


@pytest.mark.parametrize('probs', [
    {'north': 0.7, 'east': 0.2, 'west': 0.1},  # adds up to just below 1
    {'north': 0.05, 'south': 0.55, 'east': 0.3, 'west': 0.1},  # adds up to just above 1
    dict(zip(['north', 'south', 'east', 'west'], np.float32([0.1, 0.6, 0.1, 0.2]))),  # off in float32 and in float64
])
def test_sum_off_by_rounding_can_be_sampled(probs):
    func = StochasticActionFunction({'north': probs})
    rng = np.random.default_rng(0)
    outcomes = [func('north', rng) for _ in range(500)]
    assert [outcomes.count(action) / 500 for action in probs] == pytest.approx(list(probs.values()), abs=0.04)
    assert sum(func.get_actions_probs('north').values()) == pytest.approx(1, abs=1e-15)


def test_small_float32_joint_probability_is_not_zero():
    probs = dict(zip(['south', 'north'], np.float32([1e-10, 1])))
    func = JointStochasticActionFunction({taxi: {'north': probs} for taxi in range(5)})
    joint_action, prob = next(func.iterate_possible_actions(dict.fromkeys(range(5), 'north')))
    assert set(joint_action.values()) == {'south'} and prob > 0


def test_changing_the_table_afterwards_has_no_effect():
    table = {'north': {'north': 1.0}}
    func = StochasticActionFunction(table)
    table['north']['north'] = 0.5
    assert func.get_actions_probs('north') == {'north': 1.0}


@pytest.mark.parametrize('east', [0.2, 0.300001])  # np.allclose allows the second by default
def test_wrong_sum_is_rejected(east):
    with pytest.raises(ValueError, match='sum of probabilities is not 1'):
        StochasticActionFunction({'north': {'north': 0.7, 'east': east}})


def test_probabilities_outside_0_and_1_are_rejected():
    with pytest.raises(ValueError, match='must be in'):
        StochasticActionFunction({'north': {'north': 1.5, 'east': -0.5}})


def test_shared_table_of_enum_members():
    # only taxi_0 has the intended action
    env = multi_taxi_v0.parallel_env(num_taxis=2, has_engine_control=[True, False],
                                     stochastic_actions={Action.ENGINE_OFF: {Action.SOUTH: 1.0}})
    env.reset()
    *_, infos = env.step({'taxi_0': env.get_action_map('taxi_0')[Action.ENGINE_OFF], 'taxi_1': 0})
    assert infos['taxi_0']['performed_transition'] == 'south'


@pytest.mark.parametrize('stochastic_actions', [
    {'north': {'engine_off': 1.0}},  # taxi_1 cannot perform the outcome
    {'nroth': {'north': 1.0}},  # no taxi has the intended action
    [None, {'engine_off': {'north': 1.0}}],  # given to a taxi without the intended action
])
def test_actions_the_taxi_does_not_have_are_rejected(stochastic_actions):
    with pytest.raises(ValueError, match='it does not have'):
        multi_taxi_v0.parallel_env(num_taxis=2, has_engine_control=[True, False],
                                   stochastic_actions=stochastic_actions)


def test_transitions_exclude_impossible_outcomes():
    env = multi_taxi_v0.parallel_env(specify_passenger_pickup=True,
                                     stochastic_actions={'pickup0': {'pickup0': 1.0, 'north': 0.0}})
    env.reset()
    actions = {'taxi_0': env.get_action_map('taxi_0')['pickup0']}
    transitions = env.state_action_transitions(env.state(), actions)
    assert [infos['taxi_0']['performed_transition'] for *_, infos, _ in transitions] == ['pickup0']
    assert type(env.step(actions)[-1]['taxi_0']['performed_transition']) is str  # not np.str_
