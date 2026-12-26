import copy
import gc
import weakref
from copy import deepcopy

import numpy as np
import pytest
from gymnasium.utils.env_checker import data_equivalence
from pettingzoo.test import api_test, parallel_api_test

from multi_taxi import multi_taxi_v0
from multi_taxi.wrappers import (FixedPassengerStartLocationsWrapper, FixedPassengerDestinationsWrapper,
                                FixedTaxiStartLocationsWrapper)
from .common import test_env_cfgs

NUM_CYCLES = 1000


@pytest.mark.parametrize(['env_name', 'env_cfg'], test_env_cfgs.items())
def test_aec_api(env_name, env_cfg):
    __seeded_api_test(multi_taxi_v0.env, env_cfg, api_test)


@pytest.mark.parametrize(['env_name', 'env_cfg'], test_env_cfgs.items())
def test_parallel_api(env_name, env_cfg):
    __seeded_api_test(multi_taxi_v0.parallel_env, env_cfg, parallel_api_test)


def test_fixed_locations_parallel_api():
    env = FixedTaxiStartLocationsWrapper(multi_taxi_v0.parallel_env(), 1, 2)
    parallel_api_test(env, num_cycles=1)


def test_fixed_locations_aec_api():
    env = multi_taxi_v0.env(num_passengers=2)
    env = FixedPassengerStartLocationsWrapper(env, 0, 0, 0, 1)
    env = FixedPassengerDestinationsWrapper(env, 4, 0, 4, 3)
    env = FixedTaxiStartLocationsWrapper(env, 2, 2)
    env.reset()

    state = env.state()
    assert [p.location for p in state.passengers] == [(0, 0), (0, 1)]
    assert [p.destination for p in state.passengers] == [(4, 0), (4, 3)]
    assert [t.location for t in state.taxis] == [(2, 2)]
    np.testing.assert_equal(env.last()[0], env.unwrapped.observe_all()['taxi_0'])
    with pytest.raises(AssertionError):
        list(env.agent_iter(2))  # without a step
    api_test(env, num_cycles=1)


def test_set_state_restarts_aec_env():
    env = multi_taxi_v0.env(num_taxis=2, max_steps=1, clear_dead_taxis=True)
    env.reset()
    start, first_turn = env.state(), env.last()

    env.step(0)
    env.unwrapped.set_state(start)  # in an unfinished cycle
    assert env.agent_selection == 'taxi_0'

    for _ in env.agent_iter():
        if env.last()[2]:
            break  # without a step, so `agent_iter` needs a restart to run again
        env.step(0)
    env.unwrapped.set_state(env.state())  # both taxis are cleared
    assert env.agents == []

    env = copy.deepcopy(env)  # restarts itself, not the original
    env.unwrapped.set_state(start)
    assert next(iter(env.agent_iter())) == 'taxi_0'
    np.testing.assert_equal(env.last(), first_turn)


@pytest.mark.parametrize('space', ['observation_space', 'action_space'])
def test_env_is_freed_after_getting_a_space(space):
    env = multi_taxi_v0.parallel_env()
    getattr(env, space)('taxi_0')
    env = weakref.ref(env.unwrapped)
    gc.collect()
    assert env() is None


def test_none_action_only_for_cleared_taxi():
    env = multi_taxi_v0.parallel_env(num_taxis=2, max_steps=[1, 5], clear_dead_taxis=True)
    env.reset(seed=0)
    env.step(actions={'taxi_0': 0, 'taxi_1': 0})  # taxi_0 is cleared
    expected = deepcopy(env).step({'taxi_1': 0})
    assert data_equivalence(env.step({'taxi_0': None, 'taxi_1': 0}), expected)
    with pytest.raises(AssertionError):
        env.step({'taxi_1': None})


def __seeded_api_test(env_init, cfg, pz_test):
    env = env_init(**cfg)
    for seed, agent in enumerate(env.possible_agents):  # `pz_test` seeds only the environment, not the actions
        env.action_space(agent).seed(seed)
    pz_test(env, num_cycles=NUM_CYCLES)
