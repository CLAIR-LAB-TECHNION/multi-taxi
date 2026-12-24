import gc
import weakref

import pytest
from pettingzoo.test import api_test, parallel_api_test

from multi_taxi import multi_taxi_v0
from multi_taxi.wrappers import (
    FixedPassengerDestinationsWrapper,
    FixedPassengerStartLocationsWrapper,
    FixedTaxiStartLocationsWrapper,
)
from .common import test_env_cfgs

NUM_CYCLES = 1000
NUM_SEEDS = 5
INITIAL_SEED = 42


@pytest.mark.parametrize(['env_name', 'env_cfg'], test_env_cfgs.items())
def test_aec_api(env_name, env_cfg):
    __multi_seed_api_test(multi_taxi_v0.env, env_name, env_cfg, api_test)


@pytest.mark.parametrize(['env_name', 'env_cfg'], test_env_cfgs.items())
def test_parallel_api(env_name, env_cfg):
    __multi_seed_api_test(multi_taxi_v0.parallel_env, env_name, env_cfg, parallel_api_test)


def test_fixed_locations_parallel_api():
    env = FixedTaxiStartLocationsWrapper(multi_taxi_v0.parallel_env(), 1, 2)
    parallel_api_test(env, num_cycles=1)


def test_fixed_locations_aec_api():
    locs = (0, 0, 0, 1)
    dest = (4, 0, 4, 3)
    taxi_loc = (2, 2)
    env = multi_taxi_v0.env(num_passengers=2)
    env = FixedPassengerStartLocationsWrapper(env, *locs)
    env = FixedPassengerDestinationsWrapper(env, *dest)
    env = FixedTaxiStartLocationsWrapper(env, *taxi_loc)

    for _ in range(3):
        env.reset()
        s = env.state()

        for p, expected in zip(s.passengers, [(0, 0), (0, 1)]):
            assert p.location == expected
        for p, expected in zip(s.passengers, [(4, 0), (4, 3)]):
            assert p.destination == expected
        assert s.taxis[0].location == (2, 2)


@pytest.mark.parametrize('space', ['observation_space', 'action_space'])
def test_env_is_freed_after_getting_a_space(space):
    env = multi_taxi_v0.parallel_env()
    getattr(env, space)('taxi_0')
    env = weakref.ref(env.unwrapped)
    gc.collect()
    assert env() is None


def __multi_seed_api_test(env_init, name, cfg, pz_test):
    seed = hash(name)
    for _ in range(NUM_SEEDS):
        seed = abs(hash(str(seed)))
        pz_test(env_init(**cfg, initial_seed=seed), num_cycles=NUM_CYCLES)
