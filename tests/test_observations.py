import pytest
from gymnasium.spaces import MultiDiscrete, Box, Dict
import numpy as np

from multi_taxi import multi_taxi_v0, Event, ObservationType
from .common import test_env_cfgs

TRUE_SPACES = {
    'single_taxi_simple': {'taxi_0': [7, 12, 7, 12, 7, 12, 2, 2]},
    'single_taxi_two_passenger': {'taxi_0': [7, 12, 7, 12, 7, 12, 2, 2, 7, 12, 7, 12, 2, 2]},
    'single_taxi_three_passenger': {'taxi_0': [7, 12, 7, 12, 7, 12, 2, 2, 7, 12, 7, 12, 2, 2, 7, 12, 7, 12, 2, 2]},
    'single_taxi_four_passenger': {
        'taxi_0': [7, 12, 7, 12, 7, 12, 2, 2, 7, 12, 7, 12, 2, 2, 7, 12, 7, 12, 2, 2, 7, 12, 7, 12, 2, 2]
    },
    'single_taxi_five_passenger': {
        'taxi_0': [7, 12, 7, 12, 7, 12, 2, 2, 7, 12, 7, 12, 2, 2, 7, 12, 7, 12, 2, 2, 7, 12, 7, 12, 2, 2, 7, 12, 7, 12,
                   2, 2]
    },
    'single_taxi_two_passenger_pickup_only': {'taxi_0': [7, 12, 7, 12, 2, 7, 12, 2]},
    'single_taxi_three_passenger_pickup_only': {'taxi_0': [7, 12, 7, 12, 2, 7, 12, 2, 7, 12, 2]},
    'single_taxi_four_passenger_pickup_only': {'taxi_0': [7, 12, 7, 12, 2, 7, 12, 2, 7, 12, 2, 7, 12, 2]},
    'single_taxi_five_passenger_pickup_only': {'taxi_0': [7, 12, 7, 12, 2, 7, 12, 2, 7, 12, 2, 7, 12, 2, 7, 12, 2]},
    'single_taxi_fuel': {'taxi_0': [7, 12, 101, 2, 7, 12, 7, 12, 2, 2]},
    'single_taxi_engine_control': {'taxi_0': [7, 12, 2, 7, 12, 7, 12, 2, 2]},
    'single_taxi_specify_pickup': {'taxi_0': [7, 12, 7, 12, 7, 12, 2, 2, 7, 12, 7, 12, 2, 2, 7, 12, 7, 12, 2, 2]},
    'single_taxi_specify_dropoff': {'taxi_0': [7, 12, 7, 12, 7, 12, 2, 2, 7, 12, 7, 12, 2, 2, 7, 12, 7, 12, 2, 2]},
    'single_taxi_specify_pickup_and_dropoff': {
        'taxi_0': [7, 12, 7, 12, 7, 12, 2, 2, 7, 12, 7, 12, 2, 2, 7, 12, 7, 12, 2, 2]
    },
    'single_taxi_small_fuel_map': {'taxi_0': [4, 4, 4, 4, 4, 4, 2, 2]},
    'single_taxi_simple_small_map_no_obs': {'taxi_0': [5, 5, 5, 5, 5, 5, 2, 2]},
    'two_taxi_simple': {f'taxi_{i}': [7, 12, 7, 12, 7, 12, 2, 2, 2] for i in range(2)},
    'two_taxi_pickup_only': {f'taxi_{i}': [7, 12, 7, 12, 2] for i in range(2)},
    'three_taxi_simple': {f'taxi_{i}': [7, 12, 7, 12, 7, 12, 2, 2, 2, 2] for i in range(3)},
    'four_taxi_simple': {f'taxi_{i}': [7, 12, 7, 12, 7, 12, 2, 2, 2, 2, 2] for i in range(4)},
    'five_taxi_simple': {f'taxi_{i}': [7, 12, 7, 12, 7, 12, 2, 2, 2, 2, 2, 2] for i in range(5)},
    'two_taxi_see_each_other': {f'taxi_{i}': [7, 12, 7, 12, 7, 12, 7, 12, 2, 2, 2] for i in range(2)},
    'three_taxi_see_each_other': {f'taxi_{i}': [7, 12, 7, 12, 7, 12, 7, 12, 7, 12, 2, 2, 2, 2] for i in range(3)},
    'four_taxi_see_each_other': {f'taxi_{i}': [7, 12, 7, 12, 7, 12, 7, 12, 7, 12, 7, 12, 2, 2, 2, 2, 2]
                                 for i in range(4)},
    'five_taxi_see_each_other': {f'taxi_{i}': [7, 12, 7, 12, 7, 12, 7, 12, 7, 12, 7, 12, 7, 12, 2, 2, 2, 2, 2, 2]
                                 for i in range(5)},
    'two_taxi_fuel_limit': {
        'taxi_0': [7, 12, 11, 2, 7, 12, 7, 12, 2, 2, 2],
        'taxi_1': [7, 12, 6, 2, 7, 12, 7, 12, 2, 2, 2],
    },
    'three_taxi_fuel_limit': {
        'taxi_0': [7, 12, 16, 2, 7, 12, 7, 12, 2, 2, 2, 2],
        'taxi_1': [7, 12, 26, 2, 7, 12, 7, 12, 2, 2, 2, 2],
        'taxi_2': [7, 12, 100, 2, 7, 12, 7, 12, 2, 2, 2, 2]
    },
    'two_taxi_steps_limit': {
        'taxi_0': [7, 12, 3, 2, 7, 12, 7, 12, 7, 12, 2, 2, 2],
        'taxi_1': [7, 12, 7, 12, 3, 2, 7, 12, 7, 12, 2, 2, 2],
    },
    'two_taxi_small_map': {f'taxi_{i}': [5, 5, 5, 5, 5, 5, 2, 2, 2] for i in range(2)},
    'two_taxi_see_each_other_small_map': {f'taxi_{i}': [5, 5, 5, 5, 5, 5, 5, 5, 2, 2, 2] for i in range(2)},
    'three_taxi_clear_collided': {f'taxi_{i}': [7, 12, 2, 7, 12, 7, 12, 2, 2, 2, 2] for i in range(3)},
    'single_taxi_image_observation': {'taxi_0': [0, 255, (486, 806, 3)]},
    'single_taxi_multi_observation': {'taxi_0': {
            'symbolic': [7, 12, 7, 12, 7, 12, 2, 2, 7, 12, 7, 12, 2, 2],
            'image': [0, 255, (486, 806, 3)]
    }},
    'three_taxi_multi_observation': {
        'taxi_0': [7, 12, 31, 2, 7, 12, 7, 12, 2, 2, 2, 2, 7, 12, 7, 12, 2, 2, 2, 2],
        'taxi_1': [0, 255, (486, 806, 3)],
        'taxi_2': {
            'symbolic': [7, 12, 7, 12, 7, 12, 2, 2, 2, 2, 7, 12, 7, 12, 2, 2, 2, 2],
            'image': [0, 255, (486, 806, 3)]
        }
    }
}


@pytest.mark.parametrize(['env_name', 'env_cfg'], test_env_cfgs.items())
def test_observation_spaces(env_name, env_cfg):
    assert env_name in TRUE_SPACES, f'missing ground-truth observation space for env: {env_name}'

    check_observation_space_validity(env_cfg, TRUE_SPACES[env_name])


def check_observation_space_validity(taxi_env_params, expected_observation_space):
    env = multi_taxi_v0.parallel_env(**taxi_env_params)
    obs, infos = env.reset()

    # make sure expected observations have the same keys as the true observations
    assert set(obs.keys()) == set(expected_observation_space.keys())

    # check correct observation space and observations
    for agent, agent_obs in obs.items():
        obs_type = env.unwrapped.observation_type[agent]
        obs_space = env.observation_space(agent)

        if obs_type == ObservationType.SYMBOLIC:
            assert MultiDiscrete(expected_observation_space[agent]) == obs_space
            assert len(env.unwrapped.get_observation_meanings(agent)) == len(obs_space)
        elif obs_type == ObservationType.IMAGE:
            assert Box(*expected_observation_space[agent], dtype=np.uint8) == obs_space
        else:
            sym_obs = expected_observation_space[agent][ObservationType.SYMBOLIC.value]
            img_obs = expected_observation_space[agent][ObservationType.IMAGE.value]
            assert Dict(spaces={
                ObservationType.SYMBOLIC.value: MultiDiscrete(sym_obs),
                ObservationType.IMAGE.value: Box(*img_obs, dtype=np.uint8)
            }) == obs_space

            # check symbolic observation space length same as meaning length:
            meanings_length = len(env.get_observation_meanings(agent)[ObservationType.SYMBOLIC.value])
            obs_space_length = len(obs_space.spaces[ObservationType.SYMBOLIC.value])
            assert meanings_length == obs_space_length

            # changing the returned meanings does not change the environment
            env.get_observation_meanings(agent)[ObservationType.SYMBOLIC.value].clear()
            assert env.get_observation_meanings(agent)[ObservationType.SYMBOLIC.value]

        assert obs_space.contains(agent_obs)


def test_symbolic_observation_values():
    env = multi_taxi_v0.parallel_env(num_taxis=3, max_fuel=20, max_steps=30, can_see_other_taxi_info=True,
                                     observation_type=['symbolic', 'symbolic', 'mixed'])
    obs, _ = env.reset(options={'taxi_locations': [(1, 2), (3, 4), (4, 5)], 'passenger_locations': [(5, 6)],
                                'passenger_destinations': [(2, 7)]})
    taxi_0, taxi_1, taxi_2 = [[*loc, 20, 30, 0] for loc in [(1, 2), (3, 4), (4, 5)]]  # location, fuel, steps, dead
    passenger = [5, 6, 2, 7, 0, 0, 0, 0]  # location, destination, arrived, in each taxi
    assert obs['taxi_0'].tolist() == taxi_0 + taxi_1 + taxi_2 + passenger
    assert obs['taxi_1'].tolist() == taxi_1 + taxi_0 + taxi_2 + passenger
    assert obs['taxi_2']['symbolic'].tolist() == taxi_2 + taxi_0 + taxi_1 + passenger


def test_taxi_status_observations():
    env = multi_taxi_v0.parallel_env(**test_env_cfgs['two_taxi_steps_limit'], max_fuel=[2, None],
                                     has_engine_control=True, engine_off_on_empty_tank=True, can_collide=[False, True])
    obs, _ = env.reset()
    meanings = {agent: env.unwrapped.get_observation_meanings(agent) for agent in env.possible_agents}
    assert 'is_dead' not in meanings['taxi_1']  # it has nobody to collide with

    # the remaining steps and fuel of taxi_0 seen by itself and by taxi_1 count down to 0 and stay there after it dies
    for remaining in [2, 1, 0, 0]:
        for name, value in {'remaining_steps': remaining, 'remaining_fuel': remaining, 'engine_on': remaining > 0,
                            'is_dead': remaining == 0}.items():
            assert obs['taxi_0'][meanings['taxi_0'].index(name)] == value, name
            assert obs['taxi_1'][meanings['taxi_1'].index(f'taxi_0_{name}')] == value, name
        assert all(env.observation_space(agent).contains(obs[agent]) for agent in env.possible_agents)
        obs, *_ = env.step({agent: 0 for agent in env.agents})


def test_order_observations():
    env = multi_taxi_v0.parallel_env(num_passengers=3, pickup_order=[1, 0], dropoff_order=[2, 1])
    obs = env.reset()[0]['taxi_0']
    meanings = env.unwrapped.get_observation_meanings('taxi_0')
    for order, places in ('pickup', [2, 1, 0]), ('dropoff', [0, 2, 1]):  # 0 is at any time
        assert [obs[meanings.index(f'passenger_{i}_{order}_order')] for i in range(3)] == places
    assert obs in env.observation_space('taxi_0')


def test_pickup_only_ignores_dropoff_order():
    env = multi_taxi_v0.parallel_env(pickup_only=True, dropoff_order=[0])
    assert 'passenger_0_dropoff_order' not in env.unwrapped.get_observation_meanings('taxi_0')


def test_pickup_only_picked_up_observation():
    env = multi_taxi_v0.parallel_env(**test_env_cfgs['two_taxi_pickup_only'])
    obs, _ = env.reset()
    picked_up = env.unwrapped.get_observation_meanings('taxi_0').index('passenger_0_picked_up')
    assert [obs[agent][picked_up] for agent in env.possible_agents] == [0, 0]

    # both taxis see that taxi_1 picked up the passenger
    s = env.state()
    s.taxis[1].location = s.passengers[0].location
    env.unwrapped.set_state(s)
    obs, rewards, *_ = env.step({'taxi_0': 0, 'taxi_1': env.unwrapped.get_action_map('taxi_1')['pickup']})
    assert [obs[agent][picked_up] for agent in env.possible_agents] == [1, 1]
    assert rewards == {'taxi_0': -1, 'taxi_1': 99}


def test_delivery():
    env = multi_taxi_v0.parallel_env(num_taxis=2, reward_table=[{Event.STEP: -2, Event.OBJECTIVE: 10}, None],
                                     passenger_fumble=True, clear_dead_taxis=True, no_intermediate_dropoff=True)
    env.reset(options={'taxi_locations': [(0, 0), (1, 0)], 'passenger_locations': [(1, 0)],
                       'passenger_destinations': [(2, 0)]})
    meanings = env.unwrapped.get_observation_meanings('taxi_0')
    status = [meanings.index('passenger_0_in_taxi_1'), meanings.index('passenger_0_arrived')]
    actions = env.unwrapped.get_action_map('taxi_1')

    # both taxis see that taxi_1 carries the passenger until the delivery, which ends the episode for both
    for action, expected in [('pickup', [1, 0]), ('south', [1, 0]), ('dropoff', [0, 1])]:
        obs, rewards, *_ = env.step({'taxi_0': 0, 'taxi_1': actions[action]})
        assert [obs[agent][status].tolist() for agent in env.possible_agents] == [expected] * 2
    assert env.agents == []
    assert rewards == {'taxi_0': 8, 'taxi_1': 99}  # of the dropoff
