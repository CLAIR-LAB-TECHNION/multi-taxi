import numpy as np
import pytest

from multi_taxi import maps, multi_taxi_v0
from multi_taxi.utils.types import FuelType
from multi_taxi.wrappers import (FixedPassengerDestinationsWrapper, FixedPassengerStartLocationsWrapper,
                                 FixedTaxiStartLocationsWrapper)


@pytest.mark.parametrize('num_passengers, distinct_pickups, distinct_dropoffs', [
    (1, True, True),
    (3, True, True),
    (3, False, True),
    (3, False, False),
])
def test_no_passenger_starts_at_destination(num_passengers, distinct_pickups, distinct_dropoffs):
    # only 4 cells, so most resets first draw a passenger at its own destination
    env = multi_taxi_v0.parallel_env(domain_map=['+-------+', '| : : : |', '+-------+'],
                                     num_passengers=num_passengers,
                                     distinct_passenger_initial_pickups=distinct_pickups,
                                     distinct_passenger_dropoffs=distinct_dropoffs)
    for seed in range(50):
        env.reset(seed=seed)
        passengers = env.state().passengers
        assert not any(p.arrived for p in passengers), seed
        if distinct_pickups:
            assert len({p.location for p in passengers}) == num_passengers, seed
        if distinct_dropoffs:
            assert len({p.destination for p in passengers}) == num_passengers, seed


def test_passenger_may_start_at_destination_if_allowed():
    env = multi_taxi_v0.parallel_env(domain_map=['+---+', '| : |', '+---+'], allow_arrived_passengers_on_reset=True)
    arrived = set()
    for seed in range(20):
        env.reset(seed=seed)
        arrived.add(env.state().passengers[0].arrived)
    assert arrived == {True, False}


def test_only_collidable_taxis_start_collided():
    # 3 taxis in 2 cells, so every reset has a shared cell
    env = multi_taxi_v0.parallel_env(num_taxis=3, domain_map=['+---+', '| : |', '+---+'],
                                     can_collide=[True, True, False], distinct_taxi_initial_locations=False,
                                     allow_collided_taxis_on_reset=True)
    for seed in range(20):
        env.reset(seed=seed)
        taxis = env.state().taxis
        collision = taxis[0].location == taxis[1].location
        assert [t.collided for t in taxis] == [collision, collision, False], seed


def test_random_taxis_may_start_collided_if_allowed():
    env = multi_taxi_v0.parallel_env(num_taxis=2, num_passengers=0, domain_map=['+-+', '| |', '+-+'], can_collide=True,
                                     distinct_taxi_initial_locations=False, allow_collided_taxis_on_reset=True)
    env.reset()
    assert all(t.collided for t in env.state().taxis)


@pytest.mark.parametrize('cells', [(0, 0, 0, 1), (0, 0, 0, 0)])
def test_fixed_taxis_start_collided_only_if_allowed_in_one_cell(cells):
    for allowed in True, False:
        env = multi_taxi_v0.parallel_env(num_taxis=2, domain_map=['+---+', '| : |', '+---+'], can_collide=True,
                                         distinct_taxi_initial_locations=False, allow_collided_taxis_on_reset=allowed)
        env = FixedTaxiStartLocationsWrapper(env, *cells)
        for seed in range(10):
            env.reset(seed=seed)
            collision = allowed and cells[:2] == cells[2:]
            assert [t.collided for t in env.state().taxis] == [collision, collision], seed


@pytest.mark.parametrize('wrapper', [FixedPassengerStartLocationsWrapper, FixedPassengerDestinationsWrapper])
def test_no_passenger_starts_at_destination_with_one_fixed_location(wrapper):
    env = wrapper(multi_taxi_v0.parallel_env(domain_map=['+---+', '| : |', '+---+']), 0, 0)
    for seed in range(10):
        env.reset(seed=seed)
        assert not env.state().passengers[0].arrived, seed


@pytest.mark.parametrize('options', [None, {'taxi_locations': [[0, 0]]}])
def test_random_locations_stay_distinct_from_fixed_ones(options):
    env = multi_taxi_v0.parallel_env(num_taxis=3, num_passengers=3, domain_map=['+-------+', '| : : : |', '+-------+'])
    env = FixedTaxiStartLocationsWrapper(env, 0, 0)
    env = FixedPassengerStartLocationsWrapper(env, 0, 0)
    env = FixedPassengerDestinationsWrapper(env, 0, 1)
    for seed in range(20):
        env.reset(seed=seed, options=options)
        state = env.state()
        assert len({t.location for t in state.taxis}) == 3, seed
        assert len({p.location for p in state.passengers}) == 3, seed
        assert len({p.destination for p in state.passengers}) == 3, seed
        assert (state.passengers[0].location, state.passengers[0].destination) == ((0, 0), (0, 1)), seed


def test_random_taxi_avoids_fixed_ones_it_can_collide_with():
    env = multi_taxi_v0.parallel_env(num_taxis=3, domain_map=['+---+', '| : |', '+---+'],
                                     can_collide=[False, True, True], distinct_taxi_initial_locations=False)
    env = FixedTaxiStartLocationsWrapper(env, 0, 0, 0, 1)
    for seed in range(10):
        env.reset(seed=seed)
        assert env.state().taxis[2].location == (0, 0), seed


@pytest.mark.parametrize('location', [(11, 6), (0, 0)])  # off the map, in a building
def test_fixed_location_must_be_free(location):
    env = multi_taxi_v0.parallel_env(domain_map=maps.BIG_MAP)
    with pytest.raises(ValueError, match='not a free cell'):
        env.reset(options={'taxi_locations': [location]})
    assert env.agents == []


def test_positional_seed():
    env = multi_taxi_v0.parallel_env()
    np.testing.assert_equal(env.reset(42), env.reset(seed=42))


def test_coordinates_are_python_ints():
    env = multi_taxi_v0.parallel_env(intermediate_dropoff_reward_by_distance=True, render_mode='ansi')
    env.reset(seed=0, options={'taxi_locations': [(np.uint64(0), 0)]})
    assert 'np.' not in env.render()

    s = env.state()
    s.passengers[0].location = s.taxis[0].location
    s.taxis[0].pick_up(s.passengers[0])
    env.unwrapped.set_state(s)
    reward = env.step({'taxi_0': env.unwrapped.get_action_map('taxi_0')['dropoff']})[1]['taxi_0']
    assert isinstance(reward, int)


def test_fuel_station_at_sampled_location():
    # the only cell is a fuel station
    domain_map = multi_taxi_v0.parallel_env(domain_map=['+-+', '|F|', '+-+']).unwrapped.domain_map
    location, = domain_map.sample_free_locations(1)
    assert domain_map.fuel_station_at_location(location).location == (0, 0)


def test_fuel_station_at_location_given_as_list():
    domain_map = multi_taxi_v0.parallel_env(domain_map=['+-+', '|F|', '+-+']).unwrapped.domain_map
    assert domain_map.fuel_station_at_location([0, 0]).location == (0, 0)


def test_fuel_station_cannot_be_edited():
    domain_map = multi_taxi_v0.parallel_env(domain_map=['+-+', '|F|', '+-+']).unwrapped.domain_map
    with pytest.raises(AttributeError):
        domain_map.fuel_station_at_location((0, 0)).fuel_type = FuelType.GAS
