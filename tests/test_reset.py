import numpy as np
import pytest

from multi_taxi import multi_taxi_v0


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


def test_positional_seed():
    env = multi_taxi_v0.parallel_env()
    np.testing.assert_equal(env.reset(42), env.reset(seed=42))
