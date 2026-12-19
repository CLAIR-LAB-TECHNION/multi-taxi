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
