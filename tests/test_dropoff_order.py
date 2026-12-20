import pytest

from multi_taxi import Event, multi_taxi_v0, single_taxi_v0


@pytest.mark.parametrize('action, dropoff_order, p0_arrived, p2_at_destination, arrived, riders', [
    ('dropoff1', [0, 1], True, True, {0, 1}, {2}),  # order satisfied
    ('dropoff1', [0, 1], False, True, set(), {1, 2}),  # passenger 0 not delivered yet
    ('dropoff2', [0, 1, 2], False, False, set(), {1}),  # intermediate dropoff ignores the order
    ('dropoff', [0, 1], True, True, {0, 1}, {2}),  # order checked against passenger 0, not the taxi's first rider
    ('dropoff', [0, 1, 2], False, True, set(), {1, 2}),  # all riders blocked
    ('dropoff', [0, 1], False, False, set(), {1}),  # blocked rider stays, other rider dropped elsewhere
])
def test_dropoff_order(action, dropoff_order, p0_arrived, p2_at_destination, arrived, riders):
    env = single_taxi_v0.gym_env(num_passengers=3, dropoff_order=dropoff_order,
                                 specify_passenger_dropoff=action != 'dropoff')
    env.reset()

    # taxi at (0, 0) carries passengers 1 and 2. passenger 1's destination is (0, 0)
    s = env.state()
    taxi = s.taxis[0]
    taxi.location = (0, 0)
    p0, p1, p2 = s.passengers
    p0.location = p0.destination = (1, 1)
    if not p0_arrived:
        p0.location = (2, 2)
    p1.destination = (0, 0)
    p2.destination = (0, 0) if p2_at_destination else (3, 3)
    for p in (p1, p2):
        p.location = taxi.location
        taxi.pick_up(p)
    env.unwrapped.set_state(s)

    info = env.step(env.unwrapped.get_action_map()[action])[-1]
    s = env.state()
    assert info['dropoff_success'] == (riders != {1, 2})
    assert {p.id for p in s.passengers if p.arrived} == arrived
    assert {p.id for p in s.taxis[0].passengers} == riders


@pytest.mark.parametrize('p0_arrived', [False, True])
def test_fumble_at_destination_ignores_dropoff_order(p0_arrived):
    env = multi_taxi_v0.parallel_env(num_passengers=2, dropoff_order=[0, 1], passenger_fumble=True, max_fuel=1)
    env.reset()
    s = env.state()
    p0, p1 = s.passengers
    if p0_arrived:
        p0.location = p0.destination
    s.taxis[0].location = p1.location = (0, 0)
    p1.destination = (0, 1)
    s.taxis[0].pick_up(p1)
    env.unwrapped.set_state(s)

    infos = env.step({'taxi_0': env.unwrapped.get_action_map('taxi_0')['east']})[-1]
    assert env.state().passengers[1].arrived
    assert Event.FINAL_DROPOFF not in infos['taxi_0']['events']
    assert env.unwrapped.objective_achieved() == p0_arrived
