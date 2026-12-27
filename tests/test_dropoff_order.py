import pytest

from multi_taxi import single_taxi_v0, Event


@pytest.mark.parametrize('boarding', [(1, 2), (2, 1)])
@pytest.mark.parametrize('action, dropoff_order, p0_arrived, at_destination, arrived, riders', [
    ('dropoff1', [0, 1], True, {1, 2}, {0, 1}, {2}),  # order satisfied
    ('dropoff1', [0, 1], False, {1, 2}, set(), {1, 2}),  # passenger 0 not delivered yet
    ('dropoff2', [0, 1, 2], False, {1}, set(), {1}),  # intermediate dropoff ignores the order
    ('dropoff', [0, 1], True, {1, 2}, {0, 1}, {2}),  # order checked against passenger 0, not the taxi's first rider
    ('dropoff', [0, 1, 2], False, {1, 2}, set(), {1, 2}),  # all riders blocked
    ('dropoff', [0, 1], False, {1}, set(), {1}),  # blocked rider stays, other rider dropped elsewhere
    ('dropoff', [], False, {2}, {2}, {1}),  # delivery comes before dropping passenger 1 elsewhere
    ('dropoff', [], False, set(), set(), {2}),  # lowest ID dropped elsewhere
])
def test_dropoff_order(action, dropoff_order, p0_arrived, at_destination, arrived, riders, boarding):
    env = single_taxi_v0.gym_env(num_passengers=3, dropoff_order=dropoff_order,
                                 specify_passenger_dropoff=action != 'dropoff')
    env.reset()

    # taxi at (0, 0) carries passengers 1 and 2
    s = env.state()
    taxi = s.taxis[0]
    taxi.location = (0, 0)
    p0 = s.passengers[0]
    p0.location = p0.destination = (1, 1)
    if not p0_arrived:
        p0.location = (2, 2)
    for p in (s.passengers[i] for i in boarding):
        p.location = taxi.location
        p.destination = (0, 0) if p.id in at_destination else (3, 3)
        taxi.pick_up(p)
    env.unwrapped.set_state(s)

    info = env.step(env.unwrapped.get_action_map()[action])[-1]
    s = env.state()
    assert info['dropoff_success'] == (riders != {1, 2})
    assert info.get('dropped_passenger_at_destination') == (bool(arrived) if info['dropoff_success'] else None)
    assert (Event.FINAL_DROPOFF in info['events']) == bool(arrived)
    assert {p.id for p in s.passengers if p.arrived} == arrived
    assert {p.id for p in s.taxis[0].passengers} == riders
