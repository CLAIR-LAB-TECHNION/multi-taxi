import pytest

from multi_taxi import multi_taxi_v0
from multi_taxi.utils.types import Event


@pytest.mark.parametrize('pickup_only, num_passengers', [(True, 1), (False, 1), (False, 2)])
def test_objective_reward_matches_outcome_when_taxi_dies(pickup_only, num_passengers):
    # the taxi spends its last unit of fuel and dies. with pickup_only it picks up the last passenger on that step.
    # otherwise it reaches its rider's destination
    env = multi_taxi_v0.parallel_env(pickup_only=pickup_only, passenger_fumble=True, max_fuel=1,
                                     num_passengers=num_passengers, dropoff_order=[1, 0] if num_passengers == 2 else [])
    env.reset()
    s = env.state()
    s.taxis[0].location = s.passengers[0].location = (0, 0)
    s.passengers[0].destination = (0, 1)
    if not pickup_only:
        s.taxis[0].pick_up(s.passengers[0])
    env.unwrapped.set_state(s)

    action = env.unwrapped.get_action_map('taxi_0')['pickup' if pickup_only else 'east']
    _, _, _, _, infos = env.step({'taxi_0': action})
    events, achieved = infos['taxi_0']['events'], env.unwrapped.objective_achieved()

    assert not env.state().passengers[0].in_taxi
    assert (Event.PICKUP in events) == pickup_only
    if not pickup_only:
        assert env.state().passengers[0].arrived
        assert achieved == (num_passengers == 1)
        assert Event.FINAL_DROPOFF not in events
    assert (Event.OBJECTIVE in events) == achieved
    assert (Event.STUCK_WITHOUT_FUEL in events) != achieved


def test_pickup_only_ignores_fixed_destination():
    env = multi_taxi_v0.parallel_env(num_taxis=2, pickup_only=True, passenger_fumble=True, max_fuel=[1, None])
    env.reset(options={'taxi_locations': [(0, 0), (0, 1)], 'passenger_locations': [(0, 0)],
                       'passenger_destinations': [(0, 1)]})
    s = env.state()
    s.taxis[0].pick_up(s.passengers[0])
    env.unwrapped.set_state(s)

    # taxi_0 dies on the fixed destination and drops its rider. taxi_1 picks it up on the next step
    actions = {'taxi_0': env.unwrapped.get_action_map('taxi_0')['east'],
               'taxi_1': env.unwrapped.get_action_map('taxi_1')['pickup']}
    env.step(actions)
    assert not env.unwrapped.objective_achieved()
    env.step(actions)
    assert env.unwrapped.objective_achieved()
