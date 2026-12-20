import pytest

from multi_taxi import multi_taxi_v0
from multi_taxi.utils.types import Event


@pytest.mark.parametrize('pickup_only', [True, False])
def test_objective_reward_matches_outcome_when_taxi_dies(pickup_only):
    # the taxi spends its last unit of fuel and dies. with pickup_only it picks up the last passenger on that step.
    # otherwise it reaches its rider's destination
    env = multi_taxi_v0.parallel_env(pickup_only=pickup_only, passenger_fumble=True, max_fuel=1)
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
    assert (Event.OBJECTIVE in events) == achieved
    assert (Event.STUCK_WITHOUT_FUEL in events) != achieved
