from multi_taxi import single_taxi_v0


def test_pickup_order_after_intermediate_dropoff():
    env = single_taxi_v0.gym_env(num_passengers=2, pickup_order=[1, 0], specify_passenger_pickup=True)
    env.reset()
    s = env.state()
    for p in s.passengers:
        p.location, p.destination = s.taxis[0].location, (-1, -1)
    s.passengers.reverse()  # list order must not matter
    env.unwrapped.set_state(s)

    actions = env.unwrapped.get_action_map()
    for action, success in [('pickup0', False), ('pickup1', True), ('dropoff', True), ('pickup0', False),
                            ('pickup1', True), ('pickup0', True)]:
        info = env.step(actions[action])[-1]
        assert info.get('pickup_success', info.get('dropoff_success')) == success
    assert info['picked_up_passenger'] == 0


def test_arrived_passenger_in_pickup_order():
    env = single_taxi_v0.gym_env(num_passengers=2, pickup_order=[1, 0], specify_passenger_pickup=True)
    env.reset(options={'taxi_locations': [(0, 0)], 'passenger_locations': [(0, 0)] * 2,
                       'passenger_destinations': [(1, 1), (0, 0)]})  # passenger 1 has arrived
    for action, success in ('pickup1', False), ('pickup0', True):
        assert env.step(env.get_action_map()[action])[-1]['pickup_success'] == success
