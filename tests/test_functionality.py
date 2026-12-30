from copy import copy, deepcopy

import pytest

from multi_taxi import multi_taxi_v0, single_taxi_v0, maps, Action, FuelType, Event
from multi_taxi.env.state import MultiTaxiEnvState
from multi_taxi.world.domain_map import DomainMap, FuelStation
from multi_taxi.world.entities import Passenger, Taxi

movements = {
    0: (1, 0),  # south
    1: (-1, 0),  # north
    2: (0, 1),  # east
    3: (0, -1)  # west
}


def test_navigation():
    env = single_taxi_v0.gym_env(domain_map=maps.HOURGLASS)  # use a map with blockades
    env.reset()

    # use domain map object to check transition validity
    domain_map = env.unwrapped.domain_map

    # iterate free cells
    for loc in domain_map.iter_free_locations():

        # put single taxi in free cell
        s = env.state()
        s.taxis[0].location = loc
        env.unwrapped.set_state(s)

        # try all possible navigation transitions and check if transitioned correctly
        map_row, map_col = domain_map.location_to_domain_map_idx(*loc)
        for action, (row_move, col_move) in movements.items():
            env.step(action)
            taxi = env.state().taxis[0]
            next_map_row = map_row + row_move
            next_map_col = map_col + col_move

            if taxi.location != loc:  # taxi moved
                assert taxi.location == (loc.row + row_move, loc.col + col_move), f'{loc}, {action}'

                if col_move != 0:  # horizontal.
                    assert (domain_map[next_map_row, next_map_col] != '|' and
                            domain_map[next_map_row, next_map_col + col_move] != 'X'), f'{loc}, {action}'
                else:  # vertical
                    assert (domain_map[next_map_row, next_map_col] != 'X' and
                            domain_map[next_map_row, next_map_col] != '-'), f'{loc}, {action}'
            else:
                # horizontal. check for walls and blockades
                if col_move != 0:
                    assert (domain_map[next_map_row, next_map_col] == '|' or
                            domain_map[next_map_row, next_map_col + col_move] == 'X'), f'{loc}, {action}'
                else:
                    assert (domain_map[next_map_row, next_map_col] == 'X' or
                            domain_map[next_map_row, next_map_col] == '-'), f'{loc}, {action}'

            # reset state
            env.unwrapped.set_state(s)


def test_obstacle_lookup_leaves_obstacles_unchanged():
    domain_map = DomainMap(maps.DEFAULT_MAP)
    obstacles = domain_map.obstacles
    assert not domain_map.hit_obstacle((1, 2), (2, 2))  # free inner cell
    assert domain_map.obstacles == obstacles


def test_refuel():
    # use a map with both kinds of fuel stations
    env = single_taxi_v0.gym_env(domain_map=maps.DEFAULT_MAP, max_fuel=10, fuel_type=FuelType.FUEL)
    env.reset()
    action_meanings = env.unwrapped.get_action_meanings()
    refuel_action = [i for i in action_meanings if action_meanings[i] == Action.REFUEL.value][0]

    s = env.state()
    s.taxis[0].location = (0, 2)
    s.taxis[0].fuel = 3
    env.unwrapped.set_state(s)

    _, _, _, _, info = env.step(refuel_action)
    taxi = env.state().taxis[0]
    assert taxi.fuel == 10
    assert info['refueled_units'] == 7
    assert Event.REFUEL in info['events']


def test_bad_fuel():
    # use a map with both kinds of fuel stations
    env = single_taxi_v0.gym_env(domain_map=maps.DEFAULT_MAP, max_fuel=10, fuel_type=FuelType.GAS,
                                 reward_table={Event.BAD_FUEL: -10})
    env.reset()
    action_meanings = env.unwrapped.get_action_meanings()
    refuel_action = [i for i in action_meanings if action_meanings[i] == Action.REFUEL.value][0]

    s = env.state()
    s.taxis[0].location = (0, 2)
    s.taxis[0].fuel = 3
    env.unwrapped.set_state(s)

    _, reward, _, _, info = env.step(refuel_action)
    taxi = env.state().taxis[0]
    assert taxi.fuel == 2
    assert Event.BAD_FUEL in info['events']
    assert reward == -11


def test_events_of_fuel_and_engine_actions():
    env = single_taxi_v0.gym_env(max_fuel=4, can_refuel_on_empty=True, has_engine_control=True, has_standby_action=True,
                                 reward_table={event: event.value for event in Event})
    env.reset(options={'taxi_locations': [(1, 2)]})  # just south of an "F" station
    for action, *events in [
        ('refuel', Event.BAD_REFUEL),
        ('north', Event.MOVE),
        ('north', Event.MOVE, Event.HIT_OBSTACLE),
        ('engine_on', Event.ENGINE_ALREADY_ON),  # uses the last fuel
        ('south', Event.MOVE, Event.USE_ENGINE_WHILE_NO_FUEL),
        ('engine_off', Event.TURN_ENGINE_OFF),
        ('engine_on', Event.USE_ENGINE_WHILE_NO_FUEL),
        ('refuel', Event.REFUEL),
        ('standby', Event.STANDBY_ENGINE_OFF),
        ('south', Event.MOVE, Event.USE_ENGINE_WHILE_OFF),
        ('engine_on', Event.TURN_ENGINE_ON),
        ('standby', Event.STANDBY_ENGINE_ON),
        ('engine_off', Event.TURN_ENGINE_OFF),
    ]:
        _, reward, *_, info = env.step(env.get_action_map()[action])
        assert info['events'] == [Event.STEP, *events]
        assert reward == sum(event.value for event in info['events'])
    assert env.state().taxis[0].fuel == 2  # after the refuel, only engine_on and standby used fuel


def test_swap_collision():
    env = multi_taxi_v0.env(num_taxis=2, can_collide=True)
    env.reset()
    s = env.state()
    s.taxis[0].location = (0, 0)
    s.taxis[1].location = (1, 0)
    env.unwrapped.set_state(s)

    env.step(0)
    env.step(1)

    taxis = env.state().taxis
    assert all(taxi.collided for taxi in taxis)


@pytest.mark.parametrize('row, wreck', [(2, False), (1, True)])  # taxi_1 moves into the same cell or lies there
def test_same_cell_collision(row, wreck):
    env = multi_taxi_v0.env(num_taxis=2, can_collide=True)
    env.reset()
    s = env.state()
    s.taxis[0].location = (0, 0)
    s.taxis[1].location = (row, 0)
    s.taxis[1].collided = wreck
    env.unwrapped.set_state(s)

    env.step(0)
    env.step(1)

    taxis = env.state().taxis
    assert all(taxi.collided for taxi in taxis)


def test_triple_collision():
    env = multi_taxi_v0.env(num_taxis=3, can_collide=True)
    env.reset()
    s = env.state()
    s.taxis[0].location = (2, 2)
    s.taxis[1].location = (2, 3)
    s.taxis[2].location = (3, 3)
    env.unwrapped.set_state(s)

    env.step(2)
    env.step(0)
    env.step(1)

    taxis = env.state().taxis
    assert all(taxi.collided for taxi in taxis)
    assert [env.infos[a]['collided_with'] for a in env.possible_agents] == [[2], [2], [0, 1]]
    assert env.rewards == dict.fromkeys(env.possible_agents, -101)  # one step and one collision


def test_collided_with_lists_every_partner():
    env = multi_taxi_v0.parallel_env(num_taxis=4, can_collide=True, max_fuel=3)
    env.reset(options={'taxi_locations': [(0, 0), (2, 0), (1, 1), (3, 0)]})
    actions = {'taxi_0': 0, 'taxi_1': 1, 'taxi_2': 3, 'taxi_3': 1}

    infos = env.step(actions)[-1]  # the first three meet in one cell
    assert [infos[a].get('collided_with') for a in env.possible_agents] == [[1, 2], [0, 2], [0, 1], None]

    _, rewards, *_, infos = env.step(actions)  # taxi_3 drives into their wrecks
    assert [infos[a]['collided_with'] for a in env.possible_agents] == [[3], [3], [3], [0, 1, 2]]
    assert rewards == dict.fromkeys(env.possible_agents, -101)  # everyone pays for one collision
    assert [taxi.fuel for taxi in env.state().taxis] == [2, 2, 2, 1]  # wrecks use no fuel


def test_non_collider():
    env = multi_taxi_v0.env(num_taxis=3, can_collide=[True, True, False])
    env.reset()
    s = env.state()
    s.taxis[0].location = (2, 2)
    s.taxis[1].location = (2, 3)
    s.taxis[2].location = (3, 3)
    env.unwrapped.set_state(s)

    env.step(2)
    env.step(0)
    env.step(1)

    taxis = env.state().taxis
    assert all(not taxi.collided for taxi in taxis)

    for action in 0, 1, 0:  # taxi_0 and taxi_1 swap
        env.step(action)
    assert [taxi.collided for taxi in env.state().taxis] == [True, True, False]


def test_taxi_is_cleared_after_the_step_it_dies_on():
    env = multi_taxi_v0.parallel_env(num_taxis=3, can_collide=True, clear_dead_taxis=True, max_fuel=[1, 9, 9],
                                     max_steps=[1, 9, 9], can_see_other_taxi_info=True, engine_off_on_empty_tank=True)
    env.reset()
    s = env.state()
    s.taxis[0].location = (0, 0)
    s.taxis[1].location = (2, 0)
    s.taxis[2].location = (3, 0)
    env.set_state(s)

    *_, infos = env.step({'taxi_0': 0, 'taxi_1': 1, 'taxi_2': 1})  # taxi_0 collides on its last fuel and step
    assert [taxi.collided for taxi in env.state().taxis] == [True, True, False]
    assert infos['taxi_0']['events'] == [Event.STEP, Event.MOVE, Event.COLLISION, Event.STUCK_WITHOUT_FUEL,
                                         Event.OUT_OF_TIME]
    assert env.state().taxis[0].engine_on  # it has no engine control

    obs, *_ = env.step({'taxi_2': 1})  # into the cell of the cleared taxis
    assert [taxi.collided for taxi in env.state().taxis] == [True, True, False]
    assert obs['taxi_2'][:15].tolist() == [1, 0, 7, 7, 0] + [1, 0, 0, 0, 1] + [1, 0, 8, 8, 1]  # still sees them


def test_specific_pickup_and_dropoff_two_digit_passenger_id():
    env = multi_taxi_v0.parallel_env(num_passengers=11, max_capacity=2, specify_passenger_pickup=True,
                                     specify_passenger_dropoff=True)
    env.reset(seed=0)
    s = env.state()
    s.taxis[0].location = (0, 0)
    for p in s.passengers:
        p.location = (4, 4)
    s.passengers[10].location = (0, 0)
    s.passengers[10].destination = (1, 1)
    s.passengers[1].location = s.passengers[2].location = (0, 0)
    s.taxis[0].pick_up(s.passengers[1])
    env.unwrapped.set_state(s)
    action_map = env.unwrapped.get_action_map('taxi_0')

    _, _, _, _, infos = env.step({'taxi_0': action_map['pickup10']})
    assert infos['taxi_0']['pickup_success']

    _, _, _, _, infos = env.step({'taxi_0': action_map['pickup2']})
    assert not infos['taxi_0']['pickup_success']  # the taxi is full

    _, _, _, _, infos = env.step({'taxi_0': action_map['dropoff10']})
    assert infos['taxi_0']['dropoff_success']
    assert [p.id for p in env.state().taxis[0].passengers] == [1]


def test_state_equals_its_copy_after_drop_all():
    env = multi_taxi_v0.parallel_env()
    env.reset()
    s = env.state()
    s.passengers[0].location = s.taxis[0].location
    s.taxis[0].pick_up(s.passengers[0])
    s.taxis[0].drop_all()

    assert not s.passengers[0].in_taxi and not s.taxis[0].passengers
    assert s == s.copy()


def test_state_equals_its_copy_with_a_rider():
    env = multi_taxi_v0.parallel_env()
    env.reset()
    s = env.state()
    taxi, passenger = s.taxis[0], s.passengers[0]
    passenger.location = taxi.location

    for act, arg in [(taxi.pick_up, passenger), (taxi.move, Action.SOUTH)]:
        act(arg)
        assert passenger in taxi
        assert s == s.copy()
        assert hash(s) == hash(s.copy())

    taxi.drop_off(passenger)
    assert passenger not in taxi


def test_move_rejects_unknown_direction():
    env = multi_taxi_v0.parallel_env()
    env.reset()
    with pytest.raises(ValueError, match='up'):
        env.state().taxis[0].move('up')


def test_same_state_via_different_routes():
    env = multi_taxi_v0.parallel_env(domain_map=maps.SMALL_NO_OBS_MAP, num_taxis=1, num_passengers=2,
                                     pickup_only=True, specify_passenger_pickup=True,
                                     max_capacity=1)  # ignored with pickup_only
    env.reset()
    s = env.state()
    s.taxis[0].location = s.passengers[0].location = s.passengers[1].location = (2, 2)
    action_map = env.unwrapped.get_action_map('taxi_0')

    results = []
    for route in [('pickup0', 'pickup1', 'south', 'east'), ('pickup1', 'pickup0', 'east', 'south')]:
        state = s
        for action in route:
            state = env.unwrapped.state_action_transitions(state, {'taxi_0': action_map[action]})[0][0]
        results.append(state)

    assert len(results[0].taxis[0].passengers) == 2
    assert results[0] == results[1]
    assert hash(results[0]) == hash(results[1])


def test_steps_count_down_only_with_a_limit():
    for max_steps, equal, shown in (float('inf'), True, '1'), (10, False, '1/10'):
        env = multi_taxi_v0.parallel_env(max_steps=max_steps, has_standby_action=True)
        env.reset()
        s = env.state()
        env.step({'taxi_0': env.unwrapped.get_action_map('taxi_0')['standby']})
        later = env.state()
        assert (later == s) == (hash(later) == hash(s)) == equal
        assert str(later.taxis[0]).endswith(f'Step: {shown}')


def test_every_attribute_is_compared_and_copied():
    rider = Passenger(0, (1, 1), (0, 0), 0)
    taxi = Taxi(0, (1, 1), 4, 5, 10, FuelType.FUEL, 0, 100, [rider])
    values = {'id': 1, 'location': (2, 2), 'destination': (2, 2), 'passengers': []}
    for entity in rider, taxi, MultiTaxiEnvState([taxi], [rider]):
        for name in vars(entity).keys() - {'heading', 'n_steps', 'color'}:
            changed = copy(entity)
            setattr(changed, name, values.get(name, 'changed'))
            assert changed != entity and hash(changed) != hash(entity), name
            assert copy(changed) == deepcopy(changed) == changed, name


def test_comparison_with_another_type():
    env = multi_taxi_v0.parallel_env()
    env.reset()
    s = env.state()
    for value in s, s.taxis[0], s.passengers[0], FuelStation((0, 0), FuelType.FUEL):
        assert value != None  # noqa: E711


def test_replaced_taxi_is_observed():
    env = multi_taxi_v0.parallel_env()
    env.reset(options={'taxi_locations': [(0, 0)]})
    s = env.state()
    s.taxis[0] = copy(s.taxis[0])
    s.taxis[0].location = (1, 2)
    env.unwrapped.set_state(s)
    assert tuple(env.unwrapped.observe_all()['taxi_0'][:2]) == (1, 2)


@pytest.mark.parametrize('engine_on, fuel, action, heading, location', [
    (True, 5, 'south', 'south', (1, 2)),  # move
    (True, 5, 'west', 'west', (0, 2)),  # bump into a wall
    (False, 5, 'south', 'north', (0, 2)),  # engine off
    (True, 0, 'south', 'north', (0, 2)),  # empty tank at a matching station
])
def test_heading(engine_on, fuel, action, heading, location):
    env = multi_taxi_v0.parallel_env(domain_map=maps.SMALL_FUEL_MAP, max_fuel=10, has_engine_control=True,
                                     can_refuel_on_empty=True)
    env.reset()
    s = env.state()
    s.taxis[0].location, s.taxis[0].engine_on, s.taxis[0].fuel = (0, 2), engine_on, fuel
    env.unwrapped.set_state(s)

    *_, infos = env.step({'taxi_0': env.unwrapped.get_action_map('taxi_0')[action]})

    assert not infos['taxi_0']['dead']
    assert infos['taxi_0']['move_success'] == (location != (0, 2))
    assert env.state().taxis[0].heading == heading and env.state().taxis[0].location == location
    assert env.state().taxis[0].fuel == max(fuel - engine_on, 0)


def test_heading_is_display_only():
    taxi = Taxi(0, (1, 1), 4, 5, 10, FuelType.FUEL, 0, 100)
    turned = copy(taxi)
    turned.heading = Action.WEST.value
    assert taxi.heading == Action.NORTH.value
    assert turned == taxi and hash(turned) == hash(taxi) and str(turned) == str(taxi)
    assert copy(turned).heading == deepcopy(turned).heading == Action.WEST.value
    assert Taxi.from_lists([0], [(1, 1)], [4], [5], [10], [FuelType.FUEL], [0], [100], [None], [False], [False],
                           [True], [Action.EAST.value])[0].heading == Action.EAST.value


@pytest.mark.parametrize('config, event, reward', [
    ({'max_fuel': [1, 10]}, Event.STUCK_WITHOUT_FUEL, -101),
    ({'max_fuel': [1, 10], 'can_refuel_on_empty': True, 'fuel_type': FuelType.GAS}, Event.STUCK_WITHOUT_FUEL, -101),
    ({'max_steps': [1, 10]}, Event.OUT_OF_TIME, -11),
])
def test_dead_taxi_does_not_repeat_its_death_event(config, event, reward):
    # taxi_1 outlives taxi_0, so the episode continues with a dead taxi
    env = multi_taxi_v0.parallel_env(num_taxis=2, reward_table={Event.OUT_OF_TIME: -10, Event.DEAD: -5}, **config)
    env.reset(options={'taxi_locations': [(0, 2)]})  # an "F" station

    _, rewards, _, _, infos = env.step({'taxi_0': 1, 'taxi_1': 0})  # taxi_0 bumps into the wall and stays
    assert event in infos['taxi_0']['events']
    assert rewards['taxi_0'] == reward

    _, rewards, _, _, infos = env.step({'taxi_0': 0, 'taxi_1': 0})
    assert infos['taxi_0']['events'] == [Event.DEAD]
    assert rewards['taxi_0'] == -5


def test_rider_stays_in_dead_taxi_by_default():
    env = multi_taxi_v0.parallel_env(num_taxis=2, max_steps=1, passenger_fumble=[None, True])
    env.reset(options={'taxi_locations': [(0, 0)], 'passenger_locations': [(0, 0)]})
    env.step({'taxi_0': 4, 'taxi_1': 0})  # taxi_0 picks up
    assert env.state().passengers[0].in_taxi


@pytest.mark.parametrize('clear_dead_taxis, live_after_death', [(True, ['taxi_1']), (False, ['taxi_0', 'taxi_1'])])
def test_set_state_updates_agents(clear_dead_taxis, live_after_death):
    env = multi_taxi_v0.parallel_env(num_taxis=2, max_steps=[1, 2], clear_dead_taxis=clear_dead_taxis)
    env.reset()
    start = env.state()
    env.step({'taxi_0': 0, 'taxi_1': 0})
    taxi_0_dead = env.state()
    env.step({agent: 0 for agent in env.agents})
    assert env.agents == []
    assert env.step({}) == ({}, {}, {}, {}, {})

    achieved = start.copy()
    achieved.passengers[0].location = achieved.passengers[0].destination

    for state, live in (taxi_0_dead, live_after_death), (start, ['taxi_0', 'taxi_1']), (achieved, ['taxi_0', 'taxi_1']):
        env.unwrapped.set_state(state)
        assert env.agents == list(env.unwrapped.observe_all()) == live
    assert env.unwrapped.env_done()


@pytest.mark.parametrize('episode_over', [False, True])
def test_planning_uses_the_live_taxis_of_the_given_state(episode_over):
    env = multi_taxi_v0.parallel_env(num_taxis=2, max_steps=[1, 2], clear_dead_taxis=True)
    env.reset()
    state = env.state()
    while episode_over and env.agents:
        env.step({agent: 0 for agent in env.agents})

    # the last state has no live taxi
    for live in ['taxi_0', 'taxi_1'], ['taxi_1']:
        [(state, *results, _)] = env.unwrapped.state_action_transitions(state, {'taxi_0': 0, 'taxi_1': 0})
        assert [list(result) for result in results] == [live] * 4
        assert results[1] == {agent: agent == live[0] for agent in live}  # one taxi dies on each step
    assert env.unwrapped.state_action_transitions(state, {'taxi_0': 0, 'taxi_1': 0}) == []


def test_transition_probabilities():
    env = multi_taxi_v0.parallel_env(num_taxis=2, stochastic_actions={'north': {'north': 0.75, 'west': 0.25}})
    env.reset()
    transitions = env.unwrapped.state_action_transitions(env.state(), {'taxi_0': 1, 'taxi_1': 1})
    assert sorted((*[info['performed_transition'] for info in infos.values()], prob)
                  for *_, infos, prob in transitions) == [
        ('north', 'north', 0.5625), ('north', 'west', 0.1875), ('west', 'north', 0.1875), ('west', 'west', 0.0625)]


def test_generic_pickup_takes_lowest_allowed_id_until_full():
    env = single_taxi_v0.gym_env(num_passengers=4, max_capacity=1, pickup_order=[3, 0, 1])  # 0 and 1 wait for 3
    env.reset(options={'taxi_locations': [(0, 0)], 'passenger_locations': [(0, 0)] * 4})
    for event, picked_up in (Event.PICKUP, 2), (Event.BAD_PICKUP, None):
        info = env.step(4)[-1]
        assert event in info['events'] and info.get('picked_up_passenger') == picked_up
        assert [p.in_taxi for p in env.state().passengers] == [False, False, True, False]


@pytest.mark.parametrize('config, event, reward', [
    ({'no_intermediate_dropoff': True}, Event.BAD_DROPOFF, -1),
    ({'no_intermediate_dropoff': True, 'specify_passenger_dropoff': True}, Event.BAD_DROPOFF, -1),
    ({'intermediate_dropoff_reward_by_distance': True, 'reward_table': {Event.STEP: -10}},
     Event.INTERMEDIATE_DROPOFF, -15),
])
def test_dropoff_away_from_destination(config, event, reward):
    env = single_taxi_v0.gym_env(**config)
    env.reset(options={'taxi_locations': [(4, 6)], 'passenger_locations': [(4, 6)],
                       'passenger_destinations': [(6, 3)]})  # 5 cells away
    env.step(4)  # pickup
    _, actual_reward, _, _, info = env.step(5)  # dropoff
    assert (info['events'], actual_reward) == ([Event.STEP, event], reward)


def test_action_dict_order_does_not_matter():
    env = multi_taxi_v0.parallel_env(num_taxis=2, num_passengers=2)
    env.reset(options={'taxi_locations': [(0, 0)] * 2, 'passenger_locations': [(0, 0)] * 2})
    s = env.state()

    pickup = env.unwrapped.get_action_map('taxi_0')['pickup']
    actions = {'taxi_1': pickup, 'taxi_0': pickup}
    planned_state = env.unwrapped.state_action_transitions(s, actions)[0][0]
    env.step(actions)
    for state in planned_state, env.state():
        assert [p.carrying_taxi for p in state.passengers] == [0, 1]  # both try to get passenger 0


@pytest.mark.parametrize('first, second', [(0, 1), (1, 0)])
@pytest.mark.parametrize('first_action, second_action, destination, second_success', [
    ('dropoff1', 'pickup1', (0, 1), False),  # no handover within a step
    ('pickup1', 'pickup0', (0, 1), False),  # passenger 1 was not in a taxi before the step
    ('dropoff1', 'pickup0', (0, 1), True),  # passenger 1 was in a taxi before the step
    ('dropoff1', 'dropoff0', (0, 0), False),  # passenger 1 had not arrived before the step
    ('dropoff1', 'pickup', (0, 1), False),
    ('dropoff1', 'dropoff', (0, 0), False),
])
def test_same_step_actions_do_not_depend_on_taxi_ids(first, second, first_action, second_action, destination,
                                                     second_success):
    names = {first: first_action, second: second_action}
    specific = [names[taxi][-1].isdigit() for taxi in range(2)]
    env = multi_taxi_v0.parallel_env(num_taxis=2, num_passengers=2, pickup_order=[1, 0], dropoff_order=[1, 0],
                                     specify_passenger_pickup=specific, specify_passenger_dropoff=specific)
    env.reset(options={'taxi_locations': [(0, 0)] * 2, 'passenger_locations': [(0, 0)] * 2,
                       'passenger_destinations': [destination] * 2})
    s = env.state()
    for taxi, passenger in (first, 1), (second, 0):
        if names[taxi] != f'pickup{passenger}':  # a taxi that does not pick up its passenger starts with it
            s.taxis[taxi].pick_up(s.passengers[passenger])
    env.unwrapped.set_state(s)

    infos = env.step({f'taxi_{taxi}': env.unwrapped.get_action_map(f'taxi_{taxi}')[name]
                      for taxi, name in names.items()})[-1]
    assert infos[f'taxi_{first}'][f'{first_action[:-1]}_success']
    assert infos[f'taxi_{second}'][f'{second_action.rstrip("01")}_success'] == second_success
