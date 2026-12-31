import copy
import sys
import time
from itertools import combinations
from unittest.mock import patch

import numpy as np
import pygame
import pytest
from gymnasium.error import DependencyNotInstalled
from gymnasium.utils import colorize
from gymnasium.utils.env_checker import data_equivalence
from pettingzoo.test import render_test

from multi_taxi import multi_taxi_v0, maps, FuelType
from multi_taxi.env.MultiTaxiEnv import MultiTaxiEnv
from multi_taxi.rendering.renderer import (ASPHALT, DEAD, GRASS, HEADINGS, PAD, PANEL, PANEL_ROW, RANKS, TAXI_RGB,
                                           Renderer, badge_sprite, car_sprite, desat, font, margin, own_space,
                                           pill_sprite, shade, stuck_sprite, text_sprite, tray_width)
from multi_taxi.world.entities import COLORS, Passenger, Taxi
from multi_taxi.wrappers import (FixedPassengerDestinationsWrapper, FixedPassengerStartLocationsWrapper,
                                 FixedTaxiStartLocationsWrapper)


def is_image(result):
    return isinstance(result, np.ndarray) and result.ndim == 3 and result.shape[2] == 3 and result.dtype == np.uint8


def map_and_panel(env, frame):
    width = env.unwrapped.domain_map.map_width * 64 + 2 * margin(64)
    return frame[:, :width], frame[:, width:]


def test_render_modes(monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    render_test(multi_taxi_v0.env)

    human, frames = (multi_taxi_v0.parallel_env(render_mode=mode) for mode in ['human', 'rgb_array'])
    for step in [lambda env: env.reset(seed=0), lambda env: env.step({'taxi_0': 0})]:  # each draws the window
        step(human)
        step(frames)
        window = pygame.surfarray.array3d(pygame.display.get_surface()).transpose(1, 0, 2)
        assert np.array_equal(window, frames.render())
    assert pygame.display.get_caption()[0] == 'Multi-Taxi'
    human.close()
    assert not pygame.display.get_init()


def test_unsupported_render_mode(monkeypatch):
    monkeypatch.setitem(MultiTaxiEnv.metadata, 'render_modes', ['unknown'])
    env = multi_taxi_v0.parallel_env(render_mode='unknown')
    env.reset(seed=0)
    with pytest.raises(NotImplementedError):
        env.render()


def test_ansi_map_and_status():
    env = multi_taxi_v0.parallel_env(num_passengers=2, pickup_order=[1, 0], dropoff_order=[0, 1], render_mode='ansi')
    env.reset(seed=0, options={'taxi_locations': [(2, 0)]})
    lines = env.render().splitlines()
    assert lines[3].startswith(f'|{colorize(" ", "yellow", highlight=True)}:')
    assert lines[-5:] == [*map(str, env.state().passengers), 'Passenger pickup order: [1, 0]',
                          'Passenger dropoff order: [0, 1]', 'Env done: False']


def test_ansi_map_letters_and_taxis():
    env = multi_taxi_v0.parallel_env(num_taxis=4, num_passengers=3, max_steps=[9, 9, 9, 1], clear_dead_taxis=True,
                                     domain_map=['+-----------+', '| : : : : : |', '+-----------+'], render_mode='ansi')
    env.reset(options={'taxi_locations': [(0, 0), (0, 1), (0, 2), (0, 3)],
                       'passenger_locations': [(0, 0), (0, 2), (0, 4)],
                       'passenger_destinations': [(0, 5), (0, 1), (0, 4)]})
    env.step({'taxi_0': 0, 'taxi_1': 0, 'taxi_2': 4, 'taxi_3': 0})  # taxi_2 picks up, taxi_3 dies
    cells = [colorize('P', 'yellow', highlight=True),  # black letters on taxi_0 and taxi_1
             colorize('D', 'red', highlight=True),
             colorize(' ', 'white', highlight=True),  # taxi_2 with its rider
             ' ',  # the cleared taxi_3
             ' ',  # the arrived passenger
             colorize('D', 'yellow')]
    assert env.render().splitlines()[1] == f'|{":".join(cells)}|'


@pytest.mark.parametrize('pickup_only', [False, True])
def test_status_shows_destinations_unless_pickup_only(pickup_only):
    env = multi_taxi_v0.parallel_env(pickup_only=pickup_only, render_mode='ansi')
    env.reset(seed=0)
    assert ('Destination' in env.render()) != pickup_only


@pytest.mark.parametrize('side_panel', [False, True])
@pytest.mark.parametrize('cell_size', [16, 32, 64])
@pytest.mark.parametrize('domain_map', [maps.DEFAULT_MAP, maps.SMALL_MAP, maps.BIG_MAP] +
                         [['+---+'] + ['| : |'] * height + ['+---+'] for height in (1, 2, 3)])
def test_frame_shape(domain_map, cell_size, side_panel):
    env = multi_taxi_v0.parallel_env(num_taxis=2, num_passengers=2, domain_map=domain_map, pickup_order=[1, 0],
                                     render_mode='rgb_array', render_cell_size=cell_size, render_side_panel=side_panel)
    env.reset(seed=0)
    frame = env.render()

    height, width = len(domain_map) - 2, (len(domain_map[0]) - 1) // 2
    map_height, map_width = (n * cell_size + 2 * margin(cell_size) for n in (height, width))
    assert is_image(frame) and frame.shape[0] == map_height
    assert frame.shape[1] > map_width if side_panel else frame.shape[1] == map_width
    if side_panel:  # the first panel row fits in the frame
        renderer = env.unwrapped._MultiTaxiEnv__renderer
        assert renderer.taxi_xy[0][1] + renderer.rh <= frame.shape[0]


@pytest.mark.parametrize('location', [(3, 5), (0, 0), (6, 11)])
@pytest.mark.parametrize('fov', [None, 0, 2, 8])  # 8 is larger than the map
def test_image_observation_window(fov, location):
    env = multi_taxi_v0.parallel_env(num_taxis=2, observation_type='image', field_of_view=fov,
                                     render_mode='rgb_array', show_taxi_heading_in_image_obs=True)
    env.reset(seed=0)
    state = env.state()
    state.taxis[0].location = location
    env.unwrapped.set_state(state)
    obs = env.unwrapped.observe_all()
    frame = env.render()

    if fov is None:
        expected = frame
    else:  # the window around the taxi, with grass past the frame
        cs, k = 64, (2 * fov + 1) * 64
        padded = np.empty((frame.shape[0] + 2 * k, frame.shape[1] + 2 * k, 3), np.uint8)
        padded[:] = GRASS
        padded[k:-k, k:-k] = frame
        y, x = (k + margin(cs) + (n - fov) * cs for n in location)
        expected = padded[y:y + k, x:x + k]
    assert env.observation_space('taxi_0').contains(obs['taxi_0'])
    assert np.array_equal(obs['taxi_0'], expected)
    assert not np.shares_memory(obs['taxi_0'], obs['taxi_1'])


@pytest.mark.parametrize('show_heading', [False, True])
def test_heading_in_image_observation(show_heading):
    env = multi_taxi_v0.parallel_env(observation_type='image', field_of_view=0,
                                     show_taxi_heading_in_image_obs=show_heading)
    north, _ = env.reset(seed=0)
    state = env.state()
    state.taxis[0].heading = 'east'
    env.unwrapped.set_state(state)

    east = env.unwrapped.observe_all()
    assert np.array_equal(north['taxi_0'], east['taxi_0']) != show_heading


@pytest.mark.parametrize('side_panel', [False, True])
@pytest.mark.parametrize(['entities', 'attribute', 'value', 'in_panel'], [
    ('taxis', 'location', (2, 2), False),
    ('taxis', 'heading', 'west', False),
    ('taxis', 'fuel', 3, True),
    ('taxis', 'remaining_steps', 5, True),
    ('taxis', 'engine_on', False, True),
    ('taxis', 'collided', True, True),
    ('passengers', 'location', (2, 2), True),
    ('passengers', 'destination', (2, 3), True),
])
def test_state_change_changes_frame(entities, attribute, value, in_panel, side_panel):
    env = multi_taxi_v0.parallel_env(domain_map=maps.SMALL_MAP, max_fuel=10, max_steps=20, has_engine_control=True,
                                     render_mode='rgb_array', render_side_panel=side_panel)
    env.reset(seed=0)
    state = env.state()
    state.taxis[0].location, state.passengers[0].location, state.passengers[0].destination = (0, 0), (4, 4), (0, 4)
    env.unwrapped.set_state(state)
    frame = env.render()

    state = env.state()
    setattr(getattr(state, entities)[0], attribute, value)
    env.unwrapped.set_state(state)
    map_changed, panel_changed = (part.any() for part in map_and_panel(env, env.render() != frame))
    assert map_changed == (not side_panel or attribute not in ('fuel', 'remaining_steps'))  # only the panel shows them
    assert panel_changed == (side_panel and in_panel)


@pytest.mark.parametrize('side_panel', [False, True])
def test_causes_of_death_look_different(side_panel):
    env = multi_taxi_v0.parallel_env(domain_map=maps.SMALL_MAP, max_fuel=10, max_steps=20, render_mode='rgb_array',
                                     render_side_panel=side_panel)
    env.reset(seed=0)
    alive = env.state()
    frames = []
    for attribute, value in [('collided', True), ('fuel', 0), ('remaining_steps', 0)]:
        state = alive.copy()
        setattr(state.taxis[0], attribute, value)
        env.unwrapped.set_state(state)
        frames.append(map_and_panel(env, env.render()))
    for a, b in combinations(frames, 2):
        assert all(not np.array_equal(x, y) for x, y in zip(a, b) if x.size)


@pytest.mark.parametrize('side_panel', [False, True])
def test_steps_beyond_the_limit_are_shown_as_0(side_panel):
    env = multi_taxi_v0.parallel_env(max_steps=20, render_mode='rgb_array', render_side_panel=side_panel)
    env.reset(seed=0)
    state = env.state()
    frames = []
    for remaining_steps in [0, -5]:
        state.taxis[0].remaining_steps = remaining_steps
        assert state.taxis[0].out_of_time
        env.unwrapped.set_state(state)
        frames.append(env.render())
    assert np.array_equal(*frames)


@pytest.mark.parametrize('side_panel', [False, True])
@pytest.mark.parametrize('order', ['pickup_order', 'dropoff_order'])
def test_order_ranks(order, side_panel):
    frames = []
    for ranks in [[], [0], [0, 1], [1, 0]]:
        env = multi_taxi_v0.parallel_env(num_passengers=2, domain_map=maps.SMALL_MAP, render_mode='rgb_array',
                                         render_side_panel=side_panel, **{order: ranks})
        env.reset(seed=0)
        frames.append(map_and_panel(env, env.render()))
    assert all(not np.array_equal(x, y) for pair in combinations(frames, 2) for x, y in zip(*pair) if x.size)


@pytest.mark.parametrize(['cell_size', 'draws'], [(16, [1, 2, 3]), ([16, 48, 16, 64], [2, 4, 5])])
def test_one_draw_per_cell_size(cell_size, draws):
    env = multi_taxi_v0.parallel_env(num_taxis=4, observation_type=['image', 'mixed', 'image', 'symbolic'],
                                     field_of_view=[None, 1, 1, None], observation_cell_size=cell_size,
                                     max_steps=[9, 1, 9, 9], clear_dead_taxis=True, render_mode='rgb_array',
                                     render_cell_size=32)
    with patch.object(Renderer, 'draw', autospec=True, side_effect=Renderer.draw) as draw:
        obs, _ = env.reset(seed=0)
        assert draw.call_count == draws[0]
        for total in draws[1:]:  # taxi_1 is removed after the first step
            env.step({agent: 0 for agent in env.agents})
            assert draw.call_count == total

    size = lambda cs: (7 * cs + 2 * margin(cs), 12 * cs + 2 * margin(cs), 3)  # noqa: E731
    fov_size = 48 if cell_size == 16 else 144
    assert obs['taxi_0'].shape == size(16) and obs['taxi_1']['image'].shape == (fov_size, fov_size, 3)
    assert env.render().shape == size(32)


def test_cell_size_per_taxi():
    cell_sizes = [16, 48, None, 16]
    kwargs = dict(num_taxis=4, observation_type=['image', 'mixed', 'image', 'image'], field_of_view=[None, 1, 2, 4])
    env = multi_taxi_v0.parallel_env(observation_cell_size=cell_sizes, **kwargs)
    obs, _ = env.reset(seed=0)
    for agent, cell_size in zip(env.agents, cell_sizes):
        expected, _ = multi_taxi_v0.parallel_env(observation_cell_size=cell_size, **kwargs).reset(seed=0)
        assert data_equivalence(obs[agent], expected[agent], exact=True)
        assert env.observation_space(agent).contains(obs[agent])


@pytest.mark.parametrize('kwargs', [{'render_mode': 'human'}, {'render_mode': 'rgb_array'},
                                    {'observation_type': 'image'}])
@pytest.mark.parametrize('dependency', ['pygame', 'PIL'])
def test_missing_render_dependency(monkeypatch, dependency, kwargs):
    for name in [name for name in sys.modules if name.startswith('multi_taxi.rendering')]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, dependency, None)

    with pytest.raises(DependencyNotInstalled, match=r'pip install "multi-taxi\[render\]"'):
        multi_taxi_v0.parallel_env(**kwargs)
    multi_taxi_v0.parallel_env(render_mode='ansi')


def panel_env(**kwargs):
    return multi_taxi_v0.parallel_env(domain_map=maps.SMALL_MAP, render_mode='rgb_array', render_side_panel=True,
                                      **kwargs)


@pytest.mark.parametrize('riders', [0, 1])  # a cleared taxi, a ghost still holding a rider
def test_panel_shows_cause_of_death_of_cleared_taxi(riders):
    crashed, fresh = (panel_env(max_fuel=10, clear_dead_taxis=True) for _ in range(2))
    crashed.reset(seed=0)
    fresh.reset(seed=0)
    state = crashed.state()
    taxi, passenger = state.taxis[0], state.passengers[0]
    if riders:
        passenger.location = taxi.location
        taxi.pick_up(passenger)
    taxi.collided = True
    crashed.unwrapped.set_state(state)
    crashed.render()

    taxi.collided, taxi.fuel = False, 0  # out of fuel, SMALL_MAP has no stations
    for env in crashed, fresh:
        env.unwrapped.set_state(state)
    assert np.array_equal(crashed.render(), fresh.render())


def test_panel_row_cache_ignores_rider_order():
    env = panel_env(num_passengers=3)
    env.reset(seed=0)
    state = env.state()
    taxi = state.taxis[0]
    for passenger in state.passengers:
        passenger.location = taxi.location
        taxi.pick_up(passenger)
    for location in env.unwrapped.domain_map.iter_free_locations():
        for entity in [taxi, *state.passengers]:
            entity.location = tuple(location)
        taxi.passengers.append(taxi.passengers.pop(0))
        env.unwrapped.set_state(state.copy())
        env.render()
    assert len([key for key in env.unwrapped._MultiTaxiEnv__renderer.row_cache if key[0] == 't']) == 1


@pytest.mark.parametrize(['num_taxis', 'num_passengers', 'cell_size'], [
    (2, 4, 16), (5, 1, 16), (10, 1, 16), (180, 4, 16), (1, 33, 16), (1, 129, 64)
])
def test_crowded_cell(num_taxis, num_passengers, cell_size):
    env = multi_taxi_v0.parallel_env(num_taxis=num_taxis, num_passengers=num_passengers, domain_map=maps.SMALL_MAP,
                                     max_fuel=1, distinct_taxi_initial_locations=False,
                                     distinct_passenger_initial_pickups=False, distinct_passenger_dropoffs=False,
                                     observation_type='image', observation_cell_size=cell_size, field_of_view=0)
    env.reset(seed=0)
    state = env.state()
    for entity in state.taxis + state.passengers:
        entity.location = (2, 2)
    for passenger in state.passengers:
        passenger.destination = (0, 0)
    for taxi in state.taxis[::2]:
        taxi.fuel = 0  # empty gauges in tiny slots
    env.unwrapped.set_state(state)
    observations = env.unwrapped.observe_all()
    assert all(map(is_image, observations.values()))
    for entity in state.taxis[0], state.passengers[0]:  # both show in the crowd
        entity.color = 'magenta'
        before, observations = observations, env.unwrapped.observe_all()
        assert not np.array_equal(observations['taxi_0'], before['taxi_0'])


@pytest.mark.parametrize('side_panel', [False, True])
@pytest.mark.parametrize('cell_size', [16, 32, 64])
def test_fuel_gauge(cell_size, side_panel):
    kwargs = dict(can_refuel_on_empty=True, render_mode='rgb_array', render_cell_size=cell_size,
                  render_side_panel=side_panel)
    env = multi_taxi_v0.parallel_env(max_fuel=100, **kwargs)
    env.reset(seed=0)
    state = env.state()
    state.taxis[0].location = (0, 2)  # an F station, so an empty taxi is alive and only its gauge changes
    frames = []
    for fuel in (0, 1, 100):
        state.taxis[0].fuel = fuel
        env.unwrapped.set_state(state)
        frames.append(env.render())
    assert not any(np.array_equal(a, b) for a, b in combinations(frames, 2))

    env = multi_taxi_v0.parallel_env(max_fuel=0, **kwargs)
    env.reset(seed=0)
    assert is_image(env.render())


@pytest.mark.parametrize(['num_taxis', 'shown'], [(2, True), (9, False)])  # 9 taxis leave no room for the pill
def test_steps_in_shared_cell(num_taxis, shown):
    env = multi_taxi_v0.parallel_env(num_taxis=num_taxis, domain_map=maps.SMALL_MAP, max_steps=20,
                                     render_mode='rgb_array')
    env.reset(options={'passenger_locations': [(0, 0)], 'passenger_destinations': [(0, 1)]})
    state = env.state()
    for taxi in state.taxis:
        taxi.location = (2, 2)
    env.unwrapped.set_state(state)
    frame = env.render()

    state.taxis[0].remaining_steps = 5
    assert np.array_equal(env.render(), frame) != shown


def test_deepcopy_human_env(monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    env = multi_taxi_v0.parallel_env(render_mode='human')
    env.reset(seed=0)
    env_copy = copy.deepcopy(env)
    env.close()
    env_copy.reset(seed=0)  # the copy opens its own window
    assert pygame.display.get_surface() is not None
    env_copy.close()
    copy.deepcopy(env_copy)


@pytest.mark.parametrize('kind', ['live', 'stuck', 'ghost'])
@pytest.mark.parametrize('cell_size', [16, 64])
def test_riders_stay_in_their_cell(cell_size, kind):
    env = multi_taxi_v0.parallel_env(num_passengers=20, domain_map=maps.SMALL_NO_OBS_MAP, pickup_only=True,
                                     clear_dead_taxis=kind == 'ghost', render_mode='rgb_array',
                                     render_cell_size=cell_size)
    env.reset(seed=0)
    state = env.state()
    taxi = state.taxis[0]
    taxi.location, taxi.collided = (2, 2), kind != 'live'
    for passenger in state.passengers:
        passenger.location = passenger.destination  # arrived, so not drawn
    env.unwrapped.set_state(state)
    alone = env.render()
    for passenger in state.passengers:
        passenger.location = taxi.location
        taxi.pick_up(passenger)

    changed = (env.render() != alone).any(-1)
    y = x = margin(cell_size) + 2 * cell_size
    assert changed[y:y + cell_size, x:x + cell_size].any()
    changed[y:y + cell_size, x:x + cell_size] = False
    assert not changed.any()


def test_number_sprite_caches_are_bounded():
    pill_sprite.cache_clear()
    text_sprite.cache_clear()
    for cell_size, side_panel in [(32, False), (64, False), (64, True)]:
        env = multi_taxi_v0.parallel_env(max_steps=1000, render_mode='rgb_array', render_cell_size=cell_size,
                                         render_side_panel=side_panel)
        env.reset(seed=0)
        state = env.state()
        for remaining_steps in range(600):
            state.taxis[0].remaining_steps = remaining_steps
            env.unwrapped.set_state(state)
            env.render()
        if cell_size == 32:
            assert pill_sprite.cache_info().currsize == 0  # pills have no digits at 32 px
    assert pill_sprite.cache_info().currsize < 600 and text_sprite.cache_info().currsize < 600


@pytest.mark.parametrize('num_passengers, cell_size', [(7, 16), (30, 80)])
def test_panel_headers_end_before_the_next_column(num_passengers, cell_size):
    env = multi_taxi_v0.parallel_env(num_taxis=6, num_passengers=num_passengers, pickup_order=[0, 1],
                                     render_mode='rgb_array', render_cell_size=cell_size, render_side_panel=True)
    env.reset(seed=0)
    frame = env.render()
    renderer = env.unwrapped._MultiTaxiEnv__renderer
    headers = frame[PAD:PAD + round(1.2 * renderer.rh)]
    for x in renderer.col_x[1:] + [frame.shape[1] - 2]:  # every column after the first, and the right edge
        assert (headers[:, x:x + 2] == PANEL).all()


@pytest.mark.parametrize(['num_taxis', 'num_passengers', 'height'], [(1, 1, 3), (4, 15, 6)])
def test_panel_has_no_empty_columns(num_taxis, num_passengers, height):
    env = multi_taxi_v0.parallel_env(num_taxis=num_taxis, num_passengers=num_passengers, render_mode='rgb_array',
                                     domain_map=['+-----+'] + ['| : : |'] * height + ['+-----+'],
                                     render_cell_size=16, render_side_panel=True)
    env.reset(seed=0)
    env.render()
    renderer = env.unwrapped._MultiTaxiEnv__renderer
    assert {x for x, _ in renderer.taxi_xy + renderer.pass_xy} == set(renderer.col_x)


# below taxi 6, in its own column because of the rows, in its own column because of the passenger header
@pytest.mark.parametrize(['num_taxis', 'num_passengers', 'column'], [(7, 12, 1), (5, 5, 2), (3, 0, 1)])
def test_panel_key_is_at_the_bottom_right(num_taxis, num_passengers, column):
    env = panel_env(num_taxis=num_taxis, num_passengers=num_passengers, render_cell_size=32)
    env.reset(seed=0)
    frame = env.render()
    renderer = env.unwrapped._MultiTaxiEnv__renderer
    below_rows = (frame[-PAD - 10:-PAD, renderer.col_x[0]:] != PANEL).any((0, 2))
    ends = [x + w - renderer.col_x[0] for x, w in zip(renderer.col_x, renderer.col_w)]
    assert set(np.searchsorted(ends, np.flatnonzero(below_rows))) == {column}


@pytest.mark.parametrize('column', ['fuel_text', 'steps'])
def test_panel_numbers_line_up_across_different_limits(column):
    env = panel_env(num_taxis=2, max_fuel=[20, 100], max_steps=[20, 100])
    env.reset(seed=0)
    state = env.state()
    for taxi in state.taxis:
        taxi.fuel = taxi.remaining_steps = 7
    env.unwrapped.set_state(state)
    frame = env.render()
    renderer = env.unwrapped._MultiTaxiEnv__renderer
    up_to_slash = round(4 * font(renderer.fpx).getlength('0'))
    first, second = (frame[y:y + renderer.rh, round(x + renderer.xt[column]):][:, :up_to_slash]
                     for x, y in renderer.taxi_xy)
    assert np.array_equal(first, second)


def test_pickup_only_panel_has_no_destinations_or_dropoffs():
    env = panel_env(pickup_only=True, pickup_order=[0])
    env.reset(seed=0)
    frame = env.render()
    renderer = env.unwrapped._MultiTaxiEnv__renderer
    x, y = renderer.pass_xy[0]
    start = round(x + renderer.xp['dest'])
    end = start + round(max(renderer.rh, font(renderer.hpx).getlength('PICK') + 1))
    header = frame[renderer.pass_header_y:y]
    assert (header[:, start:end] != PANEL).any() and (header[:, end:] == PANEL).all()  # PICK, then nothing
    assert (frame[y + renderer.rh // 2, end:x + renderer.col_w[0] - 1] == PANEL_ROW).all()


@pytest.mark.parametrize('collided', [False, True])
def test_panel_riders_end_before_the_state_column(collided):
    env = panel_env(num_passengers=8)
    env.reset(seed=0)
    state = env.state()
    taxi = state.taxis[0]
    taxi.collided = collided
    frames = []
    for passenger in state.passengers:
        passenger.location = taxi.location
        taxi.pick_up(passenger)
        env.unwrapped.set_state(state)
        frames.append(env.render())
    renderer = env.unwrapped._MultiTaxiEnv__renderer
    x, y = renderer.taxi_xy[0]
    state_column = np.s_[y:y + renderer.rh, round(x + renderer.xt['state']):]
    assert all(np.array_equal(frame[state_column], frames[0][state_column]) for frame in frames)
    riders_column = np.s_[y:y + renderer.rh, round(x + renderer.xt['riders']):round(x + renderer.xt['state'])]
    assert all(not np.array_equal(a[riders_column], b[riders_column]) for a, b in zip(frames, frames[1:]))


@pytest.mark.parametrize('wrapper', [FixedTaxiStartLocationsWrapper, FixedPassengerStartLocationsWrapper,
                                     FixedPassengerDestinationsWrapper])
def test_fixed_locations_redraw_the_window(monkeypatch, wrapper):
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    env = wrapper(multi_taxi_v0.parallel_env(num_taxis=2, num_passengers=2, render_mode='human'), 0, 0, 6, 11)
    window = lambda: pygame.surfarray.array3d(pygame.display.get_surface())  # noqa: E731
    env.reset(seed=0)
    after_reset = window()
    env.render()
    assert np.array_equal(after_reset, window())
    env.close()


def record_flips():
    flips = []
    return flips, patch.object(pygame.display, 'flip', side_effect=lambda: flips.append(time.perf_counter()))


def test_human_pacing(monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    env = multi_taxi_v0.parallel_env(render_mode='human')
    flips, flip = record_flips()
    with flip, patch.object(pygame.event, 'pump', wraps=pygame.event.pump) as pump:
        start = time.perf_counter()
        env.reset(seed=0)  # the window opens with this frame
        env.step({'taxi_0': 0})
        time.sleep(0.3)  # a pause longer than a frame
        env.step({'taxi_0': 0})
        env.step({'taxi_0': 0})
        render_start = time.perf_counter()
        env.render()  # shows at once
        render_time = time.perf_counter() - render_start
        env.step({'taxi_0': 0})
    env.close()

    frame = 1 / env.metadata['render_fps']
    reset, after_reset, first_step, second_step, _, third_step = flips
    assert reset - start < frame / 2 and after_reset - reset > frame * 0.9
    assert second_step - first_step > frame * 0.9 and third_step - second_step > frame * 0.9
    assert render_time < frame / 2
    assert pump.call_count == 6


def test_fixed_locations_redraw_without_waiting(monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    env = multi_taxi_v0.parallel_env(num_taxis=2, num_passengers=2, render_mode='human')
    for wrapper in FixedTaxiStartLocationsWrapper, FixedPassengerStartLocationsWrapper, \
            FixedPassengerDestinationsWrapper:
        env = wrapper(env, 0, 0, 6, 11)
    flips, flip = record_flips()
    with flip:
        env.reset(seed=0)
    env.close()
    assert len(flips) == 1  # no second frame that waits for the first
    assert [taxi.location for taxi in env.state().taxis] == [(0, 0), (6, 11)]


@pytest.mark.parametrize('cell_size', [16, 24])
def test_panel_headers_fit_their_columns(cell_size):
    env = multi_taxi_v0.parallel_env(num_taxis=2, num_passengers=2, domain_map=['+---+', '| : |', '+---+'],
                                     max_capacity=1, max_fuel=10, max_steps=10, pickup_order=[1, 0],
                                     render_mode='rgb_array', render_cell_size=cell_size, render_side_panel=True)
    env.reset(seed=0)
    frame = env.render()
    renderer = env.unwrapped._MultiTaxiEnv__renderer
    headers = frame[PAD:PAD + round(1.2 * renderer.rh)]
    for x, columns in [(renderer.col_x[0], renderer.xt), (renderer.col_x[-1], renderer.xp)]:
        for key in list(columns)[1:-1]:
            if key != 'fuel_text':  # the start of every header but the first has bare panel before it
                start = round(x + columns[key])
                assert (headers[:, start - 2:start] == PANEL).all()


@pytest.mark.parametrize('side_panel', [False, True])
def test_stuck_riders_sit_in_a_tray(side_panel):
    lock = (255, 210, 80)  # the padlock's yellow, drawn only on stuck trays
    for dead in False, True:
        env = multi_taxi_v0.parallel_env(num_passengers=2, domain_map=maps.SMALL_MAP, render_mode='rgb_array',
                                         render_side_panel=side_panel)
        env.reset(seed=0)
        state = env.state()
        taxi = state.taxis[0]
        taxi.collided = dead
        for passenger in state.passengers:
            passenger.location = taxi.location
            taxi.pick_up(passenger)
        env.unwrapped.set_state(state)
        frame = env.render()
        regions = [map_and_panel(env, frame)[0]]
        if side_panel:  # the taxi's row, without the legend below it
            renderer = env.unwrapped._MultiTaxiEnv__renderer
            x, y = renderer.taxi_xy[0]
            regions.append(frame[y:y + renderer.rh, x:])
        assert all((region == lock).all(-1).any() == dead for region in regions)


def test_ghost_differs_from_crash():
    frames = []
    for clear_dead_taxis in False, True:
        env = multi_taxi_v0.parallel_env(domain_map=maps.SMALL_MAP, clear_dead_taxis=clear_dead_taxis,
                                         render_mode='rgb_array')
        env.reset(seed=0)
        state = env.state()
        taxi, passenger = state.taxis[0], state.passengers[0]
        passenger.location = taxi.location
        taxi.pick_up(passenger)
        taxi.collided = True
        env.unwrapped.set_state(state)
        frames.append(env.render())
    assert not np.array_equal(*frames)


@pytest.mark.parametrize('riders', [0, 1])  # a cleared taxi, a ghost
def test_panel_state_of_cleared_taxi_shows_its_cause(riders):
    env = panel_env(max_fuel=10, max_steps=20, clear_dead_taxis=True)
    env.reset(seed=0)
    alive = env.state()
    if riders:
        alive.passengers[0].location = alive.taxis[0].location
        alive.taxis[0].pick_up(alive.passengers[0])
    renderer = env.unwrapped._MultiTaxiEnv__renderer
    columns = []
    for attribute, value in [('collided', True), ('fuel', 0), ('remaining_steps', 0)]:
        state = alive.copy()
        setattr(state.taxis[0], attribute, value)
        env.unwrapped.set_state(state)
        x, y = renderer.taxi_xy[0]
        columns.append(env.render()[y:y + renderer.rh, round(x + renderer.xt['state']):])
    assert not any(np.array_equal(a, b) for a, b in combinations(columns, 2))


def test_panel_state_of_live_taxi_with_empty_tank():
    env = multi_taxi_v0.parallel_env(max_fuel=10, can_refuel_on_empty=True, render_mode='rgb_array',
                                     render_side_panel=True)
    env.reset(seed=0)
    state = env.state()
    taxi = state.taxis[0]
    station = (0, 2)  # an F station, so an empty taxi is alive
    renderer = env.unwrapped._MultiTaxiEnv__renderer
    x, y = renderer.taxi_xy[0]
    columns = []
    for taxi.location, taxi.engine_on, taxi.fuel in [(station, True, 10), (station, True, 0), (station, False, 10),
                                                     (station, False, 0), ((0, 0), True, 0)]:
        env.unwrapped.set_state(state)
        columns.append(env.render()[y:y + renderer.rh, round(x + renderer.xt['state']):])
    driving, empty, off, off_and_empty, dead = columns
    assert not np.array_equal(driving, empty)
    label = np.s_[:, round(0.8 * renderer.rh):]  # without the icon, which only a dead taxi has
    assert not np.array_equal(empty[label], dead[label])
    assert np.array_equal(off, off_and_empty)


def test_steps_pill_shows_each_taxis_steps_left():
    env = multi_taxi_v0.parallel_env(num_taxis=2, domain_map=maps.SMALL_MAP, max_steps=20, render_mode='rgb_array')
    env.reset(seed=0)
    state = env.state()
    for taxi, remaining_steps in zip(state.taxis, [7, 12]):
        taxi.location, taxi.remaining_steps = (2, 2), remaining_steps
    state.passengers[0].location = state.passengers[0].destination = (0, 0)  # arrived, so not drawn
    env.unwrapped.set_state(state)
    frame = env.render()

    def white_shape(pixels):  # the pure white pixels, which only pill digits have, relative to their corner
        ys, xs = np.nonzero((pixels == 255).all(-1))
        return set(zip(ys - ys.min(), xs - xs.min()))

    x = margin(64) + 2 * 64
    for i, left in enumerate(['7', '12']):  # the taxis' slots split the cell into halves
        pill = pill_sprite(round(64 * 0.19), left, (255, 255, 255))
        digits = np.frombuffer(pygame.image.tobytes(pill, 'RGBA'), np.uint8).reshape(pill.get_height(), -1, 4)
        assert white_shape(frame[x:x + 64, x + 32 * i:x + 32 * (i + 1)]) == white_shape(digits)


def test_lone_stuck_tray_keeps_its_size_in_a_shared_cell():
    env = multi_taxi_v0.parallel_env(num_taxis=2, num_passengers=2, domain_map=maps.SMALL_MAP, render_mode='rgb_array')
    env.reset(seed=0)
    state = env.state()
    for taxi in state.taxis:
        taxi.location, taxi.collided = (2, 2), True
    for passenger in state.passengers:  # both ride taxi 0, so its tray covers nobody's riders
        passenger.location, passenger.destination = (2, 2), (0, 0)
        state.taxis[0].pick_up(passenger)
    env.unwrapped.set_state(state)
    x = margin(64) + 2 * 64
    cell = env.render()[x:x + 64, x:x + 64]

    lock = (255, 210, 80, 255)  # the padlock's yellow, counted in the full shared-cell tray of 13 px
    tray = stuck_sprite(13, tuple((p.id, p.color) for p in state.passengers))
    tray = np.frombuffer(pygame.image.tobytes(tray, 'RGBA'), np.uint8).reshape(13, -1, 4)
    assert (cell == lock[:3]).all(-1).sum() == (tray == lock).all(-1).sum()


@pytest.mark.parametrize('cell_size', [{'render_cell_size': 8}, {'observation_cell_size': 15},
                                       {'observation_cell_size': [16, 15]}])
def test_cell_size_at_least_16(cell_size):
    with pytest.raises(AssertionError):
        multi_taxi_v0.parallel_env(num_taxis=2, render_mode='rgb_array', observation_type='image', **cell_size)


@pytest.mark.parametrize(['num_taxis', 'num_passengers'], [(225, 1), (1, 300)])
def test_crowd_stays_in_its_cell(num_taxis, num_passengers):
    env = multi_taxi_v0.parallel_env(num_taxis=num_taxis, num_passengers=num_passengers, domain_map=maps.SMALL_MAP,
                                     max_fuel=10, pickup_only=True, clear_dead_taxis=True,
                                     distinct_taxi_initial_locations=False, distinct_passenger_initial_pickups=False,
                                     render_mode='rgb_array', render_cell_size=16)
    env.reset(seed=0)
    state = env.state()
    for taxi in state.taxis:
        taxi.location, taxi.collided = (2, 2), True  # cleared, so not drawn
    for passenger in state.passengers:
        passenger.location = passenger.destination  # arrived, so not drawn
    env.unwrapped.set_state(state)
    empty = env.render()
    for taxi in state.taxis:
        taxi.collided = False
    for passenger in state.passengers:
        passenger.location = (2, 2)
        state.taxis[0].pick_up(passenger)
    changed = (env.render() != empty).any(-1)

    x = margin(16) + 2 * 16
    assert changed[x:x + 16, x:x + 16].any()
    changed[x:x + 16, x:x + 16] = False
    assert not changed.any()


KINDS = {  # how a taxi of each kind is made, and the kind the renderer draws it as
    'on': ({}, 'on'), 'off': ({'engine_on': False}, 'off'), 'fuel': ({'fuel': 0}, 'dead'),
    'steps': ({'remaining_steps': 0, 'max_steps': 30}, 'dead'), 'crash': ({'collided': True}, 'crash'),
    'ghost': ({'collided': True}, 'ghost'),
}


def bare_renderer(cell_size, layout='map'):
    renderer = Renderer.__new__(Renderer)  # a cell's layout and drawing need no background
    renderer.cs, renderer.m, renderer.layout, renderer.show_heading = cell_size, margin(cell_size), layout, True
    return renderer


def cell_taxi(taxi_id, name, riders, max_fuel=float('inf'), max_steps=float('inf'), heading='north'):
    """A taxi of one of KINDS with its riders, and the kind it is drawn as."""
    made, kind = KINDS[name]
    taxi = Taxi(taxi_id, (0, 0), float('inf'), max_fuel, max_fuel, FuelType.FUEL, max_steps, max_steps,
                [Passenger(10 * taxi_id + j, (0, 0), (1, 1)) for j in range(riders)])
    for attribute, value in {'heading': heading, **made}.items():
        setattr(taxi, attribute, value)
    return taxi, kind


def random_cell(rng):
    """A cell size, a renderer, taxis of random kinds with riders, and waiting passengers and pins."""
    cell_size = int(rng.integers(16, rng.choice([33, 97])))  # half of them small, where little fits
    renderer = bare_renderer(cell_size, 'side' if rng.random() < 0.2 else 'map')
    max_fuel, max_steps = rng.choice([float('inf'), 10]), rng.choice([float('inf'), 30, 10_000_000])
    taxis = [cell_taxi(i + rng.choice([0, 10, 1000]), rng.choice(list(KINDS)), int(rng.integers(0, 7)), max_fuel,
                       max_steps, str(rng.choice(HEADINGS))) for i in range(int(rng.integers(1, 10)))]
    small = [('p' if i % 2 else 'd', Passenger(100 + i, (0, 0), (1, 1))) for i in range(int(rng.integers(0, 6)))]
    return cell_size, renderer, taxis, small


def has_place(w, h, area, own, avoid):
    """Whether a w x h rect fits in `area` clear of `avoid` with three quarters of it in `own`, by trying each place."""
    places = (pygame.Rect(x, y, w, h) for y in range(area.top, area.bottom - h + 1)
              for x in range(area.left, area.right - w + 1))
    return any(p.collidelist(avoid) < 0 and 4 * p.clip(own).w * p.clip(own).h >= 3 * w * h for p in places)


def digit_pixels(badge, taxi_id):
    """Which pixels of a taxi's ID badge are digits, the only white ones on the badge of a dead taxi."""
    return (pygame.surfarray.array3d(badge_sprite(badge.get_height(), str(taxi_id), True)) == 255).all(-1)


def test_cell_layout_sweep():
    rng = np.random.default_rng(0)
    for _ in range(2000):
        cell_size, renderer, taxis, small = random_cell(rng)
        box, zone, taxis, slots, s, chosen = renderer.plan(0, 0, taxis, len(small))
        crowded = len(taxis) > 1
        assert pygame.Rect(renderer.m, renderer.m, cell_size, cell_size).contains(zone)
        assert not small or not zone.colliderect(box)
        placed = [(RANKS.index(what), i, overlays[what][0])
                  for i, overlays in enumerate(chosen) for what in RANKS if what in overlays]
        assert all(zone.contains(area) for _, _, area in placed)  # overlays stay in the zone
        assert not any(a.colliderect(b) for (_, _, a), (_, _, b) in combinations(placed, 2))  # and never overlap
        digits = []
        for (t, _), o in zip(taxis, chosen):
            if 'badge' in o:
                xs, ys = np.nonzero(digit_pixels(o['badge'][1], t.id))
                digits.append(pygame.Rect(o['badge'][0].x + xs.min(), o['badge'][0].y + ys.min(), np.ptp(xs) + 1,
                                          np.ptp(ys) + 1))
        assert not any(area.collidelist(digits) >= 0 for rank, _, area in placed if RANKS[rank] != 'riders')
        cars = [pygame.Rect(slot, (s, s)) for slot in slots]
        bodies = digits + [renderer.car_core(car, t, kind, crowded) for car, (t, kind) in zip(cars, taxis)]
        options = [renderer.options(car, t, kind, crowded) for car, (t, kind) in zip(cars, taxis)]
        least = {what: [] for what in RANKS[1:]}  # the least room that each overlay needs, if it has any
        for o in options:
            for what in RANKS[1:]:
                areas = [area for area, _ in o[what]() if area.collidelist(digits) < 0] if what in o else []
                least[what] += areas[:1] if what == 'pill' else areas[-1:]
        for i, ((t, kind), slot, car, overlays) in enumerate(zip(taxis, slots, cars, chosen)):
            own = own_space(zone, slots, s, slot)
            assert ('badge' in overlays) == (s >= 20) or s >= 20 and t.id >= 1000  # 4 digits can be too wide
            assert 'badge' not in overlays or car.contains(overlays['badge'][0])

            def before(rank):  # what was placed when it was this overlay's turn
                return [area for r, j, area in placed if (r, j) < (rank, i)]

            def shapes(n):  # n riders at their smallest, a 3 px tray or rows of 1 px chips
                return [(tray_width(3, n), 3)] if kind in DEAD else [(k, -(-n // k)) for k in range(1, min(n, s) + 1)]

            def free(sizes, avoid):
                return any(has_place(w, h, *((zone, own) if kind in DEAD else (car, car)), avoid) for w, h in sizes)

            for rank, what in enumerate(RANKS[1:], 1):  # left out only when no option keeps clear
                if what in options[i] and what not in overlays:
                    assert all(area.collidelist(before(rank) + digits) >= 0 for area, _ in options[i][what]())

            if 'riders' not in overlays:
                assert not t.passengers or not free(shapes(1), before(0))
                continue
            area, detail = overlays['riders']
            size, shown = detail[0], detail[-1]
            if kind in DEAD:
                part = area.clip(own)
                assert area.size == (tray_width(size, shown), size) and size >= 3
                assert 4 * part.w * part.h >= 3 * area.w * area.h  # a tray sits at its own taxi
            else:
                assert area.size == (detail[1] * size, -(-shown // detail[1]) * size) and car.contains(area)
            assert 1 <= shown <= len(t.passengers)
            if shown < len(t.passengers):  # fewer riders only when one more has no place
                assert not free(shapes(shown + 1), before(0))
            if area.collidelist(bodies) >= 0:  # over an ID or a car's color only without another place
                assert not free(shapes(shown), before(0) + bodies)
            avoided = before(0) + bodies
            for what in RANKS[1:]:  # the same for the least room of an icon, then of a gauge, then of a pill
                avoided += least[what]
                assert area.collidelist(least[what]) < 0 or not free(shapes(shown), avoided)


def draw_cell(renderer, taxis, small):
    """The pixels of a cell drawn alone on a black surface, which must stay black outside the cell."""
    cell_size, m = renderer.cs, renderer.m
    surface = pygame.Surface((cell_size + 2 * m,) * 2, 0, 24)
    surface.fill(ASPHALT, (m, m, cell_size, cell_size))
    renderer.draw_cell(surface, 0, 0, taxis, small, ({}, {}))
    pixels = pygame.surfarray.array3d(surface)
    outside = pixels.copy()
    outside[m:m + cell_size, m:m + cell_size] = 0
    assert not outside.any()
    return pixels


def test_cell_drawing_sweep():
    rng = np.random.default_rng(1)
    for _ in range(300):
        cell_size, renderer, taxis, small = random_cell(rng)
        _, _, taxis, slots, s, chosen = renderer.plan(0, 0, taxis, len(small))
        base = draw_cell(renderer, taxis, small)

        def changes(entity, attribute, value):  # the cell changes when one drawn element does
            old = getattr(entity, attribute)
            setattr(entity, attribute, value)
            assert not np.array_equal(draw_cell(renderer, taxis, small), base)
            setattr(entity, attribute, old)

        for _, p in small:  # waiting passengers and pins
            changes(p, 'color', COLORS[(COLORS.index(p.color) + 1) % len(COLORS)])
        areas = [area for overlays in chosen for what in RANKS if what in overlays for area in overlays[what][:1]]
        riders = [overlays['riders'][0] for overlays in chosen if 'riders' in overlays]
        for i, ((t, kind), slot, overlays) in enumerate(zip(taxis, slots, chosen)):
            core = renderer.car_core(pygame.Rect(slot, (s, s)), t, kind, len(taxis) > 1)
            if core.collidelist(areas + [o['badge'][0] for o in chosen if 'badge' in o]) < 0:
                changes(t, 'color', 'red' if t.color != 'red' else 'blue')  # an uncovered car shows its color
            if 'riders' in overlays:
                area = overlays['riders'][0]
                pixels = base[area.left:area.right, area.top:area.bottom]
                for p in sorted(t.passengers, key=lambda p: p.id)[:overlays['riders'][1][-1]]:
                    assert (pixels == TAXI_RGB[p.color]).all(-1).any()
            if 'badge' in overlays and overlays['badge'][0].collidelist(riders) < 0:  # every pixel of the ID shows
                area, badge = overlays['badge']
                pixels, digits = base[area.left:area.right, area.top:area.bottom], digit_pixels(badge, t.id)
                assert (pixels[digits] == pygame.surfarray.array3d(badge)[digits]).all()
            if 'gauge' in overlays and t.fuel:
                changes(t, 'fuel', 1)
            if 'pill' in overlays:
                changes(t, 'remaining_steps', t.remaining_steps + 1)
            if 'icon' in overlays and kind == 'off':  # the engine-off icon goes when the taxi is drawn as driving
                taxis[i] = t, 'on'
                assert not np.array_equal(draw_cell(renderer, taxis, small), base)
                taxis[i] = t, kind
            if 'icon' in overlays and kind == 'dead' and renderer.layout == 'side' and t.max_steps != float('inf'):
                # the cause of death, alone in the side layout
                changes(t, 'remaining_steps', 0 if t.remaining_steps else t.max_steps)


@pytest.mark.parametrize('taxis', [[('off', 4), ('fuel', 2)], [('fuel', 2), ('off', 4)], [('fuel', 2), ('fuel', 2)]])
@pytest.mark.parametrize('cell_size', [48, 64])
def test_riders_beside_other_riders(cell_size, taxis):
    renderer = bare_renderer(cell_size)
    for i in range(2):  # taxi i's riders are as large as when the other taxi is empty, and live ones stay in place
        picks = []
        for both in (True, False):
            cell = [cell_taxi(j, kind, n if both or j == i else 0, max_fuel=10) for j, (kind, n) in enumerate(taxis)]
            picks.append(renderer.plan(0, 0, cell, 0)[-1][i]['riders'])
        assert picks[0][1] == picks[1][1]
        assert taxis[i][0] == 'fuel' or picks[0][0] == picks[1][0]


def test_riders_leave_room_for_less_important_overlays():
    taxis = [cell_taxi(i, kind, n, max_fuel=10, max_steps=9)
             for i, (kind, n) in enumerate([('fuel', 5), ('off', 0), ('on', 0)])]
    overlays = bare_renderer(36).plan(0, 0, taxis, 0)[-1][0]  # there is one place for the riders that keeps the pill
    assert overlays['riders'][1][-1] == 5
    assert {'icon', 'gauge', 'pill'} <= overlays.keys()


@pytest.mark.parametrize('size', [1, 2, 3, 4, 5, 6, 12, 23])
@pytest.mark.parametrize('kind', ['on', 'dead'])
def test_small_cars_show_their_body(size, kind):
    body = TAXI_RGB['red'] if kind == 'on' else shade(desat(TAXI_RGB['red'], 0.6), 0.66)
    car = np.frombuffer(pygame.image.tobytes(car_sprite(size, 'red', 'north', kind, 0.82), 'RGBA'), np.uint8)
    assert (car.reshape(-1, 4) == (*body, 255)).all(-1).any()


@pytest.mark.parametrize('riders', [[2, 0], [1, 1], [4], [0, 2]])  # another taxi's icon, and the taxi's own
@pytest.mark.parametrize('cell_size', [48, 64])
def test_stuck_riders_leave_status_icons_visible(cell_size, riders):
    renderer = bare_renderer(cell_size)
    taxis = [cell_taxi(i, 'fuel', 0, max_fuel=10) for i in range(len(riders))]
    empty = draw_cell(renderer, taxis, [])
    taxis = [cell_taxi(i, 'fuel', n, max_fuel=10) for i, n in enumerate(riders)]
    full = draw_cell(renderer, taxis, [])
    for overlays in renderer.plan(0, 0, taxis, 0)[-1]:
        area = overlays['icon'][0]
        icon = np.s_[area.left:area.right, area.top:area.bottom]  # surface pixels are indexed by x, then y
        assert np.array_equal(full[icon], empty[icon])
