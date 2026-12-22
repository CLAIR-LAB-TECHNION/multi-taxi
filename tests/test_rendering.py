import copy
import sys
import time
from itertools import combinations
from unittest.mock import patch

import numpy as np
import pygame
import pytest
from gymnasium.error import DependencyNotInstalled
from pettingzoo.test import render_test

from multi_taxi import multi_taxi_v0, maps
from multi_taxi.rendering.renderer import GRASS, PAD, PANEL, Renderer, margin, pill_sprite, stuck_sprite, text_sprite
from multi_taxi.utils.ansitoimg import TaxiMapRendering
from multi_taxi.wrappers import (FixedPassengerDestinationsWrapper, FixedPassengerStartLocationsWrapper,
                                 FixedTaxiStartLocationsWrapper)


def is_image(result):
    return isinstance(result, np.ndarray) and result.ndim == 3 and result.shape[2] == 3 and result.dtype == np.uint8


def map_and_panel(env, frame):
    width = env.unwrapped.domain_map.map_width * 64 + 2 * margin(64)
    return frame[:, :width], frame[:, width:]


def test_render_modes(monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    render_test(multi_taxi_v0.env, custom_tests={'ansi_rgb_array': is_image})

    human, frames = (multi_taxi_v0.parallel_env(render_mode=mode) for mode in ['human', 'rgb_array'])
    for step in [lambda env: env.reset(seed=0), lambda env: env.step({'taxi_0': 0})]:  # each draws the window
        step(human)
        step(frames)
        window = pygame.surfarray.array3d(pygame.display.get_surface()).transpose(1, 0, 2)
        assert np.array_equal(window, frames.render())
    assert pygame.display.get_caption()[0] == 'Multi-Taxi'
    human.close()
    assert not pygame.display.get_init()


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


def test_ansi_rgb_array_draws_current_state():
    env = multi_taxi_v0.parallel_env(render_mode='ansi_rgb_array')
    env.reset(seed=0)
    state = env.state()
    frame = env.render()

    moved = env.state()
    moved.taxis[0].location = (0, 0) if state.taxis[0].location != (0, 0) else (0, 1)
    env.unwrapped.set_state(moved)
    assert not np.array_equal(env.render(), frame)

    env.unwrapped.set_state(state)
    assert np.array_equal(env.render(), frame)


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
    ('taxis', 'n_steps', 5, True),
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
    changed = env.render() != frame
    if side_panel:
        assert map_and_panel(env, changed)[1].any() == in_panel
    else:
        assert changed.any()


@pytest.mark.parametrize('side_panel', [False, True])
def test_causes_of_death_look_different(side_panel):
    env = multi_taxi_v0.parallel_env(domain_map=maps.SMALL_MAP, max_fuel=10, max_steps=20, render_mode='rgb_array',
                                     render_side_panel=side_panel)
    env.reset(seed=0)
    alive = env.state()
    frames = []
    for attribute, value in [('collided', True), ('fuel', 0), ('n_steps', 20)]:
        state = alive.copy()
        setattr(state.taxis[0], attribute, value)
        env.unwrapped.set_state(state)
        frames.append(map_and_panel(env, env.render()))
    for a, b in combinations(frames, 2):
        assert all(not np.array_equal(x, y) for x, y in zip(a, b) if x.size)


@pytest.mark.parametrize('side_panel', [False, True])
@pytest.mark.parametrize('order', ['pickup_order', 'dropoff_order'])
def test_order_ranks(order, side_panel):
    frames = []
    for ranks in [[0, 1], [1, 0]]:
        env = multi_taxi_v0.parallel_env(num_passengers=2, domain_map=maps.SMALL_MAP, render_mode='rgb_array',
                                         render_side_panel=side_panel, **{order: ranks})
        env.reset(seed=0)
        frames.append(map_and_panel(env, env.render()))
    assert all(not np.array_equal(x, y) for x, y in zip(*frames) if x.size)


def test_one_draw_per_observation_collection():
    env = multi_taxi_v0.parallel_env(num_taxis=4, observation_type=['image', 'mixed', 'image', 'symbolic'],
                                     image_observation_mode=['rgb_array', 'rgb_array', 'ansi_rgb_array', None],
                                     field_of_view=[None, 1, 1, None], observation_cell_size=16,
                                     render_mode='rgb_array', render_cell_size=32)
    with patch.object(Renderer, 'draw', autospec=True, side_effect=Renderer.draw) as draw, \
            patch.object(TaxiMapRendering, 'draw_taxis_and_passengers', autospec=True,
                         side_effect=TaxiMapRendering.draw_taxis_and_passengers) as ansi:
        obs, _ = env.reset(seed=0)
        assert draw.call_count == ansi.call_count == 1
        env.step({agent: 0 for agent in env.agents})
        assert draw.call_count == ansi.call_count == 2

    size = lambda cs: (7 * cs + 2 * margin(cs), 12 * cs + 2 * margin(cs), 3)  # noqa: E731
    assert obs['taxi_0'].shape == size(16) and obs['taxi_1']['image'].shape == (48, 48, 3)
    assert env.render().shape == size(32)


@pytest.mark.parametrize('kwargs', [{'render_mode': 'human'}, {'render_mode': 'rgb_array'},
                                    {'observation_type': 'image'}])
def test_missing_pygame(monkeypatch, kwargs):
    for name in [name for name in sys.modules if name.startswith('multi_taxi.rendering')]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, 'pygame', None)

    with pytest.raises(DependencyNotInstalled, match=r'pip install "multi-taxi\[render\]"'):
        multi_taxi_v0.parallel_env(**kwargs)
    multi_taxi_v0.parallel_env(render_mode='ansi_rgb_array', observation_type='image',
                               image_observation_mode='ansi_rgb_array')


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
        env.unwrapped.set_state(state.copy())  # a copy rebuilds the riders set, as a step does
        env.render()
    assert len([key for key in env.unwrapped._MultiTaxiEnv__renderer.row_cache if key[0] == 't']) == 1


@pytest.mark.parametrize(['num_taxis', 'num_passengers', 'cell_size'], [
    (2, 4, 16), (5, 1, 16), (10, 1, 16), (180, 4, 16), (1, 33, 16), (1, 129, 64)
])
def test_crowded_cell(num_taxis, num_passengers, cell_size):
    env = multi_taxi_v0.parallel_env(num_taxis=num_taxis, num_passengers=num_passengers, domain_map=maps.SMALL_MAP,
                                     max_fuel=1, distinct_taxi_initial_locations=False,
                                     distinct_passenger_initial_pickups=False, distinct_passenger_dropoffs=False,
                                     observation_type='image', observation_cell_size=cell_size)
    env.reset(seed=0)
    state = env.state()
    for entity in state.taxis + state.passengers:
        entity.location = (2, 2)
    for passenger in state.passengers:
        passenger.destination = (0, 0)
    for taxi in state.taxis[::2]:
        taxi.fuel = 0  # empty gauges in tiny slots
    env.unwrapped.set_state(state)
    assert all(map(is_image, env.unwrapped.observe_all().values()))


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
    env.reset(seed=0)
    state = env.state()
    for taxi in state.taxis:
        taxi.location = (2, 2)
    env.unwrapped.set_state(state)
    frame = env.render()

    state.taxis[0].n_steps = 5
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
        for n_steps in range(600):
            state.taxis[0].n_steps = n_steps
            env.unwrapped.set_state(state)
            env.render()
        if cell_size == 32:
            assert pill_sprite.cache_info().currsize == 0  # pills have no digits at 32 px
    assert pill_sprite.cache_info().currsize < 600 and text_sprite.cache_info().currsize < 600


@pytest.mark.parametrize('image_observation_mode', ['rgb', ['rgb_array', 'ansi']])
def test_unknown_image_observation_mode(image_observation_mode):
    with pytest.raises(AssertionError):
        multi_taxi_v0.parallel_env(num_taxis=2, observation_type='image', image_observation_mode=image_observation_mode)


def test_panel_headers_end_before_the_next_column():
    env = multi_taxi_v0.parallel_env(num_taxis=6, num_passengers=7, pickup_order=[0, 1], render_mode='rgb_array',
                                     render_cell_size=16, render_side_panel=True)
    env.reset(seed=0)
    frame = env.render()
    renderer = env.unwrapped._MultiTaxiEnv__renderer
    headers = frame[PAD:PAD + round(1.2 * renderer.rh)]
    for x in renderer.col_x[1:] + [frame.shape[1] - 2]:  # every column after the first, and the right edge
        assert (headers[:, x:x + 2] == PANEL).all()


def test_pickup_only_panel_has_no_destination_header():
    env = panel_env(pickup_only=True)
    env.reset(seed=0)
    frame = env.render()
    renderer = env.unwrapped._MultiTaxiEnv__renderer
    x, y = renderer.col_x[0], renderer.pass_header_y
    header = frame[y:y + round(1.2 * renderer.rh), round(x + renderer.xp['dest']):round(x + renderer.xp['order'])]
    assert (header == PANEL).all()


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
    assert len(flips) == 4 and flips[-1] - flips[0] < 1 / env.metadata['render_fps'] / 2


@pytest.mark.parametrize('clear_dead_taxis', [False, True])  # crashed taxis, ghosts
@pytest.mark.parametrize('riders', [2, 4])
def test_stuck_trays_stay_in_their_slot(riders, clear_dead_taxis):
    env = multi_taxi_v0.parallel_env(num_taxis=2, num_passengers=2 * riders, domain_map=maps.SMALL_MAP,
                                     clear_dead_taxis=clear_dead_taxis, render_mode='rgb_array')
    env.reset(seed=0)
    state = env.state()
    for taxi in state.taxis:
        taxi.location, taxi.collided = (2, 2), True
    for passenger in state.passengers:
        passenger.location = passenger.destination = (0, 0)  # arrived, so not drawn until picked up
    for taxi in state.taxis:  # one rider each, so cleared taxis stay on the map as ghosts
        state.passengers[taxi.id * riders].location = (2, 2)
        taxi.pick_up(state.passengers[taxi.id * riders])
    env.unwrapped.set_state(state)
    one_each = env.render()

    x = margin(64) + 2 * 64  # the two taxis' slots split the cell into halves
    for taxi in state.taxis:
        trial = state.copy()
        for passenger in trial.passengers[taxi.id * riders + 1:(taxi.id + 1) * riders]:
            passenger.location = (2, 2)
            trial.taxis[taxi.id].pick_up(passenger)
        env.unwrapped.set_state(trial)
        cell = np.s_[x:x + 64, x:x + 64]
        columns = x + np.nonzero((env.render()[cell] != one_each[cell]).any(-1).any(0))[0]
        assert x + 32 * taxi.id <= columns.min() and columns.max() < x + 32 * (taxi.id + 1)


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
    for attribute, value in [('collided', True), ('fuel', 0), ('n_steps', 20)]:
        state = alive.copy()
        setattr(state.taxis[0], attribute, value)
        env.unwrapped.set_state(state)
        x, y = renderer.taxi_xy[0]
        columns.append(env.render()[y:y + renderer.rh, round(x + renderer.xt['state']):])
    assert not any(np.array_equal(a, b) for a, b in combinations(columns, 2))


def test_steps_pill_shows_each_taxis_steps_left():
    env = multi_taxi_v0.parallel_env(num_taxis=2, domain_map=maps.SMALL_MAP, max_steps=20, render_mode='rgb_array')
    env.reset(seed=0)
    state = env.state()
    for taxi, n_steps in zip(state.taxis, [13, 8]):  # 7 and 12 steps left
        taxi.location, taxi.n_steps = (2, 2), n_steps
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


@pytest.mark.parametrize(['cell_size', 'riders', 'pin'], [(64, 4, True), (16, 1, False)])
def test_tiny_rider_chips_keep_their_colour(cell_size, riders, pin):
    frames = []
    for swap in False, True:  # the two crashed taxis swap all their riders
        env = multi_taxi_v0.parallel_env(num_taxis=2, num_passengers=2 * riders, domain_map=maps.SMALL_MAP,
                                         render_mode='rgb_array', render_cell_size=cell_size)
        env.reset(seed=0)
        state = env.state()
        for taxi in state.taxis:
            taxi.location, taxi.collided = (2, 2), True
        for i, passenger in enumerate(state.passengers):
            passenger.location = (2, 2)
            passenger.destination = (2, 2) if pin and i == 0 else (0, 0)  # a pin in the cell leaves tiny chips
            state.taxis[i // riders ^ swap].pick_up(passenger)
        env.unwrapped.set_state(state)
        frames.append(env.render())
    assert not np.array_equal(*frames)


@pytest.mark.parametrize(['cell_size', 'num_taxis', 'live_riders', 'stuck', 'waiting', 'fuel'], [
    (32, 2, 4, 1, True, True), (64, 2, 7, 1, True, True), (20, 2, 3, 1, True, True),  # beside a stuck tray
    (26, 5, 3, 2, False, False),  # beside two trays moved into their own slots
    (32, 2, 6, 0, False, False),  # beside another live taxi
])
def test_every_live_rider_shows_in_a_shared_cell(cell_size, num_taxis, live_riders, stuck, waiting, fuel):
    env = multi_taxi_v0.parallel_env(num_taxis=num_taxis, num_passengers=live_riders + 1 + stuck + waiting,
                                     domain_map=maps.SMALL_MAP, max_fuel=[10 if fuel else None] + [1] * stuck +
                                     [None] * (num_taxis - 1 - stuck), render_mode='rgb_array',
                                     render_cell_size=cell_size)
    env.reset(seed=0)
    base = env.state()
    for taxi in base.taxis:
        taxi.location = (2, 2)
    for passenger in base.passengers:  # passengers nobody picks up wait in the cell
        passenger.location, passenger.destination = (2, 2), (0, 0)
    for taxi in base.taxis[1:1 + stuck]:  # out of fuel, SMALL_MAP has no stations
        taxi.fuel = 0
        taxi.pick_up(base.passengers[live_riders + taxi.id])
    for passenger in base.passengers[:live_riders - 1]:
        base.taxis[0].pick_up(passenger)
    x = margin(cell_size) + 2 * cell_size
    cells = []
    for last in live_riders - 1, live_riders:  # two different passengers as the last live rider
        state = base.copy()
        other = state.passengers[2 * live_riders - 1 - last]
        other.location = other.destination  # arrived, so not drawn
        state.taxis[0].pick_up(state.passengers[last])
        env.unwrapped.set_state(state)
        cells.append(env.render()[x:x + cell_size, x:x + cell_size])
    assert not np.array_equal(*cells)


@pytest.mark.parametrize('cell_size', [{'render_cell_size': 8}, {'observation_cell_size': 15}])
def test_cell_size_at_least_16(cell_size):
    with pytest.raises(AssertionError):
        multi_taxi_v0.parallel_env(render_mode='rgb_array', observation_type='image', **cell_size)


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


@pytest.mark.parametrize(['cell_size', 'riders', 'other_riders'], [(48, 2, 0), (64, 1, 1)])
def test_stuck_tray_avoids_another_taxis_status_icon(cell_size, riders, other_riders):
    env = multi_taxi_v0.parallel_env(num_taxis=2, num_passengers=riders + other_riders, domain_map=maps.SMALL_MAP,
                                     max_fuel=10, render_mode='rgb_array', render_cell_size=cell_size)
    env.reset(seed=0)
    state = env.state()
    for taxi in state.taxis:  # out of fuel, so each draws a status icon
        taxi.location, taxi.fuel = (2, 2), 0
    for passenger in state.passengers:
        passenger.location = passenger.destination = (0, 0)  # arrived, so not drawn until picked up
    for i, passenger in enumerate(state.passengers):
        if i >= riders:
            passenger.location = (2, 2)
            state.taxis[1].pick_up(passenger)
    env.unwrapped.set_state(state)
    before = env.render()
    for passenger in state.passengers[:riders]:
        passenger.location = (2, 2)
        state.taxis[0].pick_up(passenger)

    x = margin(cell_size) + 2 * cell_size  # the two taxis' slots split the cell into halves
    cell = np.s_[x:x + cell_size, x:x + cell_size]
    columns = np.nonzero((env.render()[cell] != before[cell]).any(-1).any(0))[0]
    assert columns.max() < cell_size // 2


def test_long_steps_pill_stays_in_its_cell():
    env = multi_taxi_v0.parallel_env(domain_map=maps.SMALL_MAP, max_steps=10_000_000, render_mode='rgb_array',
                                     render_cell_size=35)
    env.reset(seed=0)
    state = env.state()
    state.taxis[0].location = (2, 2)
    state.passengers[0].location = state.passengers[0].destination = (0, 0)  # arrived, so not drawn
    env.unwrapped.set_state(state)
    frame = env.render()  # 10000000 steps left, a pill wider than the cell
    state.taxis[0].n_steps = 1
    changed = (env.render() != frame).any(-1)

    x = margin(35) + 2 * 35
    changed[x:x + 35, x:x + 35] = False
    assert not changed.any()


@pytest.mark.parametrize('riders', [1, 2, 4])
@pytest.mark.parametrize(['num_taxis', 'rider_taxi'], [(1, 0), (2, 0), (2, 1)])  # alone, left slot, right slot
@pytest.mark.parametrize('cell_size', [48, 64])
def test_stuck_tray_leaves_its_own_icon_visible(cell_size, num_taxis, rider_taxi, riders):
    env = multi_taxi_v0.parallel_env(num_taxis=num_taxis, num_passengers=riders, domain_map=maps.SMALL_MAP,
                                     max_fuel=10, render_mode='rgb_array', render_cell_size=cell_size)
    env.reset(seed=0)
    state = env.state()
    for taxi in state.taxis:  # the rider's taxi and any after it are out of fuel, SMALL_MAP has no stations
        taxi.location, taxi.fuel = (2, 2), 0 if taxi.id >= rider_taxi else 10
    for passenger in state.passengers:
        passenger.location = passenger.destination = (0, 0)  # arrived, so not drawn until picked up
    env.unwrapped.set_state(state)
    frame = env.render()
    for passenger in state.passengers:
        passenger.location = (2, 2)
        state.taxis[rider_taxi].pick_up(passenger)

    x = margin(cell_size) + 2 * cell_size
    s = cell_size // num_taxis  # one or two slots across the cell
    icon = Renderer.icon_area(x + rider_taxi * s, x + (cell_size - s) // 2, s, 'fuel')
    area = np.s_[icon.top:icon.bottom, icon.left:icon.right]
    assert np.array_equal(env.render()[area], frame[area])
