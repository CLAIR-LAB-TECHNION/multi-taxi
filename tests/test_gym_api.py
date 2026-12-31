import warnings
from typing import Any, Dict, Union

import gymnasium as gym
import numpy as np
import pygame
import pytest
from gymnasium import spaces
from gymnasium.envs.registration import EnvSpec
from gymnasium.utils import env_checker

from multi_taxi import multi_taxi_v0, single_taxi_v0
from multi_taxi.env.MultiTaxiEnv import MultiTaxiEnv
from multi_taxi.wrappers import (FixedPassengerStartLocationsWrapper, FixedTaxiStartLocationsWrapper,
                                 SingleTaxiWrapper)
from .common import single_agent_cfgs


@pytest.mark.parametrize(['env_name', 'env_cfg'], single_agent_cfgs.items())
def test_gym_api(env_name, env_cfg):
    env = single_taxi_v0.gym_env(**env_cfg, initial_seed=0, render_mode='ansi')
    env.action_space.seed(0)
    check_env(env, skip_render_check=False)


def test_gymnasium_check_env(monkeypatch):
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')  # all render modes are checked
    # mixed observations hold both the symbolic and the image observation
    env_cfg = single_agent_cfgs['single_taxi_multi_observation']
    env = gym.make(EnvSpec('SingleTaxi-v0', entry_point=single_taxi_v0.gym_env), **env_cfg, render_mode='rgb_array')
    with warnings.catch_warnings(action='error'):
        env_checker.check_env(env.unwrapped)

    env = single_taxi_v0.gym_env(render_mode='human')
    env.reset()
    env.close()
    assert not pygame.display.get_init()


def test_gym_env_arguments():
    env = single_taxi_v0.gym_env(3, num_taxis=1)
    assert len(env.reset()[0]) == len(single_taxi_v0.gym_env(num_passengers=3).reset()[0])
    with pytest.raises(AssertionError, match='exactly one taxi'):
        single_taxi_v0.gym_env(num_taxis=2)
    with pytest.raises(TypeError):
        single_taxi_v0.gym_env(num_taxis=1.0)
    single_taxi_v0.gym_env(num_taxis=None)


def test_gym_env_np_random():
    env = single_taxi_v0.gym_env(initial_seed=7)
    assert env.np_random_seed == 7

    env.reset(seed=42)
    rng_state = env.np_random.bit_generator.state
    assert env.np_random_seed == 42

    env.reset()  # sampling an episode advances the generator
    assert env.np_random.bit_generator.state != rng_state

    env.reset(seed=42)
    assert env.np_random.bit_generator.state == rng_state

    env.np_random = rng = np.random.default_rng(0)
    rng_state = rng.bit_generator.state
    env.reset()  # sampling an episode advances the assigned generator
    assert rng.bit_generator.state != rng_state
    assert env.np_random_seed == -1


def test_single_taxi_wrapper_shares_seed():
    p_env = multi_taxi_v0.parallel_env()
    env = SingleTaxiWrapper(p_env)
    p_env.reset(seed=10)
    assert env.np_random_seed == 10
    env.reset(seed=12)
    assert p_env.unwrapped._np_random_seed == 12
    assert p_env.unwrapped.np_random is env.np_random


def test_gym_env_metadata():
    env = single_taxi_v0.gym_env()

    assert env.unwrapped is env
    assert env.metadata['render_modes'] == MultiTaxiEnv.metadata['render_modes']
    assert env.metadata['name'] == 'single_taxi_v0'
    gym.make(EnvSpec('SingleTaxi-v0', entry_point=single_taxi_v0.gym_env), render_mode='ansi_list')

    # renaming the single-taxi env must not rename the underlying multi-taxi env (shared class attribute)
    assert multi_taxi_v0.parallel_env().metadata['name'] == 'multi_taxi_env_v0'
    assert str(multi_taxi_v0.parallel_env()) == 'multi_taxi_env_v0'


def test_gym_env_taxi_methods():
    p_env = multi_taxi_v0.parallel_env(num_taxis=1, max_steps=1, clear_dead_taxis=True, observation_type='mixed')
    p_env.reset(options={'taxi_locations': [(0, 0)]})
    env = SingleTaxiWrapper(p_env)
    state = env.state()

    np.testing.assert_equal(env.observe_all(), p_env.observe_all()['taxi_0'])
    assert env.get_observation_meanings() == p_env.get_observation_meanings('taxi_0')

    [transition] = env.state_action_transitions(state, 0)
    [(new_state, *rets, prob)] = p_env.state_action_transitions(state, {'taxi_0': 0})
    assert new_state != state
    assert transition == (new_state, *(ret['taxi_0'] for ret in rets), prob)

    assert not env.objective_achieved() and not env.env_done()
    state.passengers[0].location = state.passengers[0].destination
    assert env.objective_achieved(state) and env.env_done(state)
    assert env.state() != state  # it was a copy

    last_observation = env.step(0)[0]
    np.testing.assert_equal(env.observe_all(), last_observation)
    env.set_state(env.state())  # the taxi is dead and cleared
    np.testing.assert_equal(env.observe_all(), last_observation)
    assert p_env.observe_all() == {}


def test_gym_make():
    source = single_taxi_v0.gym_env()
    source.reset()
    state = source.state()

    env = gym.make(EnvSpec('SingleTaxi-v0', entry_point=single_taxi_v0.gym_env))
    env.unwrapped.set_state(state)  # needs no reset
    assert env.unwrapped.state() == state

    env = FixedTaxiStartLocationsWrapper(env, 1, 2)
    assert env.spec.make().reset()[0][:2].tolist() == [1, 2]


def test_fixed_locations_set_attributes_of_inner_wrappers():
    inner = gym.wrappers.NormalizeObservation(single_taxi_v0.gym_env())
    FixedTaxiStartLocationsWrapper(inner, 1, 2).set_wrapper_attr('update_running_mean', False)
    assert not inner.update_running_mean


def test_fixed_locations_inside_and_around_gym_env():
    env = FixedTaxiStartLocationsWrapper(multi_taxi_v0.parallel_env(), 1, 2)
    env = FixedPassengerStartLocationsWrapper(SingleTaxiWrapper(env), 3, 4)
    obs, _ = env.reset()
    assert obs[:4].tolist() == [1, 2, 3, 4]
    assert env.reset(options={'passenger_locations': [(5, 6)]})[0][:4].tolist() == [1, 2, 5, 6]
    env_checker.check_env(env)


def test_gym_env_passes_reset_options_as_given(monkeypatch):
    monkeypatch.setattr(MultiTaxiEnv, 'reset', lambda self, options: ({'taxi_0': options}, {'taxi_0': {}}))
    assert single_taxi_v0.gym_env().reset(options={'a': 1})[0] == {'a': 1}
    with pytest.raises(TypeError):  # keyword-only, unlike PettingZoo's `reset`
        single_taxi_v0.gym_env().reset(42)
    with pytest.raises(TypeError):
        FixedTaxiStartLocationsWrapper(single_taxi_v0.gym_env(), 1, 2).reset(42)


# The env checker below was taken adapted from:
# https://github.com/DLR-RM/stable-baselines3/blob/feat/gymnasium-support/stable_baselines3/common/env_checker.py

def _is_numpy_array_space(space: spaces.Space) -> bool:
    """
    Returns False if provided space is not representable as a single numpy array
    (e.g. Dict and Tuple spaces return False)
    """
    return not isinstance(space, (spaces.Dict, spaces.Tuple))


def _is_image_space_channels_first(observation_space: spaces.Box) -> bool:
    """
    Check if an image observation space (see ``is_image_space``)
    is channels-first (CxHxW, True) or channels-last (HxWxC, False).
    Use a heuristic that channel dimension is the smallest of the three.
    If second dimension is smallest, raise an exception (no support).
    :param observation_space:
    :return: True if observation space is channels-first image, False if channels-last.
    """
    smallest_dimension = np.argmin(observation_space.shape).item()
    if smallest_dimension == 1:
        warnings.warn("Treating image space as channels-last, while second dimension was smallest of the three.")
    return smallest_dimension == 0


def _check_image_input(observation_space: spaces.Box, key: str = "") -> None:
    """
    Check that the input will be compatible with Stable-Baselines
    when the observation is apparently an image.

    :param observation_space: Observation space
    :key: When the observation space comes from a Dict space, we pass the
        corresponding key to have more precise warning messages. Defaults to "".
    """
    if observation_space.dtype != np.uint8:
        warnings.warn(
            f"It seems that your observation {key} is an image but its `dtype` "
            f"is ({observation_space.dtype}) whereas it has to be `np.uint8`. "
            "If your observation is not an image, we recommend you to flatten the observation "
            "to have only a 1D vector"
        )

    if np.any(observation_space.low != 0) or np.any(observation_space.high != 255):
        warnings.warn(
            f"It seems that your observation space {key} is an image but the "
            "upper and lower bounds are not in [0, 255]. "
            "Because the CNN policy normalize automatically the observation "
            "you may encounter issue if the values are not in that range."
        )

    non_channel_idx = 0
    # Check only if width/height of the image is big enough
    if _is_image_space_channels_first(observation_space):
        non_channel_idx = -1

    if observation_space.shape[non_channel_idx] < 36 or observation_space.shape[1] < 36:
        warnings.warn(
            "The minimal resolution for an image is 36x36 for the default `CnnPolicy`. "
            "You might need to use a custom features extractor "
            "cf. https://stable-baselines3.readthedocs.io/en/master/guide/custom_policy.html"
        )


def _check_unsupported_spaces(env: gym.Env, observation_space: spaces.Space, action_space: spaces.Space) -> None:
    """Emit warnings when the observation space or action space used is not supported by Stable-Baselines."""

    if isinstance(observation_space, spaces.Dict):
        nested_dict = False
        for key, space in observation_space.spaces.items():
            if isinstance(space, spaces.Dict):
                nested_dict = True
            if isinstance(space, spaces.Discrete) and space.start != 0:
                warnings.warn(
                    f"Discrete observation space (key '{key}') with a non-zero start is not supported by Stable-Baselines3. "
                    "You can use a wrapper or update your observation space."
                )

        if nested_dict:
            warnings.warn(
                "Nested observation spaces are not supported by Stable Baselines3 "
                "(Dict spaces inside Dict space). "
                "You should flatten it to have only one level of keys."
                "For example, `dict(space1=dict(space2=Box(), space3=Box()), spaces4=Discrete())` "
                "is not supported but `dict(space2=Box(), spaces3=Box(), spaces4=Discrete())` is."
            )

    if isinstance(observation_space, spaces.Tuple):
        warnings.warn(
            "The observation space is a Tuple,"
            "this is currently not supported by Stable Baselines3. "
            "However, you can convert it to a Dict observation space "
            "(cf. https://github.com/openai/gym/blob/master/gym/spaces/dict.py). "
            "which is supported by SB3."
        )

    if isinstance(observation_space, spaces.Discrete) and observation_space.start != 0:
        warnings.warn(
            "Discrete observation space with a non-zero start is not supported by Stable-Baselines3. "
            "You can use a wrapper or update your observation space."
        )

    if isinstance(action_space, spaces.Discrete) and action_space.start != 0:
        warnings.warn(
            "Discrete action space with a non-zero start is not supported by Stable-Baselines3. "
            "You can use a wrapper or update your action space."
        )

    if not _is_numpy_array_space(action_space):
        warnings.warn(
            "The action space is not based off a numpy array. Typically this means it's either a Dict or Tuple space. "
            "This type of action space is currently not supported by Stable Baselines 3. You should try to flatten the "
            "action using a wrapper."
        )


def _is_goal_env(env: gym.Env) -> bool:
    """
    Check if the env uses the convention for goal-conditioned envs (previously, the gym.GoalEnv interface)
    """
    # We need to unwrap the env since gym.Wrapper has the compute_reward method
    return hasattr(env.unwrapped, "compute_reward")


def _check_goal_env_obs(obs: dict, observation_space: spaces.Dict, method_name: str) -> None:
    """
    Check that an environment implementing the `compute_rewards()` method
    (previously known as GoalEnv in gym) contains three elements,
    namely `observation`, `desired_goal`, and `achieved_goal`.
    """
    assert len(observation_space.spaces) == 3, (
        "A goal conditioned env must contain 3 observation keys: `observation`, `desired_goal`, and `achieved_goal`."
        f"The current observation contains {len(observation_space.spaces)} keys: {list(observation_space.spaces.keys())}"
    )

    for key in ["observation", "achieved_goal", "desired_goal"]:
        if key not in observation_space.spaces:
            raise AssertionError(
                f"The observation returned by the `{method_name}()` method of a goal-conditioned env requires the '{key}' "
                "key to be part of the observation dictionary. "
                f"Current keys are {list(observation_space.spaces.keys())}"
            )


def _check_goal_env_compute_reward(
        obs: Dict[str, Union[np.ndarray, int]],
        env: gym.Env,
        reward: float,
        info: Dict[str, Any],
) -> None:
    """
    Check that reward is computed with `compute_reward`
    and that the implementation is vectorized.
    """
    achieved_goal, desired_goal = obs["achieved_goal"], obs["desired_goal"]
    assert reward == env.compute_reward(  # type: ignore[attr-defined]
        achieved_goal, desired_goal, info
    ), "The reward was not computed with `compute_reward()`"

    achieved_goal, desired_goal = np.array(achieved_goal), np.array(desired_goal)
    batch_achieved_goals = np.array([achieved_goal, achieved_goal])
    batch_desired_goals = np.array([desired_goal, desired_goal])
    if isinstance(achieved_goal, int) or len(achieved_goal.shape) == 0:
        batch_achieved_goals = batch_achieved_goals.reshape(2, 1)
        batch_desired_goals = batch_desired_goals.reshape(2, 1)
    batch_infos = np.array([info, info])
    rewards = env.compute_reward(batch_achieved_goals, batch_desired_goals, batch_infos)  # type: ignore[attr-defined]
    assert rewards.shape == (2,), f"Unexpected shape for vectorized computation of reward: {rewards.shape} != (2,)"
    assert rewards[
               0] == reward, f"Vectorized computation of reward differs from single computation: {rewards[0]} != {reward}"


def _check_obs(obs: Union[tuple, dict, np.ndarray, int], observation_space: spaces.Space, method_name: str) -> None:
    """
    Check that the observation returned by the environment
    correspond to the declared one.
    """
    if not isinstance(observation_space, spaces.Tuple):
        assert not isinstance(
            obs, tuple
        ), f"The observation returned by the `{method_name}()` method should be a single value, not a tuple"

    # The check for a GoalEnv is done by the base class
    if isinstance(observation_space, spaces.Discrete):
        # Since https://github.com/Farama-Foundation/Gymnasium/pull/141,
        # `sample()` will return a np.int64 instead of an int
        assert np.issubdtype(type(obs),
                             np.integer), f"The observation returned by `{method_name}()` method must be an int"
    elif _is_numpy_array_space(observation_space):
        assert isinstance(obs,
                          np.ndarray), f"The observation returned by `{method_name}()` method must be a numpy array"

    assert observation_space.contains(
        obs
    ), f"The observation returned by the `{method_name}()` method does not match the given observation space"


def _check_box_obs(observation_space: spaces.Box, key: str = "") -> None:
    """
    Check that the observation space is correctly formatted
    when dealing with a ``Box()`` space. In particular, it checks:
    - that the dimensions are big enough when it is an image, and that the type matches
    - that the observation has an expected shape (warn the user if not)
    """
    # If image, check the low and high values, the type and the number of channels
    # and the shape (minimal value)
    if len(observation_space.shape) == 3:
        _check_image_input(observation_space, key)

    if len(observation_space.shape) not in [1, 3]:
        warnings.warn(
            f"Your observation {key} has an unconventional shape (neither an image, nor a 1D vector). "
            "We recommend you to flatten the observation "
            "to have only a 1D vector or use a custom policy to properly process the data."
        )


def _check_returned_values(env: gym.Env, observation_space: spaces.Space, action_space: spaces.Space) -> None:
    """
    Check the returned values by the env when calling `.reset()` or `.step()` methods.
    """
    # because env inherits from gymnasium.Env, we assume that `reset()` and `step()` methods exists
    reset_returns = env.reset()
    assert isinstance(reset_returns, tuple), "`reset()` must return a tuple (obs, info)"
    assert len(reset_returns) == 2, f"`reset()` must return a tuple of size 2 (obs, info), not {len(reset_returns)}"
    obs, info = reset_returns
    assert isinstance(info, dict), "The second element of the tuple return by `reset()` must be a dictionary"

    if _is_goal_env(env):
        # Make mypy happy, already checked
        assert isinstance(observation_space, spaces.Dict)
        _check_goal_env_obs(obs, observation_space, "reset")
    elif isinstance(observation_space, spaces.Dict):
        assert isinstance(obs, dict), "The observation returned by `reset()` must be a dictionary"

        if not obs.keys() == observation_space.spaces.keys():
            raise AssertionError(
                "The observation keys returned by `reset()` must match the observation "
                f"space keys: {obs.keys()} != {observation_space.spaces.keys()}"
            )

        for key in observation_space.spaces.keys():
            try:
                _check_obs(obs[key], observation_space.spaces[key], "reset")
            except AssertionError as e:
                raise AssertionError(f"Error while checking key={key}: " + str(e)) from e
    else:
        _check_obs(obs, observation_space, "reset")

    # Sample a random action
    action = action_space.sample()
    data = env.step(action)

    assert len(data) == 5, "The `step()` method must return five values: obs, reward, terminated, truncated, info"

    # Unpack
    obs, reward, terminated, truncated, info = data

    if _is_goal_env(env):
        # Make mypy happy, already checked
        assert isinstance(observation_space, spaces.Dict)
        _check_goal_env_obs(obs, observation_space, "step")
        _check_goal_env_compute_reward(obs, env, reward, info)  # type: ignore[arg-type]
    elif isinstance(observation_space, spaces.Dict):
        assert isinstance(obs, dict), "The observation returned by `step()` must be a dictionary"

        if not obs.keys() == observation_space.spaces.keys():
            raise AssertionError(
                "The observation keys returned by `step()` must match the observation "
                f"space keys: {obs.keys()} != {observation_space.spaces.keys()}"
            )

        for key in observation_space.spaces.keys():
            try:
                _check_obs(obs[key], observation_space.spaces[key], "step")
            except AssertionError as e:
                raise AssertionError(f"Error while checking key={key}: " + str(e)) from e

    else:
        _check_obs(obs, observation_space, "step")

    # We also allow int because the reward will be cast to float
    assert isinstance(reward, (float, int)), "The reward returned by `step()` must be a float"
    assert isinstance(terminated, bool), "The `terminated` signal must be a boolean"
    assert isinstance(truncated, bool), "The `truncated` signal must be a boolean"
    assert isinstance(info, dict), "The `info` returned by `step()` must be a python dictionary"


def _check_spaces(env: gym.Env) -> None:
    """
    Check that the observation and action spaces are defined and inherit from spaces.Space. For
    envs that follow the goal-conditioned standard (previously, the gym.GoalEnv interface) we check
    the observation space is gym.spaces.Dict
    """
    # Helper to link to the code, because gym has no proper documentation
    gym_spaces = " cf https://github.com/openai/gym/blob/master/gym/spaces/"

    assert hasattr(env, "observation_space"), "You must specify an observation space (cf gym.spaces)" + gym_spaces
    assert hasattr(env, "action_space"), "You must specify an action space (cf gym.spaces)" + gym_spaces

    assert isinstance(env.observation_space, spaces.Space), (
            "The observation space must inherit from gymnasium.spaces" + gym_spaces
    )
    assert isinstance(env.action_space,
                      spaces.Space), "The action space must inherit from gymnasium.spaces" + gym_spaces

    if _is_goal_env(env):
        assert isinstance(
            env.observation_space, spaces.Dict
        ), "Goal conditioned envs (previously gym.GoalEnv) require the observation space to be gym.spaces.Dict"


# Check render cannot be covered by CI
def _check_render(env: gym.Env, warn: bool = False) -> None:  # pragma: no cover
    """
    Check the instantiated render mode (if any) by calling the `render()`/`close()`
    method of the environment.

    :param env: The environment to check
    :param warn: Whether to output additional warnings
    :param headless: Whether to disable render modes
        that require a graphical interface. False by default.
    """
    render_modes = env.metadata.get("render_modes")
    if render_modes is None:
        if warn:
            warnings.warn(
                "No render modes was declared in the environment "
                "(env.metadata['render_modes'] is None or not defined), "
                "you may have trouble when calling `.render()`"
            )

    # TODO: if we want to check all declared render modes,
    # we need to initialize new environments so the class should be passed as argument.
    if env.render_mode:
        env.render()
    env.close()


def _check_for_nested_spaces(obs_space: spaces.Space) -> None:
    """
    Make sure the observation space does not have nested spaces (Dicts/Tuples inside Dicts/Tuples).
    If so, raise an Exception informing that there is no support for this.
    :param obs_space: an observation space
    """
    if isinstance(obs_space, (spaces.Dict, spaces.Tuple)):
        sub_spaces = obs_space.spaces.values() if isinstance(obs_space, spaces.Dict) else obs_space.spaces
        for sub_space in sub_spaces:
            if isinstance(sub_space, (spaces.Dict, spaces.Tuple)):
                raise NotImplementedError(
                    "Nested observation spaces are not supported (Tuple/Dict space inside Tuple/Dict space)."
                )


def check_env(env: gym.Env, warn: bool = True, skip_render_check: bool = True) -> None:
    """
    Check that an environment follows Gym API.
    This is particularly useful when using a custom environment.
    Please take a look at https://github.com/openai/gym/blob/master/gym/core.py
    for more information about the API.

    It also optionally check that the environment is compatible with Stable-Baselines.

    :param env: The Gym environment that will be checked
    :param warn: Whether to output additional warnings
        mainly related to the interaction with Stable Baselines
    :param skip_render_check: Whether to skip the checks for the render method.
        True by default (useful for the CI)
    """
    assert isinstance(
        env, gym.Env
    ), "Your environment must inherit from the gym.Env class cf https://github.com/openai/gym/blob/master/gym/core.py"

    # ============= Check the spaces (observation and action) ================
    _check_spaces(env)

    # Define aliases for convenience
    observation_space = env.observation_space
    action_space = env.action_space

    # Warn the user if needed.
    # A warning means that the environment may run but not work properly with Stable Baselines algorithms
    if warn:
        _check_unsupported_spaces(env, observation_space, action_space)

        obs_spaces = observation_space.spaces if isinstance(observation_space, spaces.Dict) else {"": observation_space}
        for key, space in obs_spaces.items():
            if isinstance(space, spaces.Box):
                _check_box_obs(space, key)

        # Check for the action space, it may lead to hard-to-debug issues
        if isinstance(action_space, spaces.Box) and (
                np.any(np.abs(action_space.low) != np.abs(action_space.high))
                or np.any(action_space.low != -1)
                or np.any(action_space.high != 1)
        ):
            warnings.warn(
                "We recommend you to use a symmetric and normalized Box action space (range=[-1, 1]) "
                "cf https://stable-baselines3.readthedocs.io/en/master/guide/rl_tips.html"
            )

        if isinstance(action_space, spaces.Box):
            assert np.all(
                np.isfinite(np.array([action_space.low, action_space.high]))
            ), "Continuous action space must have a finite lower and upper bound"

        if isinstance(action_space, spaces.Box) and action_space.dtype != np.dtype(np.float32):
            warnings.warn(
                f"Your action space has dtype {action_space.dtype}, we recommend using np.float32 to avoid cast errors."
            )

    # ============ Check the returned values ===============
    _check_returned_values(env, observation_space, action_space)

    # ==== Check the render method and the declared render modes ====
    if not skip_render_check:
        _check_render(env, warn)  # pragma: no cover

    try:
        _check_for_nested_spaces(env.observation_space)
    except NotImplementedError:
        pass
