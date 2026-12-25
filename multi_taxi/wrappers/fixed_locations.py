import gymnasium
from pettingzoo import AECEnv
from pettingzoo.utils.wrappers import BaseParallelWrapper, BaseWrapper


class _FixedLocationsParallelWrapper(BaseParallelWrapper):
    def __init__(self, env, option, locs):
        super().__init__(env)
        self.option = option
        self.locs = locs

    def reset(self, seed=None, options=None):
        return self.env.reset(seed=seed, options={self.option: self.locs, **(options or {})})


class _FixedLocationsAECWrapper(BaseWrapper):
    def __init__(self, env, option, locs):
        super().__init__(env)
        self.option = option
        self.locs = locs

    def reset(self, seed=None, options=None):
        self.env.reset(seed=seed, options={self.option: self.locs, **(options or {})})

    def agent_iter(self, max_iter=2**63):  # keeps the wrapped env's check that every turn takes a step
        return self.env.agent_iter(max_iter)


class _FixedLocationsGymWrapper(gymnasium.Wrapper):
    def __init__(self, env, option, locs):
        super().__init__(env)
        self.option = option
        self.locs = locs

    def __getattr__(self, name):
        if name.startswith('_'):
            raise AttributeError(name)
        return self.env.get_wrapper_attr(name)

    def reset(self, seed=None, options=None):
        return self.env.reset(seed=seed, options={self.option: self.locs, **(options or {})})


def _fix_locations(env, option, locs):
    """Wraps `env` in the API it already has. `reset` gets `locs` (row, col, row, col, ...) as `option`."""
    locs = [(locs[i], locs[i + 1]) for i in range(0, len(locs), 2)]
    if isinstance(env, gymnasium.Env):  # checked first, since `SingleTaxiWrapper` is a `ParallelEnv` too
        return _FixedLocationsGymWrapper(env, option, locs)
    if isinstance(env, AECEnv):
        return _FixedLocationsAECWrapper(env, option, locs)
    return _FixedLocationsParallelWrapper(env, option, locs)


def FixedPassengerStartLocationsWrapper(env, *locs):
    return _fix_locations(env, 'passenger_locations', locs)


def FixedPassengerDestinationsWrapper(env, *locs):
    return _fix_locations(env, 'passenger_destinations', locs)


def FixedTaxiStartLocationsWrapper(env, *locs):
    return _fix_locations(env, 'taxi_locations', locs)
