from pettingzoo.utils.wrappers import BaseParallelWrapper


class _SameAPIWrapper(BaseParallelWrapper):
    """Keeps the type and spaces of the wrapped environment, for Gymnasium, AEC and parallel environments."""

    @property
    def __class__(self):  # makes `isinstance` accept this wrapper wherever it accepts the wrapped environment
        return self.env.__class__

    @property
    def action_space(self):
        return self.env.action_space

    @property
    def observation_space(self):
        return self.env.observation_space


class FixedPassengerStartLocationsWrapper(_SameAPIWrapper):
    def __init__(self, env, *locs):
        super().__init__(env)
        self.locs = [(locs[i], locs[i + 1]) for i in range(0, len(locs), 2)]

    def reset(self, seed=None, options=None):
        return self.env.reset(seed=seed, options={'passenger_locations': self.locs, **(options or {})})


class FixedPassengerDestinationsWrapper(_SameAPIWrapper):
    def __init__(self, env, *locs):
        super().__init__(env)
        self.locs = [(locs[i], locs[i + 1]) for i in range(0, len(locs), 2)]

    def reset(self, seed=None, options=None):
        return self.env.reset(seed=seed, options={'passenger_destinations': self.locs, **(options or {})})


class FixedTaxiStartLocationsWrapper(_SameAPIWrapper):
    def __init__(self, env, *locs):
        super().__init__(env)
        self.locs = [(locs[i], locs[i + 1]) for i in range(0, len(locs), 2)]

    def reset(self, seed=None, options=None):
        return self.env.reset(seed=seed, options={'taxi_locations': self.locs, **(options or {})})
