from pettingzoo.utils.wrappers import BaseParallelWrapper


class FixedPassengerStartLocationsWrapper(BaseParallelWrapper):
    def __init__(self, env, *locs):
        super().__init__(env)
        self.locs = [(locs[i], locs[i + 1]) for i in range(0, len(locs), 2)]

    def reset(self, seed=None, options=None):
        return self.env.reset(seed=seed, options={'passenger_locations': self.locs, **(options or {})})


class FixedPassengerDestinationsWrapper(BaseParallelWrapper):
    def __init__(self, env, *locs):
        super().__init__(env)
        self.locs = [(locs[i], locs[i + 1]) for i in range(0, len(locs), 2)]

    def reset(self, seed=None, options=None):
        return self.env.reset(seed=seed, options={'passenger_destinations': self.locs, **(options or {})})


class FixedTaxiStartLocationsWrapper(BaseParallelWrapper):
    def __init__(self, env, *locs):
        super().__init__(env)
        self.locs = [(locs[i], locs[i + 1]) for i in range(0, len(locs), 2)]

    def reset(self, seed=None, options=None):
        return self.env.reset(seed=seed, options={'taxi_locations': self.locs, **(options or {})})
