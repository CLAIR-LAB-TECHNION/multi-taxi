from pettingzoo.utils.wrappers import BaseParallelWrapper


class FixedLocationsWrapper(BaseParallelWrapper):
    def __init__(self, env, *locs):
        super().__init__(env)

        self.locs = [
            (locs[i], locs[i + 1])
            for i in range(0, len(locs), 2)
        ]

    def reset(self, seed=None, options=None):
        return self.env.reset(seed=seed, options={self.option: self.locs, **(options or {})})

    def seed(self, seed=None):
        return self.env.seed(seed)


class FixedPassengerStartLocationsWrapper(FixedLocationsWrapper):
    option = 'passenger_locations'


class FixedPassengerDestinationsWrapper(FixedLocationsWrapper):
    option = 'passenger_destinations'


class FixedTaxiStartLocationsWrapper(FixedLocationsWrapper):
    option = 'taxi_locations'
