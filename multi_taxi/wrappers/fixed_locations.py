from abc import ABC, abstractmethod

from pettingzoo.utils.wrappers import BaseParallelWrapper


class FixedLocationsWrapper(BaseParallelWrapper, ABC):
    def __init__(self, env, *locs):
        super().__init__(env)

        self.locs = [
            (locs[i], locs[i + 1])
            for i in range(0, len(locs), 2)
        ]

    def reset(self, seed=None, options=None):
        result = self.env.reset(seed=seed, options=options)
        self.set_locations()

        if self.unwrapped.render_mode == 'human':  # the window was drawn before the new locations
            self.render()

        if result is None:  # AEC environments give observations and infos through last, not reset
            return None

        # must re-observe with new locations
        obs = self.unwrapped.observe_all()

        return obs, result[1]

    @abstractmethod
    def set_locations(self):
        pass

    def seed(self, seed=None):
        return self.env.seed(seed)


class FixedPassengerStartLocationsWrapper(FixedLocationsWrapper):
    def set_locations(self):
        s = self.env.state()

        for p, loc in zip(s.passengers, self.locs):
            p.location = loc

        self.unwrapped.set_state(s)


class FixedPassengerDestinationsWrapper(FixedLocationsWrapper):
    def set_locations(self):
        s = self.state()
        for p, loc in zip(s.passengers, self.locs):
            p.destination = loc

        self.unwrapped.set_state(s)


class FixedTaxiStartLocationsWrapper(FixedLocationsWrapper):
    def set_locations(self):
        s = self.state()
        for t, loc in zip(s.taxis, self.locs):
            t.location = loc

        self.unwrapped.set_state(s)
