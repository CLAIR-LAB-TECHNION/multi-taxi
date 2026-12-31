import gymnasium


class SingleTaxiWrapper(gymnasium.Env):
    """
    A Gymnasium environment around a parallel environment with a single taxi.
    """

    def __init__(self, env):
        # assert single agent environment, also under `python -O`
        if len(env.possible_agents) != 1:
            raise AssertionError('the environment must have exactly one taxi')

        self._env = env
        self._taxi = env.possible_agents[0]
        self.metadata = env.metadata
        self.render_mode = env.render_mode
        self.action_space = env.action_space(self._taxi)
        self.observation_space = env.observation_space(self._taxi)
        self.domain_map = env.unwrapped.domain_map

    @property
    def _np_random(self):  # `gymnasium.Env.np_random` reads and sets the simulation's generator through this
        return self._env.unwrapped._np_random

    @_np_random.setter
    def _np_random(self, np_random):
        self._env.unwrapped._np_random = np_random

    @property
    def _np_random_seed(self):
        return self._env.unwrapped._np_random_seed

    @_np_random_seed.setter
    def _np_random_seed(self, seed):
        self._env.unwrapped._np_random_seed = seed

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        observations, infos = self._env.reset(options=options)
        return observations[self._taxi], infos[self._taxi]

    def step(self, action):
        return tuple(ret[self._taxi] for ret in self._env.step({self._taxi: action}))

    def render(self):
        return self._env.render()

    def close(self):
        self._env.close()

    def state(self):
        return self._env.state()

    def set_state(self, state):
        self._env.set_state(state)

    def state_action_transitions(self, state, action):
        return [(new_state, *(ret[self._taxi] for ret in rets), prob)
                for new_state, *rets, prob in self._env.state_action_transitions(state, {self._taxi: action})]

    def observe_all(self):
        env = self._env.unwrapped
        live_agents, env.agents = env.agents, [self._taxi]  # observe the taxi even if it is not live
        observation = self._env.observe_all()[self._taxi]
        env.agents = live_agents
        return observation

    def get_observation_meanings(self):
        return self._env.get_observation_meanings(self._taxi)

    def get_action_meanings(self):
        return self._env.get_action_meanings(self._taxi)

    def get_action_map(self):
        return self._env.get_action_map(self._taxi)

    def objective_achieved(self, state=None):
        return self._env.objective_achieved(state)

    def env_done(self, state=None):
        return self._env.env_done(state)
