from functools import cached_property

import gymnasium
from pettingzoo.utils.wrappers import BaseParallelWrapper


class SingleAgentParallelEnvToGymWrapper(BaseParallelWrapper, gymnasium.Env):
    """
    A wrapper for single-agent parallel environments aligning the environments'
    API with OpenAI Gym.
    """
    # gym API class variables
    reward_range = (-float("inf"), float("inf"))
    _spec = None

    def __init__(self, env):
        super().__init__(env)

        # assert single agent environment
        assert len(env.possible_agents) == 1

        # copy, since `gymnasium.Env.metadata` would otherwise shadow the wrapped env's metadata
        self.metadata = dict(env.metadata)

    @property
    def render_mode(self):
        return self.env.unwrapped.render_mode

    @cached_property
    def unwrapped(self):  # this API directly around the environment below all wrappers
        return self if self.env is self.env.unwrapped else type(self)(self.env.unwrapped)

    @property
    def spec(self):
        return self.unwrapped._spec

    @spec.setter
    def spec(self, spec):  # `gymnasium.make` sets it on the unwrapped environment
        self.unwrapped._spec = spec

    @property
    def _np_random(self):
        return self.env.unwrapped._np_random

    @_np_random.setter
    def _np_random(self, np_random):
        self.env.unwrapped._np_random = np_random

    @property
    def _np_random_seed(self):
        return self.env.unwrapped._np_random_seed

    @_np_random_seed.setter
    def _np_random_seed(self, seed):
        self.env.unwrapped._np_random_seed = seed

    def reset(self, seed=None, options=None):
        # run `reset` as usual.
        obs, infos = self.env.reset(seed=seed, options=options)

        # return the single entry value as is.
        # no need for the key (only one agent)
        return next(iter(obs.values())), next(iter(infos.values()))

    def step(self, action):
        # step using "joint action" of a single agnet as a dictionary
        step_rets = self.env.step({self.env.agents[0]: action})

        # unpack step return values from their dictionaries
        return tuple(next(iter(ret.values())) for ret in step_rets)

    @property  # make property for gym-like access
    def action_space(self, _=None):  # ignore second argument in API
        # get action space of the single agent
        return self.env.action_space(self.env.possible_agents[0])

    @property  # make property for gym-like access
    def observation_space(self, _=None):  # ignore second argument in API
        # get observation space of the single agent
        return self.env.observation_space(self.env.possible_agents[0])

    def seed(self, seed=None):
        return self.env.seed(seed)


class SingleTaxiWrapper(SingleAgentParallelEnvToGymWrapper):
    def state_action_transitions(self, state, action):
        transitions = self.env.state_action_transitions(state, {self.possible_agents[0]: action})
        single_agent_transitions = []
        for res in transitions:
            new_state, rewards, terms, truncs, infos, prob = res

            # extract single agent values
            rewards = next(iter(rewards.values()))
            terms = next(iter(terms.values()))
            truncs = next(iter(truncs.values()))
            infos = next(iter(infos.values()))

            single_agent_transitions.append((new_state, rewards, terms, truncs, infos, prob))

        return single_agent_transitions

    def observe_all(self):
        return next(iter(self.env.observe_all().values()))

    def get_observation_meanings(self):
        return self.env.get_observation_meanings(self.possible_agents[0])

    def get_action_meanings(self):
        return self.env.get_action_meanings(self.possible_agents[0])

    def get_action_map(self):
        return self.env.get_action_map(self.possible_agents[0])
