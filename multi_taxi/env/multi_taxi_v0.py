from pettingzoo.utils import wrappers as __pz_wrappers, parallel_to_aec as __parallel_to_aec

from .MultiTaxiEnv import MultiTaxiEnv
from .. import wrappers as __custom_wrappers

_KEEP_STATE = object()  # the `reset` option with which `set_state` restarts the AEC environment


class _ObservationsOnDemand(dict):
    """Observations that are made when the first one is read, because images are expensive to draw."""

    def __init__(self, observe_all):
        super().__init__()
        self.observe_all = observe_all

    def __missing__(self, agent):
        observations = self.observe_all()
        self.update(observations)
        return observations[agent]


class _AECMultiTaxiEnv(MultiTaxiEnv):
    """The environment inside `aec_env`, which has its own copy of what `reset` and `step` return."""

    def set_state(self, state):
        """
        Sets the current environment state and `agents` as in `MultiTaxiEnv`, and restarts the AEC environment as if
        `reset` had returned this state. actions already collected in an unfinished cycle are discarded.

        Args:
            state: the state to set in the environment
        """
        super().set_state(state)
        live_agents = self.agents
        self.agents = live_agents or self.possible_agents  # the AEC environment cannot reset without agents
        self.aec_env.reset(options=_KEEP_STATE)
        self.agents = live_agents
        self.aec_env.agents[:] = live_agents

    def reset(self, seed=None, options=None):
        if options is _KEEP_STATE:
            return _ObservationsOnDemand(self.observe_all), {agent: {} for agent in self.agents}
        return super().reset(seed=seed, options=options)


def env(*args, **kwargs):
    aec_env = raw_env(*args, **kwargs)
    aec_env = __pz_wrappers.AssertOutOfBoundsWrapper(aec_env)
    aec_env = __pz_wrappers.OrderEnforcingWrapper(aec_env)
    aec_env.unwrapped.aec_env = aec_env
    return aec_env


def raw_env(*args, **kwargs):
    p_env = _AECMultiTaxiEnv(*args, **kwargs)
    p_env.aec_env = __parallel_to_aec(p_env)
    return p_env.aec_env


def parallel_env(*args, **kwargs):
    p_env = MultiTaxiEnv(*args, **kwargs)
    p_env = __custom_wrappers.AssertOutOfBoundsParallelWrapper(p_env)
    p_env = __custom_wrappers.OrderEnforcingParallelWrapper(p_env)
    return p_env
