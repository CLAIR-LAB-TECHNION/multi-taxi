from pettingzoo.utils.wrappers import BaseParallelWrapper
from pettingzoo.utils.env_logger import EnvLogger


class OrderEnforcingParallelWrapper(BaseParallelWrapper):

    def __init__(self, env):
        self._has_reset = False
        super().__init__(env)

    def render(self):
        if not self._has_reset:
            EnvLogger.error_render_before_reset()
        else:
            return self.env.render()

    def step(self, actions):
        if not self._has_reset:
            EnvLogger.error_step_before_reset()
        elif not self.agents:
            EnvLogger.warn_step_after_terminated_truncated()
            return {}, {}, {}, {}, {}
        else:
            return super().step(actions)

    def state(self):
        if not self._has_reset:
            EnvLogger.error_state_before_reset()
        return super().state()

    def reset(self, seed=None, options=None):
        self._has_reset = True
        return super().reset(seed=seed, options=options)

    def seed(self, seed=None):
        return self.env.seed(seed)
