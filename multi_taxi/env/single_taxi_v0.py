from .MultiTaxiEnv import MultiTaxiEnv as __MultiTaxiEnv
from ..wrappers import SingleTaxiWrapper as __SingleTaxiWrapper


def gym_env(*args, num_taxis=1, **kwargs):
    """
    Takes the arguments of `MultiTaxiEnv` without `num_taxis`, so positional arguments start at `num_passengers`.
    `num_taxis` can still be given by name, but only as 1.
    """
    single_taxi_env = __SingleTaxiWrapper(__MultiTaxiEnv(num_taxis, *args, **kwargs))
    single_taxi_env.metadata = gym_env.metadata
    return single_taxi_env


gym_env.metadata = {**__MultiTaxiEnv.metadata, 'name': 'single_taxi_v0'}  # also read by `gymnasium.make`
