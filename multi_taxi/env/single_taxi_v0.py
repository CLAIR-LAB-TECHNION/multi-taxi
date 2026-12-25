from .MultiTaxiEnv import MultiTaxiEnv as __MultiTaxiEnv
from ..wrappers import SingleTaxiWrapper as __SingleTaxiWrapper


def gym_env(num_taxis=1, *args, **kwargs):
    single_taxi_env = __SingleTaxiWrapper(__MultiTaxiEnv(num_taxis, *args, **kwargs))
    single_taxi_env.metadata = gym_env.metadata
    return single_taxi_env


gym_env.metadata = {**__MultiTaxiEnv.metadata, 'name': 'single_taxi_v0'}  # also read by `gymnasium.make`
