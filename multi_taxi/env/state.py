from copy import deepcopy

from ..utils.value_object import ValueObject


class MultiTaxiEnvState(ValueObject):
    def __init__(self, taxis, passengers):
        self.taxis = list(taxis)
        self.passengers = list(passengers)

    @property
    def taxi_by_name(self):
        return {taxi.name: taxi for taxi in self.taxis}

    def copy(self):
        return deepcopy(self)

    def __hash__(self):
        return hash((tuple(self.taxis), tuple(self.passengers)))
