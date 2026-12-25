from copy import deepcopy
from inspect import signature
from operator import attrgetter


class ValueObject:
    """
    An object that is compared, hashed and copied by the attributes named after its constructor parameters. Those in
    `_special` need a subclass `_value` to take part in comparison and hashing.
    """
    _special = ()

    def __init_subclass__(cls):
        fields = [name.rstrip('_') for name in signature(cls).parameters]
        cls._all_fields = attrgetter(*fields)
        cls._plain_fields = attrgetter(*(name for name in fields if name not in cls._special))

    def _value(self):
        return self._plain_fields(self)

    def __eq__(self, other):
        # equal attributes are the common case and the fastest to check
        return type(other) is type(self) and (self.__dict__ == other.__dict__ or self._value() == other._value())

    def __hash__(self):
        return hash(self._value())

    def __copy__(self):
        return self.__class__(*self._all_fields(self))

    def __deepcopy__(self, memo):
        copy_ = memo[id(self)] = self.__class__(*[[deepcopy(item, memo) for item in value]
                                                  if type(value) is list else value
                                                  for value in self._all_fields(self)])

        return copy_
