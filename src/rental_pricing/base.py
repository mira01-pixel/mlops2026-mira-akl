from abc import ABC, abstractmethod


class Stage(ABC):
    """Every pipeline stage must have a run() method."""

    @abstractmethod
    def run(self, *args, **kwargs):
        ...