from abc import ABC , abstractmethod

class BaseChunk(ABC):
    @abstractmethod
    def create(self):
        pass 