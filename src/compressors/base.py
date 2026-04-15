from abc import ABC, abstractmethod


class BaseCompressor(ABC):
    @abstractmethod
    def compress(self, question: str, context: str) -> dict:
        raise NotImplementedError