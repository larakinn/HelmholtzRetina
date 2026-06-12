"""Tiny name -> class registry used by preprocessing, splits, and methods.

Usage:
    from src.registry import Registry

    PREPROCESSORS = Registry("preprocessor")

    @PREPROCESSORS.register("ben_graham")
    class BenGraham(Preprocessor):
        ...

    cls = PREPROCESSORS.get("ben_graham")
    instance = cls(**config)
"""
from __future__ import annotations

from typing import Callable, Dict, Type, TypeVar

T = TypeVar("T")


class Registry:
    def __init__(self, kind: str):
        self.kind = kind
        self._items: Dict[str, Type] = {}

    def register(self, name: str) -> Callable[[Type[T]], Type[T]]:
        def _wrap(cls: Type[T]) -> Type[T]:
            if name in self._items:
                raise KeyError(f"{self.kind} '{name}' already registered")
            self._items[name] = cls
            return cls
        return _wrap

    def get(self, name: str) -> Type:
        if name not in self._items:
            raise KeyError(
                f"Unknown {self.kind} '{name}'. "
                f"Registered: {sorted(self._items)}"
            )
        return self._items[name]

    def available(self) -> list[str]:
        return sorted(self._items)
