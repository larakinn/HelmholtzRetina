"""Split registry."""
from src.registry import Registry

SPLITTERS = Registry("splitter")

from src.splits import patient_stratified  # noqa: F401,E402
