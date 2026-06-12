"""Preprocessing registry. Importing this module registers all preprocessors."""
from src.registry import Registry

PREPROCESSORS = Registry("preprocessor")

# Side-effect imports register each class.
from src.preprocessing import crop_resize, ben_graham, retina_normalize  # noqa: F401,E402
