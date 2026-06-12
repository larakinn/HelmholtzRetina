"""Method registry. Importing this registers the methods.

Heavy methods (anomalib) are imported lazily inside their own modules so the
framework can run without anomalib installed.
"""
from src.registry import Registry

METHODS = Registry("method")

# Always-available methods.
from src.methods.classification import torchvision_classifier  # noqa: F401,E402

# Lazily-imported methods — try, ignore ImportError.
try:
    from src.methods.anomaly import patchcore  # noqa: F401
except ImportError:
    pass

try:
    from src.methods.anomaly import padim  # noqa: F401
except ImportError:
    pass
