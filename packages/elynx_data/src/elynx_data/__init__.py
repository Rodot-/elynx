"""elynx_data: turn finished elynx datasets into training, validation and test data.

Reads datasets and never changes them. Does not import ``elynx`` (which changes thread and cache settings).
"""

from elynx_data.catalog import Catalog
from elynx_data.classmap import ClassMap
from elynx_data.splits import Split

__version__ = "0.1.0"

__all__ = ["Catalog", "ClassMap", "Split", "__version__"]
