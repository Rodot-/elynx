"""elynx_data: turn finished elynx datasets into training, validation and test data.

Reads datasets and never changes them. Does not import ``elynx`` (which changes thread and cache settings).
"""

__version__ = "0.1.0"

from elynx_data.catalog import Catalog  # noqa: E402
from elynx_data.checks import shortcut_check  # noqa: E402
from elynx_data.classmap import ClassMap  # noqa: E402
from elynx_data.export import export  # noqa: E402
from elynx_data.prepare import Prepare  # noqa: E402
from elynx_data.reader import ExportReader  # noqa: E402
from elynx_data.splits import Split  # noqa: E402

__all__ = ["Catalog", "ClassMap", "ExportReader", "Prepare", "Split", "export", "shortcut_check", "__version__"]
