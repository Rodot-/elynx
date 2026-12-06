"""elynx_data: turn finished elynx datasets into training, validation and test data.

Reads datasets and never changes them. Does not import ``elynx`` (which changes thread and cache
settings).
"""

__version__ = "0.1.0"

from elynx_data.balance import Balance, class_weights  # noqa: E402
from elynx_data.catalog import Catalog  # noqa: E402
from elynx_data.checks import shortcut_check  # noqa: E402
from elynx_data.classmap import ClassMap  # noqa: E402
from elynx_data.export import export  # noqa: E402
from elynx_data.prepare import Prepare  # noqa: E402
from elynx_data.reader import ExportReader  # noqa: E402
from elynx_data.splits import Split, split_surveys  # noqa: E402

_TORCH = {
    "make_loader",
    "leave_out",
    "cross_survey",
    "LightCurveDataset",
    "BatchSampler",
    "Loader",
    "multi_view_loader",
    "MultiViewLoader",
    "to_device",
}


def __getattr__(name):  # PyTorch is imported only when a loader is asked for
    if name in _TORCH:
        from elynx_data import torch_data

        return getattr(torch_data, name)
    raise AttributeError(f"module 'elynx_data' has no attribute {name!r}")


__all__ = [
    "Balance",
    "BatchSampler",
    "Catalog",
    "ClassMap",
    "ExportReader",
    "LightCurveDataset",
    "Loader",
    "Prepare",
    "Split",
    "class_weights",
    "cross_survey",
    "export",
    "leave_out",
    "make_loader",
    "multi_view_loader",
    "shortcut_check",
    "split_surveys",
    "to_device",
    "__version__",
]
