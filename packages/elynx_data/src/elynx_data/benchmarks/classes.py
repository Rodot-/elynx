"""The elynx <-> ELAsTiCC class map used by the benchmarks (``class_map.yaml``)."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import yaml


@dataclass(frozen=True)
class BenchClassMap:
    """Shared classes, broad groups and open-set classes.

    Attributes
    ----------
    shared : dict
        elynx class -> list of ELAsTiCC classes made with the same model.
    groups : dict
        group -> ``{"elynx": [...], "elasticc": [...]}``.
    open_set : list of str
        ELAsTiCC classes with no elynx counterpart.
    """

    shared: dict[str, list[str]]
    groups: dict[str, dict[str, list[str]]]
    open_set: list[str]

    @classmethod
    def load(cls, path: str | Path | None = None) -> BenchClassMap:
        """Read a class map file (default: the one shipped with the package).

        Parameters
        ----------
        path : str or Path, optional

        Returns
        -------
        BenchClassMap
        """
        if path is None:
            text = resources.files(__package__).joinpath("class_map.yaml").read_text()
        else:
            text = Path(path).read_text()
        d = yaml.safe_load(text)
        return cls(d["shared"], d["groups"], list(d.get("open_set", [])))

    def elasticc_to_elynx(self) -> dict[str, str]:
        """ELAsTiCC class -> shared elynx class.

        Returns
        -------
        dict
        """
        return {e: k for k, v in self.shared.items() for e in v}

    def group_of(self, side: str) -> dict[str, str]:
        """Class -> group, for one side.

        Parameters
        ----------
        side : {"elynx", "elasticc"}

        Returns
        -------
        dict
        """
        return {c: g for g, members in self.groups.items() for c in members[side]}
