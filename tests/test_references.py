"""docs/references.bib and docs/references.md describe the same references."""

import re
from pathlib import Path
from urllib.parse import unquote

DOCS = Path(__file__).resolve().parents[1] / "docs"


def _md_entries() -> dict[str, str]:
    text = (DOCS / "references.md").read_text()
    parts = re.split(r"\n(?=\(ref-[^)]+\)=\n)", text)
    out = {}
    for p in parts:
        m = re.match(r"\(ref-([^)]+)\)=\n", p)
        if m:
            out[m.group(1)] = p
    return out


def _bib_entries() -> dict[str, str]:
    text = (DOCS / "references.bib").read_text()
    return {
        m.group(1).strip(): m.group(0)
        for m in re.finditer(r"(?ms)^@\w+\{([^,]+),.*?^\}\s*$", text)
    }


def _field(entry: str, name: str) -> str | None:
    m = re.search(rf"^\s*{name}\s*=\s*[{{\"](.+?)[}}\"],?\s*$", entry, re.M | re.I)
    return m.group(1).strip("{}").lower() if m else None


def test_every_reference_has_one_bib_entry():
    md, bib = _md_entries(), _bib_entries()
    assert sorted(md) == sorted(bib), (
        f"only on references.md: {sorted(set(md) - set(bib))}; "
        f"only in references.bib: {sorted(set(bib) - set(md))}"
    )


def test_bib_entries_are_the_papers_the_page_links():
    md, bib = _md_entries(), _bib_entries()
    wrong = []
    for key, text in md.items():
        entry = bib[key]
        dois = [d.lower().rstrip(".") for d in re.findall(r"doi\.org/(10\.[^\s)\]]+)", text)]
        arx = re.findall(r"arxiv\.org/abs/([0-9.]+|[a-z-]+/\d+)", text)
        codes = [unquote(c) for c in re.findall(r"adsabs\.harvard\.edu/abs/([^/\s)\]]+)", text)]
        bdoi, beprint = _field(entry, "doi"), _field(entry, "eprint")
        code = re.search(
            r"% ADS bibcode: (\S+)\n@\w+\{" + re.escape(key) + ",",
            (DOCS / "references.bib").read_text(),
        )
        ok = (
            (bdoi and bdoi in dois)
            or (beprint and any(beprint.endswith(a.lower().rstrip(".")) for a in arx))
            or (code and code.group(1) in codes)
            or not (dois or arx or codes)  # no identifier on the page (software, data)
        )
        if not ok:
            wrong.append(key)
    assert wrong == [], f"bib entry doesn't match the page's DOI, arXiv id or ADS link: {wrong}"
