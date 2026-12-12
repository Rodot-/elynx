"""Open an elynx dozynki export with dozynki's own code, with every network call blocked.

Usage: python -I dozynki_check.py DOZYNKI_REPO DOZYNKI_SQLITE

Run by tests/test_dozynki.py when DOZYNKI_REPO points at a dozynki checkout. Packages dozynki
imports at module level but never calls for cached objects (python-dotenv, alerce) are replaced
by empty stand-ins, so no extra installs are needed.
"""

import os
import shutil
import socket
import sys
import tempfile
import types


class NetworkCallError(Exception):
    """Raised when dozynki tries to reach any server."""


def _no_net(*args, **kwargs):
    raise NetworkCallError("network call")


def main(repo: str, db_file: str) -> None:
    work = tempfile.mkdtemp()
    shutil.copy(db_file, os.path.join(work, "dozynki.sqlite"))
    os.environ["DOZYNKI_DATA_DIR"] = work
    socket.create_connection = _no_net
    socket.socket.connect = lambda self, *a: _no_net()
    dotenv = types.ModuleType("dotenv")
    dotenv.load_dotenv = lambda *a, **k: None
    core = types.ModuleType("alerce.core")
    core.Alerce = lambda *a, **k: None
    sys.modules.update(
        {"dotenv": dotenv, "alerce": types.ModuleType("alerce"), "alerce.core": core}
    )
    sys.path.insert(0, repo)
    from dozynki import assemble, db, details

    ids = [r["object_id"] for r in db.query("SELECT object_id FROM queue")]
    print("queue:", len(ids), "pending:", db.count_pending("anonymous"))
    for oid in ids:
        raw = assemble.load(oid)  # would ask every broker if an entry were missing
        raw = assemble.with_profile(oid, raw, "anonymous")
        ev, op = assemble.evidence(oid, raw), assemble.opinions(raw)
        assemble.skybot(oid)
        n_lsst = sum(p["survey"] == "lsst" for p in ev["points"])
        n_ztf = sum(p["survey"] == "ztf" for p in ev["points"])
        n_cut = sum(bool(v) for v in ev["thumbs"].values())
        cls = op["alerce"]["lsst"]["elynx_class"]["top"]
        broad = op["alerce"]["lsst"]["elynx_broad_class"]["top"]
        host = details.hosts(oid)
        ddlr = host[0]["d_dlr"] if host else None
        print(f"{oid}: lsst {n_lsst} ztf {n_ztf} points; cutouts {n_cut}; {cls} ({broad})", ddlr)
    print("no network calls made")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
