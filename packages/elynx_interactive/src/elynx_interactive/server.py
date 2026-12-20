"""The dashboard's web server: a local HTTP API plus the pages in ``static/``.

Every page action is an API call, so the same API serves the browser now and assistants later
(step 6 of #144). The server listens on localhost only and needs a token (like Jupyter): the URL
printed at start carries it once, then a cookie holds it.
"""

from __future__ import annotations

import secrets
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from . import codegen, data, registry

STATIC = Path(__file__).parent / "static"
COOKIE = "elynx_ui_token"


def create_app(datasets: list[str | Path] | None = None, token: str | None = None) -> FastAPI:
    """Make the dashboard app.

    Parameters
    ----------
    datasets : list of str or Path, optional
        Dataset folders to open at start. Without any, the page asks with a folder picker that
        starts at ``$ELYNX_OUTPUT_DIR``.
    token : str, optional
        Access token (default: a new random one, in ``app.state.token``).

    Returns
    -------
    fastapi.FastAPI
    """
    import elynx_interactive

    app = FastAPI(
        title="elynx dashboard",
        version=elynx_interactive.__version__,
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    app.state.token = token or secrets.token_urlsafe(24)
    app.state.datasets = []
    for p in datasets or []:
        app.state.datasets.append(data.Dataset(p))

    @app.middleware("http")
    async def check_token(request: Request, call_next: Any) -> Any:
        path = request.url.path
        if path.startswith("/static/") or path == "/favicon.ico":
            return await call_next(request)
        given = (
            request.query_params.get("token")
            or request.cookies.get(COOKIE)
            or request.headers.get("x-elynx-token")
        )
        if not given or not secrets.compare_digest(given, app.state.token):
            return JSONResponse(
                {
                    "detail": "missing or wrong token: open the URL elynx ui "
                    "printed (it ends in ?token=...)"
                },
                status_code=401,
            )
        response = await call_next(request)
        if request.query_params.get("token"):
            response.set_cookie(COOKIE, app.state.token, httponly=True, samesite="strict")
        return response

    def ds(i: int) -> data.Dataset:
        try:
            return app.state.datasets[i]
        except IndexError:
            raise HTTPException(404, f"no dataset {i}") from None

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/api/info")
    def info() -> dict:
        """Versions, pages and permissions (read-only in this step)."""
        import elynx

        return {
            "elynx_version": elynx.__version__,
            "ui_version": elynx_interactive.__version__,
            "pages": registry.pages(),
            "exporters": registry.exporters(),
            "read_only": True,
        }

    @app.get("/api/browse")
    def browse(path: str | None = None) -> dict:
        """Sub-folders of a folder, for the folder picker (starts at ``$ELYNX_OUTPUT_DIR``)."""
        try:
            return data.browse(path)
        except (FileNotFoundError, PermissionError) as e:
            raise HTTPException(404, str(e)) from e

    @app.get("/api/datasets")
    def datasets_list() -> list[dict]:
        """The open datasets (short facts)."""
        return [
            {"id": i, "name": d.name, "path": str(d.path), "models": len(d.models)}
            for i, d in enumerate(app.state.datasets)
        ]

    @app.post("/api/datasets")
    def datasets_open(body: dict) -> dict:
        """Open a dataset folder (read-only). Opening one already open returns it."""
        p = Path(str(body.get("path", ""))).expanduser().resolve()
        for i, d in enumerate(app.state.datasets):
            if d.path == p:
                return {"id": i, "name": d.name}
        try:
            d = data.Dataset(p)
        except FileNotFoundError as e:
            raise HTTPException(400, str(e)) from e
        app.state.datasets.append(d)
        return {"id": len(app.state.datasets) - 1, "name": d.name}

    @app.get("/api/datasets/{i}/summary")
    def summary(i: int) -> dict:
        return ds(i).summary()

    @app.get("/api/datasets/{i}/columns")
    def columns(i: int) -> list[dict]:
        return ds(i).columns()

    @app.post("/api/datasets/{i}/points")
    def points(i: int, body: dict) -> dict:
        """Scatter-plot points for a view: ``x``, ``y``, ``color``, ``filters``, ``max_points``."""
        try:
            return ds(i).points(
                body.get("x", "SKY"),
                body.get("y"),
                body.get("color", "MODEL"),
                body.get("filters"),
                int(body.get("max_points", 200_000)),
            )
        except KeyError as e:
            raise HTTPException(400, str(e)) from e

    @app.get("/api/datasets/{i}/objects/{snid}")
    def obj(i: int, snid: str) -> dict:
        try:
            return ds(i).object(snid)
        except KeyError as e:
            raise HTTPException(404, str(e)) from e

    @app.get("/api/datasets/{i}/objects/{snid}/host_images")
    def host_images(i: int, snid: str, survey: str, source: str = "hst") -> dict:
        try:
            return ds(i).host_images(snid, survey, source)
        except (KeyError, FileNotFoundError) as e:
            raise HTTPException(404, str(e)) from e

    @app.get("/api/datasets/{i}/recipe")
    def recipe(i: int) -> dict:
        return ds(i).recipe()

    @app.post("/api/datasets/{i}/code")
    def code(i: int, view: dict) -> Response:
        """Python that reproduces a view with ``elynx_data`` ("copy as code")."""
        return Response(codegen.view_code(ds(i).path, view), media_type="text/x-python")

    @app.post("/api/datasets/{i}/export_commands")
    def export_commands(i: int, body: dict) -> list[dict]:
        """The commands that would export a selection (copy them; starting them is step 5)."""
        return registry.export_commands(ds(i).path, body.get("ids_file", "selection_ids.txt"))

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
