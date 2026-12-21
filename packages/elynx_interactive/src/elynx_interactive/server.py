"""The dashboard's web server: a local HTTP API plus the pages in ``static/``.

Every page action is an API call, so the same API serves the browser now and assistants later
(step 6 of #144). The server listens on localhost only and needs a token (like Jupyter): the URL
printed at start carries it once, then a cookie holds it.
"""

from __future__ import annotations

import asyncio
import json
import secrets
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    PlainTextResponse,
    Response,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles

from . import bench, codegen, data, live, registry

STATIC = Path(__file__).parent / "static"
COOKIE = "elynx_ui_token"
LIVE_SECONDS = 2.0  # how often the live channel looks at the run registry


def _sse(kind: str, payload: object) -> str:
    return f"event: {kind}\ndata: {json.dumps(payload, default=str)}\n\n"


def create_app(
    datasets: list[str | Path] | None = None,
    token: str | None = None,
    benchmarks: list[str | Path] | None = None,
) -> FastAPI:
    """Make the dashboard app.

    Parameters
    ----------
    datasets : list of str or Path, optional
        Dataset folders to open at start. Without any, the page asks with a folder picker that
        starts at ``$ELYNX_OUTPUT_DIR``.
    token : str, optional
        Access token (default: a new random one, in ``app.state.token``).
    benchmarks : list of str or Path, optional
        Benchmark folders (``elynx bench`` output) to open at start.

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
    app.state.benchmarks = [bench.BenchFolder(p) for p in benchmarks or []]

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
            "bench_views": registry.bench_views(),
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

    # ------------------------------------------------------------------------ benchmarks
    def bf(i: int) -> bench.BenchFolder:
        try:
            return app.state.benchmarks[i]
        except IndexError:
            raise HTTPException(404, f"no benchmark folder {i}") from None

    def bench_rows(i: int, test: str, table: str) -> list[dict]:
        try:
            return bf(i).rows(test, table)
        except KeyError as e:
            raise HTTPException(404, str(e)) from e

    @app.get("/api/benchmarks")
    def benchmarks_list() -> list[dict]:
        """The open benchmark folders."""
        return [
            {"id": i, "name": b.name, "path": str(b.path), "tests": len(b.tests())}
            for i, b in enumerate(app.state.benchmarks)
        ]

    @app.post("/api/benchmarks")
    def benchmarks_open(body: dict) -> dict:
        """Open a benchmark folder (read-only). Opening one already open returns it."""
        p = Path(str(body.get("path", ""))).expanduser().resolve()
        for i, b in enumerate(app.state.benchmarks):
            if b.path == p:
                return {"id": i, "name": b.name}
        try:
            b = bench.BenchFolder(p)
        except FileNotFoundError as e:
            raise HTTPException(400, str(e)) from e
        app.state.benchmarks.append(b)
        return {"id": len(app.state.benchmarks) - 1, "name": b.name}

    @app.get("/api/benchmarks/{i}/summary")
    def bench_summary(i: int) -> dict:
        """Every test in the folder: when it ran, code version, datasets, tables."""
        return bf(i).summary()

    @app.get("/api/benchmarks/{i}/tests/{test}")
    def bench_test(i: int, test: str) -> dict:
        """One test: provenance, tables (labels and metrics), figures, report, custom views."""
        try:
            out = bf(i).test(test)
        except KeyError as e:
            raise HTTPException(404, str(e)) from e
        out["views"] = registry.bench_views(test)
        return out

    @app.get("/api/benchmarks/{i}/tests/{test}/tables/{table}/rows")
    def bench_table_rows(i: int, test: str, table: str) -> list[dict]:
        """A table's rows, as stored."""
        return bench_rows(i, test, table)

    @app.post("/api/benchmarks/{i}/tests/{test}/tables/{table}/aggregate")
    def bench_aggregate(i: int, test: str, table: str, view: dict) -> list[dict]:
        """Mean, lowest and highest of ``metric`` per ``group`` and ``color``, after ``fixed``."""
        rows = bench_rows(i, test, table)
        if not view.get("metric"):
            raise HTTPException(400, "give a metric")
        return bench.aggregate(
            rows, view["metric"], view.get("group"), view.get("color"), view.get("fixed")
        )

    @app.post("/api/benchmarks/{i}/tests/{test}/tables/{table}/latex")
    def bench_latex(i: int, test: str, table: str, view: dict) -> PlainTextResponse:
        """The aggregated table as a LaTeX tabular (the page copies it; no file is written)."""
        cells = bench_aggregate(i, test, table, view)
        return PlainTextResponse(
            bench.latex_table(cells, view["metric"], view.get("group"), view.get("color"))
        )

    @app.post("/api/benchmarks/{i}/tests/{test}/tables/{table}/code")
    def bench_code(i: int, test: str, table: str, view: dict) -> Response:
        """Python (pandas) that makes the same table from results.json ("copy as code")."""
        bench_rows(i, test, table)
        path = bf(i).file(test, "results.json")
        return Response(bench.table_code(path, table, view), media_type="text/x-python")

    @app.get("/api/benchmarks/{i}/tests/{test}/files/{name:path}")
    def bench_file(i: int, test: str, name: str) -> FileResponse:
        """A figure or the report of a test (only files inside the test's folder)."""
        try:
            return FileResponse(bf(i).file(test, name))
        except KeyError as e:
            raise HTTPException(404, str(e)) from e

    # ------------------------------------------------------------------------ runs (live)
    @app.get("/api/runs")
    def runs_list() -> dict:
        """Every run in the run registry on this machine, newest first."""
        import socket

        return {
            "host": socket.gethostname(),
            "registry": str(live.registry_folder()),
            "runs": live.list_runs(),
        }

    @app.get("/api/runs/{run_id}")
    def run_detail(run_id: str) -> dict:
        """One run: record, state, progress, events, resources and the commands to copy."""
        try:
            return live.detail(run_id)
        except KeyError as e:
            raise HTTPException(404, str(e)) from e

    @app.get("/api/runs/{run_id}/log")
    def run_log(run_id: str, offset: int | None = None) -> dict:
        """Log text since ``offset`` (bytes), or the end of the log."""
        try:
            return live.log_tail(run_id, offset)
        except KeyError as e:
            raise HTTPException(404, str(e)) from e

    @app.get("/api/live")
    async def live_stream(
        request: Request, run: str | None = None, offset: int | None = None, once: bool = False
    ) -> StreamingResponse:
        """Server-Sent Events: the run list and, for ``run``, its details and new log text.

        Events: ``runs`` (the list, when it changes), ``run`` (its details, when they
        change), ``log`` (new log text) and ``error``. ``once`` sends one round, for tests.
        """

        async def stream() -> AsyncIterator[str]:
            seen_runs = seen_run = None
            off = offset
            watched = run
            while True:
                lst = await asyncio.to_thread(live.list_runs)
                fp = live.fingerprint(lst)
                if fp != seen_runs:
                    seen_runs = fp
                    yield _sse("runs", lst)
                if watched:
                    try:
                        d = await asyncio.to_thread(live.detail, watched)
                        lg = await asyncio.to_thread(live.log_tail, watched, off)
                    except KeyError as e:
                        yield _sse("error", {"detail": str(e)})
                        watched = None
                    else:
                        fp = live.fingerprint(d)
                        if fp != seen_run:
                            seen_run = fp
                            yield _sse("run", d)
                        if lg["text"] or off is None:
                            yield _sse("log", lg)
                        off = lg["offset"]
                if once:
                    return
                yield ": still here\n\n"  # a comment line keeps proxies from closing the stream
                await asyncio.sleep(LIVE_SECONDS)
                if await request.is_disconnected():
                    return

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
