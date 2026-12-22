"""The dashboard's web server: a local HTTP API plus the pages in ``static/``.

Every page action is an API call, so the same API serves the browser and assistants. The server
listens on localhost only and needs a token (like Jupyter): the URL printed at start carries it
once, then a cookie holds it. Assistants use a separate agent token (header
``X-Elynx-Agent-Token``); what they may do is set on the Settings page (``permissions``).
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

from . import bench, builder, codegen, data, latex, live, permissions, registry

STATIC = Path(__file__).parent / "static"
COOKIE = "elynx_ui_token"
LIVE_SECONDS = 2.0  # how often the live channel looks at the run registry


def _sse(kind: str, payload: object) -> str:
    return f"event: {kind}\ndata: {json.dumps(payload, default=str)}\n\n"


def create_app(
    datasets: list[str | Path] | None = None,
    token: str | None = None,
    agent_token: str | None = None,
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
    app.state.agent_token = agent_token or secrets.token_urlsafe(24)
    # messages for open pages (view changes by assistants, refusals), sent over /api/live
    app.state.bus = {"seq": 0, "items": []}
    app.state.view_current = None  # the view the page last reported

    def publish(kind: str, payload: dict) -> None:
        bus = app.state.bus
        bus["seq"] += 1
        bus["items"] = [*bus["items"][-49:], (bus["seq"], kind, payload)]

    def is_agent(request: Request) -> bool:
        return getattr(request.state, "role", "user") == "agent"

    def guard(request: Request, key: str, summary: str = "") -> None:
        """Refuse an assistant's request unless ``key`` is allowed (the user is never limited)."""
        if not is_agent(request):
            return
        route = f"{request.method} {request.url.path}"
        if permissions.allowed(key):
            permissions.log(route, key, "allowed", summary)
            return
        permissions.log(route, key, "refused", summary)
        body = permissions.refusal(key)
        publish("notice", {"kind": "refused", "permission": key,
                           "title": permissions.TITLES[key], "text": body["ask"]})  # fmt: skip
        raise HTTPException(403, body["detail"], headers={"X-Elynx-Permission": key})

    def user_only(request: Request, what: str) -> None:
        if is_agent(request):
            permissions.log(f"{request.method} {request.url.path}", None, "refused", what)
            raise HTTPException(403, f"permission denied: {what} is for the user only")

    app.state.datasets = []
    for p in datasets or []:
        app.state.datasets.append(data.Dataset(p))
    app.state.benchmarks = [bench.BenchFolder(p) for p in benchmarks or []]

    @app.middleware("http")
    async def check_token(request: Request, call_next: Any) -> Any:
        path = request.url.path
        if path.startswith("/static/") or path == "/favicon.ico":
            return await call_next(request)
        agent = request.headers.get(permissions.AGENT_HEADER)
        if agent:
            if not secrets.compare_digest(agent, app.state.agent_token):
                return JSONResponse(
                    {"detail": "wrong agent token: read the file elynx ui wrote (agent.json)"},
                    status_code=401,
                )
            request.state.role = "agent"
            if request.method != "GET" and path.startswith("/api/"):
                permissions.log(f"{request.method} {path}", None, "request")
            return await call_next(request)
        request.state.role = "user"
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
    def info(request: Request) -> dict:
        """Versions, pages and permissions.

        ``read_only`` is about data: the pages never change a dataset or benchmark folder. Runs
        are started only from the New run and Runs pages, after a confirmation (step 5).
        """
        import elynx

        return {
            "elynx_version": elynx.__version__,
            "ui_version": elynx_interactive.__version__,
            "pages": registry.pages(),
            "exporters": registry.exporters(),
            "bench_views": registry.bench_views(),
            "read_only": True,
            "starts_runs": True,
            "agent": is_agent(request),
        }

    @app.get("/api/browse")
    def browse(path: str | None = None, missing_ok: bool = False) -> dict:
        """Sub-folders of a folder, for the folder picker (starts at ``$ELYNX_OUTPUT_DIR``).

        With ``missing_ok``, a folder that doesn't exist yet (an export makes it) lists its
        nearest existing parent's sub-folders, keeps ``path`` and says ``missing: true``.
        """
        try:
            if missing_ok and path and not Path(path).expanduser().is_dir():
                probe = Path(path).expanduser().resolve()
                while not probe.is_dir() and probe != probe.parent:
                    probe = probe.parent
                return {**data.browse(str(probe)), "path": str(Path(path).expanduser()),
                        "parent": str(probe), "missing": True}  # fmt: skip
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
        from elynx import settings

        try:
            return ds(i).points(
                body.get("x", "SKY"),
                body.get("y"),
                body.get("color", "MODEL"),
                body.get("filters"),
                int(body.get("max_points", 200_000)),
                computed=body.get("computed"),
                max_faded=int(settings.get("ui.max_faded_points")),
            )
        except (KeyError, ValueError) as e:
            raise HTTPException(400, str(e)) from e

    @app.post("/api/datasets/{i}/ids")
    def view_ids(i: int, body: dict) -> dict:
        """Ids of every object a view shows (all of them, not the plotted sample)."""
        try:
            snids = ds(i).ids(body)
        except (KeyError, ValueError) as e:
            raise HTTPException(400, str(e)) from e
        return {"snids": snids, "n": len(snids)}

    @app.get("/api/explorer/operators")
    def explorer_operators() -> list[dict]:
        """The operators for computed columns."""
        from .viewdata import operators

        return operators()

    @app.post("/api/explorer/computed")
    def explorer_computed(body: dict) -> list[dict]:
        """Check computed columns and describe them like HEAD columns (for the page's menus)."""
        from .viewdata import View

        try:
            return View(ds(int(body.get("dataset", 0))), body).columns()
        except (KeyError, ValueError) as e:
            raise HTTPException(400, str(e)) from e

    @app.get("/api/settings/ui")
    def ui_settings() -> dict:
        """The dashboard's own settings (for now: hide missing values automatically)."""
        from elynx import settings

        return {
            "auto_filter_missing": bool(settings.get("ui.auto_filter_missing")),
            "max_faded_points": int(settings.get("ui.max_faded_points")),
        }

    @app.put("/api/settings/ui")
    def ui_settings_set(body: dict, request: Request) -> dict:
        """Change the dashboard's settings: ``{"auto_filter_missing": false}``. Browser only."""
        from elynx import settings

        user_only(request, "changing settings")
        try:
            if "auto_filter_missing" in body:
                settings.set_value("ui.auto_filter_missing", bool(body["auto_filter_missing"]))
            if "max_faded_points" in body:
                settings.set_value("ui.max_faded_points", int(body["max_faded_points"]))
        except (TypeError, ValueError) as e:
            raise HTTPException(400, str(e)) from e
        return ui_settings()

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
        d = ds(i)
        text = [c["name"] for c in d.columns() if c["type"] == "text"]
        return Response(codegen.view_code(d.path, view, text), media_type="text/x-python")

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

    @app.post("/api/benchmarks/{i}/tests/{test}/predictions")
    def bench_predictions(i: int, test: str, body: dict) -> dict:
        """Test objects of one setting (``fixed``), for example one confusion-matrix cell."""
        try:
            return bf(i).predictions(test, body.get("fixed"), int(body.get("limit", 500)))
        except KeyError as e:
            raise HTTPException(404, str(e)) from e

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

    # ------------------------------------------------------------- run controls (step 5)
    @app.post("/api/runs/{run_id}/cancel")
    def run_cancel(run_id: str, body: dict, request: Request) -> dict:
        """Stop a run: ``{"mode": "now" | "after_step"}`` (the page asks first)."""
        from elynx import runs

        guard(request, "cancel_resume", f"cancel {run_id}")
        mode = body.get("mode", "now")
        if mode not in ("now", "after_step"):
            raise HTTPException(400, "mode must be now or after_step")
        try:
            r = runs.get(run_id)
        except KeyError as e:
            raise HTTPException(404, str(e)) from e
        return {"message": runs.cancel(r, mode=mode, wait=10.0)}

    @app.post("/api/runs/{run_id}/resume")
    def run_resume(run_id: str, body: dict, request: Request) -> dict:
        """Start a run again where it stopped, with ``{"caps": {memory, cpus, nice}}``."""
        from elynx import runs

        guard(request, "cancel_resume", f"resume {run_id}")
        try:
            r = runs.get(run_id)
            argv = runs.resume_argv(r)
        except KeyError as e:
            raise HTTPException(404, str(e)) from e
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        if r.state() in ("running", "stopping", "starting", "unresponsive"):
            raise HTTPException(409, f"run {r.id} is still {r.state()}")
        caps = body.get("caps") or {}
        new = runs.start(argv, memory=caps.get("memory") or None,
                         cpus=float(caps["cpus"]) if caps.get("cpus") else None,
                         nice=int(caps.get("nice", 10)))  # fmt: skip
        return {"run_id": new.id, "command": "elynx " + " ".join(argv)}

    # ------------------------------------------------------------------ run builder (step 5)
    @app.get("/api/builder/info")
    def builder_info() -> dict:
        """Settings list, start points, commands, default caps and folders."""
        import elynx
        from elynx import estimate, schema

        return {
            "groups": schema.groups(),
            "settings": schema.settings(),
            "sources": builder.sources(app.state.datasets),
            "commands": builder.launchable(),
            "caps": estimate.half_machine(),
            "run_files_dir": str(builder.run_files_dir()),
            "output_dir": str(elynx.OUTPUT_DIR),
        }

    @app.get("/api/builder/commands/{name}")
    def builder_command(name: str) -> dict:
        """A command's options, for its form (``bench classify`` as ``bench%20classify``)."""
        try:
            return builder.command_form(name)
        except KeyError as e:
            raise HTTPException(404, str(e)) from e

    @app.post("/api/builder/load")
    def builder_load(body: dict) -> dict:
        """A start point's settings: ``{"kind", "path"}`` from the sources list."""
        known = {(s["kind"], s["path"]) for s in builder.sources(app.state.datasets)}
        key = (body.get("kind", ""), body.get("path", ""))
        if key not in known:
            raise HTTPException(404, "not one of the listed start points")
        config = builder.load_source(*key)
        return {"config": config, "form": builder.to_form(config)}

    @app.post("/api/builder/check")
    def builder_check(body: dict) -> dict:
        """Mistakes, YAML text, changes and estimates for ``{"form", "start", "jobs"}``.

        ``form`` holds the form's text fields (``{dotted key: text}``); ``config`` (settings) can
        be sent instead.
        """
        config, problems = builder.from_form(body.get("form") or {})
        if body.get("config"):
            config = body["config"]
        jobs = body.get("jobs")
        out = builder.check(config, body.get("start") or {}, int(jobs) if jobs else None)
        out["problems"] = problems + out["problems"]
        out["config"] = config
        return out

    @app.post("/api/builder/save")
    def builder_save(body: dict, request: Request) -> dict:
        """Write a run file: ``{"form", "name", "folder", "overwrite"}``.

        Returns ``{"path"}``, or ``{"exists": true, "detail"}`` without writing when the file
        exists and ``overwrite`` isn't set (the page then asks).
        """
        name = str(body.get("name", ""))
        guard(request, "edit_run_files", f"save run file {name}")
        if body.get("overwrite"):
            guard(request, "delete_overwrite", f"replace run file {name}")
        config, problems = builder.from_form(body.get("form") or {})
        if body.get("config"):
            config = body["config"]
        if problems:
            raise HTTPException(400, "; ".join(problems))
        try:
            path = builder.save(
                config, str(body.get("name", "")), body.get("folder") or None,
                bool(body.get("overwrite")),
            )  # fmt: skip
        except FileExistsError as e:
            return {"exists": True, "detail": str(e)}
        except (ValueError, OSError) as e:
            raise HTTPException(400, str(e)) from e
        return {"path": path}

    @app.post("/api/launch/preview")
    def launch_preview(body: dict) -> dict:
        """The exact command, estimates and resource warnings, without starting anything."""
        try:
            return builder.preview(body.get("command", ""), body.get("values") or {},
                                   body.get("caps") or {})  # fmt: skip
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    @app.post("/api/launch")
    def launch(body: dict, request: Request) -> dict:
        """Start a command detached (after the page's confirmation)."""
        command = str(body.get("command", ""))
        key = "start_benchmark_runs" if command.startswith("bench") else "start_dataset_runs"
        guard(request, key, f"start {command}")
        if body.get("confirmed") is not True:
            raise HTTPException(400, "confirm first (send confirmed: true)")
        try:
            return builder.launch(body.get("command", ""), body.get("values") or {},
                                  body.get("caps") or {})  # fmt: skip
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    # ---------------------------------------------------------------- LaTeX exports (step 7a)
    app.state.exports = []  # folders written by this dashboard (the only ones it zips)

    def export_view(body: dict) -> dict:
        """The export's view with folder indices turned into paths."""
        view = dict(body.get("view") or {})
        if isinstance(view.get("dataset"), int):
            view["dataset"] = str(ds(view["dataset"]).path)
        if isinstance(view.get("benchmarks"), int):
            try:
                view["benchmarks"] = str(app.state.benchmarks[view["benchmarks"]].path)
            except IndexError:
                raise HTTPException(404, "no such benchmark folder") from None
        return view

    @app.get("/api/export/styles")
    def export_styles() -> dict:
        """Journal styles (installed or what to install), export kinds and the default folder."""
        import elynx

        return {
            "styles": latex.styles(),
            "kinds": latex.KINDS,
            "folder": str(Path(elynx.OUTPUT_DIR) / "exports" / "latex"),
        }

    @app.post("/api/export/preview")
    def export_preview(body: dict) -> dict:
        """What an export would contain, without writing: ``{view, style, siunitx}``."""
        try:
            ex = latex.make(export_view(body), body.get("style", "aastex"),
                            bool(body.get("siunitx")))  # fmt: skip
        except (ValueError, RuntimeError, FileNotFoundError, KeyError) as e:
            raise HTTPException(400, str(e)) from e
        files = []
        for name, d in ex.files.items():
            text = d if isinstance(d, str) else None
            files.append({"name": name, "bytes": len(d), "text": text[:4000] if text else None})
        return {"files": files, "notes": ex.notes, "inputs": ex.inputs}

    @app.post("/api/export")
    def export_write(body: dict, request: Request) -> dict:
        """Write an export: ``{view, style, siunitx, name, folder, overwrite, compile}``."""
        name = str(body.get("name") or "")
        guard(request, "latex_exports", f"LaTeX export {name}")
        if body.get("overwrite"):
            guard(request, "delete_overwrite", f"replace LaTeX export {name}")
        try:
            folder = latex.default_folder(name)  # checks the name
            if body.get("folder"):
                folder = Path(body["folder"]) / name
            ex = latex.make(export_view(body), body.get("style", "aastex"),
                            bool(body.get("siunitx")))  # fmt: skip
            out = latex.write(ex, folder, bool(body.get("overwrite")))
        except FileExistsError as e:
            return {"exists": True, "detail": str(e)}
        except (ValueError, RuntimeError, FileNotFoundError, KeyError, OSError) as e:
            raise HTTPException(400, str(e)) from e
        app.state.exports.append(str(out.resolve()))
        res: dict[str, Any] = {"folder": str(out), "files": sorted(ex.files), "notes": ex.notes,
                               "inputs": ex.inputs}  # fmt: skip
        if body.get("compile"):
            res["compiled"] = latex.compile_preview(out)
        return res

    @app.get("/api/export/zip")
    def export_zip(folder: str) -> Response:
        """A zip of a folder this dashboard exported (no other folders)."""
        import io
        import zipfile

        p = Path(folder).resolve()
        if str(p) not in app.state.exports or not p.is_dir():
            raise HTTPException(404, "not a folder exported by this dashboard")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(p.iterdir()):
                if f.is_file():
                    z.write(f, f"{p.name}/{f.name}")
        return Response(buf.getvalue(), media_type="application/zip", headers={
            "Content-Disposition": f'attachment; filename="{p.name}.zip"'})  # fmt: skip

    # --------------------------------------------------------- data exports (step 7b, #155)
    def data_export_plan(body: dict) -> dict:
        """The command, folder and checks of a data export, from the dialog's choices."""
        import shutil as _shutil

        import elynx
        from elynx import export_selection as xs

        d = ds(int(body.get("dataset", 0)))
        snids = body.get("snids")
        ids = [str(s) for s in snids] if snids is not None else None
        if ids is not None and not ids:
            raise HTTPException(400, "no objects chosen")
        formats = [str(f) for f in body.get("formats") or []]
        name = str(body.get("name") or "").strip()
        if not name or not all(c.isalnum() or c in "-_." for c in name) or name.startswith("."):
            raise HTTPException(400, "give a name of letters, digits, - _ or .")
        base = Path(body["folder"]).expanduser() if body.get("folder") else (
            Path(elynx.OUTPUT_DIR) / "exports" / "data")  # fmt: skip
        out = (base / name).resolve()
        try:
            plan = xs.steps(formats, ids is not None)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        if not plan:
            raise HTTPException(400, "choose at least one format")
        s = d.summary()
        argv = ["export-selection", str(d.path), "-o", str(out)]
        argv += [a for f in formats for a in ("--format", f)]
        if ids is not None:
            argv += ["--ids", str(out / "selection_ids.txt")]
        need = xs.estimate_bytes(s["size_bytes"], s["objects"], len(ids) if ids else None, plan)
        probe = out
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        free = _shutil.disk_usage(probe).free
        warnings = []
        if need > free:
            warnings.append(f"disk: needs about {need / 1e9:.1f} GB, but only "
                            f"{free / 1e9:.1f} GB is free at {probe}")  # fmt: skip
        missing = [f for f in plan if f != "subset" and not xs.available(f)]
        warnings += [
            f"{f}: not installed here (needs {xs.FORMATS[f]['install']})" for f in missing
        ]
        return {
            "argv": argv, "command": "elynx " + " ".join(argv), "folder": str(out), "ids": ids,
            "steps": plan, "objects": len(ids) if ids is not None else s["objects"],
            "disk_bytes": need, "free_bytes": free, "existing": xs.existing(out, plan),
            "warnings": warnings, "missing": missing,
        }  # fmt: skip

    @app.get("/api/exports/data/formats")
    def data_export_formats() -> dict:
        """The formats (and whether each is installed here) and the default folder."""
        import elynx
        from elynx import export_selection as xs

        return {
            "formats": [{"key": k, **{x: v[x] for x in ("title", "note", "install")},
                         "available": xs.available(k)} for k, v in xs.FORMATS.items()],
            "folder": str(Path(elynx.OUTPUT_DIR) / "exports" / "data"),
        }  # fmt: skip

    @app.post("/api/exports/data/preview")
    def data_export_preview(body: dict) -> dict:
        """What an export would do: command, folder, estimate, warnings, folders to replace."""
        p = data_export_plan(body)
        p.pop("ids")
        return p

    @app.post("/api/exports/data")
    def data_export_start(body: dict, request: Request) -> dict:
        """Start an export as a recorded run (after the page's confirmation)."""
        from elynx import runs

        p = data_export_plan(body)
        guard(request, "data_exports", f"export {p['folder']}")
        if p["existing"]:
            if not body.get("overwrite"):
                return {"exists": True, "existing": p["existing"], "folder": p["folder"]}
            guard(
                request, "delete_overwrite", f"replace {', '.join(p['existing'])} in {p['folder']}"
            )
        if p["missing"]:
            raise HTTPException(400, "; ".join(w for w in p["warnings"] if "not installed" in w))
        if body.get("confirmed") is not True:
            raise HTTPException(400, "confirm first (send confirmed: true)")
        argv = list(p["argv"]) + (["--overwrite"] if body.get("overwrite") else [])
        out = Path(p["folder"])
        if p["ids"] is not None:
            out.mkdir(parents=True, exist_ok=True)
            (out / "selection_ids.txt").write_text("\n".join(p["ids"]) + "\n")
        try:
            r = runs.start(argv, nice=10)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        return {"run_id": r.id, "command": "elynx " + " ".join(argv), "folder": p["folder"]}

    # ------------------------------------------------- table exports (#154 part 3, export panel)
    app.state.table_jobs = {}

    def table_export_plan(body: dict) -> dict:
        """Folder, spec and checks of a table export, from the dialog's choices."""
        import shutil as _shutil

        import elynx

        from . import tables

        i = int(body.get("dataset", 0))
        d = ds(i)
        name = str(body.get("name") or "").strip()
        if not name or not all(c.isalnum() or c in "-_." for c in name) or name.startswith("."):
            raise HTTPException(400, "give a name of letters, digits, - _ or .")
        base = Path(body["folder"]).expanduser() if body.get("folder") else (
            Path(elynx.OUTPUT_DIR) / "exports" / "tables")  # fmt: skip
        out = (base / name).resolve()
        formats = [str(f) for f in body.get("formats") or []]
        spec = {
            "dataset": str(d.path), "view": body.get("view") or {},
            "columns": [str(c) for c in body.get("columns") or []],
            "include_faded": bool(body.get("include_faded")),
            "missing_empty": bool(body.get("missing_empty")),
        }  # fmt: skip
        if not spec["columns"]:
            raise HTTPException(400, "choose at least one column")
        try:
            plan = tables.plan(d, spec, out, formats)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        probe = out
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        free = _shutil.disk_usage(probe).free
        if plan["bytes"] > free:
            plan["warnings"].append(f"disk: needs about {plan['bytes'] / 1e9:.1f} GB, but only "
                                    f"{free / 1e9:.1f} GB is free at {probe}")  # fmt: skip
        argv = ["export-table", str(out / "view.json"), "-o", str(out)]
        argv += [a for f in formats for a in ("-f", f)]
        return {**plan, "folder": str(out), "formats": formats, "spec": spec, "free_bytes": free,
                "argv": argv, "command": "elynx " + " ".join(argv)}  # fmt: skip

    @app.get("/api/exports/table/formats")
    def table_export_formats() -> dict:
        """The table formats and the default folder."""
        import elynx

        from . import tables

        return {
            "formats": [{"key": k, "file": v[0], "note": v[2]} for k, v in tables.FORMATS.items()],
            "folder": str(Path(elynx.OUTPUT_DIR) / "exports" / "tables"),
        }

    @app.post("/api/exports/table/preview")
    def table_export_preview(body: dict) -> dict:
        """What a table export would write: rows, size, warnings, files it would replace."""
        p = table_export_plan(body)
        p.pop("spec")
        return p

    @app.post("/api/exports/table")
    def table_export_start(body: dict, request: Request) -> dict:
        """Write a table export: directly (with progress) or, when large, as a recorded run."""
        import threading

        from elynx import runs

        from . import tables

        p = table_export_plan(body)
        guard(request, "data_exports", f"export a table to {p['folder']}")
        if p["existing"]:
            if not body.get("overwrite"):
                return {"exists": True, "existing": p["existing"], "folder": p["folder"]}
            guard(request, "delete_overwrite",
                  f"replace {', '.join(p['existing'])} in {p['folder']}")  # fmt: skip
        if body.get("confirmed") is not True:
            raise HTTPException(400, "confirm first (send confirmed: true)")
        out = Path(p["folder"])
        if p["mode"] == "run":
            out.mkdir(parents=True, exist_ok=True)
            (out / "view.json").write_text(json.dumps({**p["spec"], "formats": p["formats"]},
                                                      indent=1) + "\n")  # fmt: skip
            argv = list(p["argv"]) + (["--overwrite"] if body.get("overwrite") else [])
            try:
                r = runs.start(argv, nice=10)
            except ValueError as e:
                raise HTTPException(400, str(e)) from e
            return {"run_id": r.id, "command": "elynx " + " ".join(argv), "folder": str(out)}
        job_id = secrets.token_hex(6)
        job: dict = {"state": "running", "step": "starting", "fraction": 0.0, "folder": str(out),
                     "files": [], "error": None, "rows": p["rows"]}  # fmt: skip
        app.state.table_jobs[job_id] = job
        d = ds(int(body.get("dataset", 0)))

        def work() -> None:
            def progress(step: str, frac: float) -> None:
                job.update(step=step, fraction=round(frac, 3))

            try:
                files = tables.write(
                    d,
                    p["spec"],
                    out,
                    p["formats"],
                    overwrite=bool(body.get("overwrite")),
                    progress=progress,
                )
                job.update(state="finished", files=[str(f) for f in files], fraction=1.0)
            except Exception as e:  # shown in the page
                job.update(state="failed", error=str(e))

        threading.Thread(target=work, daemon=True).start()
        return {"job": job_id, "folder": str(out)}

    @app.get("/api/exports/table/jobs/{job_id}")
    def table_export_job(job_id: str) -> dict:
        """Progress of a table export written from the page."""
        job = app.state.table_jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "no such export")
        return job

    # ------------------------------------------------------- assistants and settings (step 6)
    @app.get("/api/view")
    def view_get() -> dict:
        """What the open page shows (its view state, as in the address bar)."""
        return {"view": app.state.view_current}

    @app.put("/api/view")
    def view_set(body: dict, request: Request) -> dict:
        """Change what open pages show: ``{"view": {...}, "note": "why"}`` (no box needed).

        The page applies it and offers *Undo*. Keys left out keep their current value.
        """
        view = body.get("view")
        if not isinstance(view, dict):
            raise HTTPException(400, "send {'view': {...}}")
        by = "assistant" if is_agent(request) else "user"
        if by == "assistant":
            permissions.log("PUT /api/view", None, "done", str(body.get("note", ""))[:200])
        publish("view", {"view": view, "note": str(body.get("note", ""))[:300], "by": by})
        return {"sent": True}

    @app.post("/api/view/current")
    def view_report(body: dict, request: Request) -> dict:
        """The page reports its view, so ``GET /api/view`` can answer (browser only)."""
        user_only(request, "reporting the page's view")
        app.state.view_current = body.get("view")
        return {"ok": True}

    def settings_state() -> dict:
        return {
            "values": permissions.load(),
            "permissions": permissions.PERMISSIONS,
            "used_by": permissions.used_by(),
            "file": str(permissions.settings_path()),
            "connection_file": str(permissions.connection_path()),
            "log_file": str(permissions.log_path()),
        }

    @app.get("/api/settings/agents")
    def agent_settings() -> dict:
        """What assistants may do now, what each box allows, and where it is stored."""
        return settings_state()

    @app.put("/api/settings/agents")
    def agent_settings_set(body: dict, request: Request) -> dict:
        """Tick or untick boxes: ``{"values": {"enabled": true, "latex_exports": true}}``.

        Browser only: an assistant can never change its own permissions.
        """
        user_only(request, "changing agent permissions")
        try:
            permissions.save(body.get("values") or {})
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        return settings_state()

    @app.get("/api/settings/agents/log")
    def agent_log(n: int = 200) -> list[dict]:
        """The newest assistant actions and refusals, newest first."""
        return permissions.read_log(max(1, min(n, 2000)))

    @app.get("/api/agent/help")
    def agent_help() -> dict:
        """For assistants: what they may do now and how to ask for more."""
        perms = permissions.load()
        return {
            "read": "Everything the pages show: GET any /api route (see /api/openapi.json).",
            "view": "PUT /api/view {view, note} changes what the user's open page shows (no "
            "box needed; the page offers Undo). GET /api/view gives the current view.",
            "allowed_now": [k for k in permissions.KEYS if permissions.allowed(k, perms)],
            "main_switch": perms["enabled"],
            "permissions": [
                {
                    **p,
                    "allowed": permissions.allowed(p["key"], perms),
                    "used_by": permissions.used_by()[p["key"]],
                }
                for p in permissions.PERMISSIONS
            ],  # fmt: skip
            "refused": "A refused request returns 403 'permission denied: <key>'. Tell the "
            "user which box to tick on the Settings page; don't work around it (for example "
            "by running elynx in a terminal) unless the user asks you to.",
        }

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
            seen_bus = app.state.bus["seq"]  # only messages from now on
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
                for seq, kind, payload in app.state.bus["items"]:
                    if seq > seen_bus:
                        seen_bus = seq
                        yield _sse(kind, payload)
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
