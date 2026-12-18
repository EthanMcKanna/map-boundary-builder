from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import os
import re
import secrets
import threading
import time
from dataclasses import dataclass, field, replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from .asset_response import web_asset_response
from .extract import DEFAULT_SIMPLIFY_PX, ExtractionResult
from .github_reports import FailureReport, GithubReportError, create_failure_issue
from .image_io import safe_image_extension
from .pipeline_version import get_pipeline_version, pipeline_version_dependency_versions
from .pipeline import (
    PipelineOptions,
    PipelineResult,
    complete_with_city,
    ordered_objects,
    proposal_details,
    run_pipeline,
)
from .request_options import (
    city_hint_for_request,
    proposal_field,
    selection_payload,
    extraction_hints_for_request,
    float_field,
    int_field,
)
from .runtime_warmup import prewarm_generation_runtime, should_prewarm_generation_runtime
from .upload_payload import UploadPayloadError, json_upload_body_limit, parse_json_upload_body

MAX_UPLOAD_BYTES = 50 * 1024 * 1024
TERMINAL_STATUSES = {"complete", "needs_city", "needs_selection", "error", "failed"}
RUNS: dict[str, RunState | SavedRun] = {}
RUNS_LOCK = threading.Lock()


@dataclass
class RunState:
    run_id: str
    city: str | None
    original_filename: str
    run_dir: Path
    image_path: Path
    output_path: Path
    debug_dir: Path
    created_at: float = field(default_factory=time.time)
    status: str = "queued"
    percent: int = 0
    events: list[dict[str, Any]] = field(default_factory=list)
    summary: dict[str, Any] | None = None
    profile: dict[str, Any] | None = None
    error: str | None = None
    vector_preview: bool = False
    trace_event: bytes | None = field(default=None, repr=False)
    condition: threading.Condition = field(default_factory=threading.Condition, repr=False)

    def snapshot(self) -> dict[str, Any]:
        with self.condition:
            return {
                "id": self.run_id,
                "city": (self.summary or {}).get("city") or self.city or "Auto",
                "filename": self.original_filename,
                "status": self.status,
                "percent": self.percent,
                "created_at": self.created_at,
                "summary": self.summary,
                "profile": self.profile,
                "error": self.error,
                "events": self.events[-20:],
                "artifacts": artifact_urls(self) if self.status in {"complete", "needs_city"} else {},
            }


@dataclass(frozen=True)
class SavedRun:
    """Keep the paths and a small event log. Geometry lives with its artifacts."""

    state: RunState

    def restore(self) -> RunState:
        state = self.state
        details = json.loads((state.debug_dir / "summary.json").read_bytes())
        events = [*state.events[:-1], dict(state.events[-1], details=details)]
        return replace(state, events=events, summary=None if state.error else details)


def save_run(state: RunState) -> None:
    # Replace the registry entry, never the object in a live stream. A
    # reconnect can replay the same terminal event from the summary file.
    last = dict(state.events[-1])
    last.pop("details", None)
    stripped = replace(state, summary=None, events=[*state.events[-20:-1], last])
    with RUNS_LOCK:
        if RUNS.get(state.run_id) is state:
            RUNS[state.run_id] = SavedRun(stripped)


@dataclass(frozen=True)
class CityRetry:
    image_path: Path
    filename: str
    digest: str
    options: PipelineOptions
    result: PipelineResult
    expires: float


# Keep masks only for recent city prompts. Ordinary run history contains
# descriptions and artifact paths, never a live reference to the mask.
CITY_RETRIES: dict[str, CityRetry] = {}
MAX_RETRY_MASK_BYTES = 32 * 1024 * 1024


def retry_mask_bytes(result: PipelineResult) -> int:
    # A picker references the same masks as its individual results.
    return sum(
        choice.extraction.mask.nbytes
        for choice in result.choices or (result,)
        if choice.extraction is not None
    )


def remember_city_retry(state: RunState, options: PipelineOptions, result: PipelineResult) -> bool:
    if (
        result.extraction is None
        or not result.cacheable
        or not any(choice.status == "needs_city" for choice in result.choices or (result,))
    ):
        return False
    size = retry_mask_bytes(result)
    if size > MAX_RETRY_MASK_BYTES:
        return False
    try:
        with state.image_path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
    except OSError:
        return False
    now = time.monotonic()
    with RUNS_LOCK:
        while CITY_RETRIES:
            oldest = next(iter(CITY_RETRIES))
            used = sum(retry_mask_bytes(r.result) for r in CITY_RETRIES.values())
            if len(CITY_RETRIES) < 8 and used + size <= MAX_RETRY_MASK_BYTES and CITY_RETRIES[oldest].expires > now:
                break
            del CITY_RETRIES[oldest]
        CITY_RETRIES[state.run_id] = CityRetry(
            state.image_path, state.original_filename, digest, options, result, now + 120,
        )
    return True


def take_city_retry(run_id: str, digest: str, options: PipelineOptions) -> CityRetry:
    with RUNS_LOCK:
        entry = CITY_RETRIES.get(run_id)
        if entry and entry.result.choices:
            n = options.proposal
            if type(n) is not int or not 1 <= n <= len(entry.result.choices):
                raise RequestError(HTTPStatus.CONFLICT, "Choose a boundary before retrying.")
            entry = replace(
                entry, options=replace(entry.options, proposal=n), result=entry.result.choices[n - 1]
            )
        if (
            entry is None
            or entry.result.status != "needs_city"
            or entry.expires <= time.monotonic()
            or entry.options != options
            or not digest.isascii()
            or not secrets.compare_digest(entry.digest, digest)
            or not entry.image_path.is_file()
        ):
            raise RequestError(HTTPStatus.CONFLICT, "Retry unavailable. Upload the image again.")
        del CITY_RETRIES[run_id]
        return entry


class RequestError(ValueError):
    def __init__(self, status: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.status = status


class BoundaryWebHandler(BaseHTTPRequestHandler):
    server_version = "MapBoundaryWeb/0.1"

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/api/places":
                from map_boundary_builder.locations import search

                query = first_query_value(parse_qs(parsed.query), "q")
                self.send_json({"places": search(query)})
                return
            if parsed.path == "/api/health":
                payload: dict[str, Any] = {
                    "ok": True,
                    "runtime": "local-python",
                    "pipeline_version": get_pipeline_version(),
                    "runtime_dependencies": dict(pipeline_version_dependency_versions()),
                }
                warm = first_query_value(parse_qs(parsed.query), "warm")
                if should_prewarm_generation_runtime(warm):
                    payload["warm"] = prewarm_generation_runtime()
                self.send_json(payload)
                return
            if parsed.path == "/":
                self.send_asset("index.html")
                return
            if parsed.path.startswith("/static/"):
                self.send_asset(unquote(parsed.path.removeprefix("/static/")))
                return
            if parsed.path.startswith("/api/runs/"):
                self.handle_run_get(parsed.path)
                return
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
        except RequestError as exc:
            self.send_json({"error": str(exc)}, status=exc.status)
        except (BrokenPipeError, ConnectionResetError):
            return

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/api/geometry":
                from map_boundary_builder.comparison import geometry_request

                geometry_request(self)
                return
            if parsed.path == "/api/runs":
                self.handle_create_run()
                return
            if parsed.path == "/api/reports":
                self.handle_create_report()
                return
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
        except RequestError as exc:
            self.send_json({"error": str(exc)}, status=exc.status)
        except (BrokenPipeError, ConnectionResetError):
            # The worker owns the upload now. Its outcome remains available
            # on the run URL even if the browser leaves during the stream.
            return

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"[map-boundary-web] {self.address_string()} - {fmt % args}")

    def handle_run_get(self, path: str) -> None:
        parts = [part for part in path.split("/") if part]
        if len(parts) < 3:
            raise RequestError(HTTPStatus.NOT_FOUND, "Run not found")
        run_id = parts[2]
        state = get_run(run_id, details=parts[3:4] != ["artifact"])
        if state is None:
            raise RequestError(HTTPStatus.NOT_FOUND, "Run not found")

        if len(parts) == 3:
            self.send_json(state.snapshot())
            return
        if len(parts) == 4 and parts[3] == "events":
            self.stream_events(state)
            return
        if len(parts) == 5 and parts[3] == "artifact":
            self.send_artifact(state, parts[4])
            return
        raise RequestError(HTTPStatus.NOT_FOUND, "Run not found")

    def handle_create_run(self) -> None:
        fields, files = self.parse_upload_request()
        city = city_hint_for_request(fields)
        upload = files.get("image")
        extraction_hints = extraction_hints_for_request(fields) or {}
        try:
            proposal = proposal_field(fields)
        except ValueError as exc:
            raise RequestError(HTTPStatus.BAD_REQUEST, str(exc)) from exc
        options = PipelineOptions(
            proposal=proposal,
            compact_preview=fields.get("preview") == "compact",
            allow_manual_placement=fields.get("manual_placement") == "1",
            simplify_px=float_field(fields, "simplify_px", DEFAULT_SIMPLIFY_PX, 0.0, 10.0),
            min_confidence=float_field(fields, "min_confidence", 0.55, 0.0, 1.0),
            min_control_points=int_field(fields, "min_control_points", 3, 0, 12),
            seed_point=extraction_hints.get("seed_point"),  # type: ignore[arg-type]
            target_rgb=extraction_hints.get("target_rgb"),  # type: ignore[arg-type]
        )
        retry = None
        if upload is not None:
            original_filename, image_bytes = upload
            if not image_bytes:
                raise RequestError(HTTPStatus.BAD_REQUEST, "Uploaded image is empty.")
        elif city and fields.get("resume_id"):
            retry = take_city_retry(fields["resume_id"], fields.get("image_sha256", ""), options)
            original_filename, image_bytes = retry.filename, b""
        else:
            raise RequestError(HTTPStatus.BAD_REQUEST, "Image upload is required.")

        run_id = secrets.token_hex(6)
        output_root = Path(os.environ.get("MAP_BOUNDARY_WEB_OUT", "out/web-runs"))
        run_dir = output_root / run_id
        debug_dir = run_dir / "debug"
        run_dir.mkdir(parents=True, exist_ok=True)
        if retry:
            image_path = retry.image_path
        else:
            image_path = run_dir / f"input{safe_extension(original_filename)}"
            image_path.write_bytes(image_bytes)
        output_path = run_dir / "boundary.geojson"
        state = RunState(
            run_id=run_id,
            city=city,
            original_filename=Path(original_filename).name or "uploaded-image",
            run_dir=run_dir,
            image_path=image_path,
            output_path=output_path,
            debug_dir=debug_dir,
            vector_preview=fields.get("preview") == "vector",
            profile={
                "pipeline_version": get_pipeline_version(),
                "upload_bytes": len(image_bytes),
            },
        )
        with RUNS_LOCK:
            RUNS[run_id] = state

        record_event(
            state,
            {
                "stage": "queued",
                "message": "Run queued",
                "percent": 1,
                "status": "queued",
            },
        )
        args = (state, options, retry.result) if retry else (state, options)
        thread = threading.Thread(target=run_worker, args=args, daemon=True)
        thread.start()
        # Send the same events on the original connection when requested.
        # A dropped connection can replay this run without another upload.
        if self.headers.get("Accept", "").strip().lower() == "text/event-stream":
            self.stream_events(state, created=True)
            return
        self.send_json({"id": run_id, "status_url": f"/api/runs/{run_id}"}, status=HTTPStatus.CREATED)

    def handle_create_report(self) -> None:
        fields, files = self.parse_upload_request()
        upload = files.get("image")
        if upload is None:
            raise RequestError(HTTPStatus.BAD_REQUEST, "Image upload is required.")
        original_filename, image_bytes = upload
        try:
            events = json.loads(fields.get("events", "[]") or "[]")
        except json.JSONDecodeError:
            events = []
        try:
            settings = json.loads(fields.get("settings", "{}") or "{}")
        except json.JSONDecodeError:
            settings = {}
        try:
            summary = json.loads(fields.get("summary", "{}") or "{}")
        except json.JSONDecodeError:
            summary = {}
        try:
            profile = json.loads(fields.get("profile", "{}") or "{}")
        except json.JSONDecodeError:
            profile = {}
        try:
            result = create_failure_issue(
                FailureReport(
                    filename=original_filename,
                    image_bytes=image_bytes,
                    error=fields.get("error", "").strip() or "Generation failed without an error message.",
                    issue_type=fields.get("issue_type", "").strip() or "Generation issue",
                    generation_status=fields.get("generation_status", "").strip() or "unknown",
                    user_note=fields.get("user_note", "").strip() or None,
                    run_id=fields.get("run_id", "").strip() or None,
                    events=events if isinstance(events, list) else [],
                    user_agent=fields.get("user_agent", "").strip() or self.headers.get("User-Agent"),
                    page_url=fields.get("page_url", "").strip() or None,
                    settings=settings if isinstance(settings, dict) else {},
                    summary=summary if isinstance(summary, dict) else {},
                    profile=profile if isinstance(profile, dict) else {},
                )
            )
        except GithubReportError as exc:
            raise RequestError(HTTPStatus.BAD_GATEWAY, str(exc)) from exc
        self.send_json(result, status=HTTPStatus.CREATED)

    def parse_upload_request(self) -> tuple[dict[str, str], dict[str, tuple[str, bytes]]]:
        content_type = self.headers.get("Content-Type", "").lower()
        if "multipart/form-data" in content_type:
            return self.parse_multipart()
        if "application/json" in content_type:
            return self.parse_json_upload()
        raise RequestError(HTTPStatus.BAD_REQUEST, "Expected multipart/form-data or application/json.")

    def parse_json_upload(self) -> tuple[dict[str, str], dict[str, tuple[str, bytes]]]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            raise RequestError(HTTPStatus.BAD_REQUEST, "Request body is empty.")
        if length > json_upload_body_limit(MAX_UPLOAD_BYTES):
            raise RequestError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Upload is larger than 50 MB.")
        try:
            return parse_json_upload_body(self.rfile.read(length), max_upload_bytes=MAX_UPLOAD_BYTES)
        except UploadPayloadError as exc:
            raise RequestError(exc.status, str(exc)) from exc

    def parse_multipart(self) -> tuple[dict[str, str], dict[str, tuple[str, bytes]]]:
        content_type = self.headers.get("Content-Type", "")
        match = re.search(r'boundary="?([^";]+)"?', content_type)
        if "multipart/form-data" not in content_type or match is None:
            raise RequestError(HTTPStatus.BAD_REQUEST, "Expected multipart/form-data.")
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            raise RequestError(HTTPStatus.BAD_REQUEST, "Request body is empty.")
        if length > MAX_UPLOAD_BYTES:
            raise RequestError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Upload is larger than 50 MB.")

        body = self.rfile.read(length)
        boundary = ("--" + match.group(1)).encode()
        fields: dict[str, str] = {}
        files: dict[str, tuple[str, bytes]] = {}
        for raw_part in body.split(boundary):
            part = raw_part
            if part.startswith(b"\r\n"):
                part = part[2:]
            if part.endswith(b"\r\n"):
                part = part[:-2]
            if not part or part == b"--":
                continue
            if part.endswith(b"--"):
                part = part[:-2].rstrip(b"\r\n")
            header_blob, separator, content = part.partition(b"\r\n\r\n")
            if not separator:
                continue
            headers = header_blob.decode("utf-8", "replace").split("\r\n")
            disposition = next(
                (header for header in headers if header.lower().startswith("content-disposition:")),
                "",
            )
            name_match = re.search(r'name="([^"]+)"', disposition)
            if name_match is None:
                continue
            field_name = name_match.group(1)
            filename_match = re.search(r'filename="([^"]*)"', disposition)
            if filename_match is not None:
                files[field_name] = (filename_match.group(1), content)
            else:
                fields[field_name] = content.decode("utf-8", "replace").strip()
        return fields, files

    def stream_events(self, state: RunState, *, created: bool = False) -> None:
        self.send_response(HTTPStatus.CREATED if created else HTTPStatus.OK)
        if created:
            self.send_header("Location", f"/api/runs/{state.run_id}")
            self.send_header("X-Run-Id", state.run_id)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        index = 0
        sent_trace = None
        while True:
            with state.condition:
                if (index >= len(state.events) and state.status not in TERMINAL_STATUSES
                        and state.trace_event is sent_trace):
                    state.condition.wait(timeout=15)
                trace = state.trace_event
                new_events = state.events[index:]
                index = len(state.events)
                terminal = state.status in TERMINAL_STATUSES

            if trace is not None and trace is not sent_trace:
                self.wfile.write(trace)
                self.wfile.flush()
                sent_trace = trace
            elif not new_events:
                self.wfile.write(b": ping\n\n")
                self.wfile.flush()
            for event in new_events:
                if event.get("status") == "complete":
                    event = {**event, "result": completed_result(state)}
                elif event.get("status") == "needs_city" and state.vector_preview:
                    # The geometry is already in details. Reuse it client-side
                    # instead of doing a second round trip for the same payload.
                    event = {**event, "vector_preview": True}
                self.wfile.write(sse_event(event))
                self.wfile.flush()
            if terminal and index >= len(state.events):
                self.close_connection = True
                return

    def send_artifact(self, state: RunState, name: str) -> None:
        artifact_path = artifact_file(state, name)
        if artifact_path is None or not artifact_path.exists():
            raise RequestError(HTTPStatus.NOT_FOUND, "Artifact not available.")
        mime = mimetypes.guess_type(str(artifact_path))[0] or "application/octet-stream"
        if artifact_path.suffix == ".geojson":
            mime = "application/geo+json"
        elif artifact_path.suffix.lower() in {".svg", ".svgz"}:
            mime = "image/svg+xml"
        elif artifact_path.suffix.lower() == ".webp":
            # Minimal Linux images may not include a system MIME database.
            mime = "image/webp"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(artifact_path.stat().st_size))
        if name == "input":
            # An uploaded vector is image data. Keep it isolated even if
            # a user opens the artifact URL in its own browser tab.
            self.send_header(
                "Content-Security-Policy",
                "sandbox; default-src 'none'; style-src 'unsafe-inline'; img-src data:",
            )
            self.send_header("X-Content-Type-Options", "nosniff")
            if artifact_path.suffix.lower() == ".svgz":
                self.send_header("Content-Encoding", "gzip")
        if name in {"geojson", "summary"}:
            self.send_header("Content-Disposition", f'attachment; filename="{artifact_path.name}"')
        self.end_headers()
        with artifact_path.open("rb") as handle:
            self.wfile.write(handle.read())

    def send_asset(self, name: str) -> None:
        try:
            data, mime = web_asset_response(name)
        except (FileNotFoundError, ValueError):
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, payload: dict[str, Any], *, status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def publish_trace(state: RunState, extraction: ExtractionResult) -> None:
    """Keep only a bounded, in-flight preview. Never put a draft in history or reports."""
    from shapely import get_num_coordinates
    from shapely.geometry import mapping

    objects = ordered_objects(extraction)
    if sum(get_num_coordinates(item.pixel_geometry) for item in objects) > 4096:
        return
    height, width = extraction.mask.shape
    if extraction.alternatives:
        # No geographic coordinates or download until registration has
        # passed the same checks as a single-object upload.
        event = "proposals"
        payload = {"image_width": width, "image_height": height, "proposals": proposal_details(objects)}
    else:
        event = "trace"
        payload = {"width": width, "height": height, "geometry": mapping(extraction.pixel_geometry)}
    data = json.dumps(payload, separators=(",", ":"))
    if len(data) > 65536:
        return
    with state.condition:
        if state.status not in TERMINAL_STATUSES:
            state.trace_event = f"event: {event}\ndata: {data}\n\n".encode()
            state.condition.notify_all()


def run_worker(state: RunState, options: PipelineOptions, prior: PipelineResult | None = None) -> None:
    build_started = time.perf_counter()

    def progress(stage: str, percent: int, detail: str) -> None:
        if stage in TERMINAL_STATUSES:
            return
        record_event(
            state,
            {"stage": stage, "message": detail, "percent": percent, "status": "running"},
        )

    try:
        if prior is not None and state.city:
            result = complete_with_city(
                state.image_path, prior, state.city, output_path=state.output_path,
                debug_dir=None if state.vector_preview else state.debug_dir, options=options, progress=progress,
            )
        else:
            result = run_pipeline(
                state.image_path, city=state.city, output_path=state.output_path,
                debug_dir=None if state.vector_preview else state.debug_dir, options=options, progress=progress,
                trace=lambda extraction: publish_trace(state, extraction),
            )
        if result.status in {"needs_city", "needs_selection"}:
            result.summary["can_resume"] = remember_city_retry(state, options, result)
        event = _result_event(result)
        summary_path = state.debug_dir / "summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(event["details"], separators=(",", ":")) + "\n", encoding="utf-8")
    except Exception as exc:
        # A failed encode or disk write must terminate the event stream
        # just like an inference error. Never leave an open progress bar.
        record_event(
            state,
            {
                "stage": "failed",
                "message": "Generation failed",
                "percent": 100,
                "status": "failed",
                "details": {"error": str(exc)},
            },
            started=build_started,
        )
        return
    record_event(state, event, started=build_started)
    save_run(state)


def _result_event(result: PipelineResult) -> dict[str, Any]:
    status = result.status
    details = result.summary
    if status == "complete":
        message = "Boundary complete"
    elif status == "needs_selection":
        message = "Choose a boundary"
        details = selection_payload(result)
    elif status == "needs_city":
        message = (
            "City match uncertain. Place the boundary manually or try another city."
            if details.get("city_input")
            else "Boundary extracted. Enter a city to finish georeferencing."
        )
    else:
        message = details.get("message", "Generation failed")
        details = {"error": details.get("message", result.reason), **details}
    return {"stage": status, "message": message, "percent": 100, "status": status, "details": details}


def elapsed_seconds(started: float) -> float:
    return round(max(0.0, time.perf_counter() - started), 6)


def event_stage_elapsed_seconds(events: list[dict[str, Any]]) -> dict[str, float]:
    timestamped: list[tuple[str, float]] = []
    for event in events:
        stage = event.get("stage")
        timestamp = event.get("timestamp")
        if isinstance(stage, str) and isinstance(timestamp, (int, float)):
            timestamped.append((stage, float(timestamp)))

    totals: dict[str, float] = {}
    for (stage, timestamp), (_, next_timestamp) in zip(timestamped, timestamped[1:]):
        totals[stage] = totals.get(stage, 0.0) + max(0.0, next_timestamp - timestamp)
    return {stage: round(total, 6) for stage, total in totals.items()}


def terminal_events(
    events: list[dict[str, Any]],
    *,
    stage: str,
    message: str,
    status: str,
    details: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    if events and events[-1].get("stage") == stage and events[-1].get("status") == status:
        return events[-20:]
    event: dict[str, Any] = {
        "timestamp": time.time(),
        "stage": stage,
        "message": message,
        "percent": 100,
        "status": status,
    }
    if details:
        event["details"] = details
    return [*events[-19:], event]


def completed_result(state: RunState) -> dict[str, Any]:
    """Send the result with the terminal event without retaining geometry in RAM."""
    result = state.snapshot()
    result.pop("events")
    try:
        if state.output_path.stat().st_size <= 512 * 1024:
            result["geojson"] = json.loads(state.output_path.read_bytes())
    except (OSError, ValueError):
        # Keep the normal artifact URL for large or unavailable downloads.
        pass
    return result


def record_event(state: RunState, event: dict[str, Any], *, started: float | None = None) -> None:
    enriched = {
        "timestamp": time.time(),
        **event,
    }
    with state.condition:
        state.events.append(enriched)
        state.status = str(enriched.get("status", state.status))
        state.percent = int(enriched.get("percent", state.percent))
        if state.status in TERMINAL_STATUSES:
            state.trace_event = None
        if state.status in {"complete", "needs_city", "needs_selection"}:
            state.summary = enriched.get("details") if isinstance(enriched.get("details"), dict) else state.summary
        elif state.status in {"error", "failed"}:
            details = enriched.get("details")
            error = details.get("error") if isinstance(details, dict) else None
            state.error = str(error or enriched.get("message", "Run failed."))
        if started is not None:
            # Publish the final timings and terminal event atomically.
            elapsed = elapsed_seconds(started)
            state.profile = dict(
                state.profile or {},
                build_boundary_s=elapsed,
                build_stage_elapsed_s=event_stage_elapsed_seconds(state.events),
                total_before_send_s=elapsed,
            )
        state.condition.notify_all()


def get_run(run_id: str, *, details=True) -> RunState | None:
    with RUNS_LOCK:
        state = RUNS.get(run_id)
    if isinstance(state, SavedRun):
        if not details:
            return state.state
        try:
            return state.restore()
        except (OSError, ValueError) as exc:
            raise RequestError(HTTPStatus.NOT_FOUND, "Run summary unavailable") from exc
    return state


def artifact_urls(state: RunState) -> dict[str, str]:
    base = f"/api/runs/{state.run_id}/artifact"
    urls = {
        "input": f"{base}/input",
        "geojson": f"{base}/geojson",
        "summary": f"{base}/summary",
    }
    if artifact_file(state, "mask") and artifact_file(state, "mask").exists():
        urls["mask"] = f"{base}/mask"
    if artifact_file(state, "overlay") and artifact_file(state, "overlay").exists():
        urls["overlay"] = f"{base}/overlay"
    return urls


def artifact_file(state: RunState, name: str) -> Path | None:
    if name == "input":
        return state.image_path
    if name == "geojson":
        return state.output_path
    if name == "mask":
        return state.debug_dir / "mask.png"
    if name == "overlay":
        compact = state.debug_dir / "overlay.webp"
        return compact if compact.is_file() else state.debug_dir / "overlay.png"
    if name == "summary":
        return state.debug_dir / "summary.json"
    return None


def sse_event(event: dict[str, Any]) -> bytes:
    return f"event: update\ndata: {json.dumps(event)}\n\n".encode("utf-8")


def safe_extension(filename: str) -> str:
    return safe_image_extension(filename)


def first_query_value(query: dict[str, list[str]], name: str) -> str | None:
    values = query.get(name)
    if not values:
        return None
    return values[0]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="map-boundary-web",
        description="Run the interactive Map Boundary Builder web app.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--output-dir", default="out/web-runs")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    os.environ["MAP_BOUNDARY_WEB_OUT"] = args.output_dir
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((args.host, args.port), BoundaryWebHandler)
    print(f"Map Boundary Builder running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Map Boundary Builder.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
