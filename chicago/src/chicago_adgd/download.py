from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from .config import RunConfig, ensure_directories


_CONTENT_RANGE = re.compile(r"bytes\s+(\d+)-(\d+)/(\d+)", re.IGNORECASE)
_RANGE_CHUNK_BYTES = 8 * 1024 * 1024


def _digest(path: Path, algorithm: str) -> str:
    hasher = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _download_one(
    session: requests.Session,
    url: str,
    destination: Path,
    expected_md5: str | None = None,
) -> dict[str, Any]:
    temporary = destination.with_suffix(destination.suffix + ".part")
    downloaded_at = datetime.now(timezone.utc).isoformat()
    request_headers = {
        "Accept": "application/zip,application/octet-stream,application/json,text/plain,*/*;q=0.8",
        "Accept-Encoding": "identity",
        "Referer": url.rsplit("/", 1)[0] + "/",
    }
    used_range_fallback = False
    try:
        with session.get(
            url,
            headers=request_headers,
            stream=True,
            timeout=(30, 300),
            allow_redirects=True,
        ) as response:
            if response.status_code == 403:
                used_range_fallback = True
            else:
                response.raise_for_status()
                with temporary.open("wb") as stream:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            stream.write(chunk)
                headers = dict(response.headers)
                final_url = response.url
    except requests.RequestException:
        # Preserve a partial body for a later Range resume. Non-403 errors still
        # propagate; they should not silently change the authoritative source.
        raise

    if used_range_fallback:
        try:
            headers, final_url = _download_by_ranges(
                session, url, temporary, request_headers=request_headers
            )
        except requests.RequestException as range_error:
            raise requests.HTTPError(
                "Census returned HTTP 403 for a full download and the byte-range "
                f"fallback also failed. Manually download {url} and place it at "
                f"{destination.resolve()}, then rerun without --force-download. "
                f"Range error: {range_error}"
            ) from range_error
    temporary.replace(destination)
    sha256 = _digest(destination, "sha256")
    md5 = _digest(destination, "md5")
    if expected_md5 and md5.lower() != expected_md5.lower():
        raise ValueError(
            f"MD5 mismatch for {destination.name}: expected {expected_md5}, got {md5}"
        )
    return {
        "requested_url": url,
        "final_url": final_url,
        "downloaded_at_utc": downloaded_at,
        "filename": destination.name,
        "bytes": destination.stat().st_size,
        "sha256": sha256,
        "md5": md5,
        "etag": headers.get("ETag"),
        "last_modified": headers.get("Last-Modified"),
        "content_type": headers.get("Content-Type"),
        "used_http_range_fallback": used_range_fallback,
    }


def _download_by_ranges(
    session: requests.Session,
    url: str,
    temporary: Path,
    request_headers: dict[str, str],
) -> tuple[dict[str, str], str]:
    """Download with resumable HTTP byte ranges after a full GET is forbidden."""
    probe_headers = {**request_headers, "Range": "bytes=0-0"}
    last_error: requests.RequestException | None = None
    probe = None
    for attempt in range(4):
        try:
            probe = session.get(
                url,
                headers=probe_headers,
                stream=True,
                timeout=(30, 120),
                allow_redirects=True,
            )
            if probe.status_code == 206:
                break
            probe.raise_for_status()
            raise requests.HTTPError(
                f"Server ignored Range probe with status {probe.status_code}", response=probe
            )
        except requests.RequestException as error:
            last_error = error
            if probe is not None:
                probe.close()
                probe = None
            if attempt < 3:
                time.sleep(2**attempt)
    if probe is None or probe.status_code != 206:
        assert last_error is not None
        raise last_error
    content_range = probe.headers.get("Content-Range", "")
    match = _CONTENT_RANGE.fullmatch(content_range.strip())
    if not match:
        probe.close()
        raise requests.HTTPError(
            f"Invalid Content-Range in Census response: {content_range!r}", response=probe
        )
    total_bytes = int(match.group(3))
    final_url = probe.url
    final_headers = dict(probe.headers)
    probe.close()

    completed = temporary.stat().st_size if temporary.exists() else 0
    if completed > total_bytes:
        temporary.unlink()
        completed = 0
    mode = "ab" if completed else "wb"
    with temporary.open(mode) as stream:
        while completed < total_bytes:
            end = min(completed + _RANGE_CHUNK_BYTES - 1, total_bytes - 1)
            range_headers = {**request_headers, "Range": f"bytes={completed}-{end}"}
            response = None
            for attempt in range(4):
                try:
                    response = session.get(
                        url,
                        headers=range_headers,
                        stream=True,
                        timeout=(30, 300),
                        allow_redirects=True,
                    )
                    response.raise_for_status()
                    if response.status_code != 206:
                        raise requests.HTTPError(
                            f"Expected 206 for {range_headers['Range']}, got {response.status_code}",
                            response=response,
                        )
                    returned_range = _CONTENT_RANGE.fullmatch(
                        response.headers.get("Content-Range", "").strip()
                    )
                    if not returned_range or int(returned_range.group(1)) != completed:
                        raise requests.HTTPError(
                            f"Unexpected Content-Range: {response.headers.get('Content-Range')!r}",
                            response=response,
                        )
                    break
                except requests.RequestException as error:
                    last_error = error
                    if response is not None:
                        response.close()
                        response = None
                    if attempt < 3:
                        time.sleep(2**attempt)
            if response is None:
                assert last_error is not None
                raise last_error
            before = completed
            try:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        stream.write(chunk)
                        completed += len(chunk)
            finally:
                final_headers = dict(response.headers)
                final_url = response.url
                response.close()
            if completed != end + 1:
                raise requests.HTTPError(
                    f"Incomplete byte range: expected through {end}, received through {completed - 1}"
                )
            if completed <= before:
                raise requests.HTTPError("Range download made no progress")
    return final_headers, final_url


def download_sources(cfg: RunConfig, force: bool = False) -> Path:
    ensure_directories(cfg)
    raw = cfg.path("raw")
    manifest_path = raw / "download_manifest.json"
    previous: dict[str, Any] = {}
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/124.0 Safari/537.36 "
                "Chicago-ADGD-Reproduction/1.1"
            ),
            "Accept-Language": "en-US,en;q=0.9",
        }
    )
    records: dict[str, Any] = {}
    for name, source in cfg.values["sources"].items():
        destination = raw / source["filename"]
        if destination.exists() and not force:
            records[name] = {
                **previous.get("sources", {}).get(name, {}),
                "requested_url": source["url"],
                "filename": destination.name,
                "bytes": destination.stat().st_size,
                "sha256": _digest(destination, "sha256"),
                "md5": _digest(destination, "md5"),
                "reused_existing_file": True,
            }
            expected = source.get("expected_md5")
            if expected and records[name]["md5"].lower() != expected.lower():
                raise ValueError(f"Existing file failed MD5 validation: {destination}")
            continue
        try:
            records[name] = _download_one(
                session,
                source["url"],
                destination,
                expected_md5=source.get("expected_md5"),
            )
        except requests.RequestException as error:
            if not source.get("optional", False):
                raise
            records[name] = {
                "requested_url": source["url"],
                "filename": destination.name,
                "optional": True,
                "download_failed": True,
                "error": str(error),
            }

    manifest = {
        "manifest_created_at_utc": datetime.now(timezone.utc).isoformat(),
        "sources": records,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest_path
