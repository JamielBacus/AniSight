"""Ingest: download PSA's raw responses and keep every version unchanged.

Each distinct download is one folder, `<raw>/psa/snapshots/<PSA update date>-<hash>/`, with
`production.json`, `area.json` (the exact bytes PSA sent) and `manifest.json`. The hash
comes from the content, so downloading the same data again adds nothing, and a snapshot
is never rewritten. Reading a snapshot checks its hashes, so an edited raw file is caught.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import requests

from cropyield.download_psa import HEADERS, TABLES, fetch_table, read_response

MANIFEST = "manifest.json"


class SourceUnavailable(RuntimeError):
    """PSA could not be reached or refused the request (not a data problem)."""


class RawDataChanged(RuntimeError):
    """A stored raw file no longer matches the hash recorded when it was saved."""


@dataclass(frozen=True)
class Snapshot:
    id: str
    path: Path
    psa_updated: str | None  # PSA's own "updated" stamp
    is_new: bool


def fetch() -> dict[str, bytes]:
    """Raw response bytes per table name ("production", "area")."""
    try:
        with requests.Session() as s:
            s.headers.update(HEADERS)
            return {name: fetch_table(s, name)[0] for name in TABLES}
    except (requests.exceptions.RequestException, RuntimeError) as e:
        raise SourceUnavailable(str(e)) from e


def _sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def content_hash(raw: Mapping[str, bytes]) -> str:
    """One hash over all tables, independent of their order."""
    return _sha("".join(f"{n}:{_sha(raw[n])};" for n in sorted(raw)).encode())


def _updated(raw: Mapping[str, bytes]) -> str | None:
    """Latest "updated" stamp in the responses; None if unreadable (validation reports it)."""
    stamps = []
    for content in raw.values():
        try:
            stamps.append(read_response(content).get("updated"))
        except (ValueError, AttributeError, KeyError):
            pass
    return max((s for s in stamps if isinstance(s, str)), default=None)


def save_snapshot(raw: Mapping[str, bytes], root: Path, fetched_at: datetime) -> Snapshot:
    """Keep `raw` under `root` unless the same content is already there."""
    root = Path(root)
    digest = content_hash(raw)
    updated = _updated(raw)
    day = updated[:10] if updated and updated[:10].replace("-", "").isdigit() else "undated"
    sid = f"{day}-{digest[:12]}"
    path = root / sid
    if path.exists():
        load_snapshot(path)  # raises if the stored files were edited
        return Snapshot(sid, path, updated, is_new=False)
    root.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".tmp-", dir=root))
    try:
        for name, content in raw.items():
            (tmp / f"{name}.json").write_bytes(content)
        (tmp / MANIFEST).write_text(json.dumps({
            "id": sid, "fetched_at_utc": fetched_at.isoformat(timespec="seconds"),
            "psa_updated": updated, "content_hash": digest,
            "files": {f"{n}.json": _sha(c) for n, c in sorted(raw.items())},
        }, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)  # the folder appears complete or not at all
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return Snapshot(sid, path, updated, is_new=True)


def load_snapshot(path: Path) -> dict[str, bytes]:
    """Raw bytes of a snapshot; raises RawDataChanged if a file was edited or is missing."""
    path = Path(path)
    manifest = json.loads((path / MANIFEST).read_text(encoding="utf-8"))
    raw = {}
    for file, sha in manifest["files"].items():
        f = path / file
        if not f.exists() or _sha(f.read_bytes()) != sha:
            raise RawDataChanged(f"{f} is missing or was edited after it was saved; delete "
                                 "that snapshot folder and run the pipeline again")
        raw[Path(file).stem] = f.read_bytes()
    return raw
