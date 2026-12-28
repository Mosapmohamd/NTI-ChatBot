"""Move the indexed collection from one Qdrant to another with a snapshot. Standard library only.

    python scripts/qdrant_snapshot.py export              # on the machine that has the index
    python3 scripts/qdrant_snapshot.py restore FILE       # on the server

`nti_chunks` is usually an alias over a versioned collection (see app/retrieval/vector_store.py),
and a snapshot holds the collection only. So the file is named after the real collection, and
restore points the alias back at it."""

import argparse
import json
import urllib.error
import urllib.request
import uuid
from pathlib import Path


def _call(url: str, method: str = "GET", data: bytes | None = None,
          content_type: str = "application/json") -> bytes:
    request = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": content_type})
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        raise SystemExit(f"Qdrant {method} {url}: {error.code} {error.read().decode(errors='replace')}")
    except urllib.error.URLError as error:
        raise SystemExit(f"cannot reach Qdrant at {url}: {error.reason}")


def _result(url: str, method: str = "GET", body: dict | None = None):
    data = None if body is None else json.dumps(body).encode()
    return json.loads(_call(url, method, data))["result"]


def _aliases(base: str) -> dict[str, str]:
    return {a["alias_name"]: a["collection_name"] for a in _result(f"{base}/aliases")["aliases"]}


def export(base: str, name: str, out_dir: Path) -> Path:
    """Snapshot the collection behind `name` into out_dir/<collection>.snapshot."""
    collection = _aliases(base).get(name, name)
    if collection not in [c["name"] for c in _result(f"{base}/collections")["collections"]]:
        raise SystemExit(f"no collection or alias named {name} at {base}")
    snapshots = f"{base}/collections/{collection}/snapshots"
    snapshot = _result(f"{snapshots}?wait=true", "POST")["name"]
    path = Path(out_dir) / f"{collection}.snapshot"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_call(f"{snapshots}/{snapshot}"))
    _call(f"{snapshots}/{snapshot}?wait=true", "DELETE")
    return path


def restore(base: str, path: Path, alias: str) -> int:
    """Upload the snapshot, point `alias` at it and return the number of points."""
    path = Path(path)
    collection = path.stem
    boundary = uuid.uuid4().hex
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="snapshot"; filename="{path.name}"\r\n'
        "Content-Type: application/octet-stream\r\n\r\n"
    ).encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    _call(f"{base}/collections/{collection}/snapshots/upload?priority=snapshot&wait=true", "POST", body,
          f"multipart/form-data; boundary={boundary}")
    if collection != alias:
        actions = [{"delete_alias": {"alias_name": alias}}] if alias in _aliases(base) else []
        actions.append({"create_alias": {"collection_name": collection, "alias_name": alias}})
        _result(f"{base}/collections/aliases", "POST", {"actions": actions})
    count = _result(f"{base}/collections/{collection}/points/count", "POST", {"exact": True})["count"]
    if not count:
        raise SystemExit(f"restored {collection} has 0 points")
    return count


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["export", "restore"])
    parser.add_argument("file", nargs="?", help="restore: the .snapshot file")
    parser.add_argument("--url", default="http://localhost:6333")
    parser.add_argument("--collection", default="nti_chunks", help="the name the app queries")
    parser.add_argument("--out", default="snapshots", help="export: output folder")
    args = parser.parse_args(argv)
    base = args.url.rstrip("/")
    if args.command == "export":
        print(export(base, args.collection, Path(args.out)))
    elif not args.file:
        parser.error("restore needs the snapshot file")
    else:
        print(f"{restore(base, Path(args.file), args.collection)} points behind {args.collection}")


if __name__ == "__main__":
    main()
