"""scripts/qdrant_snapshot.py moves the indexed collection from one Qdrant to another.

A small fake Qdrant answers over real HTTP, so the tool's requests are checked as sent."""

import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "qdrant_snapshot.py"
_SPEC = importlib.util.spec_from_file_location("qdrant_snapshot", _PATH)
tool = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(tool)

SNAPSHOT = b"snapshot-bytes\x00\x01\xff"


class FakeQdrant:
    def __init__(self, collections=(), aliases=None, points=3):
        self.collections = set(collections)
        self.aliases = dict(aliases or {})
        self.points = points
        self.snapshots: dict[str, bytes] = {}
        self.uploads: list[tuple[str, str, bytes]] = []

    def handle(self, method, path, body):
        route, _, query = path.partition("?")
        parts = route.strip("/").split("/")
        if method == "GET" and parts == ["aliases"]:
            return {"aliases": [{"alias_name": a, "collection_name": c} for a, c in self.aliases.items()]}
        if method == "GET" and parts == ["collections"]:
            return {"collections": [{"name": c} for c in sorted(self.collections)]}
        if method == "POST" and parts == ["collections", "aliases"]:
            for action in json.loads(body)["actions"]:
                if "delete_alias" in action:
                    self.aliases.pop(action["delete_alias"]["alias_name"])
                else:
                    new = action["create_alias"]
                    self.aliases[new["alias_name"]] = new["collection_name"]
            return True
        name = parts[1]
        if method == "POST" and parts[2:] == ["snapshots"]:
            self.snapshots["s1.snapshot"] = SNAPSHOT
            return {"name": "s1.snapshot"}
        if method == "GET" and parts[2:3] == ["snapshots"]:
            return self.snapshots[parts[3]]
        if method == "DELETE" and parts[2:3] == ["snapshots"]:
            del self.snapshots[parts[3]]
            return True
        if method == "POST" and parts[2:] == ["snapshots", "upload"]:
            self.uploads.append((name, query, body))
            self.collections.add(name)
            return True
        if method == "POST" and parts[2:] == ["points", "count"]:
            return {"count": self.points}
        raise KeyError(path)


@pytest.fixture
def serve():
    servers = []

    def start(fake: FakeQdrant) -> str:
        class Handler(BaseHTTPRequestHandler):
            def _go(self):
                body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                result = fake.handle(self.command, self.path, body)
                payload = result if isinstance(result, bytes) else json.dumps({"result": result}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            do_GET = do_POST = do_DELETE = _go

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_port}"

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def test_export_follows_the_alias_and_names_the_file_after_the_real_collection(serve, tmp_path):
    fake = FakeQdrant(["nti_chunks_v1", "nti_chunks_v2"], {"nti_chunks": "nti_chunks_v2"})
    path = tool.export(serve(fake), "nti_chunks", tmp_path)
    assert path == tmp_path / "nti_chunks_v2.snapshot"
    assert path.read_bytes() == SNAPSHOT
    assert fake.snapshots == {}, "the server-side copy is removed after the download"


def test_export_of_a_missing_collection_says_so(serve, tmp_path):
    with pytest.raises(SystemExit, match="nti_chunks"):
        tool.export(serve(FakeQdrant()), "nti_chunks", tmp_path)


def test_restore_uploads_the_snapshot_and_points_the_alias_at_it(serve, tmp_path):
    snapshot = tmp_path / "nti_chunks_v2.snapshot"
    snapshot.write_bytes(SNAPSHOT)
    fake = FakeQdrant(["nti_chunks_v1"], {"nti_chunks": "nti_chunks_v1"}, points=1137)

    assert tool.restore(serve(fake), snapshot, "nti_chunks") == 1137

    [(name, query, body)] = fake.uploads
    assert name == "nti_chunks_v2"
    assert "priority=snapshot" in query
    assert SNAPSHOT in body and b'name="snapshot"' in body
    assert fake.aliases == {"nti_chunks": "nti_chunks_v2"}


def test_restore_of_a_plain_collection_needs_no_alias(serve, tmp_path):
    snapshot = tmp_path / "nti_chunks.snapshot"
    snapshot.write_bytes(SNAPSHOT)
    fake = FakeQdrant()
    tool.restore(serve(fake), snapshot, "nti_chunks")
    assert fake.aliases == {}
    assert fake.collections == {"nti_chunks"}


def test_restore_that_ends_with_no_points_fails(serve, tmp_path):
    snapshot = tmp_path / "nti_chunks_v2.snapshot"
    snapshot.write_bytes(SNAPSHOT)
    with pytest.raises(SystemExit, match="0 points"):
        tool.restore(serve(FakeQdrant(points=0)), snapshot, "nti_chunks")
