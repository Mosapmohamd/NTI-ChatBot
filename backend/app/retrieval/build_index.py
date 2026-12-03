import argparse
import json

from .embedding import get_embedder
from .vector_store import DEFAULT_CHUNKS, VectorStore, load_chunks


def main(argv=None):
    ap = argparse.ArgumentParser(prog="build_index")
    ap.add_argument("cmd", choices=["rebuild", "sync", "search", "info", "rollback"])
    ap.add_argument("query", nargs="?")
    ap.add_argument("--chunks", default=str(DEFAULT_CHUNKS))
    ap.add_argument("--backend", default=None, help="bge-m3 (default) | hash")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--lang")
    ap.add_argument("--initiative")
    ap.add_argument("--record-type")
    ap.add_argument("--audience", choices=["students", "graduates", "employees"])
    ap.add_argument("--year", type=int, help="current study year (1-5)")
    ap.add_argument("--grad-years", type=int, help="years since graduation")
    a = ap.parse_args(argv)

    store = VectorStore()
    if a.cmd == "info":
        print(json.dumps(store.info(), ensure_ascii=False))
    elif a.cmd == "rebuild":
        chunks = load_chunks(a.chunks)
        name = store.rebuild(chunks, get_embedder(a.backend))
        print(f"built {name} with {len(chunks)} chunks; alias {store.alias} -> {name}")
    elif a.cmd == "rollback":
        print(f"alias {store.alias} -> {store.rollback()}")
    elif a.cmd == "sync":
        print(json.dumps(store.sync(load_chunks(a.chunks), get_embedder(a.backend)), ensure_ascii=False))
    else:
        if not a.query:
            ap.error("search needs a query")
        hits = store.search(get_embedder(a.backend).embed_query(a.query), a.k, language=a.lang,
                            initiative_id=a.initiative, record_type=a.record_type,
                            audience=a.audience, student_year=a.year,
                            years_since_graduation=a.grad_years)
        for h in hits:
            print(f"{h['score']:.3f}  [{h['record_type']}/{h['section_type']}] {h['title']}\n       {h['url']}\n       {h['text'][:110]!r}")


if __name__ == "__main__":
    main()