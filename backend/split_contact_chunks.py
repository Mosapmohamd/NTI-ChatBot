"""Split the 'NTI Contact and Locations' page into one small chunk per location.

Why: the page was cut into 3 big chunks that mix 17 addresses. A small model then
merges facts across branches (e.g. "Smart Village" from the Asyut address with the
Mansoura branch). One chunk per location, labelled in English and Arabic, is easy to
retrieve (Arabic questions too) and impossible to mix up.

    cd backend
    python split_contact_chunks.py          # rewrites ../data/chunked/chunks.jsonl (backup: .bak)
    python -m app.retrieval.build_index rebuild

Safe to run twice: it does nothing if the page is already split.
"""

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

CHUNKS = Path(__file__).resolve().parents[1] / "data" / "chunked" / "chunks.jsonl"
TITLE = "NTI Contact and Locations"
HEADER = "NTI Contact and Locations > NTI Contact and Locations\n\n# Contact Us\n\n"
PREFIX = "Initiative: NTI Contact and Locations\nSection: Contact Us\n\n"

CAMPUS_AR = {"Nasr City": "مدينة نصر", "Smart Village": "القرية الذكية", "New Capital": "العاصمة الإدارية"}
BRANCH_AR = {"Giza": "الجيزة", "Monufia": "المنوفية", "Mansoura": "المنصورة", "Alexandria": "الإسكندرية",
             "Bani sweif": "بني سويف", "Minya": "المنيا", "Qena": "قنا", "Sohag": "سوهاج", "Aswan": "أسوان",
             "New Valley": "الوادي الجديد", "Banha": "بنها", "Port Said": "بورسعيد", "Fayoum": "الفيوم",
             "Asyut": "أسيوط"}


def parse(body: str) -> list[tuple[str, str]]:
    """-> [(label_block_text, kind)] with kind in {'campus', 'branch'}."""
    heads = list(re.finditer(r"^(Nasr City|Smart Village|New Capital|Creativa)$", body, re.M))
    out = []
    for h, nxt in zip(heads, heads[1:] + [None]):
        name, block = h.group(1), body[h.end(): nxt.start() if nxt else len(body)].strip()
        if name == "Creativa":
            parts = re.split(r"(?m)^(?=NTI [A-Za-z ]+:)", block)
            out += [(p.strip(), "branch") for p in parts if p.strip()]
        else:
            out.append((f"{name}\n\n{block}", "campus"))
    return out


def build(base: dict, entries: list[tuple[str, str]]) -> list[dict]:
    n, new = len(entries), []
    for i, (block, kind) in enumerate(entries, 1):
        if kind == "campus":
            name = block.split("\n", 1)[0]
            ar = CAMPUS_AR[name]
            text = (f"{TITLE} > Contact Us > {name}\n\nLocation: NTI {name} campus ({ar})\n"
                    f"{block.split(chr(10), 1)[1].strip()}")
        else:
            name = re.match(r"NTI ([A-Za-z ]+):", block).group(1).strip()
            ar = BRANCH_AR[name]
            addr = block.split(":", 1)[1].strip()
            text = (f"{TITLE} > Contact Us > Creativa branches\n\nLocation: NTI {name} Creativa "
                    f"branch (مركز إبداع مصر الرقمية - {ar})\nAddress (العنوان): {addr}")
        cid = f"{base['record_id']}-{hashlib.sha1(text.encode()).hexdigest()[:16]}"
        words = len(text.split())
        r = dict(base, id=cid, chunk_id=cid, chunk_index=i, chunk_count=n, text=text,
                 embedding_text=PREFIX + text, word_count=words, token_count=int(words * 2.2),
                 embedding_token_count=int(words * 2.2) + 16, source_span=None,
                 previous_chunk_id=None, next_chunk_id=None)
        r["heading_path"] = [TITLE, "Contact Us", name]
        new.append(r)
    for a, b in zip(new, new[1:]):
        a["next_chunk_id"], b["previous_chunk_id"] = b["chunk_id"], a["chunk_id"]
    return new


def main(path: Path = CHUNKS) -> None:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    idx = [i for i, r in enumerate(rows) if r.get("title") == TITLE and r.get("record_type") == "initiative"]
    if not idx:
        sys.exit("contact chunks not found; nothing changed")
    if any("Location: NTI" in rows[i]["text"] for i in idx):
        sys.exit("already split; nothing changed")
    old = [rows[i] for i in idx]
    body = old[0]["text"].removeprefix(HEADER) + "".join(r["text"] for r in old[1:])
    entries = parse(body)
    new = build(old[0], entries)
    assert len(new) == 17, f"expected 17 locations, got {len(new)}"
    shutil.copy(path, path.with_suffix(".jsonl.bak"))
    rows[idx[0]: idx[-1] + 1] = new
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"replaced {len(old)} chunks with {len(new)}; total {len(rows)}. Backup: {path.with_suffix('.jsonl.bak')}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else CHUNKS)