"""python -m app.feedback.report [--limit N]: how visitors rated their chats, lowest first.

Reads the feedback database (FEEDBACK_DB_PATH). Comments were scrubbed before they were stored."""

import argparse

from app import config
from app.feedback.store import SqliteFeedbackStore


def summarize(rows: list[dict], limit: int = 10) -> dict:
    rated = [row for row in rows if row["outcome"] == "rated"]
    stars = [row["stars"] for row in rated]
    return {
        "rated": len(rated),
        "skipped": sum(1 for row in rows if row["outcome"] == "skipped"),
        "average_stars": round(sum(stars) / len(stars), 2) if stars else None,
        "lowest": sorted(rated, key=lambda row: (row["stars"], row["created_at"]))[:limit],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=10, help="how many low-rated chats to list")
    args = parser.parse_args()
    summary = summarize(SqliteFeedbackStore(config.FEEDBACK_DB_PATH).rows(), args.limit)
    print(f"rated: {summary['rated']}  skipped: {summary['skipped']}  average: {summary['average_stars']}")
    for row in summary["lowest"]:
        comment = f"  \"{row['comment']}\"" if row["comment"] else ""
        print(f"  {row['stars']}★  {row['created_at']}  {row['session_hash'][:10]}{comment}")


if __name__ == "__main__":
    main()
