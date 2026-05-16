import sqlite3
import json
import numpy as np
from pathlib import Path

DB_FILE = Path(__file__).parent.parent / "tickets.db"

# 启动时加载一次，驻留内存
_cache: list | None = None

RESULT_FIELDS = [
    "ticket_id", "user_problem_ja",
    "issue_type_ja",
    "support_action_ja",
    "required_info_ja",
    "final_reply_summary_ja",
    "reply_template_ja",
    "raw_first_message",
    "raw_last_message",
]


def load_records() -> list:
    global _cache
    if _cache is not None:
        return _cache

    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    query_fields = ", ".join(RESULT_FIELDS) + ", embedding_json"
    rows = conn.execute(
        f"SELECT {query_fields} FROM tickets WHERE embedding_json IS NOT NULL AND embedding_json != ''"
    ).fetchall()
    conn.close()

    records = []
    for row in rows:
        d = dict(row)
        emb_raw = d.pop("embedding_json")
        d["embedding"] = np.array(json.loads(emb_raw), dtype=np.float32)
        records.append(d)

    _cache = records
    return _cache
