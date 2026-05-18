import sqlite3
import json
from datetime import datetime, timezone, timedelta
from pathlib import Path

DB_FILE = Path(__file__).parent.parent / "tickets.db"
TZ_UTC8 = timezone(timedelta(hours=8))

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS run_logs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp     TEXT NOT NULL,
    input_msgs    TEXT,

    extract_1     TEXT,
    extract_2     TEXT,
    extract_3     TEXT,
    extract_4     TEXT,

    rag_1         TEXT,
    rag_2         TEXT,
    rag_3         TEXT,
    rag_4         TEXT,

    reply_1       TEXT,
    reply_2       TEXT,
    reply_3       TEXT,
    reply_4       TEXT,

    final_attempt INTEGER,
    review_passed INTEGER
)
"""


def init_log_table():
    conn = sqlite3.connect(DB_FILE)
    conn.execute(_CREATE_TABLE)
    conn.commit()
    conn.close()


def insert_run_log(
    input_messages: list,
    extracts: list,   # list of dict, one per attempt
    rags: list,       # list of list[int] (ticket_ids), one per attempt
    replies: list,    # list of str, one per attempt
    final_attempt: int,
    review_passed: bool,
):
    timestamp = datetime.now(TZ_UTC8).strftime("%Y-%m-%d %H:%M:%S")

    def _json(lst, i):
        if i >= len(lst):
            return None
        v = lst[i]
        return json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v

    conn = sqlite3.connect(DB_FILE)
    conn.execute(
        """INSERT INTO run_logs
           (timestamp, input_msgs,
            extract_1, extract_2, extract_3, extract_4,
            rag_1, rag_2, rag_3, rag_4,
            reply_1, reply_2, reply_3, reply_4,
            final_attempt, review_passed)
           VALUES (?,?, ?,?,?,?, ?,?,?,?, ?,?,?,?, ?,?)""",
        (
            timestamp,
            json.dumps(input_messages, ensure_ascii=False),
            _json(extracts, 0), _json(extracts, 1), _json(extracts, 2), _json(extracts, 3),
            _json(rags, 0),     _json(rags, 1),     _json(rags, 2),     _json(rags, 3),
            _json(replies, 0),  _json(replies, 1),  _json(replies, 2),  _json(replies, 3),
            final_attempt,
            1 if review_passed else 0,
        ),
    )
    conn.commit()
    conn.close()
