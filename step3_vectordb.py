import os
import json
import sqlite3
import asyncio
from pathlib import Path
from openai import AsyncOpenAI
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
EMBEDDING_MODEL = "text-embedding-3-small"
EMBED_BATCH_SIZE = 100      # 每批并发向量化数量
INPUT_FILE = "output.jsonl"
DB_FILE = "tickets.db"

client = AsyncOpenAI(api_key=OPENAI_API_KEY)

FIELDS = [
    "ticket_id", "user_problem_ja", "user_problem_zh",
    "issue_type_ja", "issue_type_zh",
    "platform", "device", "os", "app_version",
    "support_action_ja", "support_action_zh",
    "required_info_ja", "required_info_zh",
    "final_reply_summary_ja", "final_reply_summary_zh",
    "reply_template_ja", "reply_template_zh",
    "raw_first_message", "raw_last_message",
    "embedding_text", "embedding_json",
]


def init_db(conn):
    cols = []
    for f in FIELDS:
        if f == "ticket_id":
            cols.append("ticket_id INTEGER PRIMARY KEY")
        else:
            cols.append(f"{f} TEXT")
    conn.execute(f"CREATE TABLE IF NOT EXISTS tickets ({', '.join(cols)})")
    conn.commit()


def load_jsonl(path):
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except Exception:
                    pass
    return records


def get_existing_ids(conn):
    rows = conn.execute("SELECT ticket_id FROM tickets").fetchall()
    return {r[0] for r in rows}


async def embed_batch(texts):
    resp = await client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in resp.data]


async def main():
    records = load_jsonl(INPUT_FILE)
    print(f"读取 {len(records)} 条记录")

    conn = sqlite3.connect(DB_FILE)
    init_db(conn)

    existing_ids = get_existing_ids(conn)
    pending = [r for r in records if r["ticket_id"] not in existing_ids]
    print(f"已入库 {len(existing_ids)} 条，待处理 {len(pending)} 条")

    if not pending:
        print("全部已完成。")
        conn.close()
        return

    # 准备 embedding_text
    for r in pending:
        r["embedding_text"] = r.get("user_problem_ja", "") + "\n" + r.get("issue_type_ja", "")

    # 分批并发向量化并写库
    batches = [pending[i:i + EMBED_BATCH_SIZE] for i in range(0, len(pending), EMBED_BATCH_SIZE)]

    with tqdm(total=len(pending), desc="向量化 & 入库", unit="条") as bar:
        for batch in batches:
            texts = [r["embedding_text"] for r in batch]
            embeddings = await embed_batch(texts)

            rows = []
            for r, emb in zip(batch, embeddings):
                r["embedding_json"] = json.dumps(emb)
                rows.append(tuple(r.get(f, "") for f in FIELDS))

            conn.executemany(
                f"INSERT OR REPLACE INTO tickets ({','.join(FIELDS)}) VALUES ({','.join(['?']*len(FIELDS))})",
                rows,
            )
            conn.commit()
            bar.update(len(batch))

    total = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
    print(f"\n完成。{DB_FILE} 共 {total} 条记录。")
    conn.close()


if __name__ == "__main__":
    asyncio.run(main())
