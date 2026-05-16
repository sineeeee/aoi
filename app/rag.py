import logging
import numpy as np
from openai import AsyncOpenAI
from .db import load_records, RESULT_FIELDS
from .schemas import TicketResult

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "text-embedding-3-small"


async def embed_text(client: AsyncOpenAI, text: str) -> np.ndarray:
    resp = await client.embeddings.create(model=EMBEDDING_MODEL, input=text)
    return np.array(resp.data[0].embedding, dtype=np.float32)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


async def search(client: AsyncOpenAI, query: str, top_k: int) -> list[TicketResult]:
    logger.info("[RAG] 输入 | query=%s | top_k=%d", query, top_k)

    query_emb = await embed_text(client, query)
    records = load_records()

    scored = sorted(records, key=lambda r: _cosine(query_emb, r["embedding"]), reverse=True)

    results = []
    for r in scored[:top_k]:
        results.append(TicketResult(
            score=round(_cosine(query_emb, r["embedding"]), 4),
            **{f: r.get(f, "") for f in RESULT_FIELDS},
        ))

    ids = [r.ticket_id for r in results]
    scores = [r.score for r in results]
    logger.info("[RAG] 返回 top%d | ticket_ids=%s | scores=%s", top_k, ids, scores)

    return results
