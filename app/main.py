import os
import logging
from contextlib import asynccontextmanager
from dotenv import load_dotenv

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
from fastapi import FastAPI, HTTPException
from openai import AsyncOpenAI

from .db import load_records
from .rag import search
from .agent import extract_query, generate_reply
from .schemas import (
    RAGSearchRequest, RAGSearchResponse,
    ChatRequest, ChatResponse,
)

load_dotenv()

openai_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
deepseek_client = AsyncOpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    records = load_records()
    print(f"[startup] 加载 {len(records)} 条向量记录到内存")
    yield


app = FastAPI(
    title="ぽちゃガチョ！ CS Agent API",
    description="基于RAG的日文客服自动回复系统",
    version="1.0.0",
    lifespan=lifespan,
)


@app.post("/rag/search", response_model=RAGSearchResponse, summary="向量检索相似工单")
async def rag_search(req: RAGSearchRequest):
    """
    输入查询文本，返回向量数据库中最相似的 top_k 条历史工单。
    embedding 使用 OpenAI text-embedding-3-small 计算，相似度为余弦相似度。
    """
    try:
        results = await search(openai_client, req.query, req.top_k)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return RAGSearchResponse(query=req.query, results=results)


@app.post("/chat/reply", response_model=ChatResponse, summary="AI自动生成客服回复")
async def chat_reply(req: ChatRequest):
    """
    输入邮件对话列表（role: player/support），经过两步 AI 处理后返回日文客服回复：
    1. DeepSeek-V4-Pro 分析对话，提取问题意图和类型作为 RAG query
    2. 检索相似历史工单（top_k）
    3. DeepSeek-V4-Pro 综合原始对话 + RAG 结果，生成专业日文回复
    """
    if not req.messages:
        raise HTTPException(status_code=400, detail="messages 不能为空")

    try:
        # 节点1：提取查询意图
        extracted = await extract_query(deepseek_client, req.messages)
        query = extracted.get("query", "")
        issue_type_ja = extracted.get("issue_type_ja", "その他")

        # 检索 RAG
        rag_results = await search(openai_client, query, req.top_k)

        # 节点2：生成回复
        reply_ja = await generate_reply(deepseek_client, req.messages, rag_results, extracted)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return ChatResponse(
        extracted_query=query,
        issue_type_ja=issue_type_ja,
        rag_results=rag_results,
        reply_ja=reply_ja,
    )


@app.get("/health")
async def health():
    records = load_records()
    return {"status": "ok", "records_in_memory": len(records)}
