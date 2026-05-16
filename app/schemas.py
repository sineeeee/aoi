from pydantic import BaseModel
from typing import List


class RAGSearchRequest(BaseModel):
    query: str
    top_k: int = 8


class TicketResult(BaseModel):
    ticket_id: int
    score: float
    user_problem_ja: str
    issue_type_ja: str
    support_action_ja: str
    required_info_ja: str
    final_reply_summary_ja: str
    reply_template_ja: str
    raw_first_message: str
    raw_last_message: str


class RAGSearchResponse(BaseModel):
    query: str
    results: List[TicketResult]


class EmailMessage(BaseModel):
    role: str       # "player" | "support"
    content: str


class ChatRequest(BaseModel):
    messages: List[EmailMessage]
    top_k: int = 8


class ChatResponse(BaseModel):
    extracted_query: str
    issue_type_ja: str
    rag_results: List[TicketResult]
    reply_ja: str
