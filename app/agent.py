import json
import logging
from openai import AsyncOpenAI
from .schemas import EmailMessage, TicketResult

logger = logging.getLogger(__name__)

EXTRACT_MODEL = "deepseek-v4-flash"   # 节点1：简单提取，用 flash 足够
REPLY_MODEL = "deepseek-v4-pro"       # 节点2：生成高质量回复，用 pro

# ── 节点1：从对话中提取查询意图 ──────────────────────────────────────────

EXTRACT_SYSTEM = """あなたはモバイルゲーム「ぽちゃガチョ！」のカスタマーサポートアナリストです。
以下のメール会話を分析し、プレイヤーの現在の問題をJSON形式で返してください。

【指示】
- player のメールからプレイヤーの問題を抽出し、日本語で簡潔に記述すること
- 複数回のやり取りがある場合、最新のプレイヤーメッセージを優先すること
- ゲーム固有の名詞（アイテム名・イベント名など）はそのまま使用すること

返却形式（JSONのみ、余分なテキスト不可）:
{
  "query": "<プレイヤーの問題を日本語で簡潔に記述>",
  "issue_type_ja": "<アカウント問題 / データ消失 / ログイン問題 / アイテム・課金問題 / 不具合・バグ / ご意見・ご要望 / その他>"
}"""


def _format_conversation(messages: list[EmailMessage]) -> str:
    lines = []
    for i, m in enumerate(messages, 1):
        role_label = "【プレイヤー】" if m.role == "player" else "【サポート】"
        lines.append(f"--- {i}通目 {role_label} ---\n{m.content}")
    return "\n\n".join(lines)


async def extract_query(client: AsyncOpenAI, messages: list[EmailMessage]) -> dict:
    conversation = _format_conversation(messages)
    resp = await client.chat.completions.create(
        model=EXTRACT_MODEL,
        messages=[
            {"role": "system", "content": EXTRACT_SYSTEM},
            {"role": "user", "content": conversation},
        ],
        response_format={"type": "json_object"},
        temperature=0.1,
        max_tokens=512,
    )
    result = json.loads(resp.choices[0].message.content)
    logger.info(
        "[Agent节点1] 提取结果 | query=%s | issue_type_ja=%s",
        result.get("query", ""),
        result.get("issue_type_ja", ""),
    )
    return result


# ── 节点2：整合原始对话 + RAG 结果，生成回复 ────────────────────────────

REPLY_SYSTEM = """あなたは日本語モバイルゲーム「ぽちゃガチョ！」のカスタマーサポート担当です。
以下に提供されるのは、プレイヤーから届いた実際のお問い合わせメールおよびこれまでの対応履歴です。
また、社内の類似対応事例も参考情報として提供されます。
これらをもとに、次のサポート返信メールを日本語で作成してください。

【返信作成のガイドライン】
1. 丁寧な敬語を使用すること。
2. 提供された類似対応事例の対応フローおよび返信テンプレートを参考にし、同様の問題には同様の手順で対応すること。
3. 問題の解決に必要な情報が不足している場合は、無理に解決策を提示しようとせず、まず必要な情報をプレイヤーに確認・依頼すること。その際は類似事例で収集していた情報項目（required_info）を参考にすること。
4. 対応は段階的に行うこと。一通のメールですべてを解決しようとせず、類似事例の対応フロー（support_action）に沿って進めること。
5. 類似事例の情報および現在の会話内容から問題の原因が明確に特定でき、解決策を確実に提示できる場合のみ、具体的な解決策を案内すること。
6. ゲーム固有のアイテム名・イベント名・機能名は原文の表記をそのまま使用すること。
7. 返信本文のみを返すこと（余分な説明・注釈・コメント不要）。
8. 返信の末尾は必ず以下の2行で締めること：
   今後とも『ぽちゃガチョ！』をよろしくお願いいたします。

   ※本メール内容の無断掲載、無断複製、転送はお控えください。"""


def _format_rag(results: list[TicketResult]) -> str:
    parts = []
    for i, r in enumerate(results, 1):
        parts.append(
            f"[類似事例{i}] 類似度スコア={r.score} / 問題種別={r.issue_type_ja}\n"
            f"  プレイヤーの問題（要約） : {r.user_problem_ja}\n"
            f"  ── プレイヤー原文メール ──\n{r.raw_first_message.strip()}\n"
            f"  ── サポート返信原文 ──\n{r.raw_last_message.strip()}\n"
            f"  過去の対応内容    : {r.support_action_ja}\n"
            f"  収集した情報      : {r.required_info_ja}\n"
            f"  対応経緯・結果    : {r.final_reply_summary_ja}\n"
            f"  返信テンプレート  :\n{r.reply_template_ja}"
        )
    return "\n\n".join(parts)


async def generate_reply(
    client: AsyncOpenAI,
    messages: list[EmailMessage],
    rag_results: list[TicketResult],
    extracted: dict,
) -> str:
    conversation = _format_conversation(messages)
    rag_context = _format_rag(rag_results)

    user_content = f"""=== プレイヤーからのお問い合わせ（現在の対応履歴） ===
{conversation}

=== 今回の問い合わせ内容の分析結果 ===
問題の概要 : {extracted.get('query', '')}
問題の種別 : {extracted.get('issue_type_ja', '')}

=== 社内類似対応事例（参考情報） ===
{rag_context}

上記の情報をもとに、次のサポート返信メールを作成してください。"""

    resp = await client.chat.completions.create(
        model=REPLY_MODEL,
        messages=[
            {"role": "system", "content": REPLY_SYSTEM},
            {"role": "user", "content": user_content},
        ],
        temperature=0.3,
        max_tokens=4096,
    )

    msg = resp.choices[0].message
    content = msg.content

    # deepseek-v4-pro 推理模型：正文在 content，思维链在 reasoning_content
    # 若 content 为空则尝试取 reasoning_content 作为降级输出
    if not content:
        reasoning = getattr(msg, "reasoning_content", None)
        logger.warning(
            "[Agent节点2] content 为空，model=%s | reasoning_content 存在=%s",
            REPLY_MODEL, bool(reasoning),
        )
        content = reasoning or ""

    logger.info("[Agent节点2] 生成完成，model=%s | 字数=%d", REPLY_MODEL, len(content))
    return content.strip()


# ── 节点3：审查回复格式与完整性 ──────────────────────────────────────────

REVIEW_MODEL = "deepseek-v4-flash"

REVIEW_SYSTEM = """あなたはカスタマーサポートメールの品質検査担当です。
渡された「返信メール本文」が、送信可能な正常なメール本文として成立しているかどうかだけを審査します。
内容の正しさや対応方針の妥当性は審査対象外です。

【審査チェックリスト】
1. 本文が空でないこと、または極端に短すぎないこと（10文字未満は不合格）
2. AIの思考過程・推論メモ・自己言及（「以下に返信します」「上記を踏まえ」など）が本文に混入していないこと
3. 文章が途中で切れていないこと（文末が「。」「ください。」「います。」などで正常に完結していること）
4. 末尾に「今後とも『ぽちゃガチョ！』をよろしくお願いいたします。」が含まれていること
5. 末尾に「※本メール内容の無断掲載、無断複製、転送はお控えください。」が含まれていること

すべて満たしていれば pass: true、1つでも欠けていれば pass: false。

返却形式（JSONのみ、余分なテキスト不可）:
{
  "pass": true または false,
  "reason": "<不合格の場合、どのチェックに引っかかったかを日本語で1行で記述。合格の場合は「問題なし」>"
}"""


async def review_reply(client: AsyncOpenAI, reply_ja: str) -> dict:
    resp = await client.chat.completions.create(
        model=REVIEW_MODEL,
        messages=[
            {"role": "system", "content": REVIEW_SYSTEM},
            {"role": "user", "content": f"=== 審査対象の返信メール本文 ===\n{reply_ja}"},
        ],
        response_format={"type": "json_object"},
        temperature=0.0,
        max_tokens=4096,
    )

    msg = resp.choices[0].message
    raw = msg.content or getattr(msg, "reasoning_content", None) or ""
    # strip markdown code fences if present
    raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()

    try:
        result = json.loads(raw)
    except Exception:
        logger.warning("[Review節点3] JSON解析失败，raw=%r，默认 pass=False", raw[:200])
        result = {"pass": False, "reason": f"レビュー結果のJSON解析に失敗しました: {raw[:100]}"}

    logger.info(
        "[Review節点3] pass=%s | reason=%s",
        result.get("pass"),
        result.get("reason", ""),
    )
    return result
