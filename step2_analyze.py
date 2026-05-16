import os
import json
import asyncio
import openpyxl
from pathlib import Path
from openai import AsyncOpenAI
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

API_KEY = os.getenv("DEEPSEEK_API_KEY")
MODEL = "deepseek-v4-flash"
BASE_URL = "https://api.deepseek.com"

INPUT_FILE = "step1_output.xlsx"
OUTPUT_FILE = "output.jsonl"
BATCH_SIZE = 20
MAX_RETRIES = 3
RETRY_DELAY = 5

client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)

SYSTEM_PROMPT = """あなたはモバイルゲームのカスタマーサポートデータを専門とするアナリストです。
日本語のサポートメールを分析し、構造化されたJSONを返します。

【重要な指示】
- 日本語フィールド（_ja）は、メール原文の表現・語彙・文体を最大限に活かして記述すること。
  特にゲーム固有の名詞（アイテム名・イベント名・機能名など）は原文の表記をそのまま使用すること。
- 中国語フィールド（_zh）は日本語フィールドの自然な翻訳とすること。
- すべてのフィールドを必ず埋めること。省略・追加フィールド不可。"""


def build_user_prompt(ticket_id, first_email, last_email):
    return f"""以下のカスタマーサポートチケットを分析し、指定のJSON形式で返答してください。

=== チケットID ===
{ticket_id}

=== 1通目のメール（プレイヤーからの問い合わせ）===
{first_email}

=== 最後のメール（サポートの返信またはプレイヤーの追加連絡）===
{last_email}

=== 返却するJSONの仕様 ===
{{
  "ticket_id": <チケットID（整数）>,

  "user_problem_ja": "<1通目の「お問い合わせ内容」欄からプレイヤーの問題を原文のまま抽出する>",
  "user_problem_zh": "<上記の中国語訳>",

  "issue_type_ja": "<問題の種別を以下から1つ選ぶ：アカウント問題 / データ消失 / ログイン問題 / アイテム・課金問題 / 不具合・バグ / ご意見・ご要望 / その他>",
  "issue_type_zh": "<issue_type_jaの中国語訳：账号问题 / 数据丢失 / 登录问题 / 道具・充值问题 / 故障・Bug / 意见・建议 / 其他>",

  "platform": "<1通目から抽出：iOS / Google Play / 不明>",
  "device": "<1通目から抽出した端末名。不明の場合は「不明」>",
  "os": "<1通目から抽出したOSバージョン。不明の場合は「不明」>",
  "app_version": "<1通目から抽出したアプリバージョン。不明の場合は「不明」>",

  "support_action_ja": "<両メールの内容に基づき、サポートの対応内容を原文の語彙・文体を活かして日本語で簡潔に記述する（例：謝罪の上、追加情報を依頼 / 調査中として返答待ち依頼 / 仕様として説明し対応完了）。ゲーム固有の機能名やアイテム名はメール原文の表現を使用すること>",
  "support_action_zh": "<support_action_jaの中国語訳>",

  "required_info_ja": "<サポートがプレイヤーに依頼した追加情報を、原文の表現を使って日本語で列挙する。なければ「なし」>",
  "required_info_zh": "<required_info_jaの中国語訳。なければ「无」>",

  "final_reply_summary_ja": "<このチケットの対応経緯と結果を、原文の語彙・丁寧語のトーンを保ちつつ日本語でまとめる>",
  "final_reply_summary_zh": "<final_reply_summary_jaの中国語訳>",

  "reply_template_ja": "<最後のサポートメールを元に、再利用可能な標準日本語返信テンプレートを作成する。敬語・定型文はメール原文から引用し、個別情報は{{プレイヤー名}}のようにプレースホルダーに置き換える>",
  "reply_template_zh": "<reply_template_jaの中国語参考訳>"
}}

JSONオブジェクトのみ返すこと。余分なテキスト不可。"""


async def call_api_async(row):
    ticket_id, _, first_content, __, last_content = row
    prompt = build_user_prompt(ticket_id, first_content or "", last_content or "")

    for attempt in range(MAX_RETRIES):
        try:
            response = await client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
                max_tokens=4096,
            )
            result = json.loads(response.choices[0].message.content)
            result["raw_first_message"] = first_content or ""
            result["raw_last_message"] = last_content or ""
            return result
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                print(f"\n  [重试 {attempt+1}/{MAX_RETRIES}] 工单 {ticket_id} 出错: {e}")
                await asyncio.sleep(RETRY_DELAY)
            else:
                print(f"\n  [跳过] 工单 {ticket_id} 连续失败: {e}")
                return None


def load_processed_ids():
    ids = set()
    if Path(OUTPUT_FILE).exists():
        with open(OUTPUT_FILE, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        obj = json.loads(line)
                        ids.add(obj.get("ticket_id"))
                    except Exception:
                        pass
    return ids


async def main():
    processed_ids = load_processed_ids()
    print(f"已有 {len(processed_ids)} 条处理记录，将跳过这些工单。")

    wb = openpyxl.load_workbook(INPUT_FILE)
    ws = wb.active
    rows = list(ws.iter_rows(min_row=2, values_only=True))

    pending = [r for r in rows if r[0] not in processed_ids]
    total = len(pending)
    print(f"共 {len(rows)} 条，待处理 {total} 条，每批 {BATCH_SIZE} 个并发\n")

    batches = [pending[i:i + BATCH_SIZE] for i in range(0, total, BATCH_SIZE)]

    with open(OUTPUT_FILE, "a", encoding="utf-8") as out_f:
        with tqdm(total=total, desc="处理工单", unit="条") as bar:
            for batch in batches:
                results = await asyncio.gather(*[call_api_async(row) for row in batch])
                for result in results:
                    if result is not None:
                        out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
                out_f.flush()
                bar.update(len(batch))

    total_done = len(load_processed_ids())
    print(f"\n完成，output.jsonl 共 {total_done} 条记录。")


if __name__ == "__main__":
    asyncio.run(main())
