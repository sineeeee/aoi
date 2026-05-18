# ぽちゃガチョ！ Auto Reply Agent

基于 RAG + 多节点 AI 流水线的日文客服自动回复系统，面向中国客服团队处理日文游戏工单的场景。

（仓库占空间比较大是因为向量化后的database放在本地了，占了80M）

---

## 系统架构

```
原始邮件数据 (Excel)
       │
       ▼
┌──────────────────────────────────────────────────────────────┐
│                        数据预处理                             │
│   step1_clean.py  →  step2_analyze.py  →  step3_vectordb.py  │
│   工单清洗            AI 结构化分析          向量化 & 写入 SQLite │
└──────────────────────────┬───────────────────────────────────┘
                           │  tickets.db
                           ▼
┌──────────────────────────────────────────────────────────────┐
│                       FastAPI 服务                            │
│                                                              │
│   POST /chat/reply                                           │
│   ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌─────────┐  │
│   │  Node 1  │──▶│   RAG    │──▶│  Node 2  │──▶│ Review  │  │
│   │ 问题提取  │   │ 向量检索  │   │ 回复生成  │   │ 格式审查 │  │
│   │ (Flash)  │   │  top-8   │   │  (Pro)   │   │ (Flash) │  │
│   └──────────┘   └──────────┘   └──────────┘   └────┬────┘  │
│                                                      │ pass? │
│   ◀──────────── 审查不通过则完整重走，最多 3 次 ◀──────┘       │
│                                                              │
│   POST /rag/search        GET /health                        │
└──────────────────────────────────────────────────────────────┘
```

---

## 快速启动

### 环境准备

```bash
pip install -r requirements.txt
```

复制 `.env.example` 为 `.env` 并填入 API Key：

```
DEEPSEEK_API_KEY=your_deepseek_key
OPENAI_API_KEY=your_openai_key
```

### 数据预处理（`tickets.db` 已内置，可跳过）

```bash
python step1_clean.py       # 工单清洗，提取首末邮件
# 可以先进行手动清理一些低质量条目
python step2_analyze.py     # DeepSeek 结构化分析，20 并发
python step3_vectordb.py    # OpenAI Embedding 向量化，写入 SQLite
```

### 启动服务

```bash
uvicorn app.main:app --reload --port 8000
```

- 前端测试界面：双击打开 `index.html`（服务需运行在 8000 端口）

### 命令行测试

```bash
# 单封玩家邮件
python test_api.py "ダイヤを購入しましたが、反映されていません。"

# 多轮对话
python test_api.py "ログインできません" "ログアウトしてお試しください" "試しましたがまだできません"
```

---

## API 说明

### `POST /chat/reply` — 自动生成客服回复

输入邮件对话列表，经三节点 AI 处理后返回日文客服回复。

**请求体：**

| 字段 | 类型 | 说明 |
|------|------|------|
| `messages` | `EmailMessage[]` | 邮件对话列表，按时间顺序排列 |
| `messages[].role` | `string` | `"player"` 或 `"support"` |
| `messages[].content` | `string` | 邮件正文 |
| `top_k` | `int` | RAG 检索返回数量，默认 `8` |

```json
{
  "messages": [
    { "role": "player",  "content": "ダイヤを購入しましたが反映されていません。" },
    { "role": "support", "content": "ご連絡ありがとうございます。詳細を教えてください。" },
    { "role": "player",  "content": "購入から2時間経ちましたがまだ届いていません。" }
  ],
  "top_k": 8
}
```

**响应体：**

| 字段 | 类型 | 说明 |
|------|------|------|
| `extracted_query` | `string` | Node 1 提取的玩家问题描述（日文） |
| `issue_type_ja` | `string` | 问题类型分类（日文） |
| `rag_results` | `TicketResult[]` | RAG 检索到的相似历史工单 |
| `reply_ja` | `string` | 生成的日文客服回复正文 |

**`TicketResult` 字段：**

| 字段 | 类型 | 说明 |
|------|------|------|
| `ticket_id` | `int` | 工单 ID |
| `score` | `float` | 余弦相似度得分（0~1） |
| `user_problem_ja` | `string` | 玩家问题原文（日文） |
| `issue_type_ja` | `string` | 问题类型 |
| `support_action_ja` | `string` | 客服处理动作描述 |
| `required_info_ja` | `string` | 客服要求玩家补充的信息 |
| `final_reply_summary_ja` | `string` | 本工单的处理经过与结果 |
| `reply_template_ja` | `string` | 可复用的标准日文回复模板 |
| `raw_first_message` | `string` | 玩家原始首封邮件正文 |
| `raw_last_message` | `string` | 工单最后一封邮件正文（含回复链） |

```json
{
  "extracted_query": "ダイヤ購入後に反映されない",
  "issue_type_ja": "アイテム・課金問題",
  "rag_results": [
    {
      "ticket_id": 1234,
      "score": 0.9231,
      "user_problem_ja": "ダイヤを購入したが増えていない",
      "issue_type_ja": "アイテム・課金問題",
      "support_action_ja": "謝罪の上、プレイヤー情報と購入記録の提供を依頼",
      "required_info_ja": "プレイヤー名、アカウントID、購入日時、購入金額",
      "final_reply_summary_ja": "情報収集後に調査を実施し、補填対応を完了",
      "reply_template_ja": "いつもご利用いただきありがとうございます...",
      "raw_first_message": "お問い合わせ\nアカウントID : ...",
      "raw_last_message": "いつもご利用いただきありがとうございます..."
    }
  ],
  "reply_ja": "いつもご利用いただきありがとうございます。\n『ぽちゃガチョ！』サポート担当です。\n\nご不便をおかけし..."
}
```

---

### `POST /rag/search` — 向量检索历史工单

直接向量检索，不经过 AI 节点，返回最相似的历史工单列表。可用于调试和验证知识库质量。

**请求体：**

| 字段 | 类型 | 说明 |
|------|------|------|
| `query` | `string` | 检索查询文本（建议用日文） |
| `top_k` | `int` | 返回数量，默认 `8` |

```json
{ "query": "ダイヤが消えた", "top_k": 5 }
```

**响应体：**

| 字段 | 类型 | 说明 |
|------|------|------|
| `query` | `string` | 原始查询文本 |
| `results` | `TicketResult[]` | 按相似度降序排列的结果（字段同上） |

---

### `GET /health` — 健康检查

```json
{ "status": "ok", "records_in_memory": 2170 }
```

---

## 文件结构

```
.
├── app/
│   ├── main.py        # FastAPI 入口，三节点审查循环
│   ├── agent.py       # Node1 / Node2 / Node3 Review
│   ├── rag.py         # 余弦相似度向量检索
│   ├── db.py          # SQLite 读取 + embedding 内存缓存
│   ├── log_db.py      # run_logs 运行日志写入
│   └── schemas.py     # Pydantic 数据模型
├── step1_clean.py     # 数据清洗
├── step2_analyze.py   # AI 结构化分析（20 并发）
├── step3_vectordb.py  # 向量化 & 入库
├── test_api.py        # 简易命令行测试脚本
├── index.html         # 简易前端测试界面
├── tickets.db         # SQLite 知识库（向量 + 运行日志）
├── requirements.txt
├── .env.example
└── README.md
```
