"""
用法：
  python test_api.py "玩家邮件1" "客服回复" "玩家追问" ...
  python test_api.py                  # 使用默认示例

角色按顺序自动交替：player → support → player → support ...
"""

import sys
import json
import urllib.request
import urllib.error

API_URL = "http://localhost:8000/chat/reply"

DEFAULT_MESSAGES = [
    {
        "role": "player",
        "content": (
            "お問い合わせ\n"
            "アカウントID : \n"
            "アプリバージョン : 1.1.4\n"
            "ご利用のOSバージョン : iOS17\n"
            "ご利用端末名 : iPhone14\n"
            "お問い合わせ内容の種類 : 不具合について\n"
            "ご利用環境 : iOS\n"
            "お問い合わせ内容 ：\n"
            "イベントのアイテムを購入したのですが、ダイヤが減っているのにアイテムが届いていません。"
        ),
    }
]


def build_messages(args):
    roles = ["player", "support"] * 10
    return [{"role": roles[i], "content": content} for i, content in enumerate(args)]


def call_api(messages):
    body = json.dumps({"messages": messages, "top_k": 8}).encode("utf-8")
    req = urllib.request.Request(
        API_URL,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        print(f"HTTP {e.code}: {e.read().decode()}")
        sys.exit(1)
    except urllib.error.URLError as e:
        print(f"接続エラー: {e.reason}\nサーバーが localhost:8000 で起動しているか確認してください。")
        sys.exit(1)


def main():
    messages = build_messages(sys.argv[1:]) if len(sys.argv) > 1 else DEFAULT_MESSAGES
    result = call_api(messages)
    print(result.get("reply_ja", ""))


if __name__ == "__main__":
    main()
