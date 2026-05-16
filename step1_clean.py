import openpyxl
from collections import defaultdict

INPUT_FILE = "脱敏数据2026.2.10.xlsx"
OUTPUT_FILE = "step1_output.xlsx"

wb_in = openpyxl.load_workbook(INPUT_FILE)
ws_in = wb_in.active

# ticket_id -> {seq_num: content}
tickets = defaultdict(dict)

for row in ws_in.iter_rows(min_row=2, values_only=True):
    ticket_id, seq_num, content = row
    if ticket_id is None:
        continue
    tickets[ticket_id][seq_num] = content

wb_out = openpyxl.Workbook()
ws_out = wb_out.active
ws_out.title = "Sheet1"

ws_out.append(["工单ID", "第一封邮件序号", "第一封邮件内容", "最后一封邮件序号", "最后一封邮件内容"])

skipped = 0
for ticket_id, emails in sorted(tickets.items(), reverse=True):
    last_seq = max(emails.keys())
    if last_seq == 1:
        skipped += 1
        continue

    first_content = emails.get(1, "")
    last_content = emails[last_seq]

    ws_out.append([ticket_id, 1, first_content, last_seq, last_content])

wb_out.save(OUTPUT_FILE)
kept = len(tickets) - skipped
print(f"处理完成：共 {len(tickets)} 个工单，跳过单封邮件工单 {skipped} 个，保留 {kept} 个，输出到 {OUTPUT_FILE}")

# 打印前5行验证
print("\n前5行预览：")
for i, row in enumerate(ws_out.iter_rows(values_only=True)):
    if i >= 6:
        break
    col1, col2, col3, col4, col5 = row
    preview3 = str(col3)[:50].replace('\n', ' ') if col3 else ""
    preview5 = str(col5)[:50].replace('\n', ' ') if col5 else ""
    print(f"  [{col1}] seq1={col2} | first='{preview3}...' | last_seq={col4} | last='{preview5}...'")
