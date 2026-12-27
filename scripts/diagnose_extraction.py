"""Diagnose character-extraction gaps for a session.

Three signals:
  1. checkpoint lag  - pipeline stopped advancing (last-character-message vs total)
  2. last error      - pipeline recorded a failure
  3. missing names   - names spoken/bolded in recent chat with no profile file
"""

import os
import re
import sys
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8")

SID = int(sys.argv[1]) if len(sys.argv) > 1 else 9
WINDOW = int(sys.argv[2]) if len(sys.argv) > 2 else 400

BASE = f"data/memory/{SID}"
CHARS = f"{BASE}/characters"
STATE = f"{BASE}/memory_state.md"
CHAT = f"{BASE}/chat.md"

# ---- 1. checkpoint lag ---------------------------------------------------
state = open(STATE, encoding="utf-8").read() if os.path.exists(STATE) else ""


def field(name):
    m = re.search(rf"<!-- {name}: (.*?) -->", state)
    return m.group(1) if m else "?"


chat_text = open(CHAT, encoding="utf-8").read() if os.path.exists(CHAT) else ""
total = len(re.findall(r"^## \[\d+\]", chat_text, re.M)) or chat_text.count("\n## ")

last_char = field("last-character-message")
last_mem = field("last-memory-message")
err_len = field("last-error-length")

print(f"=== session {SID} ===")
print(f"total messages       : {total}")
print(f"last-character-message: {last_char}")
print(f"last-memory-message   : {last_mem}")
try:
    lag = total - int(last_char)
    flag = "  <-- LAGGING" if lag > 50 else ""
    print(f"character lag        : {lag}{flag}")
except ValueError:
    pass

print(f"last-error-length    : {err_len}")
if err_len not in ("0", "?"):
    i = state.find("## Last Error")
    print("ERROR RECORDED:\n" + state[i : i + 400])

# ---- 2. profiles on disk -------------------------------------------------
known = {f[:-3] for f in os.listdir(CHARS) if f.endswith(".md")} if os.path.isdir(CHARS) else set()
print(f"\nprofiles on disk     : {len(known)}")

# ---- 3. candidate names in recent chat ----------------------------------
blocks = re.split(r"^## ", chat_text, flags=re.M)[-WINDOW:]
recent = "\n".join(blocks)

# CJK names in bold markers or followed by speech verbs
cands = Counter()
for m in re.finditer(r"\*\*([\u4e00-\u9fff]{2,4})(?:·[^*]{0,20})?\*\*", recent):
    cands[m.group(1)] += 1
for m in re.finditer(r"([\u4e00-\u9fff]{2,4})(?:说|问|笑|点头|摇头|看着|走过来|坐下)", recent):
    cands[m.group(1)] += 1

STOP = {
    "当前状态", "关键事件", "基本信息", "人物关系", "性格特点", "亲密值",
    "第二天", "这时候", "另一边", "所有人", "两个人", "三个人", "大家",
}
missing = [
    (n, c) for n, c in cands.most_common()
    if n not in known and n not in STOP and c >= 3
]

print(f"\ncandidates in last {WINDOW} blocks with NO profile (count>=3):")
if not missing:
    print("  (none)")
for n, c in missing[:25]:
    print(f"  {n:8} x{c}")
