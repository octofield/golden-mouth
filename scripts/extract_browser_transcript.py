"""從內建瀏覽器 javascript_tool 存下的結果檔取出逐字稿 JSON。usage: extract.py <result.txt> <SID>"""
import json, re, sys
from pathlib import Path
raw = Path(sys.argv[1]).read_text()
try:
    txt = "".join(x.get("text", "") for x in json.loads(raw))
except Exception:
    txt = raw
sid = sys.argv[2]
m = re.search(r"BEGIN_" + sid + r"(.*?)END_" + sid, txt, re.S)
s = m.group(1)
try:
    data = json.loads(s)
except json.JSONDecodeError:
    data = json.loads(json.loads('"' + s + '"'))  # 若被當成 JSON 字串再跳脫一次
out = [{"start": float(a), "duration": 0.0, "text": b} for a, b in data]
p = Path("/home/claude/whos_mouth/data/raw/transcripts") / f"{sid}.json"
p.write_text(json.dumps(out, ensure_ascii=False))
print(sid, len(out), "segments; last at", out[-1]["start"], "s;", out[len(out)//2]["text"][:60])
