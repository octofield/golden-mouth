"""掃描內建瀏覽器存下的所有結果檔，取出 BEGIN_Sxx...END_Sxx 之間的逐字稿。"""
import glob, json, re
from pathlib import Path
OUT = Path("/home/claude/whos_mouth/data/raw/transcripts"); OUT.mkdir(parents=True, exist_ok=True)
found = {}
for f in sorted(glob.glob("/tmp/claude-tool-results/*/*.txt")):
    raw = Path(f).read_text()
    try:
        txt = "\n".join(x.get("text", "") for x in json.loads(raw))
    except Exception:
        txt = raw
    for m in re.finditer(r"BEGIN_(S\d\d)(\[.*?\])END_\1", txt, re.S):
        sid, s = m.group(1), m.group(2)
        try:
            data = json.loads(s)
        except json.JSONDecodeError:
            data = json.loads(s.encode().decode("unicode_escape"))
        found[sid] = data
    for m in re.finditer(r"NOBTN_(S\d\d)", txt):
        print("no transcript button:", m.group(1))
for sid, data in sorted(found.items()):
    out = [{"start": float(a), "duration": 0.0, "text": b} for a, b in data]
    (OUT / f"{sid}.json").write_text(json.dumps(out, ensure_ascii=False))
    print(sid, len(out), "segs, last", out[-1]["start"] if out else None)
