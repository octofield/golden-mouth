"""掃描瀏覽器結果檔，取出 BEGIN_Ixx{meta,data}END_Ixx，存成逐字稿與 metadata。"""
import glob, json, re
from pathlib import Path
import pandas as pd
OUT = Path("/home/claude/whos_mouth/data/raw/transcripts"); OUT.mkdir(parents=True, exist_ok=True)
found = {}
for f in sorted(glob.glob("/tmp/claude-tool-results/*/*.txt") + glob.glob("/tmp/claude-tool-results/*/*.json")):
    raw = Path(f).read_text(errors="ignore")
    try:
        txt = "\n".join(x.get("text", "") for x in json.loads(raw))
    except Exception:
        txt = raw
    for m in re.finditer(r"BEGIN_(I\d\d)(.*?)END_\1", txt, re.S):
        sid, s = m.group(1), m.group(2)
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            try:
                obj = json.loads(json.loads('"' + s + '"'))
            except Exception as e:
                print("parse fail", sid, f[-40:], e); continue
        if len(obj.get("data", [])) >= len(found.get(sid, {}).get("data", [])):
            found[sid] = obj
meta = []
for sid, obj in sorted(found.items()):
    data = obj["data"]
    out = [{"start": float(a), "duration": 0.0, "text": b} for a, b in data]
    (OUT / f"{sid}.json").write_text(json.dumps(out, ensure_ascii=False))
    meta.append({"sid": sid, **obj["meta"], "n_segs": len(out)})
m = pd.DataFrame(meta)
m.to_csv("/home/claude/whos_mouth/data/raw/interviews_meta.csv", index=False)
print(m[["sid", "vid", "title", "pub", "live", "n_segs"]].to_string())
