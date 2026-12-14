"""工作包一：下載 YouTube 字幕當逐字稿（存成 JSON：[{start, duration, text}]）。"""
import json
import time

import pandas as pd
from youtube_transcript_api import YouTubeTranscriptApi

from config import ROOT, RAW


def main():
    # 演講與專訪（含 Bonus 大會）都讀；已有逐字稿的跳過
    speeches = pd.concat([pd.read_csv(ROOT / "data" / "speeches.csv"),
                          pd.read_csv(ROOT / "data" / "interviews.csv")], ignore_index=True)
    out_dir = RAW / "transcripts"
    out_dir.mkdir(parents=True, exist_ok=True)
    api = YouTubeTranscriptApi()
    for _, row in speeches.iterrows():
        out = out_dir / f"{row.speech_id}.json"
        if out.exists():
            continue
        for attempt in range(3):
            try:
                t = api.fetch(row.video_id, languages=["en", "en-US"])
                data = [{"start": s.start, "duration": s.duration, "text": s.text} for s in t.snippets]
                out.write_text(json.dumps(data, ensure_ascii=False))
                print(row.speech_id, row.event, len(data), "snippets")
                break
            except Exception as e:  # noqa: BLE001
                print(row.speech_id, "attempt", attempt + 1, "failed:", repr(e)[:200])
                time.sleep(5)
        time.sleep(2)


if __name__ == "__main__":
    main()
