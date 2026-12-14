"""報告與影片用圖表（matplotlib，PNG 300 dpi）。"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager

from config import FIGS, RESULTS

for f in font_manager.findSystemFonts():
    if "NotoSansCJK-Regular" in f or "NotoSansCJK-Medium" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({
    "font.family": ["Microsoft JhengHei", "PingFang TC", "Heiti TC", "Noto Sans CJK TC", "Noto Sans TC",
                    "Noto Sans CJK JP", "Arial Unicode MS", "WenQuanYi Zen Hei", "DejaVu Sans"],  # 依序找可用的中文字型
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#999999", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True, "font.size": 10,
})
BLUE, ORANGE, GRAY, TEXT2 = "#257de0", "#f47230", "#9c9c9c", "#666666"


def fig_ranking():
    """影響力排行榜：事件數 ≥ 30 的發言者，事件日 |SCAR| vs 同股票非事件日（安慰劑）。"""
    r = pd.read_csv(RESULTS / "speaker_ranking.csv").set_index("發言者")
    keep = r[r.納入排名].index
    s = pd.read_csv(RESULTS / "placebo_summary.csv")
    s = s[s.組別.isin(keep)].sort_values("事件平均|SCAR|")
    fig, ax = plt.subplots(figsize=(6.4, 0.5 * len(s) + 1.4))
    for i, (_, row) in enumerate(s.iterrows()):
        rr = r.loc[row.組別]
        ax.plot([rr["|SCAR|_CI下界"], rr["|SCAR|_CI上界"]], [i, i], color=BLUE, lw=2, solid_capstyle="round")
        ax.scatter(row["事件平均|SCAR|"], i, s=60, color=BLUE, zorder=3, edgecolor="white", linewidth=2)
        ax.scatter(row["安慰劑平均|SCAR|"], i, s=60, facecolor="white", edgecolor=ORANGE, linewidth=2, zorder=3)
        ax.text(max(rr["|SCAR|_CI上界"], row["安慰劑平均|SCAR|"]) + 0.02, i, f"n={int(row.事件數)}", va="center", color=TEXT2, fontsize=9)
    ax.set_yticks(range(len(s)), s.組別)
    ax.set_xlabel("平均 |SCAR|（CAR ÷ 該股平常兩日波動）")
    ax.scatter([], [], s=60, color=BLUE, label="發言事件（95% CI）")
    ax.scatter([], [], s=60, facecolor="white", edgecolor=ORANGE, linewidth=2, label="同股票非事件日")
    # 圖例放在圖外上方，避免蓋到 n= 標籤
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=9)
    ax.set_title("誰的嘴最靈？標準化後各發言者的股價反應大小", loc="left", fontsize=11, pad=24)
    lo = min(r.loc[keep, "|SCAR|_CI下界"].min(), s["安慰劑平均|SCAR|"].min())
    hi = r.loc[keep, "|SCAR|_CI上界"].max()
    ax.set_xlim(lo - 0.05, hi + 0.15)
    ax.set_ylim(-0.6, len(s) - 0.4)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_ranking.png", dpi=300)


def fig_context():
    """情境（發言形式 × 點名類型）：事件 |SCAR| − 安慰劑 |SCAR|。"""
    s = pd.read_csv(RESULTS / "placebo_summary.csv")
    s = s[s.組別.str.contains("・")].iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(s) + 1.2))
    for i, (_, row) in enumerate(s.iterrows()):
        sig = row.CI下界 > 0 or row.CI上界 < 0
        col = BLUE if sig else GRAY
        ax.plot([row.CI下界, row.CI上界], [i, i], color=col, lw=2, solid_capstyle="round")
        ax.scatter(row.差異, i, s=60, color=col, zorder=3, edgecolor="white", linewidth=2)
        ax.text(max(row.CI上界, 0) + 0.03, i, f"n={int(row.事件數)}", va="center", color=TEXT2, fontsize=9)
    ax.axvline(0, color="#999999", lw=1)
    ax.set_yticks(range(len(s)), s.組別)
    ax.set_xlabel("|SCAR| 差異：事件 − 同股票非事件日（95% CI，逐筆 bootstrap）")
    ax.set_title("在什麼情境下嘴才有用？（藍：CI 不含 0）", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_context.png", dpi=300)


def fig_classification():
    frames = [pd.read_csv(RESULTS / "classification_traditional.csv")]
    if (RESULTS / "classification_bert.csv").exists():
        frames.append(pd.read_csv(RESULTS / "classification_bert.csv"))
    c = pd.concat(frames).sort_values("macro-F1")
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for i, (_, row) in enumerate(c.iterrows()):
        base = row.模型.startswith("基準") or row.模型.startswith("非文字")
        col = GRAY if base else BLUE
        ax.plot([row["95%CI下界"], row["95%CI上界"]], [i, i], color=col, lw=2, solid_capstyle="round")
        ax.scatter(row["macro-F1"], i, s=60, color=col, zorder=3, edgecolor="white", linewidth=2)
        ax.text(row["95%CI上界"] + 0.005, i, f"{row['macro-F1']:.3f}", va="center", fontsize=9, color=TEXT2)
    ax.set_yticks(range(len(c)), c.模型)
    ax.set_xlabel("測試集 macro-F1（95% bootstrap CI）")
    ax.set_title("分類結果比較（灰：基準；藍：文字模型）", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_classification.png", dpi=300)


def fig_spillover():
    b = pd.read_csv(RESULTS / "spillover_by_speech.csv")
    b["label"] = b.發言者 + "・" + b.發言形式 + "・" + b.活動.str.slice(0, 18)
    b = b.sort_values("差異")
    fig, ax = plt.subplots(figsize=(7.2, 0.22 * len(b) + 1.4))
    for i, (_, row) in enumerate(b.iterrows()):
        ax.plot([row["沒被點名平均CAR(%)"], row["被點名平均CAR(%)"]], [i, i], color="#cccccc", lw=2, zorder=1)
        ax.scatter(row["沒被點名平均CAR(%)"], i, s=30, facecolor="white", edgecolor=ORANGE, linewidth=1.5, zorder=3)
        ax.scatter(row["被點名平均CAR(%)"], i, s=30, color=BLUE, zorder=3, edgecolor="white", linewidth=1)
    ax.axvline(0, color="#999999", lw=1)
    ax.set_yticks(range(len(b)), b.label, fontsize=7)
    ax.set_xlabel("台股平均 CAR[0,+1]（%）")
    ax.scatter([], [], s=40, color=BLUE, label="被點名的台股")
    ax.scatter([], [], s=40, facecolor="white", edgecolor=ORANGE, linewidth=1.5, label="同日沒被點名的台股")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=9)
    ax.set_title("外溢效應：被點名 vs 沒被點名的台灣供應鏈", loc="left", fontsize=11, pad=20)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_spillover.png", dpi=300)


if __name__ == "__main__":
    FIGS.mkdir(exist_ok=True)
    fig_ranking(); fig_context(); fig_classification(); fig_spillover()
    print("saved figures")
