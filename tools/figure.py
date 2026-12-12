"""Regenerate the report's interval chart from the three paired service launches."""

from pathlib import Path
from statistics import median

from tools.analyze import changes, summarize


def render():
    stats = summarize()
    series = [
        (256, 32, 1),
        (512, 32, 1),
        (4096, 32, 1),
        (32768, 32, 1),
        (512, 128, 8),
        (4096, 128, 8),
    ]
    parts = [
        """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 970 438" role="img" aria-labelledby="title description">
<title id="title">同一输入下，首字等待缩短了多少</title>
<desc id="description">每行是三轮配对结果。横线为最小到最大值，圆点为中位数，越靠右表示节省越多。</desc>
<rect width="970" height="438" rx="12" fill="#f3f7f8"/>
<g font-family="system-ui,Microsoft YaHei,sans-serif" font-size="16" fill="#193844">
<text x="32" y="42" font-weight="700" font-size="23">首字等待缩短幅度</text>
<text x="935" y="40" text-anchor="end" fill="#456372">黎曼 IQ3　/　63 个张量重排　/　单卡 L40</text>
<text x="32" y="92" fill="#466572">输入 / 输出 · 并发</text>
<text x="932" y="92" fill="#466572" text-anchor="end">中位数</text>"""
    ]
    for n in range(0, 11, 2):
        x = 244 + 57 * n
        parts.append(
            f'<text x="{x}" y="92" text-anchor="middle" fill="#466572">{n}%</text><path d="M{x} 108V368" stroke="#d6e2e5"/>'
        )
    for i, (k, n, c) in enumerate(series):
        base, opt = [stats["paired", arm, k, n, c]["first"] for arm in ("stock", "pair")]
        samples = [-x for x in changes(base, opt)]
        value = median(samples)
        a, b, m = [244 + 57 * x for x in [min(samples), max(samples), value]]
        y = 129 + 43 * i
        color = "#007369" if c == 1 else "#315e9d"
        parts.append(f'''<text x="32" y="{y + 6}">{k:,} / {n} · {c}</text>
<path d="M{a:.1f} {y}H{b:.1f}" stroke="{color}" stroke-width="6" stroke-linecap="round" opacity=".48"/>
<circle cx="{m:.1f}" cy="{y}" r="8" fill="{color}" stroke="#fff" stroke-width="2"/>
<text x="932" y="{y + 6}" fill="{color}" text-anchor="end" font-weight="700">{value:.1f}%</text>''')
    parts.append(
        '<text x="32" y="408" fill="#466572">圆点为三轮配对中位数，横线为实测最小值至最大值。32K 每轮仅两条请求。</text></g></svg>'
    )
    return "\n".join(parts) + "\n"


if __name__ == "__main__":
    dest = Path(__file__).resolve().parents[1] / "figures/ttft.svg"
    dest.parent.mkdir(exist_ok=True)
    dest.write_bytes(render().encode())
