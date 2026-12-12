"""Regenerate the two bilingual report figures from the numerical release."""

from pathlib import Path
from statistics import median

from tools.analyze import changes, read, summarize


def canvas(title, desc, height):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 {height}" role="img" aria-labelledby="title description">',
        f'<title id="title">{title}</title><desc id="description">{desc}</desc>',
        f'<rect width="960" height="{height}" rx="14" fill="#f4f8f8"/>',
        '<g font-family="system-ui,Segoe UI,Microsoft YaHei,sans-serif" font-size="17" fill="#173547">',
        f'<text x="32" y="43" font-size="23" font-weight="700">{title}</text>',
    ]


def finish(parts):
    return "\n".join([*parts, "</g></svg>"]) + "\n"


def timeline(en=False):
    """One observed short request. Use elapsed time, including any admission delay."""
    cases = {
        row["arm"]: row
        for row in read("traffic")
        if row["scenario"] == "fixed" and row["run"] == "2" and row["id"] == "13"
    }
    title = (
        "When did the reader get the full answer?" if en else "同一条短请求，读者要等多久才能看完？"
    )
    subtitle = "FP8   /   512 in · 128 out" if en else "FP8   /   输入 512 · 输出 128"
    desc = (
        "One long request at a time: first text at 1.76 s, done at 6.35 s. Short priority: first text at 0.13 s, done at 1.84 s."
        if en
        else "限制长文并发时，首字 1.76 秒，答完 6.35 秒。保护短请求时，首字 0.13 秒，答完 1.84 秒。"
    )
    parts = canvas(title, desc, 335)
    parts.append(f'<text x="926" y="42" fill="#496477" text-anchor="end">{subtitle}</text>')
    for x, color, label in [
        (33, "#486686", "Waiting for first text" if en else "等待首字"),
        (281, "#007569", "From first text to completion" if en else "从首字到答完"),
    ]:
        parts.append(f'<rect x="{x}" y="70" width="16" height="16" rx="3" fill="{color}"/>')
        parts.append(f'<text x="{x + 25}" y="84">{label}</text>')
    x0, scale = 204, 95
    for sec in range(8):
        x = x0 + sec * scale
        parts.append(f'<path d="M{x} 124V276" stroke="#d2e1e2"/>')
        parts.append(f'<text x="{x}" y="306" text-anchor="middle" fill="#4a6776">{sec} s</text>')
    x5 = x0 + 5 * scale
    deadline = "5 s deadline" if en else "5 秒答完目标"
    parts.append(
        f'<path d="M{x5} 123V276" stroke="#a65e25" stroke-width="2" stroke-dasharray="5 5"/>'
    )
    parts.append(f'<text x="{x5}" y="112" text-anchor="middle" fill="#8e4d19">{deadline}</text>')
    for arm, y, label in [
        ("one_long", 163, "One long at a time" if en else "长文并发限 1"),
        ("guarded", 247, "Short priority" if en else "优先完成短请求"),
    ]:
        row = cases[arm]
        first, last = float(row["ttft_s"]), float(row["e2e_s"])
        left, right = x0 + scale * first, x0 + scale * last
        parts.extend(
            [
                f'<text x="32" y="{y + 6}" font-weight="600">{label}</text>',
                f'<rect x="{x0}" y="{y - 12}" width="{left - x0:.2f}" height="24" fill="#486686"/>',
                f'<rect x="{left:.2f}" y="{y - 12}" width="{right - left:.2f}" height="24" fill="#007569"/>',
                f'<path d="M{left:.2f} {y - 16}v32" stroke="#fff" stroke-width="2"/>',
                f'<text x="{left:.2f}" y="{y - 22}" font-size="16" text-anchor="middle" fill="#354f6a">{first:.2f} s</text>',
                f'<text x="{right + 11:.2f}" y="{y + 7}" font-weight="700" fill="#006356" font-size="19">{last:.2f} s</text>',
            ]
        )
    return finish(parts)


def render(en=False):
    """TTFT improvement, one median and one observed range per workload."""
    stats = summarize()
    series = [
        (256, 32, 1),
        (512, 32, 1),
        (4096, 32, 1),
        (32768, 32, 1),
        (512, 128, 8),
        (4096, 128, 8),
    ]
    title = "Time saved before the first text" if en else "重排权重后，首字等待缩短了多少"
    note = (
        "Dots show paired medians. Lines span three runs. Only two requests per run at 32K."
        if en
        else "圆点是三轮配对中位数，横线表示三轮实测范围。32K 每轮仅两条请求。"
    )
    sub = (
        "GSQ-RCO IQ3   /   63 tensors   /   L40"
        if en
        else "黎曼 IQ3   /   63 个张量   /   单卡 L40"
    )
    label = "Input / output · clients" if en else "输入 / 输出 · 并发"
    mid = "Median" if en else "中位数"
    parts = canvas(title, note, 433)
    parts.extend(
        [
            f'<text x="924" y="42" font-size="16" text-anchor="end" fill="#496477">{sub}</text>',
            f'<text x="32" y="92" fill="#466572">{label}</text>',
            f'<text x="924" y="92" fill="#466572" text-anchor="end">{mid}</text>',
        ]
    )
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
        color = "#007369" if c == 1 else "#365c87"
        parts.extend(
            [
                f'<text x="32" y="{y + 6}">{k:,} / {n} · {c}</text>',
                f'<path d="M{a:.1f} {y}H{b:.1f}" stroke="{color}" stroke-width="6" stroke-linecap="round" opacity=".48"/>',
                f'<circle cx="{m:.1f}" cy="{y}" r="8" fill="{color}" stroke="#fff" stroke-width="2"/>',
                f'<text x="924" y="{y + 6}" fill="{color}" text-anchor="end" font-weight="700">{value:.1f}%</text>',
            ]
        )
    parts.append(f'<text x="32" y="407" font-size="16" fill="#466572">{note}</text>')
    return finish(parts)


if __name__ == "__main__":
    dest = Path(__file__).resolve().parents[1] / "figures"
    dest.mkdir(exist_ok=True)
    for name, func in (("ttft", render), ("timeline", timeline)):
        for suffix in ("", ".en"):
            (dest / f"{name}{suffix}.svg").write_bytes(func(en=bool(suffix)).encode())
