"""Regenerate the bilingual report figures from the numerical release."""

import json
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


def profile(en=False):
    """Two distinct captures: 32K hotspot attribution and matched 4K kernel calls."""
    root = Path(__file__).resolve().parents[1]
    _, meta = json.loads((root / "lab/evidence.json").read_bytes())
    capture = meta["ns"]["profiles/gsq_32k_c8.sqlite"]
    cats = capture["categories"]
    traces = json.loads((root / "data/profiles.json").read_bytes())
    calls = []
    for arm in ("off", "pair"):
        (row,) = [
            item for item in traces[arm]["kernels"] if "(ggml_type)21, (int)32," in item["Name"]
        ]
        calls.append((row["Name"].split("<")[0].split()[-1], float(row["Avg (ns)"]) / 1000))
    title = "IQ3_S expert matrix products" if en else "黎曼 IQ3 的专家矩阵乘法"
    a = (
        "32K input   /   cumulative CUDA kernel time, including startup"
        if en
        else "32K 输入   /   CUDA 内核累计耗时占比，含启动阶段"
    )
    b = (
        "4K input   /   mean time per call, 32 columns, 2,016 calls per path"
        if en
        else "4K 输入   /   单次调用平均耗时，分块列宽 32，两组各 2,016 次调用"
    )
    parts = canvas(title, "Nsight Systems · " + a + " · " + b, 328)
    parts.append(
        '<text x="928" y="42" text-anchor="end" fill="#516478">Nsight Systems   /   L40</text>'
        f'<text x="32" y="84">{a}</text>'
    )
    labels = (
        ["IQ3_S MMQ", "Other quantized MMQ", "FlashAttention", "Other kernels"]
        if en
        else ["IQ3_S 矩阵乘", "其他量化矩阵乘", "FlashAttention", "其余内核"]
    )
    percentages = [cats[k]["pct"] for k in ("IQ3_S MMQ", "other MMQ", "FlashAttention")]
    percentages.append(100 - sum(percentages))
    x = 32
    for name, value, bg in zip(labels, percentages, ["#076c60", "#3b5a7e", "#934626", "#d9e4eb"]):
        w = value * 8.96
        fg = "#173547" if bg == "#d9e4eb" else "#fff"
        mid = x + w / 2
        parts.append(
            f'<rect x="{x:.2f}" y="102" width="{w - 1:.2f}" height="37" rx="2" fill="{bg}"/>'
            f'<text x="{mid:.2f}" y="127" text-anchor="middle" fill="{fg}" '
            f'font-weight="700">{value:.1f}%</text>'
            f'<text x="{mid:.2f}" y="162" text-anchor="middle" font-size="15">{name}</text>'
        )
        x += w
    parts.append(f'<path d="M32 183H928" stroke="#c3d2da"/><text x="32" y="213">{b}</text>')
    for j, (name, usec) in enumerate(calls):
        y = 231 + 41 * j
        width = 566 * usec / max(t for _, t in calls)
        color = ["#3b5a7e", "#076c60"][j]
        parts.append(
            f'<text x="32" y="{y + 20}" font-family="monospace">{name}</text>'
            f'<rect x="208" y="{y}" width="{width:.2f}" height="28" rx="2" fill="{color}"/>'
            f'<text x="{222 + width:.2f}" y="{y + 20}" font-weight="700">{usec:.1f} µs</text>'
        )
    return finish(parts)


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


def mtp(en=False):
    """MTP-3 medians and pooled nearest-rank p95 at identical 300-token prompts."""
    groups = json.loads((Path(__file__).resolve().parents[1] / "data/controls.json").read_bytes())
    title = "Throughput vs p95 TTFT with MTP-3" if en else "开启 MTP-3 后，吞吐与首字 p95 的取舍"
    desc = (
        "Higher and further left is preferable." if en else "越靠左上角，吞吐越高且尾部等待越短。"
    )
    p = canvas(title, desc, 244)
    label = "p95 TTFT (s)" if en else "首字 p95（秒）"
    p.append(f'<text x="925" y="42" text-anchor="end">{label} →</text>')

    def x(v):
        return 112 + 318 * (v - 0.5)

    def y(v):
        return 203 - 2.3 * (v - 385)

    for tick in [400, 420, 440]:
        z = y(tick)
        p.append(
            f'<path d="M112 {z}H907" stroke="#c3d5dc"/><text x="98" y="{z + 6}" text-anchor="end">{tick}</text>'
        )
    p.append('<text x="98" y="63" text-anchor="end" font-size="15">tok/s</text>')
    for tick in [0.5, 1, 1.5, 2, 2.5, 3]:
        z = x(tick)
        p.append(
            f'<path d="M{z} 68V205" stroke="#cfdee1"/><text x="{z}" y="229" text-anchor="middle">{tick}</text>'
        )
    for key, name in [
        ("gsq_mtp3", "GSQ-RCO IQ3" if en else "黎曼 IQ3"),
        ("ud_iq3_mtp3", "Unsloth IQ3"),
        ("ud_q4_mtp3", "Unsloth Q4"),
        ("fp8_on", "FP8"),
    ]:
        g = groups[key + ".300"]
        u, v = x(g["p95"]), y(g["rate"])
        side = -1 if key == "fp8_on" else 1
        anchor = "end" if side < 0 else "start"
        color = "#006d64" if side > 0 else "#9a471f"
        p.append(
            f'<circle cx="{u:.1f}" cy="{v:.1f}" r="7" stroke="#fff" stroke-width="2" fill="{color}"/>'
        )
        p.append(
            f'<text x="{u + 13 * side:.1f}" y="{v + 6:.1f}" text-anchor="{anchor}" font-weight="600" fill="{color}">{name}</text>'
        )
    return finish(p)


def cdf(en=False):
    """Empirical distribution of time to first text over 48 requests per budget."""
    title = (
        "Share of requests with first text by time" if en else "经过多长时间，多少请求已收到首字？"
    )
    desc = (
        "48 requests per budget, 512 in and 512 out."
        if en
        else "每种预算 48 条请求，输入和输出均为 512。"
    )
    p = canvas(title, desc, 224)

    def x(v):
        return 105 + 780 * v / 7

    def y(v):
        return 176 - 105 * v

    for tick in (0, 0.5, 1):
        z = y(tick)
        p.append(
            f'<path d="M105 {z}H885" stroke="#cadade"/><text x="92" y="{z + 5}" text-anchor="end">{tick:.0%}</text>'
        )
    for tick in range(8):
        z = x(tick)
        p.append(f'<text x="{z}" y="204" text-anchor="middle">{tick}</text>')
    p.append('<text x="918" y="204">s</text>')
    for i, (arm, number, col) in enumerate(
        [("fp8_base", 8192, "#405f80"), ("fp8_policy", 4096, "#007069")]
    ):
        values = sorted(
            float(r["ttft_s"])
            for r in read("latency")
            if r["experiment"] == "deployment"
            and r["arm"] == arm
            and r["input_tokens"] == r["output_tokens"] == "512"
            and r["concurrency"] == "8"
        )
        assert len(values) == 48 and max(values) <= 7
        path = (
            "M105 176"
            + "".join(f"H{x(t):.2f}V{y(n / len(values)):.2f}" for n, t in enumerate(values, 1))
            + "H885"
        )
        dash = ' stroke-dasharray="9 5"' if i else ""
        z = 592 + 166 * i
        p.append(
            f'<path d="{path} M{z} 36h52" stroke="{col}"{dash} fill="none" stroke-width="4"/><text x="{z + 61}" y="42" fill="{col}">{number}</text>'
        )
    return finish(p)


if __name__ == "__main__":
    dest = Path(__file__).resolve().parents[1] / "figures"
    dest.mkdir(exist_ok=True)
    charts = (
        ("ttft", render),
        ("timeline", timeline),
        ("mtp", mtp),
        ("cdf", cdf),
        ("profile", profile),
    )
    for name, func in charts:
        for suffix in ("", ".en"):
            (dest / f"{name}{suffix}.svg").write_bytes(func(en=bool(suffix)).encode())
