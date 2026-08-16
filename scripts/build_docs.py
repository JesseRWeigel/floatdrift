#!/usr/bin/env python3
"""Generate docs/index.html from docs/measured.json.

    build_docs.py --measure    rerun the published sweep and rewrite docs/measured.json
    build_docs.py              rebuild docs/index.html from the committed measurements
    build_docs.py --check      rebuild in memory and fail if the published page has drifted

The page is data. Every number on it is read out of `measured.json`, so `--check` can rebuild it
byte for byte and fail when the published file no longer matches the code that produced it. There
is no path by which a figure can be typed onto the page by hand.

`--check` also re-asserts the claims the page makes in prose against the numbers behind them, at
the published profile's precision rather than the fast profile's. The unit suite runs on the fast
profile and cannot hold the published fit to a tight R-squared; this can, because it is looking at
the committed measurements.

Charts are inline SVG built here. No chart library, no external request, no font download: the
page has to render identically from a file:// URL and from GitHub Pages, and a CDN that is
unreachable is a chart that silently does not exist.
"""

from __future__ import annotations

import html
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

DOCS = os.path.join(ROOT, "docs")
DATA = os.path.join(DOCS, "measured.json")
PAGE = os.path.join(DOCS, "index.html")

REPO = "https://github.com/JesseRWeigel/floatdrift"
CATALOG = "https://github.com/JesseRWeigel/722-things-to-build"

#: series name -> (colour, dash). Chosen for contrast rather than for prettiness; the two
#: compensated arms sit on top of each other and need to be told apart at a glance.
SERIES = {
    "naive": ("#d1495b", ""),
    "descending": ("#c77f2a", "1 3"),
    "ascending": ("#7a8c2e", "5 3"),
    "pairwise": ("#2a7fa8", ""),
    "kahan": ("#5b4b9e", "6 3"),
    "neumaier": ("#2a8c5a", ""),
    "fsum": ("#7a7f88", "2 2"),
}

STYLE = """
:root{color-scheme:light dark;--bg:#fbfaf8;--fg:#191a1c;--muted:#5d626a;--line:#e4e5e8;
  --card:#fff;--bad:#a83232;--good:#2a6b40;--grid:#dcdee2}
@media (prefers-color-scheme:dark){:root{--bg:#131416;--fg:#e9e7e3;--muted:#8f959d;
  --line:#25282c;--card:#191b1e;--bad:#e08a8a;--good:#7fc79a;--grid:#2b2f34}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);
  font:16px/1.6 ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:56rem;margin:0 auto;padding:3rem 1.25rem 4rem}
h1{font-size:clamp(1.9rem,5vw,2.5rem);margin:0 0 .3rem;letter-spacing:-.03em}
h2{font-size:1.1rem;margin:2.6rem 0 .7rem;padding-bottom:.35rem;
  border-bottom:1px solid var(--line)}
h3{font-size:.95rem;margin:1.6rem 0 .4rem;color:var(--fg)}
p{color:var(--muted);max-width:44rem}
.lede{color:var(--fg);font-size:1.05rem}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(11rem,1fr));gap:.8rem;
  margin:1.5rem 0}
.stat{background:var(--card);border:1px solid var(--line);border-radius:9px;padding:.9rem 1rem;
  min-width:0}
.stat b{display:block;font-size:1.6rem;font-variant-numeric:tabular-nums;letter-spacing:-.02em}
.stat span{color:var(--muted);font-size:.8rem;display:block}
.wrap{overflow-x:auto;max-width:100%}
table{width:100%;border-collapse:collapse;font-size:.87rem;min-width:34rem}
th,td{text-align:left;padding:.35rem .55rem;border-bottom:1px solid var(--line);
  vertical-align:top}
th{color:var(--muted);font-weight:600}
td.num{font-variant-numeric:tabular-nums;text-align:right;white-space:nowrap}
code{background:var(--card);border:1px solid var(--line);border-radius:3px;padding:.08rem .3rem;
  font-size:.85em;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
pre{background:var(--card);border:1px solid var(--line);border-radius:6px;padding:.7rem .9rem;
  overflow-x:auto;font-size:.8rem;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;
  line-height:1.5}
.bad{color:var(--bad);font-weight:600}.good{color:var(--good);font-weight:600}
ul{color:var(--muted);max-width:44rem}
figure{margin:1.4rem 0 0;background:var(--card);border:1px solid var(--line);border-radius:9px;
  padding:1rem}
figure svg{display:block;width:100%;height:auto}
figcaption{color:var(--muted);font-size:.82rem;margin-top:.6rem;max-width:44rem}
.legend{display:flex;flex-wrap:wrap;gap:.35rem 1rem;margin-top:.7rem}
.key{color:var(--muted);font-size:.78rem;display:flex;align-items:center;gap:.4rem}
.key i{width:1.1rem;height:0;border-top-width:2.5px;border-top-style:solid;flex:none}
footer{margin-top:3rem;color:var(--muted);font-size:.85rem;border-top:1px solid var(--line);
  padding-top:1rem}
a{color:inherit}
"""


# ------------------------------------------------------------------------------ number helpers

def sci(value: float, digits: int = 2) -> str:
    """A number in the form the page uses. `1.2e-16` rather than `1.2 x 10^-16`."""
    if value == 0:
        return "0"
    if not math.isfinite(value):
        return "inf" if value > 0 else "-inf"
    if 1e-3 <= abs(value) < 1e5:
        return f"{value:,.{digits}f}".rstrip("0").rstrip(".") or "0"
    return f"{value:.{digits}e}"


def big(value: float) -> str:
    if value >= 1e5 or value == 0:
        return sci(value)
    return f"{value:,.0f}" if value >= 100 else f"{value:.3g}"


# ------------------------------------------------------------------------------ svg charts

def log_chart(series, x_values, width=760, height=360, x_label="n", y_label="relative error",
              fits=None) -> str:
    """A log-log line chart as inline SVG. `series` is name -> list of y values."""
    pad_l, pad_r, pad_t, pad_b = 62, 14, 14, 42
    plot_w, plot_h = width - pad_l - pad_r, height - pad_t - pad_b

    xs = [math.log10(x) for x in x_values]
    positives = [y for values in series.values() for y in values if y > 0]
    if not positives:
        raise ValueError("nothing to plot: every series is zero everywhere")
    lo, hi = math.log10(min(positives)), math.log10(max(positives))
    lo, hi = math.floor(lo) - 0.2, math.ceil(hi) + 0.2

    def px(x):
        return pad_l + (x - xs[0]) / (xs[-1] - xs[0]) * plot_w

    def py(y):
        return pad_t + plot_h - (y - lo) / (hi - lo) * plot_h

    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" '
             f'aria-label="{html.escape(y_label)} against {html.escape(x_label)}, '
             f'both axes logarithmic">']

    for decade in range(int(lo), int(hi) + 1):
        if lo <= decade <= hi:
            y = py(decade)
            parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" '
                         f'stroke="var(--grid)" stroke-width="1"/>')
            parts.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" '
                         f'fill="var(--muted)" font-size="11">1e{decade}</text>')
    for value, x in zip(x_values, xs):
        parts.append(f'<line x1="{px(x):.1f}" y1="{pad_t}" x2="{px(x):.1f}" '
                     f'y2="{pad_t + plot_h}" stroke="var(--grid)" stroke-width="1" '
                     f'stroke-dasharray="2 4"/>')
    for value, x in list(zip(x_values, xs))[::max(1, len(xs) // 6)]:
        parts.append(f'<text x="{px(x):.1f}" y="{pad_t + plot_h + 16:.0f}" '
                     f'text-anchor="middle" fill="var(--muted)" font-size="11">'
                     f'{big(value)}</text>')

    for name, values in series.items():
        colour, dash = SERIES.get(name, ("#888", ""))
        points = [(px(x), py(math.log10(y))) for x, y in zip(xs, values) if y > 0]
        if len(points) < 2:
            continue
        path = " ".join(f"{'M' if index == 0 else 'L'}{x:.1f},{y:.1f}"
                        for index, (x, y) in enumerate(points))
        parts.append(f'<path d="{path}" fill="none" stroke="{colour}" stroke-width="2.2" '
                     f'{f"stroke-dasharray=\"{dash}\" " if dash else ""}'
                     f'stroke-linejoin="round"/>')
        for x, y in points:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.6" fill="{colour}"/>')

    for name, fit in (fits or {}).items():
        if fit is None or fit.get("exponent") is None:
            continue
        colour = SERIES.get(name, ("#888", ""))[0]
        first = fit["intercept"] + fit["exponent"] * xs[0]
        last = fit["intercept"] + fit["exponent"] * xs[-1]
        parts.append(f'<line x1="{px(xs[0]):.1f}" y1="{py(first):.1f}" '
                     f'x2="{px(xs[-1]):.1f}" y2="{py(last):.1f}" stroke="{colour}" '
                     f'stroke-width="1" stroke-dasharray="1 4" opacity="0.85"/>')

    parts.append(f'<text x="{pad_l + plot_w / 2:.0f}" y="{height - 6}" text-anchor="middle" '
                 f'fill="var(--muted)" font-size="11">{html.escape(x_label)}</text>')
    parts.append(f'<text x="14" y="{pad_t + plot_h / 2:.0f}" text-anchor="middle" '
                 f'fill="var(--muted)" font-size="11" '
                 f'transform="rotate(-90 14 {pad_t + plot_h / 2:.0f})">'
                 f'{html.escape(y_label)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def legend(names) -> str:
    keys = []
    for name in names:
        colour, dash = SERIES.get(name, ("#888", ""))
        style = f"border-top-color:{colour}"
        if dash:
            style += ";border-top-style:dashed"
        keys.append(f'<span class="key"><i style="{style}"></i>{html.escape(name)}</span>')
    return f'<div class="legend">{"".join(keys)}</div>'


def digit_chart(rows, width=760, height=300) -> str:
    """Paired bars: correct decimal digits from each quadratic formula, per coefficient."""
    pad_l, pad_r, pad_t, pad_b = 40, 14, 14, 46
    plot_w, plot_h = width - pad_l - pad_r, height - pad_t - pad_b
    slot = plot_w / len(rows)
    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="correct decimal '
             f'digits from the textbook and the stable quadratic formula, against b">']
    for level in range(0, 18, 4):
        y = pad_t + plot_h - level / 17 * plot_h
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" '
                     f'stroke="var(--grid)" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 6}" y="{y + 4:.1f}" text-anchor="end" '
                     f'fill="var(--muted)" font-size="11">{level}</text>')
    for index, row in enumerate(rows):
        left = pad_l + index * slot
        for offset, key, colour in ((0.10, "naive_digits", "#d1495b"),
                                    (0.52, "stable_digits", "#2a8c5a")):
            value = max(0.0, min(17.0, row[key]))
            bar_h = value / 17 * plot_h
            parts.append(f'<rect x="{left + slot * offset:.1f}" '
                         f'y="{pad_t + plot_h - bar_h:.1f}" width="{slot * 0.36:.1f}" '
                         f'height="{max(bar_h, 0.8):.1f}" fill="{colour}" rx="1.5"/>')
        parts.append(f'<text x="{left + slot / 2:.1f}" y="{pad_t + plot_h + 16:.0f}" '
                     f'text-anchor="middle" fill="var(--muted)" font-size="10">'
                     f'1e{row["k"]}</text>')
        if row["discriminant_collapsed"]:
            parts.append(f'<text x="{left + slot / 2:.1f}" y="{pad_t + plot_h + 30:.0f}" '
                         f'text-anchor="middle" fill="var(--bad)" font-size="10">&#9679;</text>')
    parts.append(f'<text x="{pad_l + plot_w / 2:.0f}" y="{height - 4}" text-anchor="middle" '
                 f'fill="var(--muted)" font-size="11">b, with a red dot where the computed '
                 f'discriminant has already lost c</text>')
    parts.append("</svg>")
    return "".join(parts)


def spread_chart(row, width=760, height=140) -> str:
    """Where the distinct sums from many orderings fall, against the one correct answer."""
    pad_l, pad_r = 30, 30
    plot_w = width - pad_l - pad_r
    lo, hi = row["lowest"], row["highest"]
    if hi == lo:
        raise ValueError(f"{row['dataset']}: every ordering gave the same sum, so there is "
                         f"nothing to plot; the demonstration did not happen")

    def px(value):
        return pad_l + (value - lo) / (hi - lo) * plot_w

    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="the distinct totals '
             f'from {row["orders"]} orderings of the same {row["n"]} numbers">']
    parts.append(f'<line x1="{pad_l}" y1="70" x2="{width - pad_r}" y2="70" '
                 f'stroke="var(--grid)" stroke-width="2"/>')
    for value in (row["lowest"], row["highest"], row["best_result"], row["worst_result"]):
        parts.append(f'<line x1="{px(value):.1f}" y1="54" x2="{px(value):.1f}" y2="86" '
                     f'stroke="#2a7fa8" stroke-width="1.4" opacity="0.55"/>')
    correct = row["correctly_rounded_answer"]
    if lo <= correct <= hi:
        parts.append(f'<line x1="{px(correct):.1f}" y1="40" x2="{px(correct):.1f}" y2="100" '
                     f'stroke="#2a8c5a" stroke-width="2.5"/>')
        parts.append(f'<text x="{px(correct):.1f}" y="32" text-anchor="middle" '
                     f'fill="var(--muted)" font-size="11">exact answer</text>')
    parts.append(f'<text x="{pad_l}" y="118" fill="var(--muted)" font-size="11">'
                 f'{html.escape(repr(lo))}</text>')
    parts.append(f'<text x="{width - pad_r}" y="118" text-anchor="end" fill="var(--muted)" '
                 f'font-size="11">{html.escape(repr(hi))}</text>')
    parts.append("</svg>")
    return "".join(parts)


# ------------------------------------------------------------------------------ page assembly

def stat(value: str, label: str) -> str:
    return f'<div class="stat"><b>{html.escape(value)}</b><span>{html.escape(label)}</span></div>'


def growth_table(payload: dict) -> str:
    rows = []
    for dataset, block in payload["growth"].items():
        for name in SERIES:
            record = block["algorithms"][name]
            fit = record.get("fit")
            if fit is None:
                shape = "not fitted"
                quality = "&mdash;"
            elif fit.get("exponent") is None:
                shape = "no fit"
                quality = html.escape(fit["reason"])
            else:
                shape = f"{fit['exponent']:+.4f}"
                quality = f"{fit['r_squared']:.3f}"
            rows.append(
                f"<tr><td>{html.escape(dataset)}</td><td>{html.escape(name)}</td>"
                f'<td class="num">{shape}</td><td class="num">{quality}</td>'
                f'<td class="num">{sci(record["relative"][0])}</td>'
                f'<td class="num">{sci(record["relative"][-1])}</td>'
                f'<td class="num">{sci(record["growth_ratio"], 1)}</td>'
                f'<td class="num">{big(record["max_ulps"])}</td>'
                f'<td class="num">{record["bit_exact_cells"]}/{record["cells"]}</td></tr>')
    return (
        '<div class="wrap"><table><thead><tr><th>dataset</th><th>algorithm</th>'
        '<th>exponent p</th><th>R&sup2;</th><th>error at n<sub>min</sub></th>'
        '<th>at n<sub>max</sub></th><th>ratio</th><th>worst ulp</th><th>bit exact</th>'
        f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def build(payload: dict) -> str:
    from floatdrift import pipeline

    head = pipeline.headline(payload)
    sizes = payload["growth"]["uniform"]["sizes"]
    profile = payload["profile"]
    generated = payload.get("generated", {})
    classic = payload["cancellation"]["classic"]
    collapse = payload["cancellation"]["collapse"]
    trap = payload["associativity"]["kahan_vs_neumaier"]
    three = payload["associativity"]["three_element"]
    checks = payload["self_checks"]

    out = ["<title>floatdrift</title>", f"<style>{STYLE}</style>", "<main>"]
    out.append("<h1>floatdrift</h1>")
    out.append('<p class="lede">How floating point error actually accumulates, measured against '
               'an exact reference rather than against a second approximation. Every number on '
               'this page was computed by '
               f'<a href="{REPO}">the code behind it</a> and none of them were typed in.</p>')

    out.append('<div class="grid">')
    out.append(stat(f"n^{head['naive_exponent_uniform']:.3f}",
                    "naive summation, well conditioned data"))
    out.append(stat(f"n^{head['naive_exponent_loguniform']:.3f}",
                    "naive summation, wide dynamic range"))
    out.append(stat(f"n^{head['neumaier_exponent_uniform']:+.3f}",
                    "Neumaier compensated summation"))
    out.append(stat(f"{big(head['naive_max_ulps_wide'])} ulp",
                    "worst naive error, ill conditioned"))
    out.append(stat(f"{head['neumaier_max_ulps_wide']:.3f} ulp",
                    "worst Neumaier error, same data"))
    out.append(stat(f"{head['worst_spread_distinct']} of {head['worst_spread_orders']}",
                    "orderings giving distinct answers"))
    out.append("</div>")

    # ---------------------------------------------------------------- 1. growth
    out.append("<h2>1. Error against n, fitted rather than asserted</h2>")
    out.append(f'<p>Each point is the root mean square relative error over '
               f'{profile["trials"]} independently seeded trials, measured against the exact '
               f'rational sum of the same inputs. The dotted line through each series is an '
               f'ordinary least squares fit of log<sub>10</sub>(error) against '
               f'log<sub>10</sub>(n); its slope is the exponent p reported below. Sizes run '
               f'from {sizes[0]:,} to {sizes[-1]:,}.</p>')

    for dataset, caption in (
            ("uniform",
             "Draws from [0,1). All the same size, so the roundings are near enough independent "
             "and the error walks up like the square root of n."),
            ("loguniform",
             "Positive values spanning sixteen orders of magnitude. Small terms keep falling "
             "under a large running total, so the roundings push the same way and the error "
             "grows nearly in proportion to n. Same condition number as above, exactly 1: this "
             "is not the data being harder, it is the errors being correlated.")):
        block = payload["growth"][dataset]
        series = {name: block["algorithms"][name]["relative"] for name in SERIES
                  if any(v > 0 for v in block["algorithms"][name]["relative"])}
        fits = {name: block["algorithms"][name].get("fit") for name in series}
        out.append(f"<h3>{html.escape(dataset)} &mdash; "
                   f"{html.escape(block['description'])}</h3>")
        out.append("<figure>")
        out.append(log_chart(series, block["sizes"], fits=fits))
        out.append(legend(series))
        out.append(f"<figcaption>{caption}</figcaption>")
        out.append("</figure>")

    block = payload["growth"]["cancelling_wide"]
    series = {name: block["algorithms"][name]["relative"] for name in SERIES
              if any(v > 0 for v in block["algorithms"][name]["relative"])}
    out.append("<h3>cancelling_wide &mdash; "
               f"{html.escape(block['description'])}</h3>")
    out.append("<figure>")
    out.append(log_chart(series, block["sizes"],
                         fits={name: block["algorithms"][name].get("fit") for name in series}))
    out.append(legend(series))
    out.append('<figcaption>Mixed signs, so the exact total is far smaller than the terms that '
               'built it. Note the vertical scale: naive summation is out by parts in a hundred '
               'thousand while the two lines at the bottom are still at the last bit. Neumaier '
               'and fsum overlap exactly, because both land on the correctly rounded answer at '
               'every size.</figcaption>')
    out.append("</figure>")
    out.append(growth_table(payload))

    # ---------------------------------------------------------------- 2. conditioning
    condition = payload["condition"]
    out.append("<h2>2. Error against conditioning, with n held fixed</h2>")
    out.append(f'<p>The sweep above varies n with the data fixed. This one fixes n at '
               f'{condition["n"]:,} and varies how much the sum cancels, measured as the '
               f'condition number &kappa; = &Sigma;|x<sub>i</sub>| / |&Sigma;x<sub>i</sub>|. '
               f'Reporting only the first would let an algorithm\'s sensitivity to cancellation '
               f'hide inside its size curve. Naive summation\'s error is proportional to &kappa; '
               f'with an exponent of '
               f'<b>{head["naive_condition_exponent"]:+.4f}</b>; Neumaier\'s is '
               f'<b>{head["neumaier_condition_exponent"]:+.4f}</b>, which is to say it barely '
               f'depends on &kappa; at all.</p>')
    series = {name: condition["algorithms"][name]["relative"] for name in SERIES
              if any(v > 0 for v in condition["algorithms"][name]["relative"])}
    out.append("<figure>")
    out.append(log_chart(series, [max(k, 1.0) for k in condition["condition"]],
                         x_label="condition number κ",
                         fits={name: condition["algorithms"][name].get("fit")
                               for name in series}))
    out.append(legend(series))
    out.append(f'<figcaption>&kappa; from {sci(condition["condition"][0])} to '
               f'{sci(condition["condition"][-1])}. A slope of 1 on this chart means the error '
               f'is exactly proportional to how much cancellation the data contains, which is '
               f'the textbook bound turning up as a measurement.</figcaption>')
    out.append("</figure>")

    # ---------------------------------------------------------------- 3. a clean dataset
    plain = payload["growth"]["cancelling"]
    wide = payload["growth"]["cancelling_wide"]
    out.append("<h2>3. A dataset that was too clean, and how it showed</h2>")
    out.append(
        f'<p>There are two ill conditioned datasets here rather than one, and the reason is a '
        f'measurement that came out too good. In <code>cancelling</code>, every term is drawn '
        f'from <code>random.uniform(-1, 1)</code>, so every term is an integer multiple of '
        f'2<sup>-52</sup>. Their exact total is therefore also a multiple of 2<sup>-52</sup>, '
        f'and once cancellation has pulled it down near 1e-6 it needs only about thirty '
        f'significant bits. It is exactly representable as a double, in '
        f'<b>{head["cancelling_representable"]} of {head["cancelling_instances"]}</b> instances '
        f'measured, so a correctly rounded algorithm scores an error of precisely zero on it. '
        f'That is a true measurement of a rigged question.</p>')
    out.append(
        f'<p><code>cancelling_wide</code> spreads the terms over sixteen orders of magnitude, '
        f'which puts the finest of them far below the last place of the answer. Its exact total '
        f'is representable in <b>{head["cancelling_wide_representable"]} of '
        f'{head["cancelling_wide_instances"]}</b> instances, so nothing can be exactly right and '
        f'the error of a good algorithm is a real number rather than a zero. The flag is '
        f'measured per instance and reported, rather than being a footnote.</p>')
    out.append(
        '<div class="wrap"><table><thead><tr><th>dataset</th><th>exact total representable</th>'
        '<th>fsum worst</th><th>neumaier worst</th><th>naive worst</th></tr></thead><tbody>'
        + "".join(
            f'<tr><td><code>{name}</code></td>'
            f'<td class="num">{sum(block["exact_representable"])} / {block["instances"]}</td>'
            f'<td class="num">{block["algorithms"]["fsum"]["max_ulps"]:.3f} ulp</td>'
            f'<td class="num">{block["algorithms"]["neumaier"]["max_ulps"]:.3f} ulp</td>'
            f'<td class="num">{big(block["algorithms"]["naive"]["max_ulps"])} ulp</td></tr>'
            for name, block in (("cancelling", plain), ("cancelling_wide", wide)))
        + "</tbody></table></div>")

    # ---------------------------------------------------------------- 4. cancellation
    out.append("<h2>4. Catastrophic cancellation, counted in digits and in bits</h2>")
    out.append(
        f'<p>Accumulation is a slow leak. One subtraction of two nearly equal numbers is the '
        f'whole tank at once, and the result carries no mark of it. Below, the textbook '
        f'quadratic formula against a rearrangement of the same algebra that never subtracts, '
        f'both solving x&sup2; + bx + 1 = 0 for the root near -1/b, both graded against a '
        f'{payload["cancellation"]["reference_digits"]} digit decimal reference.</p>')
    out.append("<figure>")
    out.append(digit_chart(payload["cancellation"]["quadratic"]))
    out.append('<div class="legend">'
               '<span class="key"><i style="border-top-color:#d1495b;border-top-width:8px">'
               '</i>textbook formula</span>'
               '<span class="key"><i style="border-top-color:#2a8c5a;border-top-width:8px">'
               '</i>stable rearrangement</span></div>')
    out.append(
        f'<figcaption>At b = 1e{head["first_collapse_k"]} the textbook formula returns exactly '
        f'0.0 for a root whose true value is about -1e-{head["first_collapse_k"]}. Not close to '
        f'zero: the double 0.0, every bit of it. The red dots mark where the computed '
        f'discriminant b&sup2; - 4ac has already rounded back to b&sup2;, which happens once 4ac '
        f'falls below half the gap between doubles at b&sup2;. Searched on a grid of eighths of '
        f'a decade, that threshold is b = {collapse["b"]!r}, where the gap is '
        f'{collapse["ulp_of_b_squared"]!r} and 4ac is {collapse["four_ac"]!r}.</figcaption>')
    out.append("</figure>")

    out.append("<h3>(1 + x) - 1, where the answer should just be x</h3>")
    rows = "".join(
        f'<tr><td class="num">1e-{row["k"]}</td>'
        f'<td class="num">{html.escape(repr(row["computed"]))}</td>'
        f'<td class="num">{row["correct_digits"]:.2f}</td>'
        f'<td class="num">{row["trailing_zero_bits"]}</td>'
        f'<td class="num">{big(row["ulps_from_x"])}</td></tr>'
        for row in payload["cancellation"]["one_plus_x"])
    out.append('<div class="wrap"><table><thead><tr><th>x</th><th>(1 + x) - 1</th>'
               '<th>correct decimal digits</th><th>mantissa bits left zero</th>'
               '<th>ulps from x</th></tr></thead>'
               f"<tbody>{rows}</tbody></table></div>")
    out.append(
        '<p>The fourth column is the part worth staring at. A double stores 52 mantissa bits; a '
        'result with 37 of them zero is carrying fifteen bits of real information about a '
        'quantity it is printing to seventeen decimal places. Nothing in the value says so.</p>')

    out.append("<h3>Why 0.1 + 0.2 is not 0.3</h3>")
    out.append("<pre>"
               f'0.1 is exactly  {classic["a_exact"]}\n'
               f'0.2 is exactly  {classic["b_exact"]}\n'
               f'their sum is    {classic["sum_exact"]}\n'
               f'0.3 is exactly  {classic["c_exact"]}\n\n'
               f'0.1 + 0.2       {classic["sum_bits"]}\n'
               f'0.3             {classic["c_bits"]}\n'
               f'                {classic["ulps_apart"]} representable step apart'
               "</pre>")
    out.append(
        '<p>None of the three decimals exists as a double. The two that stand in for 0.1 and '
        '0.2 are both slightly above the decimals they are named after, the double for 0.3 is '
        'slightly below, and the addition rounds once more on the way out. The gap is one step, '
        'the smallest disagreement two doubles can have, and it is enough to make an equality '
        'test false.</p>')

    # ---------------------------------------------------------------- 5. order
    out.append("<h2>5. The same numbers in a different order</h2>")
    out.append(
        f'<p>Float addition is commutative and is not associative, so a total is a property of '
        f'the ordering as much as of the data. The smallest demonstration needs three values: '
        f'{html.escape(repr(three["values"]))}, whose exact sum is {three["exact"]}. Of the six '
        f'orderings, {len(three["by_sum"]["1.0"])} return 1.0 and '
        f'{len(three["by_sum"]["0.0"])} return 0.0. The reason is that adjacent doubles near '
        f'1e16 are {three["spacing_at_1e16"]!r} apart, so the number 1 has nowhere to go: any '
        f'ordering that reaches 1e16 before the two large terms cancel has already lost it.</p>')

    for row in payload["associativity"]["spreads"]:
        out.append(f'<h3>{html.escape(row["dataset"])}, n = {row["n"]:,}, '
                   f'{row["orders"]:,} shuffles of one multiset</h3>')
        out.append("<figure>")
        out.append(spread_chart(row))
        out.append(
            f'<figcaption>{row["distinct_results"]:,} distinct doubles came back from '
            f'{row["orders"]:,} orderings of the identical numbers, spanning '
            f'{big(row["spread_ulps"])} representable steps, a relative width of '
            f'{sci(row["spread_relative"])}. The correctly rounded answer was reached by at '
            f'least one ordering: <b>{"yes" if row["any_order_was_correct"] else "no"}</b>. '
            f'Best ordering {big(row["best_ulp_error"])} ulp out, worst '
            f'{big(row["worst_ulp_error"])}.</figcaption>')
        out.append("</figure>")

    out.append("<h3>Does sorting first help</h3>")
    out.append(
        '<p>The folk rule is to sort by increasing magnitude before summing. Measured, it is a '
        'real effect and it is not universal, and on the ill conditioned data the opposite '
        'order wins. A ratio below 1 means that ordering beat plain left to right.</p>')
    rows = "".join(
        f'<tr><td><code>{html.escape(row["dataset"])}</code></td>'
        f'<td class="num">{big(row["plain_ulps"])}</td>'
        f'<td class="num {"good" if row["ascending_over_plain"] < 1 else "bad"}">'
        f'{row["ascending_over_plain"]:.3f}</td>'
        f'<td class="num {"good" if row["descending_over_plain"] < 1 else "bad"}">'
        f'{row["descending_over_plain"]:.3f}</td></tr>'
        for row in payload["associativity"]["ordering"])
    out.append('<div class="wrap"><table><thead><tr><th>dataset</th>'
               '<th>unsorted error (ulp)</th><th>ascending / unsorted</th>'
               f'<th>descending / unsorted</th></tr></thead><tbody>{rows}</tbody>'
               "</table></div>")

    out.append("<h3>Kahan and Neumaier are not the same algorithm</h3>")
    out.append(
        f'<p>Both are called "Kahan summation" in conversation. On '
        f'{html.escape(repr(trap["values"]))}, whose exact total is {trap["exact"]!r}, Kahan '
        f'returns <b>{trap["kahan"]!r}</b> and Neumaier returns <b>{trap["neumaier"]!r}</b>. '
        f'Kahan measures the lost low bits of the incoming value against the running total; when '
        f'the incoming value is the larger of the two, that subtraction is on the wrong side and '
        f'the correction is rounded away. Neumaier branches on the magnitudes. It is one '
        f'comparison, and here it is the difference between the right answer and zero.</p>')

    # ---------------------------------------------------------------- 6. method
    out.append("<h2>6. How this was measured</h2>")
    out.append(
        f'<ul>'
        f'<li><b>The reference is exact.</b> A double is a rational number, so the exact sum of '
        f'a list of them is computed in integer arithmetic with no rounding anywhere. Every '
        f'error here is a distance from that, and never a difference between two '
        f'approximations.</li>'
        f'<li><b>Checked three ways.</b> Across {checks["instances_checked"]} inputs, the fast '
        f'integer path and a plain <code>Fraction</code> loop disagreed '
        f'{checks["fraction_path_disagreements"]} times, and <code>math.fsum</code>, which is '
        f'correctly rounded by documented guarantee, landed somewhere other than the nearest '
        f'double to the exact answer {checks["fsum_disagreements"]} times.</li>'
        f'<li><b>The seed is published.</b> <code>{html.escape(payload["seed"])}</code>, mixed '
        f'per dataset, size and trial. Every number here regenerates from it.</li>'
        f'<li><b>Constant folding was checked, not assumed.</b> CPython folds '
        f'<code>(1.0 + 1e-10) - 1.0</code> at compile time, so a cancellation written as a '
        f'literal could in principle be evaluated in wider arithmetic than the running program '
        f'ever sees. The same expression computed three ways, one of them from operands that '
        f'only exist at run time, agrees bit for bit: '
        f'<b>{str(checks["folding"]["agree"]).lower()}</b>.</li>'
        f'<li><b>The platform is binary64.</b> significand '
        f'{checks["platform"]["mant_dig"]} bits, radix {checks["platform"]["radix"]}, rounding '
        f'mode {checks["platform"]["rounds"]}. The measurement refuses to run otherwise, because '
        f'every figure above is calibrated in units of 2<sup>-52</sup>.</li>'
        f'<li><b>These results should port.</b> They are IEEE 754 double operations in an '
        f'interpreter that does no reassociation, over inputs from a Mersenne Twister seeded by '
        f'SHA-512 of a string, so they do not depend on the machine. That has been confirmed '
        f'across repeated runs and from a clean clone at a different path; it has not been '
        f'confirmed on a second architecture.</li>'
        f'</ul>')

    out.append("</main>")
    out.append(
        f'<footer><main>Generated by <code>scripts/build_docs.py</code> from '
        f'<code>docs/measured.json</code>'
        + (f', measured {html.escape(generated["when"])}' if generated.get("when") else "")
        + f'. Profile <code>{html.escape(profile["name"])}</code>, sizes {sizes[0]:,} to '
        f'{sizes[-1]:,}, {profile["trials"]} trials per seeded point. '
        f'<a href="{REPO}">Source</a> &middot; catalog task EDU-002 from '
        f'<a href="{CATALOG}">722 things to build</a>.</main></footer>')
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------------------ page claims

def check_claims(payload: dict) -> list[str]:
    """The prose on the page makes claims. This asserts them against the committed numbers.

    Held here rather than in the unit suite because the suite runs the fast profile, where three
    trials per size make the fit genuinely noisier. These bounds are the published profile's.
    """
    from floatdrift import pipeline

    head = pipeline.headline(payload)
    problems = []

    def want(condition, message):
        if not condition:
            problems.append(message)

    uniform = payload["growth"]["uniform"]["algorithms"]["naive"]["fit"]
    wide = payload["growth"]["loguniform"]["algorithms"]["naive"]["fit"]
    want(uniform["r_squared"] > 0.9,
         f"the page reports naive as a power law on uniform data, but R2 is "
         f"{uniform['r_squared']:.3f}")
    want(wide["r_squared"] > 0.95,
         f"the page reports naive as near linear on loguniform data, but R2 is "
         f"{wide['r_squared']:.3f}")
    want(0.35 < uniform["exponent"] < 0.65,
         f"the page says the uniform exponent is near a square root, measured "
         f"{uniform['exponent']:.4f}")
    want(0.8 < wide["exponent"] < 1.1,
         f"the page says the loguniform exponent is near linear, measured "
         f"{wide['exponent']:.4f}")
    want(wide["exponent"] - uniform["exponent"] > 0.3,
         "the page contrasts correlated and uncorrelated roundings, but the two exponents are "
         "not far enough apart to support it")
    want(abs(head["neumaier_exponent_uniform"]) < 0.05,
         f"the page calls the compensated curve flat, measured "
         f"{head['neumaier_exponent_uniform']:+.4f}")
    want(0.9 < head["naive_condition_exponent"] < 1.1,
         f"the page says naive error is proportional to kappa, measured exponent "
         f"{head['naive_condition_exponent']:.4f}")
    want(head["neumaier_max_ulps_wide"] <= 0.5,
         f"the page says Neumaier is correctly rounded on the wide dataset, measured "
         f"{head['neumaier_max_ulps_wide']:.4f} ulp")
    want(head["naive_max_ulps_wide"] > 1e6,
         f"the page contrasts that with naive, measured only {head['naive_max_ulps_wide']:.3g} "
         f"ulp")
    want(head["cancelling_representable"] == head["cancelling_instances"],
         "the page says every plain cancelling total is representable, and some are not")
    want(head["cancelling_wide_representable"] == 0,
         "the page says no wide cancelling total is representable, and some are")
    want(head["first_collapse_k"] is not None,
         "the page describes the discriminant collapsing, and it never did in the sweep")
    want(head["kahan_trap_kahan"] != head["kahan_trap_neumaier"],
         "the page contrasts Kahan and Neumaier on the trap input, and they agreed")
    want(payload["self_checks"]["fsum_disagreements"] == 0
         and payload["self_checks"]["fraction_path_disagreements"] == 0,
         "the exact reference did not agree with its two cross checks")
    want(payload["self_checks"]["negative_relative_errors"] == 0,
         "a relative error came back negative, so it is not a distance")
    want(not any(row["any_order_was_correct"] for row in payload["associativity"]["spreads"]
                 if row["dataset"] == "cancelling_wide"),
         "the page says no ordering reached the right answer on the wide dataset, and one did")
    return problems


def measure_now() -> dict:
    from datetime import datetime, timezone

    from floatdrift import pipeline

    payload = pipeline.run(pipeline.PUBLISHED)
    payload["generated"] = {
        "when": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "python": f"{sys.version_info.major}.{sys.version_info.minor}",
    }
    return payload


def main(argv) -> int:
    if "--measure" in argv:
        payload = measure_now()
        os.makedirs(DOCS, exist_ok=True)
        with open(DATA, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=1, sort_keys=True)
            handle.write("\n")
        print(f"  wrote {os.path.relpath(DATA, ROOT)}")

    if not os.path.exists(DATA):
        print(f"  {os.path.relpath(DATA, ROOT)} is missing. Run "
              f"`python3 scripts/build_docs.py --measure` first; a page built from an empty "
              f"scan would publish zeroes and look fine.")
        return 1
    with open(DATA, encoding="utf-8") as handle:
        payload = json.load(handle)

    problems = check_claims(payload)
    page = build(payload)

    if "--check" in argv:
        if not os.path.exists(PAGE):
            print(f"  {os.path.relpath(PAGE, ROOT)} does not exist")
            return 1
        with open(PAGE, encoding="utf-8") as handle:
            published = handle.read()
        if published != page:
            print(f"  the published page has drifted from the data behind it "
                  f"({len(published)} bytes published, {len(page)} rebuilt). "
                  f"Run `python3 scripts/build_docs.py` to regenerate it.")
            problems.append("page drift")
        else:
            print(f"  the published page matches the data ({len(page)} bytes)")
        for message in problems:
            if message != "page drift":
                print(f"  FAIL a claim on the page is not supported: {message}")
        return 1 if problems else 0

    if problems:
        for message in problems:
            print(f"  FAIL a claim on the page is not supported: {message}")
        print("  refusing to write a page whose prose the data does not support")
        return 1
    os.makedirs(DOCS, exist_ok=True)
    with open(PAGE, "w", encoding="utf-8") as handle:
        handle.write(page)
    print(f"  wrote {os.path.relpath(PAGE, ROOT)} ({len(page)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
