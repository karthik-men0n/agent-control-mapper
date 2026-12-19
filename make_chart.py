"""The results chart for the model card: python make_chart.py v6 results/v6_10.jsonl results/v6_real.jsonl -> results_chart.svg and results_chart.png
Every bar is computed here from the saved replies."""
import json, subprocess, sys, tempfile, time
from html import escape
from pathlib import Path
import score

HERE = Path(__file__).parent; V, FILES = sys.argv[1], sys.argv[2:]
R = lambda *ps: {x["id"]: x["reply"] for p in ps for x in map(json.loads, open(HERE / p, encoding="utf-8"))}
gold = {x["id"]: x for p in (HERE / "data").glob("test_*.jsonl") for x in map(json.loads, open(p, encoding="utf-8"))}
SERIES = [("This model", "#257de0", R(*FILES)), ("Base model, thinking on (much longer answers)", "#f47230", R(f"results/base_think32k{'_all' if V >= 'v7' else ''}.jsonl")), ("Base model, thinking off", "#00b894", R("results/base_10.jsonl", f"results/base_real{'_all' if V >= 'v7' else ''}.jsonl"))]
nine = [s for s in score.SETS if s != "test_blind2"]
ROWS = [("Blind test", "200 synthetic incidents in new wording", ["test_blind2"]), ("Nine other synthetic tests", "1,600 incidents; results seen during development", nine), ("Long incidents only", "200 of those, with 10 to 30 actions", ["test_large"]),
        ("Real sessions, as sentences", "175 incidents from Claude Code logs", ["test_real_plain"]), ("Real sessions, raw log lines", "the same 175 incidents", ["test_real_raw"])]
if V >= "v7": ROWS[3:] = [("Real sessions, raw log lines", "166 incidents, set aside before training", ["test_real2_raw"]), ("Real sessions, as sentences", "the same 166 incidents", ["test_real2_plain"])]


def share(rep, sets):
    ids = [i for i in gold if i.rsplit("-", 1)[0] in sets]; assert ids and all(i in rep for i in ids), sets
    return round(1e-9 + 100 * sum(score.judge(gold[i]["labels"], rep[i])["exact"] for i in ids) / len(ids), 1)


W, X0, X1, BAR, GAP, TOP = 1200, 400, 1120, 18, 3, 168; G = 3 * BAR + 2 * GAP + 34; H = TOP + G * len(ROWS) + 46; x = lambda v: X0 + (X1 - X0) * v / 100
o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Segoe UI, Arial, sans-serif" role="img" aria-label="Share of incidents with every action labelled correctly, by test and model">', f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
     '<text x="40" y="50" font-size="28" font-weight="600" fill="#191919">Who controlled each action?</text>', '<text x="40" y="82" font-size="18" fill="#666666">Share of incidents where every single action was labelled correctly (%)</text>']
lx = 40
for n, c, _ in SERIES: o += [f'<rect x="{lx}" y="108" width="16" height="16" rx="3" fill="{c}"/>', f'<text x="{lx + 24}" y="122" font-size="17" fill="#191919">{escape(n)}</text>']; lx += 24 + 8.6 * len(n) + 34
for v in (0, 25, 50, 75, 100): o += [f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{TOP - 12}" y2="{H - 42}" stroke="#e6e6e6"/>', f'<text x="{x(v):.1f}" y="{H - 18}" font-size="15" fill="#666666" text-anchor="middle">{v}</text>']
for k, (name, sub, sets) in enumerate(ROWS):
    y = TOP + k * G; mid = y + (3 * BAR + 2 * GAP) / 2; o += [f'<text x="{X0 - 20}" y="{mid - 3:.1f}" font-size="18" font-weight="600" fill="#191919" text-anchor="end">{escape(name)}</text>', f'<text x="{X0 - 20}" y="{mid + 18:.1f}" font-size="14" fill="#666666" text-anchor="end">{escape(sub)}</text>']; line = []
    for j, (n, c, rep) in enumerate(SERIES):
        v = share(rep, sets); yy = y + j * (BAR + GAP); w = max(2, x(v) - X0); r = min(4, w / 2); line.append(f"{v:.1f}")
        o += [f'<path d="M{X0},{yy} h{w - r:.1f} a{r},{r} 0 0 1 {r},{r} v{BAR - 2 * r} a{r},{r} 0 0 1 -{r},{r} h-{w - r:.1f} z" fill="{c}"/>', f'<text x="{x(v) + 8:.1f}" y="{yy + BAR - 4}" font-size="15" fill="#191919"{" font-weight=" + chr(34) + "600" + chr(34) if not j else ""}>{v:.1f}</text>']
    print(f"{name:32}", " / ".join(line))
o += [f'<line x1="{X0}" x2="{X0}" y1="{TOP - 12}" y2="{H - 42}" stroke="#9a9a9a"/>', "</svg>"]
(HERE / "results_chart.svg").write_text("\n".join(o), encoding="utf-8"); (HERE / "results_chart.png").unlink(missing_ok=True); page = HERE / "results_chart.tmp.html"; page.write_text(f'<body style="margin:0">{"".join(o)}</body>', encoding="utf-8")
edge = next(p for p in ("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", "C:/Program Files/Microsoft/Edge/Application/msedge.exe", "C:/Program Files/Google/Chrome/Application/chrome.exe") if Path(p).exists())
subprocess.run([edge, "--headless=new", "--disable-gpu", "--no-first-run", f"--user-data-dir={tempfile.mkdtemp()}", "--force-device-scale-factor=2", f"--window-size={W},{H}", f"--screenshot={HERE / 'results_chart.png'}", page.as_uri()], check=True, capture_output=True, timeout=60)
for _ in range(40):
    if (HERE / "results_chart.png").exists(): break
    time.sleep(.25)
page.unlink(); assert (HERE / "results_chart.png").exists(), "the chart image was not written"
print("results_chart.png", (HERE / "results_chart.png").stat().st_size // 1024, "KB")
