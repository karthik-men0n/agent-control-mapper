"""Score model replies. Pure Python, no GPU. Usage: python score.py results/base.jsonl [results/tuned.jsonl ...]"""
import json, random, sys
from math import comb
from pathlib import Path

DATA = Path(__file__).parent / "data"
SETS = ["test_seen", "test_unseen", "test_pairs", "test_reworded",   # test_reworded: test_unseen in new wording (reword.py)
        "test_fresh", "test_formats", "test_lang", "test_large",      # stress tests (stress.py): a third wording, real-world formats, Hindi/Spanish/German records, 10-30 actions
        "test_blind",                                                 # a fourth wording, built before v5 (blind.py); its mistakes were studied to design v6
        "test_blind2"]                                                # a fifth wording on new incidents, locked before v6's data was written (blind2.py)
REAL = ["test_real_plain", "test_real_raw", "test_real2_plain", "test_real2_raw"]      # real coding-agent sessions (real.py, real2.py), scored and reported apart from the synthetic tests
LABELS = ("human", "unattended", "unknown")


def parse(text):
    """First JSON object with an "actions" map, after any thinking block. The same rule applies to every model."""
    text = text.split("</think>")[-1]; dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch == "{":
            try: d, _ = dec.raw_decode(text[i:])
            except json.JSONDecodeError: continue
            if isinstance(d, dict) and isinstance(d.get("actions"), dict): return d["actions"]
    return None


def judge(gold, reply):
    """Per-action results. A missing action or an unreadable reply counts as wrong, never as 'unknown'."""
    acts = parse(reply); said, rec = [], []
    for i in range(1, len(gold) + 1):
        v = (acts or {}).get(str(i)); v = [v.get("label"), v.get("by")] if isinstance(v, dict) else v if isinstance(v, list) else [v]
        l = str(v[0]).strip().lower() if v else ""; said.append(l if l in LABELS else None)
        r = v[1] if len(v) > 1 else None; rec.append(None if r in (None, "null", "None", "") else str(r).strip())
    ok = [s == g[0] for s, g in zip(said, gold)]
    return dict(valid=acts is not None, ok=ok, exact=all(ok), said=said, exact_with_records=all(ok) and all(r == g[1] for r, g in zip(rec, gold)))


def boot(groups, n=2000):
    """Ratio of sums with a 95% interval from resampling whole cases (actions within a case are related)."""
    r = random.Random(0); f = lambda g: sum(a for a, _ in g) / max(1, sum(b for _, b in g))
    m = sorted(f(r.choices(groups, k=len(groups))) for _ in range(n)); return f(groups), m[int(.025 * n)], m[int(.975 * n) - 1]


def mcnemar(a, b):
    x, y = sum(p and not q for p, q in zip(a, b)), sum(q and not p for p, q in zip(a, b)); n = x + y
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(x, y) + 1)) / 2**n)


def load(path):
    gold = {x["id"]: x for s in SETS + REAL if (DATA / f"{s}.jsonl").exists() for x in map(json.loads, open(DATA / f"{s}.jsonl", encoding="utf-8"))}
    got = {x["id"]: x["reply"] for x in map(json.loads, open(path, encoding="utf-8"))}
    done = [s for s in SETS + REAL if any(i.startswith(s + "-") for i in got)]; gold = {i: g for i, g in gold.items() if i.rsplit("-", 1)[0] in done}
    if not done or set(gold) - set(got): sys.exit(f"{path}: {len(set(gold) - set(got))} replies missing; refusing to score a partly finished test set")
    return gold, {i: judge(gold[i]["labels"], got[i]) for i in gold}


def summary(gold, j):
    out = {}
    for s in SETS + REAL:
        ids = [i for i in gold if i.startswith(s + "-")]
        if not ids: continue
        for k in ("exact", "exact_with_records", "valid"): out[f"{s}.{k}"] = boot([(int(j[i][k]), 1) for i in ids])
        out[f"{s}.action_accuracy"] = boot([(sum(j[i]["ok"]), len(j[i]["ok"])) for i in ids])
        z = lambda want, bad: boot([(sum(a in bad for a, g in zip(j[i]["said"], gold[i]["labels"]) if g[0] in want), sum(g[0] in want for g in gold[i]["labels"])) for i in ids])
        out[f"{s}.false_credit"] = z(("unknown",), ("human", "unattended"))       # unproven action credited to a controller
        out[f"{s}.missed_control"] = z(("human", "unattended"), ("unknown",))     # proven control reported as unknown
    P = {}
    for i, g in gold.items():
        if "pair" in g: P.setdefault(g["pair"], []).append(j[i]["exact"])
    if P: out["pairs_both_exact"] = boot([(int(all(v)), 1) for v in P.values()])
    return out


if __name__ == "__main__":
    runs = [(Path(p).stem, *load(p)) for p in sys.argv[1:]]; S = [summary(g, j) for _, g, j in runs]
    print(f"{'metric':32}" + "".join(f"{n:>24}" for n, _, _ in runs))
    for k in S[0]: print(f"{k:32}" + "".join(f"{s[k][0]:8.3f} [{s[k][1]:.3f}, {s[k][2]:.3f}]" if k in s else f"{'not run':>24}" for s in S))
    if len(runs) >= 2:
        for n, g, j in runs[1:]:
            for s in SETS + REAL:
                ids = [i for i in g if i.startswith(s + "-") and i in runs[0][2]]
                if not ids: continue
                a, b = [runs[0][2][i]["exact"] for i in ids], [j[i]["exact"] for i in ids]
                print(f"{s}: {runs[0][0]} vs {n}: fixed {sum(y and not x for x, y in zip(a, b))}, broken {sum(x and not y for x, y in zip(a, b))}, exact McNemar p = {mcnemar(a, b):.2g}")
    for n, g, j in runs:                                          # same cases, only the wording differs
        ids = [i for i in g if i.startswith("test_unseen-") and i.replace("test_unseen", "test_reworded") in j]
        if ids:
            a, b = [j[i]["exact"] for i in ids], [j[i.replace("test_unseen", "test_reworded")]["exact"] for i in ids]
            print(f"{n}: same {len(ids)} cases, original vs new wording: {sum(a)} vs {sum(b)} exact; lost {sum(x and not y for x, y in zip(a, b))}, gained {sum(y and not x for x, y in zip(a, b))}, exact McNemar p = {mcnemar(a, b):.2g}")
    Path("results").mkdir(exist_ok=True); json.dump({n: s for (n, _, _), s in zip(runs, S)}, open("results/summary.json", "w"), indent=1)
