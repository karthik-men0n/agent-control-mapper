"""Robustness map: break every model's score down by test, language, incident size, log format and
error type. Pure Python, no GPU; reuses score.py so the numbers match it exactly.

Usage: python robustness.py base=results/base_all.jsonl v4=results/tuned_v4_all.jsonl [--json out.json]
Each file may hold replies for any of the test sets; a set is scored only if every one of its cases has a reply.
"""
import json, sys
from collections import Counter, defaultdict
import score

BANDS = ["10-14", "15-19", "20-24", "25-30"]


def groups(gold):
    """(row name, case ids) for every slice of the map, in display order."""
    out, by = [], defaultdict(list)
    for i in gold: by[i.rsplit("-", 1)[0]].append(i)
    for s in score.SETS:
        ids = sorted(by.get(s, []))
        if not ids: continue
        out.append((s, ids))
        if s == "test_lang":
            for l in ("hi", "es", "de"): out.append((f"  lang={l}", [i for i in ids if gold[i].get("lang") == l]))
        if s == "test_large":
            for b in BANDS: out.append((f"  actions {b}", [i for i in ids if gold[i].get("size") == b]))
        if s in ("test_formats", "test_fresh"):
            for f in sorted({gold[i].get("log_format") for i in ids}): out.append((f"  log={f}", [i for i in ids if gold[i].get("log_format") == f]))
    return out


def stats(gold, j, ids):
    """Every-action-correct share, action accuracy, false credit, missed control, unreadable replies."""
    ex = score.boot([(int(j[i]["exact"]), 1) for i in ids])
    acc = score.boot([(sum(j[i]["ok"]), len(j[i]["ok"])) for i in ids])
    fc = score.boot([(sum(s in ("human", "unattended") for s, g in zip(j[i]["said"], gold[i]["labels"]) if g[0] == "unknown"),
                      sum(g[0] == "unknown" for g in gold[i]["labels"])) for i in ids])
    mc = score.boot([(sum(s == "unknown" for s, g in zip(j[i]["said"], gold[i]["labels"]) if g[0] != "unknown"),
                      sum(g[0] != "unknown" for g in gold[i]["labels"])) for i in ids])
    return dict(n=len(ids), exact=ex, action_accuracy=acc, false_credit=fc, missed_control=mc,
                unreadable=sum(not j[i]["valid"] for i in ids))


def errors(gold, j, ids):
    """What kind of mistake each wrong action is."""
    c = Counter()
    for i in ids:
        for s, g in zip(j[i]["said"], gold[i]["labels"]):
            if s == g[0]: continue
            if not j[i]["valid"]: c["reply unreadable"] += 1
            elif s is None: c["action missing"] += 1
            elif g[0] == "unknown": c[f"credited unproven action to {s}"] += 1
            elif s == "unknown": c[f"missed {g[0]} control"] += 1
            else: c[f"{g[0]} read as {s}"] += 1
    return c


def position(gold, j, ids):
    """Action accuracy by position in the log (1-5, 6-10, ...): does a long log wear the model down?"""
    t = defaultdict(lambda: [0, 0])
    for i in ids:
        for k, ok in enumerate(j[i]["ok"]):
            b = f"{k // 5 * 5 + 1}-{k // 5 * 5 + 5}"; t[b][0] += ok; t[b][1] += 1
    return {b: (v[0] / v[1], v[1]) for b, v in sorted(t.items(), key=lambda kv: int(kv[0].split("-")[0]))}


def pct(x): return f"{100 * x[0]:.1f} [{100 * x[1]:.1f}, {100 * x[2]:.1f}]"


def main(argv):
    out_json = None
    if "--json" in argv: k = argv.index("--json"); out_json = argv[k + 1]; argv = argv[:k] + argv[k + 2:]
    runs = []
    for a in argv:
        name, path = a.split("=", 1) if "=" in a else (a, a)
        gold, j = score.load(path); runs.append((name, gold, j))
    names = [n for n, _, _ in runs]; R = {}
    rows = {}
    for n, g, j in runs:
        for row, ids in groups(g): rows.setdefault(row, ids)
    print("## Every action in the incident correct, % [95% interval]\n")
    print("| Test | Cases | " + " | ".join(names) + " |"); print("|---|---|" + "---|" * len(names))
    for row, ids in rows.items():
        cells = []
        for n, g, j in runs:
            if all(i in j for i in ids): s = stats(g, j, ids); R.setdefault(n, {})[row.strip()] = s; cells.append(pct(s["exact"]))
            else: cells.append("not run")
        print(f"| {row} | {len(ids)} | " + " | ".join(cells) + " |")
    for key, title in (("action_accuracy", "Single actions correct"), ("false_credit", "Unproven actions credited to a controller (lower is better)"),
                       ("missed_control", "Proven control reported as unknown (lower is better)")):
        print(f"\n## {title}, %\n"); print("| Test | " + " | ".join(names) + " |"); print("|---|" + "---|" * len(names))
        for row in rows:
            if row.startswith("  "): continue
            print(f"| {row} | " + " | ".join(pct(R[n][row][key]) if row in R.get(n, {}) else "not run" for n in names) + " |")
    print("\n## Unreadable replies (no answer JSON, e.g. cut off at the token limit)\n")
    for n in names: print(f"- {n}: " + (", ".join(f"{r} {s['unreadable']}/{s['n']}" for r, s in R.get(n, {}).items() if not r.startswith(("lang=", "actions", "log=")) and s["unreadable"]) or "none"))
    if len(runs) >= 2:
        print("\n## Paired comparison (same cases, exact McNemar test)\n")
        for (a, ga, ja), (b, gb, jb) in zip(runs, runs[1:]):
            for row, ids in rows.items():
                if row.startswith("  ") or not all(i in ja and i in jb for i in ids): continue
                x, y = [ja[i]["exact"] for i in ids], [jb[i]["exact"] for i in ids]
                print(f"- {row}: {a} -> {b}: fixed {sum(q and not p for p, q in zip(x, y))}, broken {sum(p and not q for p, q in zip(x, y))}, p = {score.mcnemar(x, y):.2g}")
    for n, g, j in runs:
        print(f"\n## {n}: kinds of wrong action\n")
        for row, ids in rows.items():
            if row.startswith("  ") or not all(i in j for i in ids): continue
            e = errors(g, j, ids)
            if e: print(f"- {row}: " + "; ".join(f"{k} {v}" for k, v in e.most_common()))
            R[n][row]["errors"] = dict(e)
        ids = rows.get("test_large", [])
        if ids and all(i in j for i in ids):
            p = position(g, j, ids); R[n]["test_large"]["by_position"] = p
            print(f"- test_large accuracy by position in the log: " + ", ".join(f"{b}: {100 * a:.1f}% (n={m})" for b, (a, m) in p.items()))
    if out_json: json.dump(R, open(out_json, "w"), indent=1); print(f"\nwrote {out_json}")


if __name__ == "__main__":
    main(sys.argv[1:])
