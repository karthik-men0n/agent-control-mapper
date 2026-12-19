"""Compare two versions scored by modal_eval.py and apply the rule in data/real2_manifest.json.

python choose.py v6 v7            development tests
python choose.py v6 v7 --final    adds test_real2_* and says which version is released
"""
import json, sys
from pathlib import Path
import score

HERE = Path(__file__).parent; a, b = [x for x in sys.argv[1:] if not x.startswith("--")]; final = "--final" in sys.argv; SETS = score.SETS + score.REAL[:2] + (score.REAL[2:] if final else [])
G = {x["id"]: x["labels"] for s in SETS for x in map(json.loads, open(HERE / "data" / f"{s}.jsonl", encoding="utf-8"))}


def load(v):
    R = {x["id"]: x for f in [f"{v}.jsonl"] + ([f"{v}_final.jsonl"] if final else []) for x in map(json.loads, open(HERE / "results" / "modal" / f, encoding="utf-8"))}
    if set(G) - set(R): sys.exit(f"{v}: {len(set(G) - set(R))} replies missing; refusing to compare")
    return {i: score.judge(G[i], R[i]["reply"]) for i in G}, sum(R[i]["finish"] != "stop" for i in G)


(A, ca), (B, cb) = load(a), load(b); worse, gain = [], None; print(f"{'test':18}{'n':>5}{a:>9}{b:>9}   {b} fixed / broke   exact McNemar p   single actions {a} / {b}")
for s in SETS:
    ids = [i for i in G if i.rsplit("-", 1)[0] == s]; x, y = [A[i]["exact"] for i in ids], [B[i]["exact"] for i in ids]; up, down, p = sum(q and not w for w, q in zip(x, y)), sum(w and not q for w, q in zip(x, y)), score.mcnemar(x, y)
    acc = [100 * sum(sum(J[i]["ok"]) for i in ids) / sum(len(J[i]["ok"]) for i in ids) for J in (A, B)]; print(f"{s:18}{len(ids):5}{100 * sum(x) / len(x):8.1f}%{100 * sum(y) / len(y):8.1f}%   {up:5} / {down:<5}   {p:15.2g}   {acc[0]:.1f}% / {acc[1]:.1f}%")
    if s == "test_real2_raw": gain = up > down and p < .05
    elif down > up and p < .05: worse.append(s)
print(f"cut-off replies: {a} {ca}, {b} {cb} | significantly worse on: {worse or 'nothing'}")
if final: print("RULE:", f"release {b}" if gain and not worse else f"keep {a}", f"(clearly better on fresh raw logs: {gain}; significantly worse on another test: {bool(worse)})")
