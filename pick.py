"""Pick the best candidate on the development tests only (nine older synthetic tests and the first real set), then check that one candidate on the blind test.
python pick.py v6 CANDIDATE [CANDIDATE ...]        most incidents fully right wins; a tie goes to the one listed first"""
import json, sys
from pathlib import Path
import score
L = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]; H = Path(__file__).parent; old, *cand = sys.argv[1:]; DEV = [s for s in score.SETS if s != "test_blind2"] + score.REAL[:2]
G = {x["id"]: x["labels"] for s in DEV + ["test_blind2"] for x in L(H / "data" / f"{s}.jsonl")}; J = {v: {x["id"]: score.judge(G[x["id"]], x["reply"])["exact"] for x in L(H / "results" / "modal" / f"{v}.jsonl") if x["id"] in G} for v in (old, *cand)}; assert all(set(j) == set(G) for j in J.values())
ids = {s: [i for i in G if i.rsplit("-", 1)[0] == s] for s in DEV + ["test_blind2"]}; n = lambda v, s: sum(J[v][i] for i in ids[s])
print(f"{'development test':18}{'n':>5}" + "".join(f"{v:>9}" for v in (old, *cand)))
for s in DEV: print(f"{s:18}{len(ids[s]):5}" + "".join(f"{n(v, s):9}" for v in (old, *cand)))
tot = {v: sum(n(v, s) for s in DEV) for v in (old, *cand)}; print(f"{'total':18}{sum(len(ids[s]) for s in DEV):5}" + "".join(f"{t:9}" for t in tot.values()))
best = max(cand, key=lambda v: tot[v]); bad = []
for s in DEV + ["test_blind2"]:
    x, y = [J[old][i] for i in ids[s]], [J[best][i] for i in ids[s]]; up, down, p = sum(b and not a for a, b in zip(x, y)), sum(a and not b for a, b in zip(x, y)), score.mcnemar(x, y); bad += [s] * (down > up and p < .05)
    if s == "test_blind2": print(f"\npicked {best}. Blind test: {old} {100 * sum(x) / len(x):.1f}%, {best} {100 * sum(y) / len(y):.1f}% (fixed {up}, broke {down}, p = {p:.2g})")
print("significantly worse than", old, "on:", bad or "nothing")
