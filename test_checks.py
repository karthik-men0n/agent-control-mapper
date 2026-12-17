"""Check the labels, the scorer, and that no rule can be skipped. Usage: python test_checks.py"""
import json, tempfile
from pathlib import Path
import score
from generate import solve
rows = {s: [json.loads(l) for l in open(score.DATA / f"{s}.jsonl", encoding="utf-8")] for s in ["train", *score.SETS]}
tests = [x for s in score.SETS for x in rows[s]]
def run(f):
    p = Path(tempfile.mkdtemp()) / "x.jsonl"; p.write_text("".join(json.dumps({"id": x["id"], "reply": f(x)}) + "\n" for x in tests), encoding="utf-8")
    return score.summary(*score.load(p))
wrap = lambda L: json.dumps({"checks": {}, "actions": {str(i): {"label": l[0], "by": l[1]} for i, l in enumerate(L, 1)}})
s = run(lambda x: "<think>{\"actions\": {}}</think>Here:\n```json\n" + x["response"] + "\n```")
assert all(s[f"{t}.{k}"][0] == 1 for t in score.SETS for k in ("exact", "exact_with_records", "action_accuracy", "valid")) and s["test_seen.false_credit"][0] == s["test_seen.missed_control"][0] == 0 and s["pairs_both_exact"][0] == 1
s = run(lambda x: "no idea"); assert all(s[f"{t}.{k}"][0] == 0 for t in score.SETS for k in ("exact", "action_accuracy", "valid", "false_credit"))
print(f"{'shortcut on unseen cases':34}{'all actions right':>18}{'per action':>12}{'pairs':>8}")
show = lambda n, s: print(f"{n:34}{s['test_unseen.exact'][0]:18.3f}{s['test_unseen.action_accuracy'][0]:12.3f}{s['pairs_both_exact'][0]:8.3f}")
show("always 'unknown'", run(lambda x: wrap([["unknown", None]] * len(x["labels"]))))
for k in ("signature", "timezone", "withdrawal", "scope", "link", "session"):
    s = run(lambda x: wrap(solve(x["instruction"], (k,)))); show(f"ignore the {k} rule", s); assert s["test_unseen.exact"][0] < .95
assert not {x["instruction"] for x in rows["train"]} & {x["instruction"] for x in tests}
P = {}
for x in rows["test_pairs"]: P.setdefault(x["pair"], []).append(x["instruction"].splitlines())
assert len(P) == 50 and all(len(a) == len(b) and sum(p != q for p, q in zip(a, b)) == 1 for a, b in P.values())
print("every pair differs in exactly one line\nall checks passed")
