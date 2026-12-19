"""Tests for verify_reply.py: it must accept every correct reference answer and catch deliberately broken copies. Usage: python test_verify.py"""
import json, random
from collections import Counter
from score import DATA, SETS
from verify_reply import verify

r = random.Random(7); total, caught, alarms, cases = Counter(), Counter(), 0, 0


def shift(t, m): v = (int(t[:2]) * 60 + int(t[3:]) + m) % 1440; return f"{v // 60:02}:{v % 60:02}"


for s in [s for s in SETS if s != "test_blind2"]:                      # the checker was frozen before test_blind2 existed and cannot read its clock wording
    for x in map(json.loads, open(DATA / f"{s}.jsonl", encoding="utf-8")):
        cases += 1; alarms += bool(verify(x["instruction"], x["response"])); d = json.loads(x["response"])
        def broken(name, change):
            e = json.loads(json.dumps(d)); change(e)
            if e != d: total[name] += 1; caught[name] += bool(verify(x["instruction"], json.dumps(e)))
        i = r.choice(list(d["actions"])); other = r.choice([l for l in ("human", "unattended", "unknown") if l != d["actions"][i]["label"]]); rec = r.choice(list(d["checks"]))
        broken("one label changed", lambda e: e["actions"][i].update(label=other))
        broken("one action missing", lambda e: e["actions"].pop(i))
        broken("one record note missing", lambda e: e["checks"].pop(rec))
        if d["usable"]:
            u = r.choice(list(d["usable"])); a = d["usable"][u].rsplit("; ", 1)[1][:5]
            def window(e, m):                      # the same wrong time in the note and the usable entry
                for part in ("usable", "checks"): e[part][u] = e[part][u].replace(a, shift(a, m))
            broken("start time one hour off", lambda e: window(e, 60)); broken("start time 10 minutes off", lambda e: window(e, 10))
            broken("usable record dropped", lambda e: e["usable"].pop(u))
print(f"correct answers flagged by mistake: {alarms} of {cases}")
for k in total: print(f"{k:28} caught {caught[k]}/{total[k]}")
print(f"broken answers caught: {sum(caught.values())} of {sum(total.values())}"); assert not alarms and caught == total
late = [json.loads(l) for l in open(DATA / "test_blind2.jsonl", encoding="utf-8")]
print(f"test_blind2 uses a clock wording the frozen checker cannot read: it sends {sum(bool(verify(x['instruction'], x['response'])) for x in late)} of {len(late)} correct answers to a person")
