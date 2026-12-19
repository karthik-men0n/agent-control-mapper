"""A second test from real coding-agent sessions, for choosing between version 6 and version 7: data/test_real2_plain.jsonl and data/test_real2_raw.jsonl.

python real2.py SESSIONS.json

Same sources, question, wording and label rules as real.py. The sessions are different: these have at least one call that the user refused, so the first test left them out.
A refused call never ran, so it is dropped from the log. One incident per session, chosen by a fixed seed. Locked before any version 7 training data was written.
"""
import hashlib, json, random, sys
from collections import Counter
from datetime import datetime, timezone
import real

RULE = ("Fixed before version 7's data was written. Version 7 replaces version 6 only if it gets significantly more test_real2_raw incidents fully right (exact McNemar p < 0.05) and is not significantly worse on any other test. "
        "Development may use test_real_raw, test_real_plain and the nine older synthetic tests, whose mistakes have been studied. test_real2_* is scored once, for version 6 and the final candidate, and reported whatever the result.")


def main():
    A = json.load(open(sys.argv[1])); S = {k: v[2] for k, v in A.items()}; src = {k: v[0] for k, v in A.items()}; first = {q for l in open(real.DATA / "test_real_raw.jsonl", encoding="utf-8") for q in json.loads(l)["source"]["sessions"]}
    pool = sorted(k for k in S if k not in first); r = random.Random(20261220); r.shuffle(pool); sets, why = {"plain": [], "raw": []}, Counter()
    for k in pool:
        x = real.incident(r, k, S, []); t = x and real.texts(r, *x)
        if not t: why["no clear stretch around a mode change"] += 1; continue
        for name, (p, lab) in zip(("plain", "raw"), t):
            assert real.solve(p) == lab, (k, name)
            sets[name].append(dict(instruction=p, labels=lab, source=dict(dataset=src[k], sessions=sorted(x[1])), id=f"test_real2_{name}-{len(sets[name]):04d}"))
    sha = {}
    for name, rows in sets.items():
        f = real.DATA / f"test_real2_{name}.jsonl"; f.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8", newline="\n"); sha[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    L = Counter(l for x in sets["raw"] for l, _ in x["labels"]); used = {q for x in sets["raw"] for q in x["source"]["sessions"]}; assert not used & first
    info = dict(created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), files=sha, incidents=len(sets["raw"]), actions=sum(L.values()), labels=dict(L), sources=dict(Counter(x["source"]["dataset"] for x in sets["raw"])), sessions_tried=len(pool), left_out=dict(why), rule=RULE)
    (real.DATA / "real2_manifest.json").write_text(json.dumps(info, indent=1), encoding="utf-8"); print(json.dumps(info, indent=1)); print("no session shared with the first real test")
    allu = sum(all(l == "unknown" for l, _ in x["labels"]) for x in sets["raw"]); print("incidents that are all unknown:", allu, "| records per incident", sorted(Counter(x["instruction"].split("Records:\n")[-1].count("\n") + 1 for x in sets["raw"]).items()))


if __name__ == "__main__": main()
