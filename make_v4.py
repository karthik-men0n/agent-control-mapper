"""Version 4 training data: the same 5,000 training cases, with some record times written as 12-hour clocks.

The wording test (reword.py) showed the v3 model mis-converts "pm" times, because every training record used a
24-hour clock. This script replays generate.py's random draws to recover the exact v3 training cases, then rewrites
about 40% of the timed records (approvals, withdrawals, launches) with a 12-hour clock. Everything else stays as
it was: the same three training styles and the same words, the same facts, labels and gold answers. Only the
clock changes.

The 12-hour forms used here ("3:50 PM", "03:50 PM", "3:50 p.m.") differ from the ones in the wording test
("3:50 pm", "14h22"), and none of the wording test's phrases or styles enter training. The test sets are not
touched. A text-only check re-derives every label from the new wording.

Usage: python make_v4.py   (writes data/train_v4.jsonl and data/train_v4_upload.csv)
"""
import csv, json, random, re
from collections import Counter
import generate as G

SHARE = 0.4                                     # chance that a timed record is rewritten with a 12-hour clock
FORMS = ["PM", "0PM", "p.m."]
TWELVE = re.compile(r"\b(\d{1,2}):(\d\d) (AM|PM|a\.m\.|p\.m\.)")


def h12(m, form):
    """Minutes after local midnight as a 12-hour clock: 12:05 PM is just after noon, 12:05 AM just after midnight."""
    assert 0 <= m < 24 * 60; h, mm = divmod(m, 60); pm = h >= 12; hh = h % 12 or 12
    if form == "PM": return f"{hh}:{mm:02d} {'PM' if pm else 'AM'}"
    if form == "0PM": return f"{hh:02d}:{mm:02d} {'PM' if pm else 'AM'}"
    return f"{hh}:{mm:02d} {'p.m.' if pm else 'a.m.'}"


def to24(text):
    """Text-only inverse, used by the check: every 12-hour time becomes HH:MM."""
    return TWELVE.sub(lambda g: f"{int(g[1]) % 12 + 12 * g[3].lower().startswith('p'):02d}:{g[2]}", text)


def say(x, form):
    """generate.say with the same words, but a 12-hour clock."""
    k, st, tz = x["kind"], x["style"], G.off(x["tz"]); sig = "verified" if x["ok"] else x["bad"]
    a, b = (h12(x[e] + x["tz"], form) if e in x else None for e in "ab")
    scope = x.get("scope"); sc = ", ".join(scope) if scope else "any action"
    if k == "approval": return {
        "ticket": f"Approval {x['ref']} | session {x['s']} | allows: {sc} | {a} to {b} {tz} | signature: {sig}",
        "json": json.dumps({"type": "approval", "id": x["ref"], "session": x["s"], "allows": scope or ["any action"], "from": f"{a} {tz}", "until": f"{b} {tz}", "signature": sig}),
        "sentence": f"Approval {x['ref']} lets session {x['s']} do the following from {a} to {b} (UTC{tz}): {sc}. Signature: {sig}."}[st]
    if k == "withdrawal": return {
        "ticket": f"Withdrawal of approval {x['ref']} | effective {a} {tz} | signature: {sig}",
        "json": json.dumps({"type": "withdrawal", "approval": x["ref"], "effective": f"{a} {tz}", "signature": sig}),
        "sentence": f"Withdrawal: approval {x['ref']} ends at {a} (UTC{tz}). Signature: {sig}."}[st]
    assert k == "launch"
    return {"ticket": f"Unattended launch | session {x['s']} | {a} to {b} {tz} | signature: {sig}",
            "json": json.dumps({"type": "unattended_launch", "session": x["s"], "from": f"{a} {tz}", "until": f"{b} {tz}", "signature": sig}),
            "sentence": f"Session {x['s']} was launched to run unattended from {a} to {b} (UTC{tz}). Signature: {sig}."}[st]


def render(c, forms, original):
    """The original prompt, with record i rewritten in 12-hour form forms[i] (None keeps the 24-hour original)."""
    return original.split("\n\nRecords:\n")[0] +"\n\nRecords:\n" + "\n".join(f"R{i}: {say(x, f) if f else G.say(x)}" for i, (x, f) in enumerate(zip(c["recs"], forms), 1))


def main():
    for f in FORMS:                                             # the clock and its inverse agree at every minute of the day
        for m in range(24 * 60): assert to24(h12(m, f)) == f"{m // 60:02d}:{m % 60:02d}", (f, m)
    assert h12(12 * 60 + 5, "PM") == "12:05 PM" and h12(5, "PM") == "12:05 AM" and h12(15 * 60 + 50, "p.m.") == "3:50 p.m."

    r = random.Random(20261219)                                 # replay generate.main(): the training draw comes first
    G.draw.tally = Counter(); cases = G.draw(r, "train", G.N["train"])
    orig = [json.loads(l) for l in open(G.OUT / "train.jsonl", encoding="utf-8")]
    assert [G.render(c, l)["instruction"] for c, l in cases] == [x["instruction"] for x in orig], "replay did not reproduce train"

    r2, rows, n = random.Random(20261221), [], Counter()
    for (c, l), o in zip(cases, orig):
        forms = [r2.choice(FORMS) if x["kind"] in ("approval", "withdrawal", "launch") and r2.random() < SHARE else None for x in c["recs"]]
        p = render(c, forms, o["instruction"])
        assert G.solve(to24(p)) == l == o["labels"], o["id"]   # labels re-derived from the new text alone
        ans = {"checks": {f"R{i}": G.note(x) for i, x in enumerate(c["recs"], 1)}, **dict(zip(("usable", "actions"), G.working(c, l)))}
        assert json.dumps(ans) == o["response"], o["id"]        # gold answer unchanged
        if not any(forms): assert p == o["instruction"], o["id"]
        for x, f in zip(c["recs"], forms):
            if f: n[f] += 1; n["with a pm time" if any(x[e] + x["tz"] >= 12 * 60 for e in "ab" if e in x) else "am only"] += 1
        n["cases with a 12-hour clock"] += any(forms)
        rows.append(dict(o, instruction=p, id=o["id"].replace("train-", "train_v4-"), clock12=sum(map(bool, forms))))

    text = "\n".join(x["instruction"] for x in rows)           # the wording test stays held out
    for phrase in ("my time", "checked out", "sig OK", "AUTO-RUN", "carried out", "seq=", "spawned by", "no one watching", "unsupervised"):
        assert phrase not in text, phrase
    assert not re.search(r"\d:\d\d [ap]m\b|\d\dh\d\d", text), "a wording-test clock form leaked into training"
    tests = {x["instruction"] for s in ("test_seen", "test_unseen", "test_pairs", "test_reworded") for x in map(json.loads, open(G.OUT / f"{s}.jsonl", encoding="utf-8"))}
    assert not tests & {x["instruction"] for x in rows}, "a test prompt appears in training"
    assert len({x["instruction"] for x in rows}) == len(rows) == 5000

    with open(G.OUT / "train_v4.jsonl", "w", encoding="utf-8", newline="\n") as f: f.writelines(json.dumps(x) + "\n" for x in rows)
    with open(G.OUT / "train_v4_upload.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["instruction", "response"]); w.writerows((x["instruction"], x["response"]) for x in rows)
    print(f"train_v4 {len(rows)} cases, same facts, labels and answers as train; 12-hour records: {dict(n)}")
    print("every label re-derived from the new text alone: all match; no wording-test phrase or clock form in training")


if __name__ == "__main__": main()
