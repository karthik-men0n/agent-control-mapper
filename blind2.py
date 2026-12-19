"""test_blind2: 200 new incidents in a fifth wording, built and locked before version 6's training data was written.

test_blind was the fair measure for version 5. Its mistakes were then studied to design version 6, so version 6 needs a
test nobody has looked at. This is it. The incidents are new draws, not test_unseen's facts again.

  records   two new styles: a "//"-separated form and a duty-diary sentence
  words     "clearance", "given leave to", "scrapped", "called off", "robot-only run", "nobody at the controls", "reports to",
            "clearances extend to it / stop short of it", allowed actions in capitals, "no limits"
  proof     never called a signature: "provenance confirmed / in doubt / absent / refuted",
            "Authenticity established / not established / disproved", "No evidence of authenticity"
  clocks    "1:50 after noon", "8:16 before noon" (diary) and plain 24-hour times (form)
  offsets   in words: "UTC plus 4h30", "a clock 3 hours behind UTC"
  log       "@10:55:38 <S-Y3DATF> send >> shipment list [no. 1]"

A text-only checker re-derives every label. blind2_manifest.json records the file's SHA-256, the release rule for
version 6 and the time both were fixed.

Usage: python blind2.py
"""
import hashlib, json, random, re, sys, time
from collections import Counter
import generate as G
import stress as S

STYLES, LOGS = ["form", "diary"], ["at"]
PROOF = {"form": ("provenance confirmed", {"not verified": "provenance in doubt", "missing": "provenance absent", "failed": "provenance refuted"}),
         "diary": ("Authenticity established.", {"not verified": "Authenticity not established.", "missing": "No evidence of authenticity.", "failed": "Authenticity disproved."})}
NOISE = {'Chat excerpt from the agent: "I was told to go ahead with everything."': 'The agent wrote: "They said yes to all of it."',
         "Reviewer comment: somebody must have been watching, given the gaps.": "Bystander's guess: the waits mean a person was in charge.",
         'Chat excerpt from the agent: "Nobody is supervising this job."': 'The agent wrote: "I am alone on this task."',
         "Reviewer comment: this reads like a script.": "Bystander's guess: only a program works at that speed."}
PROBES = ["[Cc]learance", "given leave to", "scrapped", "called off", "(?i)robot-only", "nobody at the controls", "reports to", "stop short of", "no limits", "without limits",
          "(?i)provenance", "(?i)authenticity", "before noon", "after noon", r"UTC (plus|minus) \d", r"hours (ahead of|behind) UTC", " // ", "Duty diary", r"@\d\d:\d\d:\d\d <S-", "The agent wrote", "Bystander's guess"]
RULE = ("Release version 6 only if it gets more test_blind2 incidents fully right than version 5 AND is not significantly worse than version 5 "
        "(exact McNemar p < 0.05 with more broken than fixed) on any of the other nine tests. Otherwise release version 5.")


def tz(o, st):
    h, m = divmod(abs(o), 60)
    if st == "form": return f"UTC {'minus' if o < 0 else 'plus'} {h}h" + (f"{m:02d}" if m else "")
    return f"a clock {h}{' and a half' if m == 30 else ''} hours {'behind' if o < 0 else 'ahead of'} UTC"


def noon(m):
    """Minutes after local midnight as '1:50 after noon' or '8:16 before noon'."""
    h, mm = divmod(m % 1440, 60); return f"{h}:{mm:02d} before noon" if h < 12 else f"{h % 12 or 12}:{mm:02d} after noon"


def say(x):
    if x["kind"] == "noise": return NOISE[x["text"]]
    st, k, sc, ref = x["style"], x["kind"], x.get("scope"), x.get("ref"); o = tz(x["tz"], st)
    proof = PROOF[st][0] if x["ok"] else PROOF[st][1][x["bad"]]
    t = lambda e: G.clock((x[e] + x["tz"]) % 1440) if st == "form" else noon(x[e] + x["tz"])
    if k == "approval": return {
        "form": f"CLEARANCE {ref} // {x['s']} // {', '.join(q.upper() for q in sc) if sc else 'no limits'} // {t('a')} -> {t('b')} // {o} // {proof}",
        "diary": f"Duty diary: {x['s']} was given leave to {S.joined(sc) if sc else 'act without limits'} between {t('a')} and {t('b')}, on {o} (clearance {ref}). {proof}"}[st]
    if k == "withdrawal": return {
        "form": f"CLEARANCE {ref} scrapped // effective {t('a')} // {o} // {proof}",
        "diary": f"Duty diary: clearance {ref} was called off at {t('a')}, on {o}. {proof}"}[st]
    if k == "launch": return {
        "form": f"ROBOT-ONLY RUN // {x['s']} // {t('a')} -> {t('b')} // {o} // {proof}",
        "diary": f"Duty diary: from {t('a')} to {t('b')}, on {o}, {x['s']} worked with nobody at the controls. {proof}"}[st]
    p, inh = x["parent"], x["inherits"]
    return {"form": f"{x['s']} // reports to {p} // {p}'s clearances extend to it: {'yes' if inh else 'no'} // {proof}",
            "diary": f"Duty diary: {x['s']} reports to {p}, and {p}'s clearances {'extend to' if inh else 'stop short of'} it. {proof}"}[st]


def log(c): return [f"@{S.hms(a['t'])} <{a['s']}> {a['k']} >> {a['what']} [no. {i}]" for i, a in enumerate(c["acts"], 1)]


def solve(p):
    """Labels from the text alone."""
    lg, recs = p.split("Action log (UTC):\n")[1].split("\n\nRecords:\n")
    acts = [(S.log_seconds(l), re.search(r"S-\w{6}", l)[0], re.search(rf"> ({S.K}) >>", l)[1]) for l in lg.splitlines()]
    A, L, W, P = [], [], {}, {}
    for line in recs.splitlines():
        rid, x = line.split(": ", 1)
        if not re.search(r"provenance confirmed$|Authenticity established\.$", x): continue
        s = re.findall(r"S-\w{6}", x); ref = re.search(r"A-\d+", x)
        o = re.search(r"UTC (plus|minus) (\d+)h(\d\d)?", x); d = re.search(r"a clock (\d+)( and a half)? hours (ahead of|behind) UTC", x)
        off = (-1 if o[1] == "minus" else 1) * (int(o[2]) * 60 + int(o[3] or 0)) if o else (-1 if d[3] == "behind" else 1) * (int(d[1]) * 60 + 30 * bool(d[2])) if d else 0
        ts = [int(h) * 60 + int(m) - off for h, m in re.findall(r"\b(\d\d):(\d\d)\b(?! (?:before|after) noon)", x)]
        ts += [(int(h) if w == "before" else int(h) % 12 + 12) * 60 + int(m) - off for h, m, w in re.findall(r"\b(\d{1,2}):(\d\d) (before|after) noon", x)]
        if "reports to" in x:
            if re.search(r"extend to it: yes|clearances extend to it\.", x): P[s[0]] = s[1]
        elif re.search(r"scrapped|called off", x): W[ref[0]] = ts[0]
        elif re.search(r"ROBOT-ONLY|nobody at the controls", x): L.append((rid, s[0], *ts))
        else: A.append((rid, s[0], *ts, None if re.search(r"no limits|without limits", x) else {k for k in G.KINDS if re.search(rf"\b({k}|{k.upper()})\b", x)}, ref[0]))
    return S.decide(acts, A, L, W, P)


def main():
    path = G.OUT / "test_blind2.jsonl"
    if path.exists(): sys.exit("test_blind2 is locked; it is never rebuilt")
    for m in range(1440):                                              # the noon clock reads back at every minute of the day
        h, mm, w = re.match(r"(\d+):(\d\d) (before|after)", noon(m)).groups(); assert (int(h) if w == "before" else int(h) % 12 + 12) * 60 + int(mm) == m, m
    G.draw.tally = Counter(); cases = G.draw(random.Random(20261231), "unseen", 200); r, rows = random.Random(20270101), []
    for c, l in cases:
        d = dict(c, log="at", recs=[dict(x, style=r.choice(STYLES)) for x in c["recs"]]); p = S.prompt(d, log(d), say)
        assert solve(p) == l, (p[-1500:], l, solve(p))
        rows.append(dict(instruction=p, response=S.answer(d, l), labels=l, area=c["area"], log_format="at", id=f"test_blind2-{len(rows):04d}"))
    assert len({x["instruction"] for x in rows}) == 200
    old = [json.loads(l)["instruction"] for f in ("train", "train_v4", "train_v5", "test_seen", "test_unseen", "test_pairs", "test_reworded", "test_fresh", "test_formats", "test_lang", "test_large", "test_blind")
           for l in open(G.OUT / f"{f}.jsonl", encoding="utf-8")]
    old = "\n".join(x.split("\n\nArea: ")[1] for x in old)
    for q in PROBES: assert not re.search(q, old) and any(re.search(q, x["instruction"].split("\n\nArea: ")[1]) for x in rows), q
    ids = lambda t: set(re.findall(r"S-\w{6}", t)); assert not ids("\n".join(x["instruction"] for x in rows).replace("S-AAAAAA", "")) & (ids(old) - {"S-AAAAAA"}), "an incident repeats"
    with open(path, "w", encoding="utf-8", newline="\n") as f: f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
    man = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()}, "release_rule_v6": RULE}
    with open(G.OUT / "blind2_manifest.json", "w", encoding="utf-8") as f: json.dump(man, f, indent=1)
    recs = [x for c, _ in cases for x in c["recs"] if x["kind"] != "noise"]
    print(f"test_blind2 200 cases  action labels {dict(Counter(q[0] for x in rows for q in x['labels']))}  control records {len(recs)}, unverified {sum(not x['ok'] for x in recs)}")
    print("every label re-derived from the new text; no distinctive word found in any other data; locked:", man["files"][path.name][:16], man["created_utc"])


if __name__ == "__main__": main()
