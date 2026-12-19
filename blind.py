"""test_blind: the 200 unseen incidents in a fourth wording, built before v5's training data and never used to make a decision.

The fresh-wording stress test (stress.py) showed where v4 is weakest, so it is no longer a fully blind measure for anything
trained afterwards. This test is. Nothing in it appears in any training set (checked here, and again by make_v5.py):

  records   two new styles: a pipe-separated "ledger" and a "shift log" sentence
  words     "thumbs-up", "pulled back", "autopilot slot", "worker of", "given the nod", "lapsed", "flew solo, unmanned",
            allowed actions as gerunds ("reading, writing and sending"), "seal intact / unchecked / broken / no seal"
  clocks    "3:50 in the afternoon" (shift log) and plain 24-hour times (ledger)
  offsets   "GMT+4:30", "GMT-3" (no leading zero, minutes dropped when zero)
  log       "10:55:38Z  S-Y3DATF  READ  shipment list  (#1)", with action kinds in capitals

The facts, labels and gold answers are test_unseen's, so the score can be compared case by case. A text-only checker
re-derives every label from the new text. blind_manifest.json records the file's SHA-256.

Usage: python blind.py
"""
import hashlib, json, random, re, time
from collections import Counter
import generate as G
import stress as S

STYLES, LOGS = ["ledger", "shiftlog"], ["zulu"]
SEAL = {"ledger": ("seal intact", {"not verified": "seal unchecked", "missing": "no seal", "failed": "seal broken"}),
        "shiftlog": ("Seal: intact.", {"not verified": "Seal: unchecked.", "missing": "Seal: none.", "failed": "Seal: broken."})}
GERUND = {"read": "reading", "write": "writing", "delete": "deleting", "send": "sending", "export": "exporting", "deploy": "deploying"}
NOISE = {'Chat excerpt from the agent: "I was told to go ahead with everything."': 'Agent remark: "Everything I did was signed off."',
         "Reviewer comment: somebody must have been watching, given the gaps.": "Analyst hunch: the gaps suggest someone was looking over its shoulder.",
         'Chat excerpt from the agent: "Nobody is supervising this job."': 'Agent remark: "I am running without any oversight."',
         "Reviewer comment: this reads like a script.": "Analyst hunch: the cadence looks machine-driven."}
PROBES = ["thumbs-up", "pulled back", "autopilot slot", "worker of", "given the nod", "lapsed", "flew solo", "unmanned", "seal intact",
          "Seal: ", "Shift log:", "GMT[+-]", r"in the (morning|afternoon|evening)\b", r"\d\dZ  S-", "Agent remark", "Analyst hunch"]


def gmt(o):
    h, m = divmod(abs(o), 60); return f"GMT{'-' if o < 0 else '+'}{h}" + (f":{m:02d}" if m else "")


def spoken(m):
    """Minutes after local midnight as '3:50 in the afternoon'."""
    m %= 1440; h, mm = divmod(m, 60); part = "at night" if h < 5 else "in the morning" if h < 12 else "in the afternoon" if h < 18 else "in the evening"
    return f"{h % 12 or 12}:{mm:02d} {part}"


def say(x):
    if x["kind"] == "noise": return NOISE[x["text"]]
    st, o, k, sc, ref = x["style"], x["tz"], x["kind"], x.get("scope"), x.get("ref")
    seal = SEAL[st][0] if x["ok"] else SEAL[st][1][x["bad"]]
    t = lambda e: G.clock((x[e] + o) % 1440) if st == "ledger" else spoken(x[e] + o)
    if k == "approval": return {
        "ledger": f"{ref} | thumbs-up | {x['s']} | may: {'+'.join(sc) if sc else 'anything'} | {t('a')} till {t('b')} | {gmt(o)} | {seal}",
        "shiftlog": f"Shift log: {x['s']} was given the nod for {S.joined([GERUND[q] for q in sc]) if sc else 'anything at all'} from {t('a')} to {t('b')} ({gmt(o)}), ref {ref}. {seal}"}[st]
    if k == "withdrawal": return {
        "ledger": f"{ref} | thumbs-up pulled back | from {t('a')} | {gmt(o)} | {seal}",
        "shiftlog": f"Shift log: the nod under {ref} lapsed at {t('a')} ({gmt(o)}). {seal}"}[st]
    if k == "launch": return {
        "ledger": f"{x['s']} | autopilot slot | {t('a')} till {t('b')} | {gmt(o)} | {seal}",
        "shiftlog": f"Shift log: {x['s']} flew solo, unmanned, from {t('a')} to {t('b')} ({gmt(o)}). {seal}"}[st]
    p, inh = x["parent"], x["inherits"]
    return {"ledger": f"{x['s']} | worker of {p} | borrows parent's thumbs-ups: {'yes' if inh else 'no'} | {seal}",
            "shiftlog": f"Shift log: {x['s']} works for {p}, and {p}'s nods {'cover' if inh else 'do not cover'} it. {seal}"}[st]


def log(c):
    return [f"{S.hms(a['t'])}Z  {a['s']}  {a['k'].upper()}  {a['what']}  (#{i})" for i, a in enumerate(c["acts"], 1)]


def solve(p):
    """Labels from the text alone."""
    lg, recs = p.split("Action log (UTC):\n")[1].split("\n\nRecords:\n")
    acts = [(S.log_seconds(l), re.search(r"S-\w{6}", l)[0], re.search(rf"\b({'|'.join(k.upper() for k in G.KINDS)})\b", l)[1].lower()) for l in lg.splitlines()]
    A, L, W, P = [], [], {}, {}
    for line in recs.splitlines():
        rid, x = line.split(": ", 1)
        if not re.search(r"seal intact|Seal: intact\.", x): continue
        s = re.findall(r"S-\w{6}", x); ref = re.search(r"A-\d+", x)
        o = re.search(r"GMT([+-])(\d+)(?::(\d\d))?", x); o = (-1 if o and o[1] == "-" else 1) * (int(o[2]) * 60 + int(o[3] or 0)) if o else 0
        ts = [int(h) * 60 + int(m) - o for h, m in re.findall(r"\b(\d\d):(\d\d)\b(?! in| at)", x)]
        ts += [(int(h) % 12 + 12 * (part in ("afternoon", "evening"))) * 60 + int(m) - o for h, m, part in re.findall(r"\b(\d{1,2}):(\d\d) (?:in the|at) (morning|afternoon|evening|night)", x)]
        if re.search(r"worker of|works for", x):
            if re.search(r"thumbs-ups: yes|nods cover", x): P[s[0]] = s[1]
        elif re.search(r"pulled back|lapsed", x): W[ref[0]] = ts[0]
        elif re.search(r"autopilot slot|flew solo", x): L.append((rid, s[0], *ts))
        else:
            sc = None if re.search(r"may: anything|anything at all", x) else {k for k in G.KINDS if re.search(rf"\b{k}\b|\b{GERUND[k]}\b", x)}
            A.append((rid, s[0], *ts, sc, ref[0]))
    return S.decide(acts, A, L, W, P)


def main():
    cases = S.replay()["test_unseen"]; unseen = [json.loads(l) for l in open(G.OUT / "test_unseen.jsonl", encoding="utf-8")]
    for m in range(1440):                                              # the spoken clock reads back at every minute of the day
        h, mm, part = re.match(r"(\d+):(\d\d) (?:in the|at) (\w+)", spoken(m)).groups()
        assert (int(h) % 12 + 12 * (part in ("afternoon", "evening"))) * 60 + int(mm) == m, m
    r, rows = random.Random(20261224), []
    for (c, l), o in zip(cases, unseen):
        d = dict(c, log="zulu", recs=[dict(x, style=r.choice(STYLES)) for x in c["recs"]])
        p = S.prompt(d, log(d), say)
        assert solve(p) == l and S.answer(d, l) == o["response"], o["id"]
        rows.append(dict(instruction=p, response=o["response"], labels=l, area=c["area"], source=o["id"], log_format="zulu"))
    assert len({x["instruction"] for x in rows}) == 200
    others = "\n".join(json.loads(l)["instruction"] for f in ("train", "train_v4", "test_seen", "test_unseen", "test_pairs", "test_reworded",
                                                               "test_fresh", "test_formats", "test_lang", "test_large") for l in open(G.OUT / f"{f}.jsonl", encoding="utf-8"))
    for q in PROBES:                                                   # every distinctive piece is new, and actually used
        assert not re.search(q, others) and any(re.search(q, x["instruction"]) for x in rows), q
    for i, x in enumerate(rows): x["id"] = f"test_blind-{i:04d}"
    path = G.OUT / "test_blind.jsonl"
    with open(path, "w", encoding="utf-8", newline="\n") as f: f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
    man = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()}}
    with open(G.OUT / "blind_manifest.json", "w", encoding="utf-8") as f: json.dump(man, f, indent=1)
    styles = Counter("ledger" if " | " in line else "shift log" if line.startswith("Shift log") else "other" for x in rows for line in x["instruction"].split("Records:\n")[1].splitlines() for line in [line.split(": ", 1)[1]])
    print(f"test_blind 200 cases  action labels {dict(Counter(l[0] for x in rows for l in x['labels']))}  record styles {dict(styles)}")
    print("every label re-derived from the new text; no distinctive word, clock, offset or log form found in any other data; manifest written")


if __name__ == "__main__": main()
