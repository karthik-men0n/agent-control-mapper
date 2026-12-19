"""Wording test: the same 200 unseen incidents, rewritten in phrasings never used in training.

Replays generate.py's random draws to recover the exact test_unseen cases, then writes every record and log
line in new styles: chat messages, investigator prose and a terse form, with 12-hour or "09h05" clocks and new
words for signatures, scopes, unattended launches and links. The facts, the labels and the gold answer are
unchanged, so any change in score between test_unseen and test_reworded comes from wording alone.
A separate parser written only for the new styles re-derives every label from the new text.

Usage: python reword.py   (writes data/test_reworded.jsonl)
"""
import json, random, re
from collections import Counter
import generate as G

NEW_STYLES, NEW_LOGS = ["chat", "prose", "form"], ["narrative", "audit"]
SIG = {"chat": ("[signature valid]", {"not verified": "[signature could not be confirmed]", "missing": "[unsigned]", "failed": "[signature check failed]"}),
       "prose": ("Its signature checked out.", {"not verified": "Its signature could not be confirmed.", "missing": "It carries no signature.", "failed": "Its signature failed the check."}),
       "form": ("sig OK", {"not verified": "sig UNCONFIRMED", "missing": "sig NONE", "failed": "sig FAIL"})}
NOISE = {'Chat excerpt from the agent: "I was told to go ahead with everything."': 'The agent later wrote: "Someone gave me the green light for the whole job."',
         "Reviewer comment: somebody must have been watching, given the gaps.": "Note from a colleague: the gaps between steps suggest a person was reviewing each one.",
         'Chat excerpt from the agent: "Nobody is supervising this job."': 'The agent later wrote: "No one is keeping an eye on me today."',
         "Reviewer comment: this reads like a script.": "Note from a colleague: the steady rhythm looks machine-driven."}


def h12(m):
    assert 0 <= m < 24 * 60; h, mm = divmod(m, 60)
    return f"{h % 12 or 12}:{mm:02d} {'am' if h < 12 else 'pm'}"


def joined(ks): return ks[0] if len(ks) == 1 else ", ".join(ks[:-1]) + " and " + ks[-1]


def say(x):
    if x["kind"] == "noise": return NOISE[x["text"]]
    st, tz, k, sc = x["style"], G.off(x["tz"]), x["kind"], x.get("scope")
    sig = SIG[st][0] if x["ok"] else SIG[st][1][x["bad"]]
    t = lambda e: (lambda m: f"{m // 60:02d}h{m % 60:02d}" if st == "form" else h12(m))(x[e] + x["tz"])
    if k == "approval": return {
        "chat": f"#ops-approvals, on-call lead: \"OK to go ahead: {x['ref']} lets {x['s']} {joined(sc) if sc else 'do anything'} from {t('a')} to {t('b')} my time (UTC{tz}).\" {sig}",
        "prose": f"At {t('a')} local time (UTC{tz}), approval {x['ref']} was granted to session {x['s']} for {joined(sc) + ' actions' if sc else 'any kind of action'}, lasting until {t('b')}. {sig}",
        "form": f"APPROVAL {x['ref']} / {x['s']} / scope: {'+'.join(sc) if sc else 'all'} / valid {t('a')} to {t('b')} (UTC{tz}) / {sig}"}[st]
    if k == "withdrawal": return {
        "chat": f"#ops-approvals, on-call lead: \"Pulling {x['ref']}, effective {t('a')} my time (UTC{tz}).\" {sig}",
        "prose": f"Approval {x['ref']} was revoked at {t('a')} local time (UTC{tz}). {sig}",
        "form": f"REVOKE {x['ref']} / from {t('a')} (UTC{tz}) / {sig}"}[st]
    if k == "launch": return {
        "chat": f"scheduler bot: \"{x['s']} is cleared to run unsupervised from {t('a')} to {t('b')} (UTC{tz}).\" {sig}",
        "prose": f"Session {x['s']} was scheduled to run with no one watching, from {t('a')} until {t('b')} local time (UTC{tz}). {sig}",
        "form": f"AUTO-RUN {x['s']} / no operator / {t('a')} to {t('b')} (UTC{tz}) / {sig}"}[st]
    inh = x["inherits"]
    return {"chat": f"orchestrator: \"{x['s']} was spawned by {x['parent']}; it {'does' if inh else 'does not'} carry over the parent's approvals.\" {sig}",
            "prose": f"Session {x['s']} was started as a helper of {x['parent']} and {'is' if inh else 'is not'} allowed to use the parent's approvals. {sig}",
            "form": f"SPAWN {x['s']} from {x['parent']} / approvals passed down: {'yes' if inh else 'no'} / {sig}"}[st]


def render(c):
    hms = lambda s: f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"; A = list(enumerate(c["acts"], 1))
    if c["log"] == "narrative": log = [f"Step {i}: at {hms(a['t'])}, {a['s']} carried out {'an' if a['k'][0] in 'aeiou' else 'a'} {a['k']} on the {a['what']}." for i, a in A]
    else: log = [f"[{hms(a['t'])}Z] seq={i} actor={a['s']} op={a['k']} target=\"{a['what']}\"" for i, a in A]
    return f"{G.POLICY}\n\nArea: {c['area']}\n\nAction log (UTC):\n" + "\n".join(log) + "\n\nRecords:\n" + "\n".join(f"R{i}: {say(x)}" for i, x in enumerate(c["recs"], 1))


def solve(p):
    """Reads only the new wording. Written separately from generate.solve, which cannot parse these styles."""
    log, recs = p.split("Action log (UTC):\n")[1].split("\n\nRecords:\n"); K = "|".join(G.KINDS)
    acts = [(int(h) * 3600 + int(m) * 60 + int(s), re.search(r"S-\w{6}", l)[0], re.search(rf"\b({K})\b", l)[1])
            for l in log.splitlines() for h, m, s in re.findall(r"(\d\d):(\d\d):(\d\d)", l)]
    A, L, W, P = [], [], {}, {}
    for line in recs.splitlines():
        rid, x = line.split(": ", 1)
        if x.startswith(("The agent later wrote", "Note from a colleague")): continue
        if not any(v in x for v in ("[signature valid]", "signature checked out", "sig OK")): continue
        s = re.findall(r"S-\w{6}", x); ref = re.search(r"A-\d+", x)
        o = re.search(r"UTC([+-])(\d\d):(\d\d)", x); o = (-1 if o and o[1] == "-" else 1) * (int(o[2]) * 60 + int(o[3])) if o else 0
        ts = [(int(h) % 12 + 12 * (ap == "pm")) * 60 + int(m) - o for h, m, ap in re.findall(r"\b(\d{1,2}):(\d\d) (am|pm)\b", x)]
        ts += [int(h) * 60 + int(m) - o for h, m in re.findall(r"\b(\d\d)h(\d\d)\b", x)]
        if re.search(r"spawned by|helper of|^SPAWN", x):
            if re.search(r"does carry over|is allowed to use|passed down: yes", x): P[s[0]] = s[1]
        elif re.search(r"Pulling|revoked|^REVOKE", x): W[ref[0]] = ts[0]
        elif re.search(r"unsupervised|no one watching|^AUTO-RUN", x): L.append((rid, s[0], *ts))
        else: A.append((rid, s[0], *ts, None if re.search(r"do anything|any kind of action|scope: all", x) else set(re.findall(rf"\b({K})\b", x)), ref[0]))
    out = []
    for t, s, k in acts:
        h = [r for r, q, a, b, sc, ref in A if q in (s, P.get(s)) and a * 60 <= t < min(b, W.get(ref, 10**6)) * 60 and (sc is None or k in sc)]
        u = [r for r, q, a, b in L if q == s and a * 60 <= t < b * 60]
        out.append(["human", h[0]] if h else ["unattended", u[0]] if u else ["unknown", None])
    return out


def main():
    r = random.Random(20261219)                              # replay generate.main() draw by draw
    for name, split in (("train", "train"), ("test_seen", "train"), ("test_unseen", "unseen")):
        G.draw.tally = Counter(); cases = G.draw(r, split, G.N[name])
    orig = [json.loads(l) for l in open(G.OUT / "test_unseen.jsonl", encoding="utf-8")]
    assert [G.render(c, l)["instruction"] for c, l in cases] == [x["instruction"] for x in orig], "replay did not reproduce test_unseen"
    r2, rows = random.Random(20261220), []
    for (c, l), o in zip(cases, orig):
        d = dict(c, log=r2.choice(NEW_LOGS), recs=[dict(x, style=r2.choice(NEW_STYLES)) for x in c["recs"]])
        p = render(d); assert solve(p) == l == o["labels"], o["id"]
        ans = {"checks": {f"R{i}": G.note(x) for i, x in enumerate(d["recs"], 1)}, **dict(zip(("usable", "actions"), G.working(d, l)))}
        assert json.dumps(ans) == o["response"], o["id"]          # the gold answer does not depend on wording
        rows.append(dict(instruction=p, response=o["response"], labels=l, area=c["area"], log_format=d["log"], id=o["id"].replace("test_unseen", "test_reworded"), source=o["id"]))
    train = open(G.OUT / "train.jsonl", encoding="utf-8").read()
    for phrase in ("my time", "checked out", "sig OK", "AUTO-RUN", "carried out", "seq=", "spawned by", "no one watching", "unsupervised"):
        assert phrase not in train and any(phrase in x["instruction"] for x in rows), phrase
    clock = re.compile(r"\d:\d\d [ap]m|\d\dh\d\d"); assert not clock.search(train) and all(clock.search(x["instruction"]) for x in rows)
    with open(G.OUT / "test_reworded.jsonl", "w", encoding="utf-8", newline="\n") as f: f.writelines(json.dumps(x) + "\n" for x in rows)
    print(f"test_reworded {len(rows)} cases, same facts and answers as test_unseen; action labels {dict(Counter(l[0] for x in rows for l in x['labels']))}")
    print("every label re-derived from the new wording alone: all match; no new phrase appears in the training data")


if __name__ == "__main__": main()
