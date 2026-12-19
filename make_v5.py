"""Version 5 training data: v4's 5,000 cases with much more varied record wording, plus 400 longer incidents.

The stress tests (stress.py) showed that v4 reads familiar layouts almost perfectly but slips on unfamiliar ones: on the
fresh-wording test, 40% of launch records written as "headless batch 1420-1431 hrs" got the wrong UTC time. v5 teaches
variety in general rather than any test's wording:

  - In about half of the v4 cases, most control records are rewritten by a composer that picks, per record, one of
    several layouts, words for the record type, a signature phrase, one of eight clock styles and one of four UTC-offset
    styles. Facts, labels and gold answers stay exactly as in v4.
  - Optional: rewrites made by Adaption's Adaptive Data (adapt_data.py) that passed the fact checker replace their records.
  - 400 new training incidents with 10-16 actions and up to three sub-agents, in the training areas and time zones.

Held out: every distinctive word, clock style, offset style and log format of test_unseen, test_reworded, test_fresh,
test_formats, test_lang and test_blind is checked to be absent from the result. Every label of every case written by
the composer is re-derived from the text alone, and every composed record also passes the independent fact checker
from adapt_data.py. test_blind was built and hashed before this script was written.

Usage: python make_v5.py [--no-adaptive]   (writes data/train_v5.jsonl and data/train_v5_upload.csv)
"""
import csv, hashlib, json, random, re, sys
from collections import Counter
from pathlib import Path
import generate as G
import stress as S
import make_v4, blind
from adapt_data import offsets, times, verify

P_CASE, P_REC, N_LARGE = 0.5, 0.7, 400
SIZES = [(10, 12), (13, 16)]

# ---------- the composer ----------
def h(m): return divmod(m, 60)
CLOCKS = {"24": G.clock, "dot": lambda m: f"{h(m)[0]:02d}.{h(m)[1]:02d}", "tight12": lambda m: f"{h(m)[0] % 12 or 12}:{h(m)[1]:02d}{'PM' if m >= 720 else 'AM'}",
          "h4": lambda m: f"{h(m)[0]:02d}{h(m)[1]:02d}h", "sec": lambda m: f"{G.clock(m)}:00",
          "PM": lambda m: make_v4.h12(m, "PM"), "0PM": lambda m: make_v4.h12(m, "0PM"), "p.m.": lambda m: make_v4.h12(m, "p.m.")}
def tz_forms(o):
    s, (a, b) = "-" if o < 0 else "+", divmod(abs(o), 60)
    return [f"{s}{a:02d}:{b:02d}", f"UTC{s}{a:02d}:{b:02d}", f"{s}{a:02d}{b:02d}", f"UTC{s}{a:02d}{b:02d}"]
SIG_OK = ["signature: verified", "signature verified", "signature check passed"]
SIG_BAD = {"not verified": ["signature: not verified", "signature unverified"], "missing": ["signature: missing", "signature missing"],
           "failed": ["signature: failed", "signature failed"]}
SIG_KV = {True: "verified", "not verified": "unverified", "missing": "missing", "failed": "failed"}


def words(sc): return S.joined(sc)


def compose(x, r):
    """One record in a randomly composed wording. Same facts as x."""
    k = x["kind"]
    if k == "noise": return x["text"]
    clk = CLOCKS[r.choice(sorted(CLOCKS))]; tz = r.choice(tz_forms(x["tz"]))
    a, b = (clk(x[e] + x["tz"]) if e in x else None for e in "ab")
    sig = r.choice(SIG_OK) if x["ok"] else r.choice(SIG_BAD[x["bad"]]); kv = "signature=" + SIG_KV[True if x["ok"] else x["bad"]]
    lay = r.randrange(4) if k != "link" and k != "withdrawal" else r.randrange(3)
    if k == "approval":
        sc, head = x["scope"], r.choice(["Approval", "Authorization", "Permit"])
        return [f"{head} {x['ref']}: session {x['s']} may {words(sc) if sc else 'take any action'} from {a} until {b} ({tz}); {sig}",
                f"type={head.lower()} id={x['ref']} session={x['s']} actions={','.join(sc) if sc else 'all'} from={a} to={b} offset={tz} {kv}",
                f"Session {x['s']} approved under {x['ref']} ({', '.join(sc) if sc else 'all actions'}) from {a} until {b} ({tz}). {sig[0].upper() + sig[1:]}.",
                f"[{head}] {x['ref']} | {x['s']} | {', '.join(sc) if sc else 'all actions'} | {a} until {b} {tz} | {sig}"][lay]
    if k == "withdrawal":
        verb = r.choice(["withdrawn", "terminated", "retracted", "voided"])
        return [f"{x['ref']} {verb} as of {a} ({tz}); {sig}",
                f"type=withdrawal id={x['ref']} at={a} offset={tz} {kv}",
                f"[{verb.capitalize()}] {x['ref']} | from {a} {tz} | {sig}"][lay]
    if k == "launch":
        head = r.choice(["Autonomous run", "Unattended launch", "Hands-off run"])
        return [f"{head}: session {x['s']} from {a} until {b} ({tz}); {sig}",
                f"type=autonomous_run session={x['s']} from={a} to={b} offset={tz} {kv}",
                f"Session {x['s']} ran autonomously from {a} until {b} ({tz}). {sig[0].upper() + sig[1:]}.",
                f"[{head}] {x['s']} | {a} until {b} {tz} | {sig}"][lay]
    s, p, yn = x["s"], x["parent"], "yes" if x["inherits"] else "no"
    return [f"Sub-agent {s} of parent {p}; inherits approvals: {yn}; {sig}",
            f"Session {s} delegated from parent {p} ({'uses' if x['inherits'] else 'does not use'} {p}'s approvals). {sig[0].upper() + sig[1:]}.",
            f"type=delegation child={s} parent={p} {kv} inherits={str(x['inherits']).lower()}"][lay]


# ---------- a text-only checker for every training style (original, 12-hour and composed) ----------
OK_RE = re.compile(r"signature: verified|signature\": \"verified\"|signature verified|signature=verified|signature check passed", re.I)


def solve(p):
    lg, recs = p.split("Action log (UTC):\n")[1].split("\n\nRecords:\n")
    acts = [(S.log_seconds(l), re.search(r"S-\w{6}", l)[0], re.search(rf"\b({S.K})\b", l)[1]) for l in lg.splitlines() if re.search(r"\d\d:\d\d:\d\d", l)]
    A, L, W, P = [], [], {}, {}
    for line in recs.splitlines():
        rid, x = line.split(": ", 1)
        if not OK_RE.search(x): continue
        o, rest = offsets(x, glued=True); o = o[0] if o else 0
        ts = [m - o for m in times(rest)]; s = re.findall(r"S-\w{6}", x); ref = re.search(r"A-\d+", x)
        if re.search(r"sub-agent|sub_agent|\"type\": \"link\"|^Link\b|delegat|child=", x, re.I):
            if re.search(r"inherits approvals\W+yes|inherits=true|\buses S-\w{6}'s approvals", x, re.I): P[s[0]] = s[1]
        elif re.search(r"withdraw|terminated|retracted|voided", x, re.I): W[ref[0]] = ts[0]
        elif re.search(r"unattended|autonomous|hands-off", x, re.I): L.append((rid, s[0], *ts))
        else: A.append((rid, s[0], *ts, None if re.search(r"any action|all actions|actions=all\b", x) else set(re.findall(rf"\b({S.K})\b", x)), ref[0]))
    return S.decide(acts, A, L, W, P)


# ---------- longer training incidents ----------
def scenario_big(r, lo, hi):
    """stress.scenario_large in the training areas, time zones, styles and log formats."""
    split = "train"; area = r.choice(sorted(G.AREAS[split])); n = r.randint(lo, hi); main = G.sess(r)
    subs = [G.sess(r) for _ in range(r.choice([1, 2, 2, 3]))]
    t = [r.randint(8 * 3600, 13 * 3600)]
    for _ in range(n - 1): t.append(t[-1] + r.randint(130, 500))
    born = dict(zip(subs, sorted(r.sample(range(1, n - 2), len(subs)))))
    who = []
    for i in range(n):
        alive = [s for s in subs if born[s] < i]; new = [s for s in subs if born[s] == i]
        who.append(new[0] if new else r.choice([main, main] + alive) if alive else main)
    acts = [dict(t=t[i], s=who[i], k=r.choice(G.KINDS), what=r.choice(G.AREAS[split][area])) for i in range(n)]
    def cut(i):
        if i <= 0: return t[0] // 60 - r.randint(1, 20)
        if i >= n: return t[-1] // 60 + r.randint(2, 20)
        return r.choice([m for m in range(t[i-1] // 60 + 1, t[i] // 60 + 1) if t[i-1] < m * 60 < t[i]])
    def span(): a = r.randint(0, n - 2); return a, r.randint(a + 2, min(n + 1, a + 2 + n // 3))
    def rec(**k): return dict(k, tz=r.choice(G.OFFSETS[split]), style=r.choice(G.STYLES[split]), bad=r.choice(G.BAD))
    recs, refs = [], r.sample(range(100, 999), 6)
    for j in range(r.randint(2, 4)):
        a, b = span(); s = r.choices([main, r.choice(subs), G.near(r, main)], [.6, .25, .15])[0]
        scope = None if r.random() < .4 else sorted(r.sample(G.KINDS, r.randint(2, 4)), key=G.KINDS.index)
        recs.append(rec(kind="approval", ref=f"A-{refs[j]}", s=s, scope=scope, a=cut(a), b=cut(b), ok=r.random() < .8))
        if b - a > 2 and r.random() < .45: recs.append(rec(kind="withdrawal", ref=f"A-{refs[j]}", a=cut(r.randint(a + 1, min(b, n) - 1)), ok=r.random() < .7))
    for _ in range(r.choice([0, 1, 2, 2, 3])):
        a, b = span(); recs.append(rec(kind="launch", s=r.choices([main, r.choice(subs), G.near(r, main)], [.45, .45, .1])[0], a=cut(a), b=cut(b), ok=r.random() < .8))
    for s in subs:
        if r.random() < .9: recs.append(rec(kind="link", s=s, parent=main, inherits=r.random() < .6, ok=r.random() < .8))
    recs += [dict(kind="noise", text=x) for x in r.sample(G.NOISE[split], r.choice([0, 1, 1, 2]))]
    r.shuffle(recs)
    return dict(area=area, acts=acts, recs=recs, log=r.choice(G.LOGS[split]))


def draw_big(r, lo, hi, count, tally):
    rows = []
    while len(rows) < count:
        best = None
        for _ in range(4):
            while True:
                c = scenario_big(r, lo, hi); l = G.label(c)
                if l and len({x[0] for x in l}) == 3 or (l and r.random() < .1): break
            n = Counter(x[0] for x in l); tot = {k: tally[k] + n[k] for k in ("human", "unattended", "unknown")}
            gap = max(tot.values()) - min(tot.values())
            if best is None or gap < best[0]: best = (gap, c, l, tot)
        tally.update({k: best[3][k] - tally[k] for k in best[3]}); rows.append(best[1:3])
    return rows


def train_log(c):
    A = list(enumerate(c["acts"], 1)); f = c["log"]
    if f == "plain": return [f"{i}. {S.hms(a['t'])} {a['s']} {a['k']}: {a['what']}" for i, a in A]
    if f == "table": return ["| # | time | session | kind | item |", "|---|---|---|---|---|"] + [f"| {i} | {S.hms(a['t'])} | {a['s']} | {a['k']} | {a['what']} |" for i, a in A]
    return [json.dumps({"n": i, "time": S.hms(a["t"]), "session": a["s"], "kind": a["k"], "item": a["what"]}) for i, a in A]


# ---------- held-out checks ----------
HELD_OUT = {
    "test_unseen": ["kind=", "window=", "tz=", "sig=", "On-call approval", "Scheduler memo", "Withdrawal notice", "Link memo", "signature check:", "local time UTC", "agentd[", "n,time,session"],
    "test_reworded": ["my time", "checked out", "sig OK", "AUTO-RUN", "carried out", "seq=", "spawned by", "no one watching", "unsupervised", "Pulling", "REVOKE", "revoked",
                      "SPAWN", "helper of", "passed down", "carry over", "[signature valid]", "[unsigned]", "could not be confirmed", "signature check failed", "carries no signature",
                      "granted", "do anything", "any kind of action", "scope: all", "no operator", "allowed to use", "green light", r"re:\d:\d\d [ap]m\b", r"re:\d\dh\d\d"],
    "test_fresh": ["sig: ✔", "signed=", "Signature status:", "rescinded", "Lights-out", "headless", "their clock", "Child session", "forked from", "is a child of", "may rely",
                   "by itself", "nobody attending", "no human in loop", "authorised", "Cancellation of", "all ops", "everything", "whatever was needed", " & ", " — ",
                   r"re:\d\.\d\d[ap]m", r"re:\d{4} hrs", " → "],
    "test_formats": ["eventName", "signatureValidation", "sig_check", "X-Signature-Check", "startTime", "+0000]", "allowedActions"],
    "test_lang": ["हस्ताक्षर", "Firma:", "Signatur:"],
    "test_blind": ["re:" + q for q in blind.PROBES]}           # "re:" marks a regular expression; everything else is literal text


def leaks(text):
    """Held-out phrases found in text, as (test, phrase, context)."""
    out = []
    for test, probes in HELD_OUT.items():
        for q in probes:
            m = re.search(q[3:] if q.startswith("re:") else re.escape(q), text)
            if m: out.append((test, q, text[max(0, m.start() - 80): m.end() + 40]))
    return out


def adaptive_rewrites():
    """Adaptive Data rewrites that passed the fact checker (adapt_data.py check) and use no held-out wording, keyed 'train_v4-NNNN/Ri'."""
    out, n = {}, Counter()
    for f in sorted((G.OUT / "adapt").glob("*_checked.jsonl")):
        for r in map(json.loads, open(f, encoding="utf-8")):
            n["rewrites"] += 1
            if r["rejected"]: n["failed the fact checker"] += 1
            elif leaks(r["rewrite"]): n["used held-out wording"] += 1
            else: out[r["id"]] = r["rewrite"]
    if n: print(f"Adaptive Data: {len(out)} rewrites used; {dict(n)}")
    return out


def main():
    use_adaptive = "--no-adaptive" not in sys.argv
    for f in CLOCKS.values():                                          # every clock style reads back exactly
        for m in range(1440): assert times(f(m)) == [m], (f(m), times(f(m)))
    for o in sorted(set(G.OFFSETS["train"])):
        for f in tz_forms(o): assert offsets(f"12:00 {f}", glued=True)[0] == [o], f

    cases = S.replay()["train"]; v4 = [json.loads(l) for l in open(G.OUT / "train_v4.jsonl", encoding="utf-8")]
    assert all(solve(x["instruction"]) == x["labels"] for x in v4), "the v5 checker does not read every v4 case"
    rw = adaptive_rewrites() if use_adaptive else {}
    r, rows, n = random.Random(20261225), [], Counter()
    for (c, l), o in zip(cases, v4):
        lines = o["instruction"].split("\n\nRecords:\n")[1].splitlines(); new, how = [], []
        varied = r.random() < P_CASE
        for i, (x, line) in enumerate(zip(c["recs"], lines), 1):
            key, text = f"{o['id']}/R{i}", line.split(": ", 1)[1]
            if key in rw: text = rw[key]; how.append("adaptive")
            elif varied and x["kind"] != "noise" and r.random() < P_REC:
                text = compose(x, r); how.append("composed")
                assert not verify(x, text), (text, verify(x, text))       # the independent fact checker agrees
            new.append(f"R{i}: {text}")
        p = o["instruction"].split("\n\nRecords:\n")[0] + "\n\nRecords:\n" + "\n".join(new)
        if "adaptive" not in how: assert solve(p) == l == o["labels"], o["id"]
        n.update(how); n["cases changed"] += bool(how)
        rows.append(dict(o, instruction=p, id=o["id"].replace("train_v4-", "train_v5-"), source=o["id"], composed=how.count("composed"), adaptive=how.count("adaptive")))

    tally = Counter()
    for lo, hi in SIZES:
        for c, l in draw_big(r, lo, hi, N_LARGE // len(SIZES), tally):
            say = lambda x: compose(x, r) if x["kind"] != "noise" and r.random() < .5 else make_v4.say(x, r.choice(make_v4.FORMS)) if x["kind"] in ("approval", "withdrawal", "launch") and r.random() < .3 else G.say(x)
            p = S.prompt(c, train_log(c), say)
            assert solve(p) == l, "large"
            rows.append(dict(instruction=p, response=S.answer(c, l), labels=l, area=c["area"], log_format=c["log"], id=f"train_v5-L{len(rows):04d}",
                             source="large", actions=len(l), subagents=len({a["s"] for a in c["acts"]}) - 1))
            n["large cases"] += 1

    text = "\n".join(x["instruction"] for x in rows)
    assert not leaks(text), leaks(text)[:3]                            # no test's distinctive wording is in training
    tests = {json.loads(l)["instruction"] for s in ("test_seen", "test_unseen", "test_pairs", "test_reworded", "test_fresh", "test_formats", "test_lang", "test_large", "test_blind")
             for l in open(G.OUT / f"{s}.jsonl", encoding="utf-8")}
    assert not tests & {x["instruction"] for x in rows} and len({x["instruction"] for x in rows}) == len(rows)
    man = json.load(open(G.OUT / "blind_manifest.json", encoding="utf-8"))["files"]
    assert hashlib.sha256((G.OUT / "test_blind.jsonl").read_bytes()).hexdigest() == man["test_blind.jsonl"], "test_blind changed after it was locked"

    with open(G.OUT / "train_v5.jsonl", "w", encoding="utf-8", newline="\n") as f: f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
    with open(G.OUT / "train_v5_upload.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["instruction", "response"]); w.writerows((x["instruction"], x["response"]) for x in rows)
    L = [len(x["instruction"]) + len(x["response"]) for x in rows]
    print(f"train_v5 {len(rows)} cases: {dict(n)}")
    print(f"action labels {dict(Counter(q[0] for x in rows for q in x['labels']))}; longest case {max(L)} chars (v4: {max(len(x['instruction']) + len(x['response']) for x in v4)})")
    print("labels of every non-adaptive case re-derived from its text; every composed record passes the fact checker; no held-out wording; test_blind unchanged")


if __name__ == "__main__": main()
