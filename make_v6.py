"""Version 6 training data: version 5's 5,400 cases with much wider record wording, plus 600 one-signature pairs of cases.

test_blind showed one main weakness in version 5: it trusted 81 of 136 records whose signature was not verified when the
record said so in unfamiliar words ("no seal", "seal unchecked"). The cause was in the training data: every signature phrase
version 5 had seen contains the word "signature". Version 6 teaches the idea instead of the word:

  - In about 60% of the 5,000 shorter cases most control records are rewritten by a wider composer: about 30 names for the proof
    (stamp, certificate, attestation, MAC, ...), about 20 ways to say each outcome, placed at the start, middle or end of the
    record; more words and orders for approvals, withdrawals, unattended runs and sub-agent links (parent first or child first);
    more UTC offsets, also without leading zeros ("UTC+2"). Facts in UTC, labels and gold answers stay exactly the same.
  - 300 new pairs of incidents that are identical except that one record's proof passes in one and not in the other, which
    changes the labels. Both sides use the same layout and the same name for the proof.
  - Adaption's Adaptive Data rewrites used in version 5 are kept.

Held out: every distinctive word of all ten tests, including test_blind (studied, so now a development test) and
test_blind2 (locked before this script was written). Offsets used by the tests (-4, -3, +3, +4:30) stay out too.

Usage: python make_v6.py   (writes data/train_v6.jsonl and data/train_v6_upload.csv)
"""
import csv, hashlib, json, random, re
from collections import Counter
import generate as G
import stress as S
import blind, blind2, make_v5 as V5
from adapt_data import offsets, times

P_CASE, P_REC, N_PAIRS = 0.6, 0.75, 300
TZ = [-600, -480, -420, -360, -300, -210, -120, -60, 0, 60, 120, 330, 345, 360, 420, 480, 540, 600]      # never -240, -180, 180 or 270: the tests use those
assert not set(TZ) & set(G.OFFSETS["unseen"])

# ---------- the proof: many names, many outcomes ----------
NOUNS = ["signature", "digital signature", "e-signature", "electronic signature", "signing check", "stamp", "digital stamp", "certificate", "cert", "attestation", "auth tag", "MAC", "HMAC",
         "hash check", "checksum", "fingerprint", "key check", "identity check", "credential check", "countersignature", "integrity check", "origin check", "trust check", "validation",
         "verification", "tamper check", "hologram", "watermark", "proof of origin", "approver's key", "PGP check", "record check", "issuer check"]
ADJ = {True: ["verified", "valid", "confirmed", "good", "accepted", "correct", "validated", "trusted", "genuine", "matching", "sound", "recognised"],
       "not verified": ["unverified", "unconfirmed", "unvalidated", "unproven", "untested", "unknown", "questionable", "doubtful", "pending", "untrusted", "unrecognised", "provisional"],
       "missing": ["missing", "absent", "empty", "blank", "omitted", "lost", "non-existent"],
       "failed": ["failed", "invalid", "rejected", "bad", "wrong", "corrupt", "forged", "expired", "faulty", "mismatched", "fake", "damaged"]}
PRED = {True: ADJ[True] + ["passed", "passes", "matches", "ok", "in order", "successful", "verified OK", "was verified", "has been confirmed", "checks clear", "yes", "fine", "positive", "pass", "true"],
        "not verified": ADJ["not verified"] + ["not verified", "not confirmed", "not checked", "not validated", "not yet verified", "never verified", "never checked", "not established yet", "skipped", "inconclusive",
                                                "awaiting review", "still open", "could not be verified", "nobody verified it", "was never tested", "undetermined", "on hold"],
        "missing": ADJ["missing"] + ["none", "not present", "not found", "not provided", "not supplied", "not attached", "n/a", "nil", "left out", "was never added", "does not exist", "null", "nowhere to be found"],
        "failed": ADJ["failed"] + ["did not pass", "does not match", "not valid", "not accepted", "mismatch", "error", "fails", "refused", "was rejected", "incorrect", "did not match", "fail", "false", "negative"]}
WHOLE = {True: ["signed and verified", "signed by a trusted key", "proof checked and accepted", "issuer confirmed", "signer recognised and confirmed", "verified record", "trusted record", "record passed its checks",
                "confirmed as genuine", "signed, key matches", "origin confirmed"],
         "not verified": ["signed but not verified", "signer not confirmed", "unverified record", "untrusted record", "nobody has confirmed who issued this", "signed by an unknown key", "issuer not confirmed",
                          "origin unknown", "proof still to be checked", "record not yet validated", "cannot tell who signed it"],
         "missing": ["not signed", "never signed", "unsigned", "nobody signed this", "came without any proof", "no proof supplied", "signature field left blank", "lacks any proof of origin", "no one put their name to it"],
         "failed": ["signed with an expired key", "signed with the wrong key", "proof rejected", "altered after signing", "key does not match the signer", "failed its checks", "found to be forged", "did not pass its checks",
                    "tampered with after signing"]}


def proof(status, r, key=None):
    """One way to say the outcome of the record's signature. key picks the same name and shape for both sides of a pair."""
    q = random.Random(key) if key is not None else r
    n, shape = q.choice(NOUNS), q.random(); pred = r.choice(PRED[status])
    if shape < .16: return r.choice(WHOLE[status]), None
    if shape < .30: return (f"no {n}" if status == "missing" and r.random() < .6 else f"{r.choice(ADJ[status])} {n}"), None
    if shape < .38: return (f"without {n}" if status == "missing" and r.random() < .6 else f"with {'an' if (a := r.choice(ADJ[status]))[0] in 'aeiou' else 'a'} {a} {n}"), None
    if shape < .62: return f"{n}: {pred}", (n, pred)
    if shape < .72: return f"{n} = {pred}", (n, pred)
    if shape < .80: return f"{n} result: {pred}", (n, pred)
    if shape < .88: return f"{n} ({pred})", (n, pred)
    return f"{n} {pred}", (n, pred)


# ---------- the wider composer ----------
def tz_forms(o):
    s, (a, b) = "-" if o < 0 else "+", divmod(abs(o), 60)
    return V5.tz_forms(o) + [f"UTC{s}{a}" + (f":{b:02d}" if b else ""), f"UTC {s}{a:02d}:{b:02d}"]


ANYS = ["any action", "all actions", "every action", "unrestricted", "all kinds", "no restriction on kind"]
SOLO = ["Autonomous run", "Unattended launch", "Hands-off run", "Unattended job", "Fully automatic run", "Self-running job", "Scheduled job without staff", "Machine-only run", "Unstaffed run", "Unattended schedule", "Automated batch, no human present"]
ENDS = ["withdrawn", "terminated", "retracted", "voided", "ended", "recalled", "taken back", "annulled", "discontinued", "cut short", "stopped", "withdrawn early"]
HEADS = ["Approval", "Authorization", "Permit", "Permission", "Consent", "Go-ahead", "Sign-off", "Licence", "Mandate", "Release", "Pass"]


def compose(x, r, key=None):
    """One record in a randomly composed wording. Same facts in UTC as x; the local offset may be any of TZ that keeps the times within one day."""
    k = x["kind"]
    if k == "noise": return x["text"]
    q = random.Random(f"{key}/lay") if key is not None else r                                # layout choices, shared by both sides of a pair
    sig, pair = proof(True if x["ok"] else x["bad"], r, key); cap = lambda t: t[0].upper() + t[1:]
    kv = f"{pair[0].replace(' ', '_')}={json.dumps(pair[1]) if ' ' in pair[1] else pair[1]}" if pair else f"proof={json.dumps(sig)}"
    if k == "link":
        s, p, i = x["s"], x["parent"], x["inherits"]
        body = [f"Sub-agent {s} of parent {p}; inherits approvals: {'yes' if i else 'no'}", f"{p} started sub-agent {s}; {p}'s approvals {'also count' if i else 'do not count'} for {s}",
                f"Parent {p}, sub-agent {s}: approvals {'inherited' if i else 'not inherited'}", f"{s} acts for {p}; {p}'s approvals {'apply' if i else 'do not apply'} to {s} as well",
                f"{p} delegates to {s}, {'including' if i else 'excluding'} its approvals", f"{s} was set up under {p}, {'with' if i else 'but without'} the approvals of {p}",
                f"Session {s} is a sub-agent; its parent is {p}; parent approvals {'are valid' if i else 'are not valid'} for it"]
        text = q.choice(body + [None])
        if text is None: return q.choice([f"type=sub_agent parent={p} child={s} inherits={'yes' if i else 'no'} {kv}", json.dumps({"type": "delegation", "parent": p, "sub_agent": s, "inherits": i, "proof": sig})])
    else:
        hi, lo = max(x[e] for e in "ab" if e in x), min(x[e] for e in "ab" if e in x)
        o = q.choice([z for z in TZ if lo + z >= 0 and hi + z < 1440]); clk = V5.CLOCKS[q.choice(sorted(V5.CLOCKS))]; tz = q.choice(tz_forms(o))
        a, b = (clk(x[e] + o) if e in x else None for e in "ab"); span = q.choice([f"from {a} until {b}", f"from {a} to {b}", f"between {a} and {b}", f"starting {a}, ending {b}"])
        if k == "approval":
            sc = x["scope"]; what = q.choice([", ".join(sc), S.joined(sc), "/".join(sc), S.joined(sc, "or")]) if sc else q.choice(ANYS); do = S.joined(sc) if sc else "take any action"; head = q.choice(HEADS); ref, s = x["ref"], x["s"]
            text = q.choice([f"{head} {ref}: session {s} may {do} {span} ({tz})", f"{head} {ref} for {s} ({what}) {span}, {tz}", f"{s} is permitted to {do} {span} ({tz}) under {ref}", f"{head} {ref} | {s} | {what} | {a} to {b} {tz}",
                             f"Session {s}: {what}; {span} {tz}; {head.lower()} {ref}", f"{ref} lets {s} {do} {span} ({tz})", None])
            if text is None: return q.choice([f"type={head.lower()} id={ref} session={s} kinds={','.join(sc) if sc else 'all'} from={a} to={b} offset={tz} {kv}",
                                              json.dumps({"type": head.lower(), "id": ref, "session": s, "kinds": sc or "all", "from": a, "to": b, "offset": tz, "proof": sig})])
        elif k == "withdrawal":
            v, ref = q.choice(ENDS), x["ref"]
            text = q.choice([f"{ref} {v} as of {a} ({tz})", f"{q.choice(HEADS[:5])} {ref} was {v} at {a} {tz}", f"{cap(v)}: {ref}, effective {a} {tz}", f"From {a} ({tz}) {ref} is {v}", f"{ref} | {v} | {a} {tz}", None])
            if text is None: return q.choice([f"type=withdrawal id={ref} at={a} offset={tz} {kv}", json.dumps({"type": "withdrawal", "id": ref, "at": a, "offset": tz, "proof": sig})])
        else:
            s, head = x["s"], q.choice(SOLO)
            text = q.choice([f"{head}: session {s} {span} ({tz})", f"{head} | {s} | {a} to {b} {tz}", f"{s} ran unattended {span} ({tz})", f"Session {s} was on an unattended schedule {span}, {tz}", f"{s} worked on its own, with no human present, {span} ({tz})", None])
            if text is None: return q.choice([f"type=unattended_run session={s} from={a} to={b} offset={tz} {kv}", json.dumps({"type": "unattended_run", "session": s, "from": a, "to": b, "offset": tz, "proof": sig})])
    return q.choice([f"{text}; {sig}", f"{text}. {cap(sig)}.", f"{text} | {sig}", f"{text} [{sig}]", f"{text} ({sig})", f"[{sig}] {text}", f"{cap(sig)}. {text}.", f"{cap(sig)} | {text}"])


# ---------- a text-only reader for the wider wording ----------
N_RE = "|".join(sorted(map(re.escape, NOUNS), key=len, reverse=True))
BAD_RE = re.compile(r"\bun(verified|confirmed|validated|proven|tested|known|trusted|recognised|determined|signed)\b|\bnot (yet )?(verified|confirmed|checked|validated|established|present|found|provided|supplied|attached|signed|accepted|pass|match|valid\b(?! for))"
                    r"|\bnever\b|questionable|doubtful|pending|provisional|skipped|inconclusive|awaiting|still (open|to be)|could not|nobody|no one|cannot tell|on hold|missing|absent|empty|blank|omitted|\blost\b|non-existent|\bnone\b|n/a|\bnil\b|left out|does not (exist|match)|\bnull\b"
                    rf"|nowhere|fail|\binvalid|rejected|\bbad\b|wrong|corrupt|forged|expired|faulty|mismatch|\bfake\b|damaged|\berror\b|refused|incorrect|\bfalse\b|negative|\b(no|without) ({N_RE}|proof)\b|without any proof|lacks|altered|tampered with", re.I)
GOOD_RE = re.compile(r"\b(verified|valid|confirmed|good|accepted|correct|validated|trusted|genuine|matching|sound|recognised|passed|passes|matches|ok|in order|successful|checks clear|yes|fine|positive|pass|true)\b", re.I)
INHERIT = [r"inherits approvals: (yes|no)", r"approvals (also count|do not count) for S-\w{6}", r"approvals (not inherited|inherited)", r"approvals (apply|do not apply) to S-\w{6} as well", r", (including|excluding) its approvals",
           r"(with|but without) the approvals of S-\w{6}", r"parent approvals (are valid|are not valid) for it", r"inherits=(yes|no)", r'"inherits": (true|false)']
YES = {"yes", "also count", "inherited", "apply", "including", "with", "are valid", "true"}
PLAIN = r"no human present|without staff|no restriction on kind|\bPass\b(?= A-)|\bpass(?= A-|\b id=)|type=pass|\"type\": \"pass\"|Release|type=\w+"


def read(line):
    """(kind, verified, facts) of one composed record, from its text only."""
    x = re.sub(r"\bS-\w{6}|\bA-\d{3}", lambda m: m[0], line); inh = None
    for p in INHERIT:
        m = re.search(p, x)
        if m: inh = m[1] in YES; x = x[: m.start()] + " " + x[m.end():]; break
    s = re.findall(r"S-\w{6}", line); ref = re.search(r"\bA-\d{3}\b", line)
    y = re.sub(r"S-\w{6}|A-\d{3}", "ID", re.sub(PLAIN, " ", x)); bad, good = bool(BAD_RE.search(y)), bool(GOOD_RE.search(y))
    assert bad or good, line
    if inh is not None:
        child = re.search(r"(?:[Ss]ub-agent|child=|\"sub_agent\": \"|delegates to|Session) ?(S-\w{6})", line) or re.search(r"(S-\w{6}) (?:acts for|was set up under)", line)
        return "link", not bad, (child[1], next(q for q in s if q != child[1]), inh)
    t = re.sub(r"\bS-\w{6}|\bA-\d{3}", " ", line); o, rest = offsets(t, glued=False)
    o2 = re.search(r"UTC ?([+-])(\d{1,2})(?::(\d\d))?(?!\d)", t); o = o[0] if o else (-1 if o2[1] == "-" else 1) * (int(o2[2]) * 60 + int(o2[3] or 0)); ts = [m - o for m in times(rest)]
    if re.search(r"withdraw|terminated|retracted|voided|\bended\b|recalled|taken back|annulled|discontinued|cut short|\bstopped\b", line, re.I): return "withdrawal", not bad, (ref[0], ts[0])
    if not ref: assert re.search(r"unattended|autonomous|hands-off|automatic|self-running|without staff|machine-only|unstaffed|no human", line, re.I), line; return "launch", not bad, (s[0], *ts)
    every = re.search(r"any action|all actions|every action|unrestricted|all kinds|no restriction on kind|kinds=all\b|\"kinds\": \"all\"", line)
    return "approval", not bad, (s[0], *ts, None if every else frozenset(re.findall(rf"\b({S.K})\b", line)), ref[0])


def facts(x):
    k = x["kind"]
    return k, x["ok"], (x["s"], x["parent"], x["inherits"]) if k == "link" else (x["ref"], x["a"]) if k == "withdrawal" else (x["s"], x["a"], x["b"]) if k == "launch" else (x["s"], x["a"], x["b"], frozenset(x["scope"]) if x["scope"] else None, x["ref"])


def say(x, r, key=None):
    """Compose until the text uses no held-out wording, then confirm that its text alone gives back every fact."""
    for _ in range(50):
        t = compose(x, r, key)
        if not V5.leaks(t) and not STUDIED.search(t): break
        key = None if key is None else key + "'"
    else: raise AssertionError(x)
    assert read(t) == facts(x), (t, read(t), facts(x)); return t


V5.HELD_OUT["test_blind2"] = ["re:" + q for q in blind2.PROBES]
STUDIED = re.compile(r"\bseals?\b|unchecked|\bbroken\b|\bintact\b|GMT|ledger|\bnods?\b|works for", re.I)           # test_blind's own words stay out of the new wording as well


def main():
    r, n = random.Random(20270107), Counter(); cases = S.replay()["train"]; v5 = [json.loads(l) for l in open(G.OUT / "train_v5.jsonl", encoding="utf-8")]
    rw = set(V5.adaptive_rewrites()); rows = []
    for i, o in enumerate(v5):
        if o["source"] == "large": rows.append(dict(o, id=o["id"].replace("train_v5-", "train_v6-"))); n["long cases kept"] += 1; continue
        c, l = cases[i]; head, recs = o["instruction"].split("\n\nRecords:\n"); lines = recs.splitlines(); assert l == o["labels"] and len(lines) == len(c["recs"])
        if r.random() < P_CASE:
            changed = 0
            for j, x in enumerate(c["recs"]):
                if x["kind"] != "noise" and f"{o['source']}/R{j + 1}" not in rw and r.random() < P_REC: lines[j] = f"R{j + 1}: {say(x, r)}"; changed += 1
            n["records reworded"] += changed; n["cases changed"] += bool(changed)
        rows.append(dict(o, instruction=head + "\n\nRecords:\n" + "\n".join(lines), id=o["id"].replace("train_v5-", "train_v6-")))

    G.draw.tally = Counter(); made = 0
    while made < N_PAIRS:
        c, l = G.draw(r, "train", 1)[0]; order = [i for i, x in enumerate(c["recs"]) if x["kind"] != "noise"]; r.shuffle(order)
        for i in order:
            d = dict(c, recs=[dict(x) for x in c["recs"]]); d["recs"][i]["ok"] = not d["recs"][i]["ok"]; m = G.label(d)
            if not (m and [q[0] for q in m] != [q[0] for q in l]): continue
            other = {j: say(x, r) for j, x in enumerate(c["recs"]) if x["kind"] != "noise" and j != i}                 # identical on both sides
            for side, lab in ((c, l), (d, m)):
                text = lambda x: x["text"] if x["kind"] == "noise" else other.get(next(j for j, y in enumerate(side["recs"]) if y is x)) or say(x, r, f"pair{made}")
                rows.append(dict(instruction=S.prompt(side, V5.train_log(side), text), response=S.answer(side, lab), labels=lab, area=side["area"], log_format=side["log"], id=f"train_v6-P{made:03d}{'ab'[side is d]}", source="pair"))
            made += 1; break
    n["pair cases"] = 2 * made

    body = "\n".join(x["instruction"] for x in rows); assert not V5.leaks(body), V5.leaks(body)[:3]
    tests = {json.loads(q)["instruction"] for s in ("test_seen", "test_unseen", "test_pairs", "test_reworded", "test_fresh", "test_formats", "test_lang", "test_large", "test_blind", "test_blind2") for q in open(G.OUT / f"{s}.jsonl", encoding="utf-8")}
    assert not tests & {x["instruction"] for x in rows} and len({x["instruction"] for x in rows}) == len(rows)
    for man in ("blind_manifest.json", "blind2_manifest.json"):
        for f, h in json.load(open(G.OUT / man, encoding="utf-8"))["files"].items(): assert hashlib.sha256((G.OUT / f).read_bytes()).hexdigest() == h, f
    r.shuffle(rows)                                                     # pairs and long cases spread through the file
    with open(G.OUT / "train_v6.jsonl", "w", encoding="utf-8", newline="\n") as f: f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
    with open(G.OUT / "train_v6_upload.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["instruction", "response"]); w.writerows((x["instruction"], x["response"]) for x in rows)
    L = [len(x["instruction"]) + len(x["response"]) for x in rows]
    print(f"train_v6 {len(rows)} cases: {dict(n)}\naction labels {dict(Counter(q[0] for x in rows for q in x['labels']))}; longest case {max(L)} characters")
    print("every new record read back to exactly its facts; no held-out wording from any of the ten tests; both blind tests unchanged")


if __name__ == "__main__": main()
