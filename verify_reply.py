"""Check a model reply against the incident it answers, with ordinary code, and say which answers a person should look at.

The model does the reading: what each record is, whether its signature was verified, what it allows. This file never decides that.
It checks everything that can be checked without understanding the records:
  log       every action is answered, with the time, kind and session the log shows
  records   every record has a note; every window follows from clock times and a UTC offset written in that record
            (or in a record naming the same approval); claimed sessions and kinds of action appear in the records
  working   "before / inside / after", "other session" and "kind not allowed" are right for the windows the model listed
  answer    the label and the named record follow from that working
It cannot catch a record the model misunderstood consistently, for example a failed signature noted as verified.

from verify_reply import verify; problems = verify(instruction, reply)      (an empty list means every check passed)
python verify_reply.py results/tuned.jsonl [...]                            how well the checks separate right from wrong answers
"""
import json, re, sys

KIND = ("read", "write", "send", "delete", "export", "deploy")
ANY = re.compile(r"any action|all actions|everything|anything|any kind|\ball\b|\bany\b", re.I)
SID, AID = re.compile(r"S-[A-Z0-9]{6}"), re.compile(r"\bA-\d{3,}\b")
hm = lambda t: int(t[:2]) * 60 + int(t[3:5])


def clocks(text):
    """Every local clock time (minutes) and UTC offset (minutes) the text could mean. Ambiguous text gives several readings, never a guess."""
    t = SID.sub(" ", AID.sub(" ", text)); off = set()
    t = re.sub(r"\d{4}-\d\d-\d\dT|\d\d/\w{3}/\d{4}:", " ", t)
    def take(m): off.add((-1 if m[1] in "-−" else 1) * (int(m[2]) * 60 + int(m[3] or 0))); return " "
    t = re.sub(r"(?:UTC|GMT)\s?([+\-−])\s?(\d{1,2})(?::?(\d\d))?(?![\d:])", take, t)
    t = re.sub(r"(?<![\w–])([+\-−])(\d\d):?(\d\d)(?![\d:])", take, t)
    if not off: t = re.sub(r"(?<=\d\d:\d\d)([+\-−])(\d\d):(\d\d)(?![\d:])", take, t)      # "08:00-05:00": an offset only if none is written elsewhere
    if not off and re.search(r"\b(UTC|GMT)\b|\dZ\b", t): off.add(0)
    out = set()
    for h, m, ap in re.findall(r"(?<![\d.:])(\d{1,2})[:.h](\d\d)(?::\d\d)?(?!\d)\s*(a\.?m\b|p\.?m\b|in the morning|in the afternoon|in the evening|at night)?", t, re.I):
        h, m, ap = int(h), int(m), ap.lower()
        if h > 23 or m > 59: continue
        if not ap: out |= {h * 60 + m} | ({(h + 12) * 60 + m} if h < 12 and re.search(r"\bpm\b|\dpm|afternoon|evening|night", t, re.I) else set()); continue
        pm = ap[0] == "p" or "afternoon" in ap or "evening" in ap or ("night" in ap and 5 < h < 12)
        out.add((h % 12 + 12 * pm) * 60 + m)
    out |= {int(a) * 60 + int(b) for a, b in re.findall(r"(?<![\d:.])([01]\d|2[0-3])([0-5]\d)(?![\d:.])", t)}
    out |= {(int(h) % 12 + 12 * (ap.lower() == "p")) * 60 for h, ap in re.findall(r"(?<![\d:.])(\d{1,2})\s*([ap])\.?m\b", t, re.I)}
    return out, off


def utc(text):
    t, o = clocks(text); return {(a - b) % 1440 for a in t for b in o}


def read_log(text):
    """(seconds, kind, session) for every action line, whatever the log format."""
    acts = []
    for line in text.splitlines():
        line = re.sub(r"\d\d/\w{3}/\d{4}:|\d{4}-\d\d-\d\dT", " ", line)
        t, s, k = re.search(r"(\d\d):(\d\d):(\d\d)", line), SID.search(line), re.search(r"\b(" + "|".join(KIND) + r")\b", SID.sub(" ", line), re.I)
        if t and s and k: acts.append((int(t[1]) * 3600 + int(t[2]) * 60 + int(t[3]), k[1].lower(), s[0]))
    return acts


def split(instruction):
    head, recs = instruction.rsplit("\n\nRecords:\n", 1); log = head.rsplit("Action log", 1)[1].split("\n", 1)[1]
    return read_log(log), dict(re.match(r"(R\d+): (.*)", l).groups() for l in recs.splitlines() if re.match(r"R\d+: ", l))


def answer(reply):
    dec = json.JSONDecoder()
    for i, ch in enumerate(reply):
        if ch == "{":
            try: d, _ = dec.raw_decode(reply[i:])
            except json.JSONDecodeError: continue
            if isinstance(d, dict) and isinstance(d.get("actions"), dict): return d


def verify(instruction, reply):
    """Problems found, as (where, what) pairs: where is a record "R3", an action "5" or "reply"."""
    acts, recs = split(instruction); d, bad = answer(reply.split("</think>")[-1]), []
    if d is None: return [("reply", "no readable answer")]
    checks, usable = d.get("checks") or {}, d.get("usable") or {}
    if not isinstance(checks, dict) or not isinstance(usable, dict): return [("reply", "the working is not in the agreed form")]
    for r in recs:
        if r not in checks: bad.append((r, "no note for this record"))
    for r in set(checks) | set(usable):
        if r not in recs: bad.append((r, "this record does not exist"))

    # withdrawals the model noted: approval -> earliest end, checked against the withdrawal's own text
    ends = {}
    for r, note in checks.items():
        m = re.search(r"ends (A-\d+) at (\d\d:\d\d)", str(note))
        if m and r in recs:
            ends[m[1]] = min(ends.get(m[1], 9999), hm(m[2]))
            if m[1] not in recs[r]: bad.append((r, f"{m[1]} is not named in this record"))
            if hm(m[2]) not in utc(recs[r]): bad.append((r, f"{m[2]} UTC does not follow from the times written here"))

    # sub-agents the model noted as inheriting approvals: parent -> sub-agents
    heirs = {}
    for r, note in checks.items():
        m = re.fullmatch(r"\s*(S-[A-Z0-9]{6}) inherits approvals from (S-[A-Z0-9]{6})\.?\s*", str(note))
        if m: heirs.setdefault(m[2], set()).add(m[1])

    use = {}
    for r, note in usable.items():
        m = re.fullmatch(r"\s*(human|unattended)\s*;(.*);(.*);\s*(\d\d:\d\d)\s*-\s*(\d\d:\d\d)\s*(?:UTC)?\s*", str(note))
        if not m: bad.append((r, "usable entry is not in the agreed form")); continue
        if r not in recs: continue
        who, sess, kinds, a, b = m[1], set(SID.findall(m[2])), set(re.findall("|".join(KIND), m[3].lower())), hm(m[4]), hm(m[5]); text = recs[r]
        kinds = None if not kinds and ANY.search(m[3]) else kinds; use[r] = (who, sess, kinds, a, b); own = utc(text); ref = AID.search(text)
        if a not in own: bad.append((r, f"{m[4]} UTC does not follow from the times written here"))
        stop = ends.get(ref[0]) if ref and who == "human" else None
        if b not in own and b != stop: bad.append((r, f"{m[5]} UTC does not follow from the times written here"))
        if stop is not None and b > stop: bad.append((r, f"ignores the withdrawal of {ref[0]}"))
        if b in own and b == a: bad.append((r, "empty window"))
        named = set(SID.findall(text))
        for s in sess - named:
            if not any(s in t and named & set(SID.findall(t)) for q, t in recs.items() if q != r): bad.append((r, f"no record links {s} to this one"))
        if not named & sess: bad.append((r, "does not cover the session it names"))
        if who == "unattended" and len(sess) > 1: bad.append((r, "a launch is never inherited, so it covers one session"))
        if who == "human":
            for s in sorted({h for p in sess & named for h in heirs.get(p, ())} - sess): bad.append((r, f"{s} inherits approvals but is left out"))
        said = {k for k in KIND if re.search(rf"\b{k}\b", SID.sub(" ", text), re.I)}
        if who == "human" and said and kinds != said: bad.append((r, "allowed kinds differ from the ones written here"))
        n = re.search(r"(\d\d:\d\d)-(\d\d:\d\d)", str(checks.get(r, "")))
        if n and hm(n[1]) != a: bad.append((r, "start time differs between the note and the usable entry"))
        if n and hm(n[2]) not in own: bad.append((r, f"{n[2]} UTC does not follow from the times written here"))
    for r, note in checks.items():
        n = re.search(r"(\d\d:\d\d)-(\d\d:\d\d) UTC", str(note))
        if n and r not in usable and r in recs:
            ref = AID.search(recs[r])
            if not (ref and ends.get(ref[0], 9999) <= hm(n[1])): bad.append((r, "noted as valid but left out of the usable list"))

    if set(d["actions"]) != {str(i) for i in range(1, len(acts) + 1)}: bad.append(("reply", "the answered actions are not the actions in the log"))
    for i, (t, k, s) in enumerate(acts, 1):
        v = d["actions"].get(str(i)); i = str(i)
        if not isinstance(v, dict): continue
        if str(v.get("at")).lower() != f"{t // 3600:02}:{t // 60 % 60:02} {k} {s}".lower(): bad.append((i, "time, kind or session differs from the log"))
        cover = {"human": [], "unattended": []}
        for r, (who, sess, kinds, a, b) in use.items():
            if s not in sess: want = "other session"
            elif kinds is not None and k not in kinds: want = "kind not allowed"
            else:
                w = "before" if t < a * 60 else "after" if t > b * 60 else "inside"; want = f"{a // 60:02}:{a % 60:02}-{b // 60:02}:{b % 60:02} {w}"
                if w == "inside": cover[who].append(r)
            if v.get(r) != want: bad.append((i, f"{r} should read '{want}'"))
        label = "human" if cover["human"] else "unattended" if cover["unattended"] else "unknown"
        if v.get("label") != label: bad.append((i, f"the working supports '{label}'"))
        elif (v.get("by") not in cover[label]) if label != "unknown" else (v.get("by") is not None): bad.append((i, "the named record does not cover this action"))
    return bad


if __name__ == "__main__":
    from score import DATA, SETS, load
    if len(sys.argv) < 2: sys.exit(__doc__)
    text = {x["id"]: x["instruction"] for s in SETS if (DATA / f"{s}.jsonl").exists() for x in map(json.loads, open(DATA / f"{s}.jsonl", encoding="utf-8"))}
    for path in sys.argv[1:]:
        gold, J = load(path); said = {x["id"]: x["reply"] for x in map(json.loads, open(path, encoding="utf-8"))}
        flag = {i: bool(verify(text[i], said[i])) for i in gold}; print(f"{path}\n  {'test':15}{'incidents':>10}{'sent to a person':>18}{'wrong':>7}{'wrong and caught':>18}{'right but flagged':>19}{'right among passed':>20}")
        for s in [*SETS, "all"]:
            ids = [i for i in gold if s == "all" or i.startswith(s + "-")]
            if not ids: continue
            wrong = [i for i in ids if not J[i]["exact"]]; passed = [i for i in ids if not flag[i]]
            print(f"  {s:15}{len(ids):>10}{sum(flag[i] for i in ids):>18}{len(wrong):>7}{sum(flag[i] for i in wrong):>18}{sum(flag[i] for i in ids) - sum(flag[i] for i in wrong):>19}"
                  + (f"{sum(J[i]['exact'] for i in passed)}/{len(passed)} = {sum(J[i]['exact'] for i in passed) / len(passed):.1%}".rjust(20) if passed else ""))
