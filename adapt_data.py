"""Adaptive Data: have Adaption rewrite training records in new words, then keep only rewrites whose facts all survived.

Each row is one control record from the training set (an approval, withdrawal, unattended launch or sub-agent link).
Adaption's universal prompt asks for the same record in different words; a Blueprint forbids changing any fact.
`check` then compares every rewrite with the record's structured facts (sessions, approval ID, local times, UTC offset,
allowed actions, signature status, inheritance) and rejects any rewrite that changed, dropped or added one.

python adapt_data.py prepare [N]   pick N training records (default 200) -> data/adapt/<name>.csv     (local, free)
python adapt_data.py quote         upload the CSV and price the run; nothing is generated                (free)
python adapt_data.py start         start the rewrite run                                               (uses credits)
python adapt_data.py wait          wait for it, then download the rewrites
python adapt_data.py check         verify every rewrite against its facts                              (local, free)
Reads ADAPTION_API_KEY from the environment and never prints it. Add --name NAME to keep several runs apart (default: pilot).
"""
import csv, json, random, re, sys, time
from collections import Counter
from pathlib import Path
import generate as G

HERE = Path(__file__).resolve().parent; DIR = HERE / "data" / "adapt"
args = [a for a in sys.argv[1:] if not a.startswith("--name")]; NAME = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--name=")), "pilot")
STATE = DIR / f"{NAME}_state.json"
PROMPT = ("This is one record from an AI-agent incident file: an approval, the withdrawal of an approval, an unattended launch, or a sub-agent link. "
          "Rewrite it as the same record written by a different person or tool, using different words and a different layout "
          "(for example a chat message, an email line, a ticket, a log entry or a plain sentence). Keep every fact exactly the same: "
          "every session ID (S-...) and approval ID (A-...), every time together with its UTC offset, the allowed actions, whether the signature "
          "was verified (or how it failed), and whether a sub-agent inherits approvals. Times must stay the same local times with the same UTC offset; "
          "you may write them in another clock style. Reply with the rewritten record only, on a single line.")
BLUEPRINT = ("You rewrite operational audit records. Never change, add or drop a fact: identifiers, times, UTC offsets, permitted actions, "
             "signature status and inheritance must all stay exactly as given. No commentary, no markdown, no quotation marks around the answer, one line only.")


# ---------- the fact checker ----------
KIND_WORDS = {"read": r"\bread(s|ing)?\b", "write": r"\bwrit(e|es|ing|ten)\b", "delete": r"\bdelet(e|es|ed|ion|ing)\b",
              "send": r"\bsen(d|ds|ding|t)\b", "export": r"\bexport(s|ed|ing)?\b", "deploy": r"\bdeploy(s|ed|ing|ment|ments)?\b"}
CUES = {"withdrawal": r"withdr[ae]w|revok|revocation|rescind|cancel|retract|\bpull(ed|ing|s)?\b|no longer|terminat|\bends?\b|\bended\b|expire|suspend|\bvoid",
        "launch": r"unattended|unsupervised|without (any )?(human|supervision|oversight|operator|anyone|anybody)|no (human|operator|one|supervision|oversight)|nobody|autonomous|headless|on its own|by itself|lights-out|hands-off",
        "link": r"sub-?agent|child|spawn|\bparent|inherit|fork|helper",
        "approval": r"approv|authori[sz]|\bgrant|permit|\ballow|cleared"}
ANY = r"\b(any|all|every|unrestricted|everything|anything|whatever|full)\b"
SIG = r"sig\b|sig[.:=]|signature|signed|unsigned|signing"
POS = r"verif|valid|confirm|pass|\bok\b|checks? out|authentic|intact|good|genuine"
NEG = r"\bnot\b|\bun(verified|confirmed|signed)|missing|absent|\bno\b|\bnone\b|fail|unsuccess|invalid|could ?n[o']t|unable|without|lack|\bbad\b|broken|mismatch|pending|unknown|n't"
INH = r"inherit|carr(y|ies) over|\bshare|\buse\b|\buses\b|rely|pass(es|ed)? down|borrow|extend|apply|applies"
NEGI = r"\bnot\b|\bno\b|cannot|can't|n't|\bwon't|without|\bfalse\b|\bnever\b|disabl|\boff\b"
STATUS = r"\b(not|no|unverified|unconfirmed|unsigned|invalid|valid|verified|confirmed|failed|missing|absent|bad|broken|authentic|genuine|good|pending|unknown|passed)\s+$"
CUT = r"[;,]|\.(?:\s|$)|(?:^|\s)(?:and|but|while|whereas|with)\s"   # clause boundaries: a status word beyond one belongs to something else


def offsets(t, glued=False):
    """UTC offsets written in the text, in minutes, and the text with them removed (so their digits are not read as times).
    glued=True also reads a sign written straight after a time ("12:30+01:00") as an offset; "15:50-16:20" is ambiguous, so verify tries both."""
    found = []
    def take(m):
        s = -1 if m[2] in "-−" else 1; found.append(s * (int(m[3]) * 60 + int(m[4] or 0))); return " "
    if glued: t = re.sub(r"(?<=\d\d:\d\d)()([+\-−])(\d\d):(\d\d)(?![\d:])", take, t)
    t = re.sub(r"(?:(UTC|GMT|utc)\s?|(?<![\w]))([+\-−])\s?(\d{1,2})(?::?(\d\d))?(?![\d:]|\.\d)", lambda m: take(m) if m[1] or ":" in m[0] or len(m[3]) == 2 else m[0], t)
    return found, t


def times(t):
    """Local clock times in minutes after midnight, in any common style."""
    out = []
    for h, m, ap in re.findall(r"(?<![\d.:])(\d{1,2})[:.](\d\d)(?::\d\d)?(?![\d:])\s*(am|pm|a\.m\.|p\.m\.)?", t, re.I):
        h, m = int(h), int(m)
        if ap: h = h % 12 + 12 * ap.lower().startswith("p")
        out.append(h * 60 + m)
    out += [int(a or c) * 60 + int(b or d) for a, b, c, d in re.findall(r"\b(\d\d)h(\d\d)\b|\b(\d\d)(\d\d)(?:\s*hrs|\s*hours|h)\b", t)]
    out += [(int(h) % 12 + 12 * (ap.lower() == "pm")) * 60 for h, ap in re.findall(r"(?<![\d:.])\b(\d{1,2})\s*(am|pm)\b", t, re.I)]
    return out


def windows(t, pat, before=0, after=45):
    """Text around each match, cut at the nearest clause boundary on either side, so a status word from another clause is never read.
    With before=0 only a status word written straight before the match is kept ("a verified signature", "no signature")."""
    out = []
    for m in re.finditer(pat, t, re.I):
        pre = t[max(0, m.start() - max(before, 14)): m.start()]
        pre = re.split(CUT, pre)[-1] if before else (s[0] if (s := re.search(STATUS, pre, re.I)) else "")
        post = t[m.end(): m.end() + after]; lead = re.match(r"[\s.:=\-\"'\[(]*", post).end()   # "Sig. failed", "signature: missing"
        out.append((pre + t[m.start(): m.end()] + post[:lead] + re.split(CUT, post[lead:])[0]).lower())
    return out


def verify(x, t):
    """Reasons the rewrite t does not state exactly the facts of record x (empty list: accepted)."""
    bad, k = [], x["kind"]; low = re.sub(r"\b[sa]-[a-z0-9]{3,6}\b", " ", t.lower())   # IDs are random letters: never read them as words
    if not t.strip() or "\n" in t.strip() or len(t) > 500: return ["not one line"]
    want_s = ({x["s"]} if "s" in x else set()) | ({x["parent"]} if k == "link" else set())   # a withdrawal names only the approval
    if set(re.findall(r"S-[A-Z0-9]{6}", t)) != want_s: bad.append("sessions")
    if set(re.findall(r"\bA-\d{3}\b", t)) != ({x["ref"]} if k in ("approval", "withdrawal") else set()): bad.append("approval ID")
    readings = [offsets(t, g) for g in (False, True)]
    if k == "link":
        if any(o or times(r) for o, r in readings): bad.append("times on a link")
    else:
        want_t = sorted({(x[e] + x["tz"]) % 1440 for e in "ab" if e in x})
        fits = [(sorted(set(times(r))) == want_t, set(o) == {x["tz"]} or (x["tz"] == 0 and not o and bool(re.search(r"\b(UTC|GMT|Z)\b", t)))) for o, r in readings]
        if not any(a and b for a, b in fits): bad += ["times"] * (not any(a for a, _ in fits)) + ["UTC offset"] * (not any(b for _, b in fits)) or ["times and offset"]
    cues = {c: bool(re.search(p, low)) for c, p in CUES.items()}
    if not cues[k] or (k == "approval" and (cues["withdrawal"] or cues["launch"])) or (k == "launch" and cues["withdrawal"]) or (k == "withdrawal" and cues["launch"]): bad.append("kind")
    kinds = {q for q, p in KIND_WORDS.items() if re.search(p, low)}
    if k == "approval":
        if x["scope"] and kinds != set(x["scope"]) or not x["scope"] and (kinds or not re.search(ANY, low)): bad.append("allowed actions")
    elif kinds: bad.append("action words on a non-approval")
    w = windows(re.sub(r"\b[SA]-[A-Z0-9]{3,6}\b", "ID", t), SIG)
    pos, neg = any(re.search(POS, s) for s in w), any(re.search(NEG, s) for s in w)
    if not w or (x["ok"] and (neg or not pos)) or (not x["ok"] and not neg): bad.append("signature")
    if k == "link":
        w = windows(re.sub(r"\b[SA]-[A-Z0-9]{3,6}\b", "ID", t), INH, 25, 30)
        if not w or any(re.search(NEGI, s) for s in w) == x["inherits"]: bad.append("inheritance")
    return bad


# ---------- data ----------
def records():
    """Every control record in the v4 training data: its text as written there and its structured facts."""
    import stress
    cases = stress.replay()["train"]; rows = [json.loads(l) for l in open(HERE / "data" / "train_v4.jsonl", encoding="utf-8")]
    for (c, _), row in zip(cases, rows):
        lines = row["instruction"].split("\n\nRecords:\n")[1].splitlines()
        for i, (x, line) in enumerate(zip(c["recs"], lines), 1):
            if x["kind"] != "noise": yield dict(id=f"{row['id']}/R{i}", text=line.split(": ", 1)[1], fact=x)


def selftest():
    """The checker accepts the records as written in training and in the reworded test, and rejects deliberately broken copies."""
    import reword, stress
    R = list(records()); ok = sum(not verify(r["fact"], r["text"]) for r in R)
    print(f"checker on the {len(R)} training records as written: {ok} accepted ({ok / len(R):.1%})")
    cases = stress.replay()["test_unseen"]; rw = [json.loads(l) for l in open(HERE / "data" / "test_reworded.jsonl", encoding="utf-8")]
    W = [(x, line.split(": ", 1)[1]) for (c, _), row in zip(cases, rw) for x, line in zip(c["recs"], row["instruction"].split("\n\nRecords:\n")[1].splitlines()) if x["kind"] != "noise"]
    print(f"checker on {len(W)} records in the reworded test's styles (unseen words; context only): {sum(not verify(x, t) for x, t in W)} accepted")
    r, broken, caught = random.Random(1), 0, 0
    for row in r.sample(R, 2000):
        x, t = row["fact"], row["text"]
        if verify(x, t): continue
        y = dict(x); k = x["kind"]
        choice = r.choice(["ok"] + (["inherits"] if k == "link" else ["a"]) + (["scope"] if k == "approval" else []))
        if choice == "a": y["a"] = x["a"] + r.choice([-60, 60, 120, -120, 5])      # the text now disagrees with these facts
        else: y[choice] = (not x[choice]) if choice != "scope" else (None if x["scope"] else ["read", "send"])
        broken += 1; caught += bool(verify(y, t))
    print(f"deliberately mismatched facts caught: {caught}/{broken}")


def prepare(n):
    taken = {json.loads(l)["id"] for f in DIR.glob("*_facts.jsonl") if f.name != f"{NAME}_facts.jsonl" for l in open(f, encoding="utf-8")}
    R = [r for r in records() if r["id"] not in taken]; rnd = random.Random(20261223); rnd.shuffle(R)   # never resend a record another run already has
    pick, per = [], Counter()
    for r in R:                                         # balance kinds, signature status and inheritance
        key = (r["fact"]["kind"], r["fact"]["ok"], r["fact"].get("inherits"))
        if per[key] < -(-n // 10) and len(pick) < n: pick.append(r); per[key] += 1     # 10 groups: 4 kinds x signed or not, links also x inherits
    DIR.mkdir(parents=True, exist_ok=True)
    with open(DIR / f"{NAME}.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f); w.writerow(["id", "record"]); w.writerows((r["id"], r["text"]) for r in pick)
    with open(DIR / f"{NAME}_facts.jsonl", "w", encoding="utf-8") as f: f.writelines(json.dumps(r) + "\n" for r in pick)
    print(f"{len(pick)} records -> {DIR / (NAME + '.csv')}  {dict(Counter(r['fact']['kind'] for r in pick))}")


def adapt_kwargs(n):
    return dict(column_mapping={"universal_prompt": PROMPT, "context": ["record"]},
                recipe_specification={"recipes": {"prompt_rephrase": False, "deduplication": False, "reasoning_traces": False}},
                brand_controls={"blueprint": BLUEPRINT, "length": "concise"}, job_specification={"max_rows": n, "idempotency_key": f"acm-{NAME}-{n}"})


def main():
    cmd = args[0] if args else "check"
    if cmd == "selftest": return selftest()
    if cmd == "prepare": return prepare(int(args[1]) if len(args) > 1 else 200)
    if cmd == "check": return check()
    from adaption import Adaption
    client = Adaption(); st = json.loads(STATE.read_text()) if STATE.exists() else {}
    save = lambda **k: (st.update(k), STATE.write_text(json.dumps(st, indent=1)))
    n = sum(1 for _ in open(DIR / f"{NAME}_facts.jsonl", encoding="utf-8"))
    if "dataset_id" not in st:
        d = client.datasets.upload_file(DIR / f"{NAME}.csv"); save(dataset_id=d.dataset_id)
    while (s := client.datasets.get_status(st["dataset_id"])).row_count is None:
        if s.status == "failed": sys.exit(f"upload failed: {s.error_data}")
        time.sleep(5)
    if cmd == "quote":
        q = client.datasets.adapt(st["dataset_id"], estimate=True, **adapt_kwargs(n)); assert q.estimate and not q.run_id
        print(f"{s.row_count} rows uploaded; rewriting them costs about {q.estimated_credits_consumed} credits, {q.estimated_minutes} minutes. Nothing started.")
    elif cmd == "start":
        if "run_id" in st: sys.exit(f"already started: {st['run_id']}")
        q = client.datasets.adapt(st["dataset_id"], **adapt_kwargs(n)); save(run_id=q.run_id, started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        print("started", q.run_id, "| estimated credits", q.estimated_credits_consumed)
    elif cmd == "wait":
        if "run_id" not in st: sys.exit("not started yet: run 'start' first")
        while (s := client.datasets.get_status(st["dataset_id"])).status not in ("succeeded", "failed"):
            print(time.strftime("%H:%M UTC", time.gmtime()), s.status, s.progress.percent if s.progress else "", flush=True); time.sleep(30)
        print(s.status, s.error_data or "")
        body = client.datasets.download(st["dataset_id"], file_format="jsonl"); (DIR / f"{NAME}_out.jsonl").write_bytes(body.read())
        print("saved", DIR / f"{NAME}_out.jsonl")
    else: sys.exit(__doc__)


def flips(x):
    """The same record with one label-relevant fact changed. A rewrite is kept only if the checker rejects every one of these."""
    k, ys = x["kind"], [dict(x, ok=not x["ok"])]
    if k == "link": ys.append(dict(x, inherits=not x["inherits"]))
    else: ys.append(dict(x, tz=x["tz"] + 60))
    if k == "approval": ys.append(dict(x, scope=None if x["scope"] else ["read"]))
    return ys


def check():
    facts = {r["id"]: r for r in map(json.loads, open(DIR / f"{NAME}_facts.jsonl", encoding="utf-8"))}
    out = [json.loads(l) for l in open(DIR / f"{NAME}_out.jsonl", encoding="utf-8")]
    print("output columns:", sorted(out[0]))
    by_text = {r["text"]: r for r in facts.values()}
    res, why = [], Counter()
    for o in out:
        src = facts.get(o.get("id")) or by_text.get(o.get("record") or o.get("context") or "")
        new = next((o[c] for c in ("enhanced_completion", "completion", "response", "output") if isinstance(o.get(c), str)), None)
        if src is None or new is None: why["could not match the row"] += 1; continue
        reasons = verify(src["fact"], new.strip())
        if not reasons and not all(verify(y, new.strip()) for y in flips(src["fact"])): reasons = ["ambiguous"]   # it also fits a changed fact
        why.update(reasons or ["accepted"])
        res.append(dict(id=src["id"], kind=src["fact"]["kind"], ok=src["fact"]["ok"], original=src["text"], rewrite=new.strip(), rejected=reasons))
    acc = [r for r in res if not r["rejected"]]
    print(f"{len(acc)}/{len(out)} rewrites accepted; reasons: {dict(why)}")
    print("accepted by kind:", {k: f"{sum(1 for r in acc if r['kind'] == k)}/{sum(1 for r in res if r['kind'] == k)}" for k in ("approval", "withdrawal", "launch", "link")})
    with open(DIR / f"{NAME}_checked.jsonl", "w", encoding="utf-8") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in res)


if __name__ == "__main__": main()
