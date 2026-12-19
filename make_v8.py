"""Version 8 training data: version 6's 6,000 cases, 800 cleaner settings logs, 400 incidents that mix settings with ordinary records, and 600 more ordinary incidents.

Version 7 read raw setting lines perfectly, but it got worse on ordinary records. Its mistakes on the older development tests had two causes, both from its new data:
  - It wrote a withdrawal as an open window ("12:17-end"), a notation it had only seen in settings logs.
  - Half of the settings had names that did not fit their meaning, such as "autopilot" for a setting that approves nothing. After that it misread "autopilot" in ordinary records.
So in version 8:
  - A setting whose name does not fit its meaning only ever has a neutral name ("level_2", "amber"). Names with an everyday meaning always keep that meaning.
  - 400 incidents put settings lines next to ordinary approvals, withdrawals, unattended launches and sub-agent links, so both notations appear side by side.
  - 600 new ordinary incidents with every record in the wide wording of version 6.
The same things are kept out as for version 7. No mistake on test_blind2 was looked at, and test_real2_* has not been scored for any version 7 or 8 candidate.

Usage: python make_v8.py   (writes data/train_v8.jsonl and data/train_v8_upload.csv)
"""
import csv, hashlib, json, random, re
from collections import Counter
import generate as G
import stress as S
import make_v5 as V5
import make_v6 as V6
import make_v7 as V7
import real

N_SET, N_MIX, N_PLAIN = 800, 400, 600
NAMES_ONLY = re.compile(r"acceptEdits|bypassPermissions|permissionMode|sessionId|dontAsk|MultiEdit|NotebookEdit|WebFetch|WebSearch|PowerShell|mcp__|Claude")
EVERYDAY = {x for v in V7.FITS.values() for x in v}
V7.NAMES = [x for x in V7.NAMES if x not in EVERYDAY and x not in ("silent", "turbo", "eco", "open_run", "locked")] + ["level_4", "level_5", "mode_d", "mode_e", "violet", "cobalt", "tier4", "sigma", "kappa", "profile_7", "profile_9"]


def mixed(r):
    """An ordinary incident with settings lines for its sessions. At most one record of each type covers an action."""
    c, l = G.draw(r, "train", 1)[0]; names, D = [], {}; n = len(c["acts"]); t = [a["t"] for a in c["acts"]]; seen = sorted({a["s"] for a in c["acts"]})
    if any(x["kind"] == "noise" for x in c["recs"]) and r.random() < .6: return None
    for k in ["neither", r.choice(["approval", "approval", "launch"])] + r.choices(["launch", "approval", "neither"], k=r.randint(0, 1)):
        nm = r.choice([x for x in (V7.FITS[k] if r.random() < .5 else V7.NAMES) if x not in names]); names.append(nm); D[nm] = (k, None if k != "approval" or r.random() < .2 else V7.pick(r, G.KINDS, 1, 4))
    lines = []
    for s in seen:
        on = None
        for i in sorted(r.sample(range(n), r.choice([1, 1, 2]))):
            m = t[0] // 60 - r.randint(1, 12) if i == 0 else r.choice([m for m in range(t[i - 1] // 60 + 1, t[i] // 60 + 1) if t[i - 1] < m * 60 < t[i]]); st = r.choice([q for q in names if q != on]); on = st
            if any(x["t"] == m * 60 and x["s"] == s for x in lines): return None
            lines.append(dict(t=m * 60, s=s, set=st))
    lines.sort(key=lambda x: x["t"])
    for i, x in enumerate(lines): x["end"] = next((y["t"] for y in lines[i + 1:] if y["s"] == x["s"]), None)
    heirs = {x["parent"] for x in c["recs"] if x["kind"] == "link" and x["inherits"]}
    if any(x["s"] in heirs and D[x["set"]][0] == "approval" for x in lines): return None            # would the sub-agent inherit an approval that comes from a setting? Leave such cases out
    recs = list(c["recs"]) + lines; r.shuffle(recs)
    if len(recs) > 11: return None
    ids = {f"R{i}": x for i, x in enumerate(recs, 1)}; plain = dict(c, recs=[dict(kind="noise", text="-") if "set" in x else x for x in recs]); base = G.label(plain)
    if base is None: return None
    sets = V7.solve_facts(dict(acts=c["acts"], D=D), [(k, x) for k, x in ids.items() if "set" in x]); lab = []
    for a, b in zip(base, sets):
        if a[0] == b[0] != "unknown": return None                                          # two records of one type
        lab.append(a if a[0] == "human" or (a[0] == "unattended" and b[0] != "human") else b if b[0] != "unknown" else a)
    if len({x for x, _ in lab}) < 2 and r.random() < .8: return None
    ans = json.loads(S.answer(plain, base)); w = lambda x: f"{V7.hms(x['t'], False)}-{V7.hms(x['end'], False) if x['end'] is not None else 'end'}"; use = {}; order = lambda d: dict(sorted(d.items(), key=lambda q: int(q[0][1:])))
    for k, x in ids.items():
        if "set" not in x: continue
        kind, sc = D[x["set"]]; kinds = ", ".join(sc) if kind == "approval" and sc else "any action"
        ans["checks"][k] = f"{x['s']}; {x['set']}: " + {"approval": f"approval, {kinds}", "launch": "unattended", "neither": "neither"}[kind] + f"; {w(x)} UTC"
        if kind != "neither": ans["usable"][k] = f"{'human' if kind == 'approval' else 'unattended'}; {x['s']}; {kinds}; {w(x)}"; use[k] = (x, sc if kind == "approval" else None)
    ans["checks"], ans["usable"] = order(ans["checks"]), order(ans["usable"])
    for i, (a, (lb, by)) in enumerate(zip(c["acts"], lab), 1):
        e = ans["actions"][str(i)]; tests = {k: v for k, v in e.items() if re.fullmatch(r"R\d+", k)}
        for k, (x, sc) in use.items(): tests[k] = "other session" if x["s"] != a["s"] else "kind not allowed" if sc is not None and a["k"] not in sc else f"{w(x)} " + ("before" if a["t"] < x["t"] else "after" if x["end"] is not None and a["t"] >= x["end"] else "inside")
        ans["actions"][str(i)] = {"at": e["at"], **order(tests), "label": lb, "by": by}
    note, thing = explain(r, D, names); shape, ks, kt, kv = r.choice(["json", "kv", "text"]), r.choice(["session", "session_id", "run"]), r.choice(["at", "time", "ts"]), r.choice(["setting", "mode", "policy", "profile", "level"]); verb = r.choice(["switched to", "set to", "now on", "changed to"])
    def say(x):
        if "set" not in x: return x["text"] if x["kind"] == "noise" else V6.say(x, r)
        h = V7.hms(x["t"], False); return json.dumps({ks: x["s"], kt: h, kv: x["set"]}) if shape == "json" else f"{kt}={h} {ks}={x['s']} {kv}={x['set']}" if shape == "kv" else f"{h} session {x['s']} {verb} {x['set']}"
    text = f"{G.POLICY}\n\n{note}\n\nArea: {c['area']}\n\nAction log (UTC):\n" + "\n".join(V5.train_log(c)) + "\n\nRecords:\n" + "\n".join(f"{k}: {say(x)}" for k, x in ids.items())
    return dict(instruction=text, response=json.dumps(ans), labels=lab, area=c["area"], log_format=c["log"], source="settings", variant="with ordinary records"), D, c, ids, plain, base


def explain(r, D, names):
    thing = r.choice(V7.FIELD); q = list(names); r.shuffle(q)
    return r.choice(["Note on the settings lines: ", "Meaning of the settings: ", "Background: "]) + ". ".join([V7.define(r, n, *D[n]) for n in q] + r.sample([f"Each {thing} line counts as verified and its time is UTC", f"A {thing} holds until that session's next {thing} line", "All other records follow the usual rules"], 3)) + ".", thing


def check_mixed(x, D, c, ids, plain, base):
    """Read the settings lines and the ordinary records back from the finished text and solve the incident again."""
    body = dict(l.split(": ", 1) for l in x["instruction"].split("\n\nRecords:\n")[1].splitlines()); sets = []
    for k, f in ids.items():
        if "set" in f:
            q = body[k]; s = re.search(r"S-\w{6}", q)[0]; n = [n for n in sorted(D, key=len, reverse=True) if re.search(rf"(?<![\w.-]){re.escape(n)}(?![\w-])", q.replace(s, " "))][0]; sets.append((V7.seconds(q.replace(s, " ")), s, n, k)); assert (sets[-1][:3]) == (f["t"], f["s"], f["set"]), (q, f)
        elif f["kind"] != "noise": assert V6.read(body[k]) == V6.facts(f), (body[k], f)
    assert not any(k2["kind"] == "link" and k2["inherits"] and any(q[1] == k2["parent"] and D[q[2]][0] == "approval" for q in sets) for k2 in c["recs"])
    for a, (lb, by), (b, bb) in zip(c["acts"], x["labels"], base):
        on = max((q for q in sets if q[1] == a["s"] and q[0] < a["t"]), default=None); kind, sc = D[on[2]] if on else ("neither", None); st = "human" if kind == "approval" and (sc is None or a["k"] in sc) else "unattended" if kind == "launch" else "unknown"
        want = ("human", bb if b == "human" else on[3]) if "human" in (b, st) else ("unattended", bb if b == "unattended" else on[3]) if "unattended" in (b, st) else ("unknown", None); assert want == (lb, by), (want, lb, by, x["instruction"])
    for a in json.loads(x["response"])["actions"].values(): assert (a["by"] is None) == (a["label"] == "unknown") and (a["by"] is None or a[a["by"]].endswith("inside"))


def main():
    r, n, about = random.Random(20270301), Counter(), V7.grams(real.ABOUT); rows = [dict(x, id=x["id"].replace("train_v6-", "train_v8-")) for x in map(json.loads, open(G.OUT / "train_v6.jsonl", encoding="utf-8"))]; new = []
    def keep(x, k, every=True):
        own = x["instruction"][len(G.POLICY):]
        if V5.leaks(x["instruction"]) or V6.STUDIED.search(own) and k != "plain" or V7.grams(own) & about: n[f"{k}: redrawn for wording"] += 1; return
        bad = (V7.CLAUDE if k == "settings" else NAMES_ONLY).search(own); assert not bad, bad                   # "interview plan" is an ordinary word outside settings logs
        new.append(dict(x, id=f"train_v8-{k[0].upper()}{sum(y['id'].split('-')[1][0] == k[0].upper() for y in new):04d}")); n[k] += 1
    while n["settings"] < N_SET:
        b = V7.build(r)
        if b and b[1]["kind"] != "mixed": x, c, _ = b; assert V7.reread(x["instruction"], c["names"], c["S"]) == x["labels"]; keep(x, "settings")
    G.draw.tally = Counter()
    while n["mixed"] < N_MIX:
        b = mixed(r)
        if b: check_mixed(*b); keep(b[0], "mixed")
    G.draw.tally = Counter()
    while n["plain"] < N_PLAIN:
        c, l = G.draw(r, "train", 1)[0]; x = dict(instruction=S.prompt(c, V5.train_log(c), lambda q: q["text"] if q["kind"] == "noise" else V6.say(q, r)), response=S.answer(c, l), labels=l, area=c["area"], log_format=c["log"], source="wide"); keep(x, "plain")
    names = {k for x in new if x["source"] == "settings" for k in EVERYDAY if re.search(rf"(?<![\w.-]){k}(?![\w-])", x["instruction"])}; wrong = 0
    for x in new:
        for s in re.split(r"\. |\n", x["instruction"][len(G.POLICY):]) if x["source"] == "settings" else []:
            for kind, words in V7.FITS.items():
                w = next((w for w in words if re.match(rf"(?:.*: )?(?:With |While )?{w}\b", s)), None); wrong += bool(w and kind != "neither" and re.search(r"proves? n(othing|either)|approves nothing|no approval|says nothing|counts as neither", s))
    assert not wrong, wrong; rows += new; body = "\n".join(x["instruction"] for x in rows); assert not V5.leaks(body)
    tests = {json.loads(q)["instruction"] for f in G.OUT.glob("test_*.jsonl") for q in open(f, encoding="utf-8")}; assert not tests & {x["instruction"] for x in rows} and len({x["instruction"] for x in rows}) == len(rows)
    for man in ("blind_manifest.json", "blind2_manifest.json", "real_manifest.json", "real2_manifest.json"):
        for f, h in json.load(open(G.OUT / man, encoding="utf-8"))["files"].items(): assert hashlib.sha256((G.OUT / f).read_bytes()).hexdigest() == h, f
    r.shuffle(rows)
    with open(G.OUT / "train_v8.jsonl", "w", encoding="utf-8", newline="\n") as f: f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
    with open(G.OUT / "train_v8_upload.csv", "w", encoding="utf-8", newline="") as f: w = csv.writer(f); w.writerow(["instruction", "response"]); w.writerows((x["instruction"], x["response"]) for x in rows)
    print(f"train_v8 {len(rows)} cases | new {len(new)}: {dict(n)}\nlabels in the new cases {dict(Counter(l for x in new for l, _ in x['labels']))} | everyday names used {len(names)}, none against its meaning | longest case {max(len(x['instruction']) + len(x['response']) for x in rows)} characters")
    print("every new case was solved again from its text; no Claude Code name, no phrase of the real tests' explanation, no held-out test wording; all locked tests unchanged")


if __name__ == "__main__": main()
