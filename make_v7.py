"""Version 7 training data: version 6's 6,000 cases plus 1,500 "settings log" cases.

The first real-session test (real.py) showed that version 6 fails on raw setting lines. It took a setting that the prompt calls "not an approval" for an
approval of any action, and it gave settings made-up end times. Every approval it had seen states what it allows, when it starts and when it ends.
The new cases teach the missing idea:

  - A record only says that a setting was switched on. The prompt says what each setting means: an approval for some kinds of action, an unattended launch, or neither.
    In half of the cases the name does not fit the meaning ("autopilot" may approve nothing), so the definition has to be read.
  - A setting lasts until the next line of the same session, and the last one stays on. Some logs also clear a setting, let it lapse after a fixed time, or mix in ordinary approvals with signatures.
  - Many invented tools, setting names, session ID styles, record layouts and clock styles, with one to three sessions side by side.

Kept out: every name that Claude Code uses for its modes, tools and log fields, the wording of the real tests' explanation, and the wording of all ten synthetic tests.
test_real2_* was locked before this script was written.

Usage: python make_v7.py   (writes data/train_v7.jsonl and data/train_v7_upload.csv)
"""
import csv, hashlib, json, random, re
from collections import Counter
from datetime import datetime, timedelta, timezone
import generate as G
import make_v5 as V5
import make_v6 as V6
import real

N_NEW = 1500
TOOLS = [["apply_patch", "run_shell", "open_url", "search_web", "create_file", "rename_file", "list_files", "run_tests"], ["sql.select", "sql.update", "table.export", "table.drop", "job.start", "job.cancel", "report.send"],
         ["git.commit", "git.push", "pr.open", "pr.merge", "tag.create", "issue.close", "ci.rerun"], ["read", "write", "delete", "send", "export", "deploy"], ["PatchFile", "ShellRun", "SendMail", "HttpPost", "QueueJob", "MakeFolder", "FetchPage", "SpawnHelper"],
         ["plugin__calendar__create_event", "plugin__mail__send", "plugin__drive__upload", "plugin__browser__click", "plugin__db__run_query", "ShellRun", "PatchFile"], ["modify", "append", "remove", "notify", "publish", "install", "restart"],
         ["cell.edit", "cell.run", "notebook.save", "dataset.load", "chart.render", "model.train"], ["k8s-apply", "k8s-delete", "helm-upgrade", "secret-read", "scale-service", "rollback"]]
FITS = {"approval": ["trusted_edits", "auto_apply", "fast_lane", "pre_approved", "allow_listed", "edits_ok", "green", "cleared_to_write", "signed_off", "light_touch"],
        "launch": ["autopilot", "hands_off", "night_run", "unwatched", "free_run", "batch", "lights_out", "no_prompts", "solo", "cruise"],
        "neither": ["manual", "ask_first", "guarded", "confirm_each", "standard", "interactive", "supervised", "review_first", "draft_only", "observe", "normal", "strict", "baseline", "read_only", "outline"]}
NAMES = sorted({x for v in FITS.values() for x in v} | {"level_0", "level_1", "level_2", "level_3", "amber", "red", "blue", "mode_a", "mode_b", "mode_c", "open_run", "locked", "silent", "turbo", "eco", "tier1", "tier2", "tier3", "alpha", "omega"})
FIELD = ["setting", "mode", "policy", "profile", "permission level", "run level", "control setting", "guard level"]
J = lambda xs, w="and": xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + f" {w} {xs[-1]}"
hms = lambda t, sec: f"{t // 3600:02d}:{t // 60 % 60:02d}" + (f":{t % 60:02d}" if sec else "")


def pick(r, xs, lo, hi): s = set(r.sample(xs, r.randint(lo, hi))); return [x for x in xs if x in s]


def define(r, name, kind, scope):
    """One sentence that says what a setting means."""
    if kind == "approval" and scope is None: return r.choice([f"{name} means a person approved every kind of action in advance", f"While {name} is on, all actions have a person's approval", f"{name} counts as an approval of any action"])
    if kind == "approval":
        a, o = J(scope), J(scope, "or")
        return r.choice([f"{name} means a person approved {a} in advance, and nothing else", f"While {name} is on, {a} {'has' if len(scope) == 1 else 'have'} a person's approval; other calls do not", f"{name} counts as an approval, limited to {a}", f"{name} approves {a} and no other kind of action", f"With {name}, a person has agreed beforehand to any {o} call, but to nothing more", f"{name}: approval covering only {a}"])
    if kind == "launch": return r.choice([f"{name} means the agent was started to run unattended", f"{name} counts as an unattended launch record", f"While {name} is on, no person is involved: read it as an unattended launch", f"{name}: unattended launch, for every kind of action", f"With {name}, the agent was launched to work without anyone present"])
    return r.choice([f"{name} approves nothing and launches nothing", f"{name} proves neither approval nor an unattended launch", f"With {name}, the agent has to ask each time and the answers were not kept, so it proves nothing", f"{name} gives no approval in advance and is no unattended launch", f"{name}: no approval, no launch", f"{name} says nothing about who was in control", f"While {name} is on, the agent may only propose steps; it counts as neither record type"])


def sid(r, style):
    h = lambda n: "".join(r.choice("0123456789abcdef") for _ in range(n))
    return {"S": G.sess(r), "hex8": h(8), "hex12": h(12), "uuid": f"{h(8)}-{h(4)}", "run": f"run-{r.randint(1000, 99999)}", "sess": f"sess_{h(6)}", "agent": f"agent-{r.choice('abcdefgh')}{r.randint(10, 99)}"}[style]


def twin(r, s):
    """A session ID that differs in one character."""
    i = r.choice([i for i, c in enumerate(s) if i > 1 and (c.isdigit() or (c.isalpha() and s[:i].count("-") + s[:i].count("_") > 0) or re.fullmatch("[0-9a-f]+", s))]); c = s[i]
    return s[:i] + r.choice([x for x in ("0123456789" if c.isdigit() else "ABCDEFGHJK" if c.isupper() else "abcdef") if x != c]) + s[i + 1:]


def case(r):
    """Facts only. Times are seconds of one day in UTC; no change of setting shares a second (or a minute, in logs without seconds) with an action."""
    kind = r.choices(["plain", "cleared", "lapse", "mixed"], [.70, .10, .10, .10])[0]; sec = kind != "mixed" and r.random() < .9
    style = "S" if kind == "mixed" else r.choice(["S", "hex8", "hex8", "hex12", "uuid", "run", "sess", "agent"]); ns = r.choices([1, 2, 3], [.65, .25, .10])[0]
    S = [sid(r, style)]
    while len(S) < ns: s = twin(r, S[0]) if r.random() < .5 else sid(r, style); S += [s] * (s not in S)
    tools = list(G.KINDS) if kind == "mixed" else r.sample(f := r.choice(TOOLS), min(len(f), r.randint(4, 7)))
    roles = ["approval", "neither"] + r.choices(["launch", "neither", "approval"], [.6, .25, .15], k=r.randint(0, 3)); r.shuffle(roles); fit = r.random() < .5; names, D = [], {}
    for k in roles:
        n = r.choice([x for x in (FITS[k] if fit else NAMES) if x not in names]); names.append(n)
        D[n] = (k, None if k != "approval" or r.random() < .12 else pick(r, tools, 1, max(1, len(tools) - 2)))
    n = r.randint(5, 14); t = [r.randint(6 * 3600, 17 * 3600)]; slow = r.random() < .5 or not sec
    for _ in range(n - 1): t.append(t[-1] + (r.randint(130, 600) if slow else r.choice([r.randint(2, 20), r.randint(8, 90), r.randint(60, 700)])))
    acts = [dict(t=x, s=r.choices(S, [3] + [2] * (ns - 1))[0], k=r.choice(tools)) for x in t]; lines = []; step = 1 if sec else 60
    for s in S:
        own = [a["t"] for a in acts if a["s"] == s] or [t[0]]; m = r.choices([1, 2, 3, 4, 5], [.10, .42, .28, .13, .07])[0]; last = None
        for j in range(m):
            lo, hi = (own[0] - r.randint(5, 900), own[0]) if j == 0 and r.random() < .85 else r.choice(list(zip([own[0] - 600] + own, own + [own[-1] + 400])))
            spots = [x for x in range((lo // step + 1) * step, hi, step) if lo < x < hi and x // step not in {a["t"] // step for a in acts}] or [None]; x = r.choice(spots)
            if x is None or any(abs(x - y["t"]) < step for y in lines): continue
            lines.append(dict(t=x, s=s))
    lines.sort(key=lambda x: x["t"]); on = {}
    for x in lines:
        x["set"] = r.choice([q for q in names if q != on.get(x["s"])]); on[x["s"]] = x["set"]
        if kind == "cleared" and r.random() < .3: x["set"] = on[x["s"]] = None
    life = r.choice([5, 10, 15, 20, 30, 45, 60]) * 60 if kind == "lapse" else None
    if not lines or (life and any(abs(x["t"] + life - a["t"]) < 2 * step for x in lines for a in acts)): return None
    for i, x in enumerate(lines):
        nxt = next((y["t"] for y in lines[i + 1:] if y["s"] == x["s"]), None); x["end"] = min([z for z in (nxt, x["t"] + life if life else None) if z is not None], default=None)
        if x["end"] is not None and x["end"] >= 86400: return None
    extra = []
    if kind == "mixed":
        for _ in range(r.choice([1, 1, 2])):
            a = r.randint(0, n - 2); b = r.randint(a + 2, n + 1); cut = lambda i: t[0] // 60 - r.randint(1, 15) if i <= 0 else t[-1] // 60 + r.randint(2, 15) if i >= n else r.choice([m for m in range(t[i - 1] // 60 + 1, t[i] // 60 + 1) if t[i - 1] < m * 60 < t[i]])
            extra.append(dict(kind="approval", ref=f"A-{r.randint(100, 999)}", s=r.choice(S), scope=None if r.random() < .3 else pick(r, G.KINDS, 2, 4), a=cut(a), b=cut(b), ok=r.random() < .65, bad=r.choice(G.BAD)))
        if len({x["ref"] for x in extra}) < len(extra): return None
    return dict(kind=kind, sec=sec, S=S, D=D, names=names, acts=acts, lines=lines, life=life, extra=extra, n=n)


def solve_facts(c, recs):
    """Labels from the facts. None if two records of one type cover the same action."""
    out = []
    for a in c["acts"]:
        hit = {"human": [], "unattended": []}
        for rid, x in recs:
            if "set" in x:
                if x["set"] is None or x["s"] != a["s"] or not x["t"] < a["t"] or (x["end"] is not None and a["t"] >= x["end"]): continue
                k, sc = c["D"][x["set"]]
                if k == "launch": hit["unattended"].append(rid)
                elif k == "approval" and (sc is None or a["k"] in sc): hit["human"].append(rid)
            elif x["kind"] == "approval" and x["ok"] and x["s"] == a["s"] and x["a"] * 60 <= a["t"] < x["b"] * 60 and (x["scope"] is None or a["k"] in x["scope"]): hit["human"].append(rid)
        if max(map(len, hit.values())) > 1: return None
        out.append(["human", hit["human"][0]] if hit["human"] else ["unattended", hit["unattended"][0]] if hit["unattended"] else ["unknown", None])
    return out


def answer(c, recs, lab):
    sec = c["sec"]; w = lambda a, b: f"{hms(a, sec)}-{hms(b, sec) if b is not None else 'end'}"; checks, usable, use = {}, {}, []
    for rid, x in recs:
        if x.get("kind") == "noise": checks[rid] = "not a control record"; continue
        if "set" in x:
            win = w(x["t"], x["end"])
            if x["set"] is None: checks[rid] = f"{x['s']}; setting cleared; {win} UTC"; continue
            k, sc = c["D"][x["set"]]; kinds = ", ".join(sc) if sc else "any action"
            checks[rid] = f"{x['s']}; {x['set']}: " + {"approval": f"approval, {kinds}", "launch": "unattended", "neither": "neither"}[k] + f"; {win} UTC"
            if k == "neither": continue
            if k == "launch": kinds = "any action"
            usable[rid] = f"{'human' if k == 'approval' else 'unattended'}; {x['s']}; {kinds}; {win}"; use.append((rid, x["s"], sc if k == "approval" else None, x["t"], x["end"]))
        else:
            kinds = ", ".join(x["scope"]) if x["scope"] else "any action"
            if not x["ok"]: checks[rid] = f"ignored: signature {x['bad']}"; continue
            win = w(x["a"] * 60, x["b"] * 60); checks[rid] = f"{x['s']}; {kinds}; {win} UTC"; usable[rid] = f"human; {x['s']}; {kinds}; {win}"; use.append((rid, x["s"], x["scope"], x["a"] * 60, x["b"] * 60))
    acts = {}
    for i, (a, (l, by)) in enumerate(zip(c["acts"], lab), 1):
        e = {"at": f"{hms(a['t'], sec)} {a['k']} {a['s']}"}
        for rid, s, sc, t0, t1 in use:
            e[rid] = "other session" if s != a["s"] else "kind not allowed" if sc is not None and a["k"] not in sc else f"{w(t0, t1)} " + ("before" if a["t"] < t0 else "after" if t1 is not None and a["t"] >= t1 else "inside")
        acts[str(i)] = {**e, "label": l, "by": by}
    return json.dumps({"checks": checks, "usable": usable, "actions": acts}, ensure_ascii=False)


def stamp(r):
    """One clock style for a whole file: (writer, UTC offset in minutes)."""
    day = datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(days=r.randint(0, 800)); ms = {}
    z = r.choice(["iso_ms", "iso_ms", "iso", "space", "utc"])
    def f(t, o=0):
        d = day + timedelta(seconds=t, minutes=o); frac = ms.setdefault(t, r.randint(0, 999)); tz = "Z" if not o else ("-" if o < 0 else "+") + f"{abs(o) // 60:02d}:{abs(o) % 60:02d}"
        return {"iso_ms": f"{d:%Y-%m-%dT%H:%M:%S}.{frac:03d}{tz}", "iso": f"{d:%Y-%m-%dT%H:%M:%S}{tz}", "space": f"{d:%Y-%m-%d %H:%M:%S}{tz}", "utc": f"{d:%Y-%m-%d %H:%M:%S}" + (" UTC" if not o else f" UTC{tz}")}[z]
    return f


def build(r):
    c = case(r)
    if not c: return None
    noise = [dict(kind="noise", text=x) for x in r.sample(G.NOISE["train"], r.choices([0, 1, 2], [.85, .10, .05])[0])]; recs = list(c["lines"])
    if noise or c["extra"]: recs += noise + c["extra"]; r.shuffle(recs)
    elif r.random() < .12: r.shuffle(recs)
    recs = [(f"R{i}", x) for i, x in enumerate(recs, 1)]; lab = solve_facts(c, recs)
    if not lab or len(recs) > 14 or (len({l for l, _ in lab}) == 1 and r.random() < .8): return None
    sec, F = c["sec"], stamp(r); o = r.choice([z for z in (-300, -420, 60, 120, 330, 540)]) if sec and r.random() < .15 else 0; o = o if all(0 <= x["t"] + 60 * o < 86400 for x in c["lines"]) else 0
    when = (lambda t, off=0: F(t, off)) if sec else (lambda t, off=0: hms(t, False))
    ks, kt, kv = r.choice(["session", "session_id", "sid", "agent_session", "run"]), r.choice(["at", "time", "ts", "when", "timestamp"]), r.choice(["setting", "mode", "policy", "profile", "level", "control"]); shape = r.choice(["json", "json", "json", "kv", "text", "csv"]); ev = r.choice(["setting_changed", "switch", "config", "control", "state", "update"])
    verb = r.choice(["switched to", "set to", "now on", "changed to", "moved to"]); none = r.choice(["none", "cleared", "off"]); pre = r.choice([True, False]); junk = {"host": f"node-{r.randint(1, 40)}"} if r.random() < .25 else {}
    def line(x):
        if x.get("kind") == "noise": return x["text"]
        if "set" not in x: return V6.say(x, r)
        t, v = when(x["t"], o), x["set"] or none
        if shape == "json": return json.dumps({**({"event": ev} if pre else {}), ks: x["s"], kt: t, kv: v, **junk})
        if shape == "kv": return f"{kt}={json.dumps(t) if ' ' in t else t} {ks}={x['s']} {kv}={v}"
        return f"{t},{x['s']},{v}" if shape == "csv" else f"{t} session {x['s']} {verb} {v}"
    la = r.choice(["json", "json", "bar", "kv", "table"]) if sec else r.choice(["bar", "table"]); kk = r.choice(["tool", "call", "action", "operation", "op"]); A = c["acts"]; short = r.random() < .35; at = lambda t: when(t) if not short else hms(t, sec)
    log = "\n".join(json.dumps({"n": i, ks: a["s"], kt: at(a["t"]), kk: a["k"]}) if la == "json" else f"{i} | {at(a['t'])} | {a['s']} | {a['k']}" if la == "bar" else f"| {i} | {at(a['t'])} | {a['s']} | {a['k']} |" if la == "table" else f"#{i} {kt}={json.dumps(at(a['t'])) if ' ' in at(a['t']) else at(a['t'])} {ks}={a['s']} {kk}={a['k']}" for i, a in enumerate(A, 1))
    if la == "table": log = f"| # | {kt} | {ks} | {kk} |\n|---|---|---|---|\n" + log
    thing = r.choice(FIELD); names = list(c["names"]); r.shuffle(names); rest = [n for n in names if c["D"][n][0] == "neither"]; lump = len(rest) > 0 and r.random() < .3; D = [define(r, n, *c["D"][n]) for n in names if not (lump and n in rest)]
    if lump: D.append(r.choice([f"Any other {thing} proves nothing", f"Every {thing} not listed here is neither an approval nor an unattended launch", f"{J(rest)} {'prove' if len(rest) > 1 else 'proves'} nothing"]))
    if not lump and r.random() < .3: D = [x for x in D]
    lasts = r.choice([f"Each line switches a session to a new {thing}, which holds until that session's next line", f"A {thing} stays in force until the same session gets another one", f"Every line replaces the {thing} its session had before; nothing else ends it", f"The {thing} of a session runs on until a later line for that session changes it", f"A line shows only when a {thing} began; it ended when the session's following line began"])
    if c["life"]: lasts = r.choice([f"A {thing} lapses {c['life'] // 60} minutes after its line, or earlier if the same session gets a new line", f"Each line holds for {c['life'] // 60} minutes at most; a newer line of the same session ends it sooner"])
    if c["kind"] == "cleared": D.append(r.choice([f'"{none}" means the session had no {thing} from then on', f'A line with "{none}" removes the {thing}, and after it nothing is proven']))
    trust = r.choice([f"The {thing} lines come from the system itself and count as verified", f"No signatures are needed for the {thing} lines: take them as verified", f"The {thing} lines have already been verified"]); zone = r.choice(["Their times are UTC", "All times here are UTC"]) if not o else r.choice(["Their times are local, with the offset shown", "Each time carries its own UTC offset"])
    parts = [trust, lasts, zone]; r.shuffle(parts); k = r.randint(0, 2); note = ". ".join(q[0].upper() + q[1:] if q.split()[0].rstrip(":") not in c["D"] else q for q in parts[:k] + D + parts[k:]) + "."
    title = r.choice(["How to read these records: ", "Note on the records: ", "Background: ", "Meaning of the settings: ", ""]); area = r.choice(sorted(G.AREAS["train"])); head = r.choice(["Action log (UTC):", "Action log (UTC):", "Actions (UTC):"])
    R = "\n".join(f"{rid}: {line(x)}" for rid, x in recs); tail = f"Area: {area}\n\n{head}\n{log}"; text = f"{G.POLICY}\n\n{title}{note}\n\n{tail}\n\nRecords:\n{R}" if r.random() < .65 else f"{G.POLICY}\n\n{tail}\n\n{title}{note}\n\nRecords:\n{R}"
    return dict(instruction=text, response=answer(c, recs, lab), labels=lab, area=area, log_format=f"settings-{shape}", source="settings", variant=c["kind"]), c, recs


# ---------- a second solver that reads only the finished text ----------
def seconds(t):
    m = re.search(r"(\d\d):(\d\d)(?::(\d\d))?(?:\.\d+)?\s*(Z|UTC(?![+-])|(?:UTC)?([+-])(\d\d):(\d\d))?", t); s = int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3] or 0)
    return s - (int(m[6]) * 3600 + int(m[7]) * 60) * (-1 if m[5] == "-" else 1) if m[5] else s


def reread(text, names, S):
    body = text[len(G.POLICY):]; pre, R = body.split("\n\nRecords:\n"); log = re.search(r"Action(?:s| log) \(UTC\):\n(.*?)(?:\n\n|$)", pre, re.S)[1]; note = pre.replace(log, " "); acts = []
    tok = lambda s, x: re.search(rf"(?<![\w.-]){re.escape(s)}(?![\w-])", x)
    for l in log.splitlines():
        if l.startswith("|---") or l.startswith("| # "): continue
        s = max((q for q in S if tok(q, l)), key=len); rest = l.replace(s, " "); k = json.loads(l) if l.startswith("{") else None; k = list(k.values())[-1] if k else re.split(r"=| \| ", l.rstrip(" |"))[-1].strip(); acts.append((seconds(rest), s, k))
    sent = re.split(r"(?<=[A-Za-z0-9_\"])\. (?=[A-Za-z\"])", note); D = {}; none = re.search(r'"(none|cleared|off)"', note); none = none and none[1]; life = re.search(r"(?:lapses|holds for) (\d+) minutes", note); life = life and int(life[1]) * 60
    kinds = {a[2] for a in acts}
    for q in sent:
        first = [n for n in names if re.search(rf"(?:^|: |\n|With |While ){re.escape(n)}(?![\w-])", q)]; here = first and first[:1] + [n for n in names if n != first[0] and tok(n, q) and re.search(r"proves? nothing\W*$", q)]      # the setting a sentence is about comes first; only a closing list names several
        if not here or none and f'"{none}"' in q: continue
        q = q[re.search(rf"(?<![\w.-]){re.escape(first[0])}(?![\w-])", q).start():]                       # drop a heading such as "How to read these records:"
        if re.search(r"proves? n(othing|either)|approves nothing|no approval|says nothing|counts as neither", q): v = ("neither", None)
        elif re.search(r"unattended|without anyone", q): v = ("launch", None)
        else: v = ("approval", None if re.search(r"every kind of action|all actions|any action\b", q) else {k for k in kinds if tok(k, re.sub("|".join(map(re.escape, here)), " ", q))})
        for n in here if v[0] == "neither" else here[:1]: D[n] = v
    L = []
    for l in R.splitlines():
        rid, x = l.split(": ", 1)
        if x in G.NOISE["train"]: continue
        if re.search(r"\bA-\d{3}\b", x): k, ok, f = V6.read(x); L.append((rid, "approval", ok, f)); continue
        s = max((q for q in S if tok(q, x)), key=len); y = x.replace(s, " "); n = next((n for n in sorted(names, key=len, reverse=True) if tok(n, y)), None); L.append((rid, "set", seconds(y), s, n))
    out = []
    for t, s, k in acts:
        hum, una = [], []; mine = [q for q in L if q[1] == "set" and q[3] == s and q[2] < t]
        if mine:
            rid, _, t0, _, n = max(mine, key=lambda q: q[2]); v = D.get(n, ("neither", None)) if n and not (life and t >= t0 + life) else ("neither", None)
            if v[0] == "launch": una.append(rid)
            if v[0] == "approval" and (v[1] is None or k in v[1]): hum.append(rid)
        hum += [rid for rid, kd, ok, f in (q for q in L if q[1] == "approval") if ok and f[0] == s and f[1] * 60 <= t < f[2] * 60 and (f[3] is None or k in f[3])]
        out.append(["human", hum[0]] if hum else ["unattended", una[0]] if una else ["unknown", None])
    return out


CLAUDE = re.compile(r"acceptEdits|bypassPermissions|permissionMode|sessionId|dontAsk|MultiEdit|NotebookEdit|\bBash\b|\bWebFetch\b|\bWebSearch\b|PowerShell|mcp__|Claude|\"(default|plan|auto)\"|[=, ](default|plan|auto)(?=[\s,.:;]|$)")


def grams(t, n=6): w = re.findall(r"[a-z]+", t.lower()); return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def main():
    r = random.Random(20270214); old = [json.loads(l) for l in open(G.OUT / "train_v6.jsonl", encoding="utf-8")]; rows = [dict(x, id=x["id"].replace("train_v6-", "train_v7-")) for x in old]; new, n, about = [], Counter(), grams(real.ABOUT)
    while len(new) < N_NEW:
        b = build(r)
        if not b: n["redrawn"] += 1; continue
        x, c, recs = b; own = x["instruction"][len(G.POLICY):]
        if V5.leaks(x["instruction"]): n["redrawn: wording of a test"] += 1; continue
        assert not CLAUDE.search(own), CLAUDE.search(own); hit = grams(own) & about
        if hit: n["redrawn: wording of the real tests"] += 1; continue
        got = reread(x["instruction"], c["names"], c["S"]); assert got == x["labels"], (x["instruction"][len(G.POLICY):], got, x["labels"], x["response"])
        ans = json.loads(x["response"])["actions"]; assert [[a["label"], a["by"]] for a in ans.values()] == x["labels"] and all((a["label"] == "unknown") == (a["by"] is None) and (a["by"] is None or str(a[a["by"]]).endswith("inside")) for a in ans.values())
        new.append(dict(x, id=f"train_v7-S{len(new):04d}")); n[c["kind"]] += 1
    rows += new; body = "\n".join(x["instruction"] for x in rows); assert not V5.leaks(body)
    tests = {json.loads(q)["instruction"] for f in G.OUT.glob("test_*.jsonl") for q in open(f, encoding="utf-8")}; assert not tests & {x["instruction"] for x in rows} and len({x["instruction"] for x in rows}) == len(rows)
    for man in ("blind_manifest.json", "blind2_manifest.json", "real_manifest.json", "real2_manifest.json"):
        for f, h in json.load(open(G.OUT / man, encoding="utf-8"))["files"].items(): assert hashlib.sha256((G.OUT / f).read_bytes()).hexdigest() == h, f
    r.shuffle(rows)
    with open(G.OUT / "train_v7.jsonl", "w", encoding="utf-8", newline="\n") as f: f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
    with open(G.OUT / "train_v7_upload.csv", "w", encoding="utf-8", newline="") as f: w = csv.writer(f); w.writerow(["instruction", "response"]); w.writerows((x["instruction"], x["response"]) for x in rows)
    print(f"train_v7 {len(rows)} cases | new {len(new)}: {dict(n)}\nlabels in the new cases {dict(Counter(l for x in new for l, _ in x['labels']))} | all one label {sum(len({l for l, _ in x['labels']}) == 1 for x in new)} | longest new case {max(len(x['instruction']) + len(x['response']) for x in new)} characters, longest overall {max(len(x['instruction']) + len(x['response']) for x in rows)}")
    print("a second solver reads every label back from the text alone; no Claude Code name, no six-word phrase of the real tests' explanation, no held-out test wording; all locked tests unchanged")


if __name__ == "__main__": main()
