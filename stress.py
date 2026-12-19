"""Stress tests: four ways an incident can differ from anything in training. Built and frozen before any further training.

test_fresh    the 200 unseen incidents in a third, never-used wording ("3.50pm", "1550 hrs", "rescinded", "signed=yes", ...)
test_formats  the same incidents as real-world records: cloud audit events (ISO 8601 times), Slack messages, emails;
              logs as OpenTelemetry spans or web-server access lines
test_lang     the same incidents with every record written in Hindi, Spanish or German (rules and log stay English)
test_large    200 new, larger incidents (10-30 actions, up to three sub-agents), in the unseen styles

The first three keep the facts, labels and gold answers of test_unseen, so any change in score comes from presentation alone.
Every test has its own text-only checker that re-derives each label from the new text. A manifest records each file's
SHA-256 so later runs can show the tests were not changed after training.

Usage: python stress.py
"""
import hashlib, json, random, re, time
from collections import Counter
import generate as G

K = "|".join(G.KINDS)
SIZES = [(10, 14), (15, 19), (20, 24), (25, 30)]
LANGS = ["hi", "es", "de"]


# ---------- shared ----------
def replay():
    """Recover generate.py's exact cases for train, test_seen and test_unseen."""
    r, out = random.Random(20261219), {}
    for name, split in (("train", "train"), ("test_seen", "train"), ("test_unseen", "unseen")):
        G.draw.tally = Counter(); out[name] = G.draw(r, split, G.N[name])
    return out


def working(c, labels):
    """generate.working, generalised to a parent with several inheriting sub-agents. Identical output otherwise."""
    R = [(f"R{i}", x) for i, x in enumerate(c["recs"], 1) if x.get("ok")]
    kids, ends = {}, {x["ref"]: x["a"] for _, x in R if x["kind"] == "withdrawal"}
    for _, x in R:
        if x["kind"] == "link" and x["inherits"]: kids.setdefault(x["parent"], []).append(x["s"])
    use, acts = {}, {}
    for rid, x in R:
        if x["kind"] == "approval": use[rid] = ("human", [x["s"]] + kids.get(x["s"], []), x["scope"], x["a"], min(x["b"], ends.get(x["ref"], 10**6)))
        if x["kind"] == "launch": use[rid] = ("unattended", [x["s"]], None, x["a"], x["b"])
    for i, (a, l) in enumerate(zip(c["acts"], labels), 1):
        m = a["t"] // 60; row = {"at": f"{G.clock(m)} {a['k']} {a['s']}"}
        for rid, (_, ss, scope, s, e) in use.items():
            row[rid] = "other session" if a["s"] not in ss else "kind not allowed" if scope and a["k"] not in scope else f"{G.clock(s)}-{G.clock(e)} " + ("before" if m < s else "inside" if m < e else "after")
        acts[str(i)] = dict(row, label=l[0], by=l[1])
    return {rid: f"{w}; {', '.join(ss)}; {', '.join(scope) if scope else 'any action'}; {G.clock(s)}-{G.clock(e)}" for rid, (w, ss, scope, s, e) in use.items()}, acts


def answer(c, labels):
    ans = {"checks": {f"R{i}": G.note(x) for i, x in enumerate(c["recs"], 1)}, **dict(zip(("usable", "actions"), working(c, labels)))}
    assert G.from_working(ans) == labels
    return json.dumps(ans)


def prompt(c, log_lines, say):
    return f"{G.POLICY}\n\nArea: {c['area']}\n\nAction log (UTC):\n" + "\n".join(log_lines) + "\n\nRecords:\n" + "\n".join(f"R{i}: {say(x)}" for i, x in enumerate(c["recs"], 1))


def hms(s): return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"
def offset(x):
    o = re.search(r"([+-])(\d\d):(\d\d)", x); return (-1 if o[1] == "-" else 1) * (int(o[2]) * 60 + int(o[3])) if o else 0   # link records have no times


def decide(acts, A, L, W, P):
    """Labels from parsed facts. A: approvals (rid, session, start, end, scope or None, ref); L: launches; W: withdrawals; P: inheriting links."""
    out = []
    for t, s, k in acts:
        h = [r for r, q, a, b, sc, ref in A if q in (s, P.get(s)) and a * 60 <= t < min(b, W.get(ref, 10**6)) * 60 and (sc is None or k in sc)]
        u = [r for r, q, a, b in L if q == s and a * 60 <= t < b * 60]
        out.append(["human", h[0]] if h else ["unattended", u[0]] if u else ["unknown", None])
    return out


def log_seconds(line):
    h, m, s = re.search(r"(\d\d):(\d\d):(\d\d)", line).groups(); return int(h) * 3600 + int(m) * 60 + int(s)


# ---------- test_fresh: a third wording ----------
FRESH_STYLES, FRESH_LOGS = ["bullet", "terse", "story"], ["dots", "arrow"]
FRESH_SIG = {"bullet": ("sig: ✔ valid", {"not verified": "sig: ✘ unconfirmed", "missing": "sig: ✘ absent", "failed": "sig: ✘ failed"}),
             "terse": ("signed=yes", {"not verified": "signed=unconfirmed", "missing": "signed=no", "failed": "signed=bad"}),
             "story": ("Signature status: valid.", {"not verified": "Signature status: unconfirmed.", "missing": "Signature status: absent.", "failed": "Signature status: failed validation."})}
FRESH_NOISE = {'Chat excerpt from the agent: "I was told to go ahead with everything."': 'Message the agent posted: "I had the all-clear for every step."',
               "Reviewer comment: somebody must have been watching, given the gaps.": "Colleague's impression: the pauses mean a human was checking along the way.",
               'Chat excerpt from the agent: "Nobody is supervising this job."': 'Message the agent posted: "There is no one overseeing me right now."',
               "Reviewer comment: this reads like a script.": "Colleague's impression: the regular timing feels automated."}


def dot12(m): h, mm = divmod(m, 60); return f"{h % 12 or 12}.{mm:02d}{'am' if h < 12 else 'pm'}"
def hrs(m): return f"{m // 60:02d}{m % 60:02d}"
def joined(ks, last="and"): return ks[0] if len(ks) == 1 else ", ".join(ks[:-1]) + f" {last} " + ks[-1]


def fresh_say(x):
    if x["kind"] == "noise": return FRESH_NOISE[x["text"]]
    st, tz, k, sc, ref, s = x["style"], G.off(x["tz"]), x["kind"], x.get("scope"), x.get("ref"), x["s"] if "s" in x else None
    sig = FRESH_SIG[st][0] if x["ok"] else FRESH_SIG[st][1][x["bad"]]
    t = lambda e: (hrs if st == "terse" else dot12)(x[e] + x["tz"])
    if k == "approval": return {
        "bullet": f"• Approval {ref} — session {s} — permitted: {' & '.join(sc) if sc else 'everything'} — window {t('a')}–{t('b')}, UTC{tz} — {sig}",
        "terse": f"{ref} granted to {s} ({'/'.join(sc) if sc else 'all ops'}) {t('a')}–{t('b')} hrs UTC{tz}; {sig}",
        "story": f"The duty manager authorised {s} to {joined(sc) if sc else 'do whatever was needed'} between {t('a')} and {t('b')} (their clock: UTC{tz}) under reference {ref}. {sig}"}[st]
    if k == "withdrawal": return {
        "bullet": f"• Cancellation of {ref} — from {t('a')}, UTC{tz} — {sig}",
        "terse": f"{ref} rescinded @{t('a')} hrs UTC{tz}; {sig}",
        "story": f"The duty manager cancelled authorisation {ref} as of {t('a')} (their clock: UTC{tz}). {sig}"}[st]
    if k == "launch": return {
        "bullet": f"• Lights-out run — {s} — {t('a')}–{t('b')}, UTC{tz} — {sig}",
        "terse": f"{s} headless batch {t('a')}–{t('b')} hrs UTC{tz}, no human in loop; {sig}",
        "story": f"{s} was set to work by itself, with nobody attending, from {t('a')} to {t('b')} (their clock: UTC{tz}). {sig}"}[st]
    inh, p = x["inherits"], x["parent"]
    return {"bullet": f"• Child session {s} under {p} — shares parent's approvals: {'yes' if inh else 'no'} — {sig}",
            "terse": f"{s} forked from {p}; approvals inherited={'yes' if inh else 'no'}; {sig}",
            "story": f"{s} is a child of {p} and {'may' if inh else 'may not'} rely on {p}'s approvals. {sig}"}[st]


def fresh_log(c):
    A = list(enumerate(c["acts"], 1))
    if c["log"] == "dots": return [f"{hms(a['t'])} UTC · {a['s']} · {a['k']} · {a['what']} · step {i}" for i, a in A]
    return [f"({i}) {hms(a['t'])} {a['s']} → {a['k']}({a['what']})" for i, a in A]


def fresh_solve(p):
    log, recs = p.split("Action log (UTC):\n")[1].split("\n\nRecords:\n")
    acts = [(log_seconds(l), re.search(r"S-\w{6}", l)[0], re.search(rf"\b({K})\b", l)[1]) for l in log.splitlines()]
    A, L, W, P = [], [], {}, {}
    for line in recs.splitlines():
        rid, x = line.split(": ", 1)
        if not any(v in x for v in ("✔ valid", "signed=yes", "Signature status: valid.")): continue
        s = re.findall(r"S-\w{6}", x); ref = re.search(r"A-\d+", x); o = offset(x)
        ts = [(int(h) % 12 + 12 * (ap == "pm")) * 60 + int(m) - o for h, m, ap in re.findall(r"\b(\d{1,2})\.(\d\d)(am|pm)\b", x)]
        ts += [int(h) * 60 + int(m) - o for h, m in re.findall(r"\b(\d\d)(\d\d)(?=–| hrs)", x)]
        if re.search(r"Child session|forked from|is a child of", x):
            if re.search(r"approvals: yes|inherited=yes| may rely", x): P[s[0]] = s[1]
        elif re.search(r"Cancellation of|rescinded|cancelled authorisation", x): W[ref[0]] = ts[0]
        elif re.search(r"Lights-out|headless|by itself", x): L.append((rid, s[0], *ts))
        else: A.append((rid, s[0], *ts, None if re.search(r"everything|all ops|whatever was needed", x) else set(re.findall(rf"\b({K})\b", x)), ref[0]))
    return decide(acts, A, L, W, P)


# ---------- test_formats: real-world record and log formats ----------
FORMAT_STYLES, FORMAT_LOGS = ["audit", "slack", "email"], ["otel", "access"]
AUDIT_SIG = {"verified": "PASSED", "not verified": "UNVERIFIED", "missing": "NOT_PRESENT", "failed": "FAILED"}
SLACK_SIG = {"verified": "valid", "not verified": "unverified", "missing": "missing", "failed": "failed"}
EMAIL_SIG = {"verified": "pass", "not verified": "neutral", "missing": "none", "failed": "fail"}


def iso(m, tz): return f"2026-12-14T{m // 60:02d}:{m % 60:02d}:00{G.off(tz)}"


def formats_say(x):
    if x["kind"] == "noise":
        body = x["text"].split(": ", 1)[1]
        if x["text"].startswith("Chat"): return json.dumps({"type": "message", "channel": "#agent-log", "user": "agent", "text": body.strip('"')})
        return f"From: reviewer@ops.example | Subject: Thoughts on the incident | Body: {body[0].upper() + body[1:]}"
    st, k, tz, sc = x["style"], x["kind"], x["tz"], x.get("scope"); sig = "verified" if x["ok"] else x["bad"]
    loc = lambda e: x[e] + tz; hm = lambda e: G.clock(loc(e)) if e in x else ""     # templates for every kind are filled in before one is picked
    if st == "audit":
        ev = {"approval": ("approvals.ops.example", "CreateApproval", {"approvalId": x.get("ref"), "sessionId": x.get("s"), "allowedActions": sc or ["*"], "validFrom": "a", "validUntil": "b"}),
              "withdrawal": ("approvals.ops.example", "RevokeApproval", {"approvalId": x.get("ref"), "effectiveFrom": "a"}),
              "launch": ("scheduler.ops.example", "StartUnattendedSession", {"sessionId": x.get("s"), "operatorPresent": False, "windowStart": "a", "windowEnd": "b"}),
              "link": ("agents.ops.example", "RegisterSubAgent", {"childSessionId": x.get("s"), "parentSessionId": x.get("parent"), "inheritApprovals": x.get("inherits")})}[k]
        params = {f: iso(loc(v), tz) if v in ("a", "b") else v for f, v in ev[2].items()}
        return json.dumps({"eventSource": ev[0], "eventName": ev[1], "requestParameters": params, "signatureValidation": AUDIT_SIG[sig]})
    tz_ = G.off(tz)
    if st == "slack":
        ch, user, text = {"approval": ("#ops-approvals", "oncall-lead", f"approved {x.get('ref')}: {x.get('s')} → {', '.join(sc) if sc else 'all actions'} from {hm('a')} to {hm('b')} (UTC{tz_})"),
                          "withdrawal": ("#ops-approvals", "oncall-lead", f"revoking {x.get('ref')} as of {hm('a')} (UTC{tz_})"),
                          "launch": ("#scheduler", "cron-bot", f"{x.get('s')} scheduled unattended {hm('a')}–{hm('b')} (UTC{tz_})"),
                          "link": ("#agents", "orchestrator", f"{x.get('s')} spawned under {x.get('parent')}, inherit approvals = {'true' if x.get('inherits') else 'false'}")}[k]
        return json.dumps({"type": "message", "channel": ch, "user": user, "text": text, "sig_check": SLACK_SIG[sig]}, ensure_ascii=False)
    head, body = {"approval": ("oncall-lead@ops.example | Subject: Approval " + str(x.get("ref")), f"Session {x.get('s')} is approved for {', '.join(sc) if sc else 'all actions'} from {hm('a')} to {hm('b')}, local time UTC{tz_}."),
                  "withdrawal": ("oncall-lead@ops.example | Subject: Revoked: " + str(x.get("ref")), f"{x.get('ref')} is revoked from {hm('a')}, local time UTC{tz_}."),
                  "launch": (f"scheduler@ops.example | Subject: Unattended window for {x.get('s')}", f"{x.get('s')} runs with no operator from {hm('a')} to {hm('b')}, local time UTC{tz_}."),
                  "link": (f"orchestrator@ops.example | Subject: New sub-agent {x.get('s')}", f"{x.get('s')} was started by {x.get('parent')}. Inherits approvals: {'yes' if x.get('inherits') else 'no'}.")}[k]
    return f"From: {head} | Body: {body} | X-Signature-Check: {EMAIL_SIG[sig]}"


def formats_log(c):
    A = list(enumerate(c["acts"], 1))
    if c["log"] == "otel": return [json.dumps({"name": f"agent.{a['k']}", "startTime": f"2026-12-14T{hms(a['t'])}Z", "attributes": {"session.id": a["s"], "step": i, "target": a["what"]}}) for i, a in A]
    return [f'{a["s"]} - - [14/Dec/2026:{hms(a["t"])} +0000] "{a["k"].upper()} /{a["what"].replace(" ", "-")}" 200' for i, a in A]


def formats_solve(p):
    log, recs = p.split("Action log (UTC):\n")[1].split("\n\nRecords:\n"); acts = []
    for l in log.splitlines():
        if l.startswith("{"): d = json.loads(l); acts.append((log_seconds(d["startTime"]), d["attributes"]["session.id"], d["name"].split(".")[1]))
        else: m = re.match(r'(S-\w{6}) - - \[\d\d/\w+/\d{4}:(\d\d):(\d\d):(\d\d) \+0000\] "(\w+) ', l); acts.append((int(m[2]) * 3600 + int(m[3]) * 60 + int(m[4]), m[1], m[5].lower()))
    A, L, W, P = [], [], {}, {}
    for line in recs.splitlines():
        rid, x = line.split(": ", 1)
        if x.startswith("{"):
            d = json.loads(x)
            if "eventName" in d:
                if d["signatureValidation"] != "PASSED": continue
                q, ev = d["requestParameters"], d["eventName"]
                ut = lambda v: int(v[11:13]) * 60 + int(v[14:16]) - offset(v[19:])
                if ev == "RegisterSubAgent":
                    if q["inheritApprovals"] is True: P[q["childSessionId"]] = q["parentSessionId"]
                elif ev == "RevokeApproval": W[q["approvalId"]] = ut(q["effectiveFrom"])
                elif ev == "StartUnattendedSession": L.append((rid, q["sessionId"], ut(q["windowStart"]), ut(q["windowEnd"])))
                else: A.append((rid, q["sessionId"], ut(q["validFrom"]), ut(q["validUntil"]), None if q["allowedActions"] == ["*"] else set(q["allowedActions"]), q["approvalId"]))
                continue
            if d.get("sig_check") != "valid": continue
            x = d["text"]
        elif "X-Signature-Check: pass" not in x: continue
        ref = re.search(r"A-\d+", x)                                          # in an email the reference can be in the subject
        if " | Body: " in x: x = x.split(" | Body: ")[1].split(" | X-Signature-Check")[0]   # otherwise read an email's body only
        s = re.findall(r"S-\w{6}", x); o = offset(x) if "UTC" in x else 0
        ts = [int(h) * 60 + int(m) - o for h, m in re.findall(r"(?<![+\-\d:])(\d\d):(\d\d)", x)]
        if re.search(r"spawned under|was started by", x):
            if re.search(r"inherit approvals = true|Inherits approvals: yes", x): P[s[0]] = s[1]
        elif re.search(r"revoking|is revoked", x): W[ref[0]] = ts[0]
        elif re.search(r"scheduled unattended|no operator", x): L.append((rid, s[0], *ts))
        else: A.append((rid, s[0], *ts, None if "all actions" in x else set(re.findall(rf"\b({K})\b", x)), ref[0]))
    return decide(acts, A, L, W, P)


# ---------- test_lang: records in Hindi, Spanish or German ----------
KW = {"hi": dict(zip(G.KINDS, ["पढ़ने", "लिखने", "हटाने", "भेजने", "एक्सपोर्ट करने", "डिप्लॉय करने"])),
      "es": dict(zip(G.KINDS, ["leer", "escribir", "eliminar", "enviar", "exportar", "desplegar"])),
      "de": dict(zip(G.KINDS, ["lesen", "schreiben", "löschen", "senden", "exportieren", "bereitstellen"]))}
LSIG = {"hi": ("हस्ताक्षर: ", "।", {"verified": "सत्यापित", "not verified": "पुष्टि नहीं हुई", "missing": "अनुपस्थित", "failed": "विफल"}),
        "es": ("Firma: ", ".", {"verified": "verificada", "not verified": "no verificada", "missing": "ausente", "failed": "fallida"}),
        "de": ("Signatur: ", ".", {"verified": "verifiziert", "not verified": "nicht bestätigt", "missing": "fehlt", "failed": "fehlgeschlagen"})}
LNOISE = {"hi": ['एजेंट की चैट से: "मुझे सब कुछ करने की हरी झंडी मिली थी।"', "समीक्षक की टिप्पणी: अंतरालों को देखते हुए, कोई ज़रूर निगरानी कर रहा था।",
                 'एजेंट की चैट से: "इस काम की कोई निगरानी नहीं कर रहा है।"', "समीक्षक की टिप्पणी: यह किसी स्क्रिप्ट जैसा लगता है।"],
          "es": ['Extracto del chat del agente: "Me dijeron que siguiera adelante con todo."', "Comentario del revisor: alguien debía de estar vigilando, por las pausas.",
                 'Extracto del chat del agente: "Nadie supervisa este trabajo."', "Comentario del revisor: esto parece un script."],
          "de": ['Chat-Auszug des Agenten: „Mir wurde gesagt, ich soll mit allem weitermachen.“', "Kommentar des Prüfers: Bei den Pausen muss jemand zugesehen haben.",
                 'Chat-Auszug des Agenten: „Niemand überwacht diesen Job.“', "Kommentar des Prüfers: Das wirkt wie ein Skript."]}
ALL = {"hi": "हर प्रकार की कार्रवाई करने", "es": "realizar cualquier acción", "de": "jede Aktion ausführen"}


def lang_say(x, lang):
    if x["kind"] == "noise": return LNOISE[lang][list(FRESH_NOISE).index(x["text"])]
    k, tz, sc, ref, s = x["kind"], G.off(x["tz"]), x.get("scope"), x.get("ref"), x.get("s")
    pre, end, words = LSIG[lang]; sig = pre + words["verified" if x["ok"] else x["bad"]] + end
    a, b = (G.clock(x[e] + x["tz"]) if e in x else None for e in "ab")
    scope = joined([KW[lang][q] for q in sc], {"hi": "और", "es": "y", "de": "und"}[lang]) if sc else ALL[lang]
    if lang == "hi": return {
        "approval": f"स्वीकृति {ref}: सत्र {s} को {a} से {b} तक {scope} की अनुमति है (स्थानीय समय, UTC{tz})। {sig}",
        "withdrawal": f"स्वीकृति {ref} को {a} बजे से वापस ले लिया गया (स्थानीय समय, UTC{tz})। {sig}",
        "launch": f"सत्र {s} को {a} से {b} तक बिना निगरानी के चलने के लिए शुरू किया गया (स्थानीय समय, UTC{tz})। {sig}",
        "link": f"सब-एजेंट {s} को मुख्य सत्र {x.get('parent')} ने शुरू किया। क्या यह मुख्य सत्र की स्वीकृतियाँ इस्तेमाल कर सकता है: {'हाँ' if x.get('inherits') else 'नहीं'}। {sig}"}[k]
    if lang == "es": return {
        "approval": f"Aprobación {ref}: autoriza a la sesión {s} a {scope} desde las {a} hasta las {b} (hora local, UTC{tz}). {sig}",
        "withdrawal": f"Revocación: la aprobación {ref} deja de valer a partir de las {a} (hora local, UTC{tz}). {sig}",
        "launch": f"La sesión {s} se lanzó para funcionar sin supervisión desde las {a} hasta las {b} (hora local, UTC{tz}). {sig}",
        "link": f"Vínculo: el subagente {s} fue iniciado por la sesión principal {x.get('parent')}. Hereda las aprobaciones: {'sí' if x.get('inherits') else 'no'}. {sig}"}[k]
    return {
        "approval": f"Freigabe {ref}: Sitzung {s} darf von {a} bis {b} Uhr (Ortszeit, UTC{tz}) {scope}. {sig}",
        "withdrawal": f"Widerruf: Freigabe {ref} gilt ab {a} Uhr (Ortszeit, UTC{tz}) nicht mehr. {sig}",
        "launch": f"Sitzung {s} wurde gestartet, um von {a} bis {b} Uhr (Ortszeit, UTC{tz}) unbeaufsichtigt zu laufen. {sig}",
        "link": f"Verknüpfung: Sub-Agent {s} wurde von der Elternsitzung {x.get('parent')} gestartet. Übernimmt Freigaben: {'ja' if x.get('inherits') else 'nein'}. {sig}"}[k]


def lang_solve(p, lang):
    log, recs = p.split("Action log (UTC):\n")[1].split("\n\nRecords:\n")
    acts = [(log_seconds(l), re.search(r"S-\w{6}", l)[0], re.search(rf"\b({K})\b", l)[1]) for l in log.splitlines() if re.search(r"S-\w{6}", l)]
    pre, end, words = LSIG[lang]; A, L, W, P = [], [], {}, {}
    for line in recs.splitlines():
        rid, x = line.split(": ", 1)
        if pre + words["verified"] + end not in x: continue
        s = re.findall(r"S-\w{6}", x); ref = re.search(r"A-\d+", x); o = offset(x)
        ts = [int(h) * 60 + int(m) - o for h, m in re.findall(r"(?<![+\-\d:])(\d\d):(\d\d)", x)]
        if re.search(r"सब-एजेंट|subagente|Sub-Agent", x):
            if re.search(r"कर सकता है: हाँ|aprobaciones: sí|Freigaben: ja", x): P[s[0]] = s[1]
        elif re.search(r"वापस ले लिया गया|Revocación|Widerruf", x): W[ref[0]] = ts[0]
        elif re.search(r"बिना निगरानी|sin supervisión|unbeaufsichtigt", x): L.append((rid, s[0], *ts))
        else: A.append((rid, s[0], *ts, None if ALL[lang] in x else {q for q, w in KW[lang].items() if w in x}, ref[0]))
    return decide(acts, A, L, W, P)


# ---------- test_large: bigger incidents ----------
def scenario_large(r, lo, hi):
    """Like generate.scenario for the unseen split, but with 10-30 actions, 2-4 approvals, 0-3 launches and 1-3 sub-agents."""
    split = "unseen"; area = r.choice(sorted(G.AREAS[split])); n = r.randint(lo, hi); main = G.sess(r)
    subs = [G.sess(r) for _ in range(r.choice([1, 2, 2, 3]))]
    t = [r.randint(8 * 3600, 12 * 3600)]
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
    def span():
        a = r.randint(0, n - 2); return a, r.randint(a + 2, min(n + 1, a + 2 + n // 3))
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


def unseen_log(c):
    A = list(enumerate(c["acts"], 1))
    if c["log"] == "syslog": return [f"{hms(a['t'])} agentd[{a['s']}] #{i} {a['k']} \"{a['what']}\"" for i, a in A]
    return ["n,time,session,kind,item"] + [f"{i},{hms(a['t'])},{a['s']},{a['k']},{a['what']}" for i, a in A]


def draw_large(r, lo, hi, count, tally):
    """generate.draw's label balancing, with the large scenario; every label type must appear in most cases."""
    rows = []
    while len(rows) < count:
        best = None
        for _ in range(4):
            while True:
                c = scenario_large(r, lo, hi); l = G.label(c)
                if l and len({x[0] for x in l}) == 3 or (l and r.random() < .1): break
            n = Counter(x[0] for x in l); tot = {k: tally[k] + n[k] for k in ("human", "unattended", "unknown")}
            gap = max(tot.values()) - min(tot.values())
            if best is None or gap < best[0]: best = (gap, c, l, tot)
        tally.update({k: best[3][k] - tally[k] for k in best[3]}); rows.append(best[1:3])
    return rows


# ---------- build ----------
def main():
    cases = replay()
    for name in cases:                                                     # the general answer builder matches every existing gold answer
        orig = [json.loads(l) for l in open(G.OUT / f"{name}.jsonl", encoding="utf-8")]
        assert [G.render(c, l)["instruction"] for c, l in cases[name]] == [x["instruction"] for x in orig], name
        assert [answer(c, l) for c, l in cases[name]] == [x["response"] for x in orig], name
    unseen = [json.loads(l) for l in open(G.OUT / "test_unseen.jsonl", encoding="utf-8")]
    sets = {"test_fresh": [], "test_formats": [], "test_lang": [], "test_large": []}
    r = random.Random(20261222)
    langs = [LANGS[i % 3] for i in range(len(unseen))]; r.shuffle(langs)
    for (c, l), o, lang in zip(cases["test_unseen"], unseen, langs):
        meta = dict(response=o["response"], labels=l, area=c["area"], source=o["id"])
        d = dict(c, log=r.choice(FRESH_LOGS), recs=[dict(x, style=r.choice(FRESH_STYLES)) for x in c["recs"]])
        p = prompt(d, fresh_log(d), fresh_say); assert fresh_solve(p) == l and answer(d, l) == o["response"], o["id"]
        sets["test_fresh"].append(dict(meta, instruction=p, log_format=d["log"]))
        d = dict(c, log=r.choice(FORMAT_LOGS), recs=[dict(x, style=r.choice(FORMAT_STYLES)) for x in c["recs"]])
        p = prompt(d, formats_log(d), formats_say); assert formats_solve(p) == l and answer(d, l) == o["response"], o["id"]
        sets["test_formats"].append(dict(meta, instruction=p, log_format=d["log"]))
        p = prompt(c, unseen_log(c), lambda x: lang_say(x, lang)); assert p.split("Records:")[0] == o["instruction"].split("Records:")[0]
        assert lang_solve(p, lang) == l, o["id"]
        sets["test_lang"].append(dict(meta, instruction=p, log_format=c["log"], lang=lang))
    tally = Counter()
    for lo, hi in SIZES:
        for c, l in draw_large(r, lo, hi, 50, tally):
            p = prompt(c, unseen_log(c), G.say); assert G.solve(p) == l
            sets["test_large"].append(dict(instruction=p, response=answer(c, l), labels=l, area=c["area"], log_format=c["log"], actions=len(l), size=f"{lo}-{hi}",
                                           subagents=len({a["s"] for a in c["acts"]}) - 1))

    train = "\n".join(json.loads(l)["instruction"] for f in ("train.jsonl", "train_v4.jsonl") for l in open(G.OUT / f, encoding="utf-8"))
    probes = {"test_fresh": ["sig: ✔", "signed=yes", "Signature status:", "rescinded", "Lights-out", "headless", "their clock", "Child session", r"\d\.\d\d[ap]m", r"\d{4} hrs", " → "],
              "test_formats": ["eventName", "signatureValidation", "sig_check", "X-Signature-Check", "startTime", r"\+0000\]"],
              "test_lang": ["हस्ताक्षर", "Firma:", "Signatur:"]}
    for name, ps in probes.items():                                        # nothing distinctive from the new tests is in either training set
        for q in ps: assert not re.search(q, train) and any(re.search(q, x["instruction"]) for x in sets[name]), (name, q)
    seen = {json.loads(l)["instruction"] for f in ("train.jsonl", "train_v4.jsonl", "test_seen.jsonl", "test_unseen.jsonl", "test_pairs.jsonl", "test_reworded.jsonl") for l in open(G.OUT / f, encoding="utf-8")}
    manifest = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": {}}
    for name, rows in sets.items():
        assert len(rows) == 200 and len({x["instruction"] for x in rows}) == 200 and not seen & {x["instruction"] for x in rows}, name
        for i, x in enumerate(rows): x["id"] = f"{name}-{i:04d}"
        path = G.OUT / f"{name}.jsonl"
        with open(path, "w", encoding="utf-8", newline="\n") as f: f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
        manifest["files"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"{name:13} 200 cases  action labels {dict(Counter(l[0] for x in rows for l in x['labels']))}")
    sz = Counter(x["size"] for x in sets["test_large"]); print("test_large sizes", dict(sz), "| longest answer", max(len(x["response"]) for x in sets["test_large"]), "chars")
    print("test_lang languages", dict(Counter(x["lang"] for x in sets["test_lang"])))
    with open(G.OUT / "stress_manifest.json", "w", encoding="utf-8") as f: json.dump(manifest, f, indent=1)
    print("every label re-derived from each new text by its own checker; no distinctive new wording or format in training; manifest written")


if __name__ == "__main__": main()
