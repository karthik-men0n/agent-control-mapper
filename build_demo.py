"""Build demo/index.html: one self-contained page with real replies to test incidents, the base model beside ours, and the checker's verdict.

python build_demo.py results/v4_all.jsonl results/base_all.jsonl
python build_demo.py OURS BASE --real test_real2_raw OURS V6 BASE [--out FILE]      adds real Claude Code sessions, each answered by this model, version 6 and the base model
The incidents are picked by fixed rules (first match in file order), including a caught mistake and, if there is one, a missed mistake.
"""
import json, re, sys
from pathlib import Path
from score import DATA, SETS, judge
from verify_reply import answer, split, verify

HERE = Path(__file__).parent
rows = {x["id"]: x for s in SETS if (DATA / f"{s}.jsonl").exists() for x in map(json.loads, open(DATA / f"{s}.jsonl", encoding="utf-8"))}
ours, base = ({x["id"]: x["reply"] for x in map(json.loads, open(p, encoding="utf-8"))} for p in sys.argv[1:3])
opt = lambda name, n: sys.argv[sys.argv.index(name) + 1:][:n] if name in sys.argv else None
both = [i for i in rows if i in ours and i in base]
right = {i: judge(rows[i]["labels"], ours[i])["exact"] for i in both}; flagged = {i: bool(verify(rows[i]["instruction"], ours[i])) for i in both}


def first(test, *need, ok=True, flag=False):
    for i in both:
        x = rows[i]["instruction"].split("Action log")[-1]; labels = {l for l, _ in rows[i]["labels"]}
        if i.startswith(test) and right[i] == ok and flagged[i] == flag and len(labels) == 3 and all(re.search(n, x) for n in need) and i not in used: used.append(i); return i


used = []
want = [("Audit logs, emails and chat exports", first("test_formats", "eventName", "Subject: Approval")), ("Record wording never seen in training", first("test_fresh", "headless")),
        ("Records in Hindi", first("test_lang", "हस्ताक्षर")), ("Records in Spanish", first("test_lang", "Firma:")), ("Records in German", first("test_lang", "Signatur:"))]
big = [i for i in both if i.startswith("test_large") and right[i] and not flagged[i] and len(rows[i]["labels"]) >= 24 and len({s for _, _, s in split(rows[i]["instruction"])[0]}) >= 3]
want += [("A long incident with sub-agents", big[0] if big else None), ("A mistake the checker caught", first("test_fresh", ok=False, flag=True)),
         ("A mistake the checker missed", next((i for i in both if not right[i] and not flagged[i]), None))]


def view(name, i, reply):
    d = answer(reply.split("</think>")[-1]) or {}; n = len(rows[i]["labels"]); get = lambda k: d.get(k) if isinstance(d.get(k), dict) else {}
    acts = []
    for j in range(1, n + 1):
        v = get("actions").get(str(j)); v = v if isinstance(v, dict) else {}
        acts.append(dict(label=str(v.get("label")).lower(), by=v.get("by"), tests={k: str(t) for k, t in v.items() if re.fullmatch(r"R\d+", k)}))
    return dict(name=name, checks={k: str(v) for k, v in get("checks").items()}, usable={k: str(v) for k, v in get("usable").items()}, actions=acts, problems=list(dict.fromkeys(verify(rows[i]["instruction"], reply))))


cases = []
for title, i in want:
    if not i: print("no incident fits:", title); continue
    acts, recs = split(rows[i]["instruction"]); log = [l for l in rows[i]["instruction"].split("\n\nRecords:\n")[0].rsplit("Action log", 1)[1].splitlines() if re.search(r"\d\d:\d\d:\d\d", l)]
    assert len(acts) == len(log) == len(rows[i]["labels"])
    cases.append(dict(title=title, id=i, acts=[dict(t=t, k=k, s=s, line=l) for (t, k, s), l in zip(acts, log)], recs=list(recs.items()), gold=rows[i]["labels"], models=[view("Our model", i, ours[i]), view("Base model", i, base[i])]))
    print(f"{title:46} {i:20} ours {sum(judge(rows[i]['labels'], ours[i])['ok'])}/{len(log)}  base {sum(judge(rows[i]['labels'], base[i])['ok'])}/{len(log)}  checker {'flags' if flagged[i] else 'passes'}")
if opt("--real", 4):
    test, *files = opt("--real", 4); R = [{x["id"]: x["reply"] for x in map(json.loads, open(p, encoding="utf-8"))} for p in files]; real = [x for x in map(json.loads, open(DATA / f"{test}.jsonl", encoding="utf-8"))]
    ok = lambda k, x: judge(x["labels"], R[k][x["id"]])["exact"]; mixed = lambda x: len({l for l, _ in x["labels"]}) > 1 and len(x["labels"]) >= 8; modes = lambda x: set(re.findall(r'"permissionMode": "(\w+)"', x["instruction"]))
    pick = [("A real Claude Code session: edits approved in advance", lambda d: next((x for x in real if x["id"] not in d and mixed(x) and ok(0, x) and not ok(1, x) and "acceptEdits" in modes(x)), None)),             # first in file order that shows what changed
            ("A real Claude Code session: permission checks off", lambda d: next((x for x in real if x["id"] not in d and mixed(x) and ok(0, x) and "bypassPermissions" in modes(x)), None)), ("A real session that the model got wrong", lambda d: next((x for x in real if x["id"] not in d and mixed(x) and not ok(0, x)), None))]
    shown = set()
    for title, find in pick:
        x = find(shown)
        if not x: print("no session fits:", title); continue
        i = x["id"]; shown.add(i); rows[i] = x; log, recs = x["instruction"].split("Action log (UTC):\n")[1].split("\n\nRecords:\n"); acts = [json.loads(l) for l in log.splitlines()]; sec = lambda t: int(t[11:13]) * 3600 + int(t[14:16]) * 60 + float(t[17:23])
        cases.append(dict(title=title, id=i, real=True, acts=[dict(t=sec(a["timestamp"]), k=a["tool"], s=a["sessionId"], line=f"{a['timestamp'][11:19]}  {a['sessionId']}  {a['tool']}") for a in acts], recs=[l.split(": ", 1) for l in recs.splitlines()], gold=x["labels"], models=[view(n, i, r[i]) for n, r in zip(("Our model", "Version 6", "Base model"), R)]))
        print(f"{title:46} {i:20} " + "  ".join(f"{n} {sum(judge(x['labels'], r[i])['ok'])}/{len(acts)}" for n, r in zip(("ours", "v6", "base"), R)))
page = (HERE / "demo_template.html").read_text(encoding="utf-8").replace("/*DATA*/", json.dumps(dict(cases=cases), ensure_ascii=False).replace("</", "<\\/"))
if any(k.get("real") for k in cases): page = page.replace("<!--INTRO-->These are the model's real replies to synthetic test incidents,", "These are the model's real replies to test incidents, including real Claude Code sessions,").replace("<!--NOTE-->All incidents, names and records are synthetic.", "The incidents are synthetic, except the real Claude Code sessions. Those use only times, tool names, modes and session IDs from public files (SWE-chat, ODC-By; Trace Commons, CC BY 4.0).")
page = page.replace("<!--INTRO-->", "").replace("<!--NOTE-->", "")
out = HERE / (opt("--out", 1) or ["demo/index.html"])[0]; out.parent.mkdir(exist_ok=True); out.write_text(page, encoding="utf-8", newline="\n"); print(out.name, len(page) // 1024, "KB")
