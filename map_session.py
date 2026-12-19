"""Who controlled each tool call in a Claude Code session? Reads a session file (.jsonl) and asks the model.

python map_session.py SESSION.jsonl                      needs a GPU; downloads the model, then everything stays on this computer
python map_session.py SESSION.jsonl --print-prompts DIR  writes the prompts instead, to run the model elsewhere
python map_session.py SESSION.jsonl --replies FILE       reads the answers back in: one JSON line per prompt, {"id": "part-001", "reply": "..."}

Claude Code keeps session files in ~/.claude/projects. Only times, tool names, permission modes and the session ID are used: no prompts, no code, no file names.
Reads and other calls that never need permission are left out, and so are calls the user refused, because they never ran.

"human" means that accept-edits mode covered the call, "unattended" that permission checks were off, "unknown" that no recorded mode covers it. Unknown is not an accusation:
in default mode Claude Code asks at each step, and the file does not record the answers. Accept-edits mode also approves a few simple file commands such as mkdir, and not edits outside the project folder;
the tool sees only tool names, so it cannot tell those apart. A long session is cut into parts of up to 12 calls.
Because Claude Code's format is known, fixed rules can answer too. The tool compares both and marks every call where they differ.
"""
import argparse, json, re, sys
from collections import Counter, defaultdict
from datetime import timezone
from pathlib import Path
import real
from generate import POLICY
from score import judge, parse

PART, LINES = 12, 10


def read_session(path):
    """{session: (mode lines, tool calls)} from the file; consecutive repeats of a mode are one line."""
    rows = []
    for l in open(path, encoding="utf-8", errors="replace"):
        try: r = json.loads(l)
        except json.JSONDecodeError: continue
        if isinstance(r, dict) and r.get("sessionId"): rows.append(r)
    blocks = lambda r: [x for x in r["message"]["content"] if isinstance(x, dict)] if isinstance(r.get("message"), dict) and isinstance(r["message"].get("content"), list) else []
    refused = {x.get("tool_use_id") for r in rows for x in blocks(r) if x.get("type") == "tool_result" and re.search("doesn't want to (proceed|take this action)", json.dumps(x))}
    out = defaultdict(lambda: ([], [])); skipped = Counter()
    for r in rows:
        modes, calls = out[r["sessionId"]]; t = r.get("timestamp")
        if not t: continue
        m = r.get("permissionMode")
        if m and (not modes or modes[-1][1] != m): modes.append((real.T(t).astimezone(timezone.utc), m))
        for x in blocks(r):
            if x.get("type") != "tool_use": continue
            n = x.get("name") or "?"
            if x.get("id") in refused: skipped["refused"] += 1
            elif n in real.ASKS or n.startswith("mcp__"): calls.append((real.T(t).astimezone(timezone.utc), n))
            else: skipped["no permission needed"] += 1
    return {k: (sorted(m), sorted(c)) for k, (m, c) in out.items() if c}, skipped


def parts(sid, modes, calls):
    """Prompts of up to PART calls within one UTC day, each with the mode lines that matter for it."""
    out, i = [], 0
    while i < len(calls):
        day = calls[i][0].date(); chunk = []; lines = []; before = [m for m in modes if m[0] <= calls[i][0]][-1:]; start = calls[i][0].replace(hour=0, minute=0, second=0, microsecond=0)
        before = [(max(t, start), m) for t, m in before]                                  # a mode that was already on at midnight is restated there
        while i < len(calls) and calls[i][0].date() == day and len(chunk) < PART:
            lines = before + [m for m in modes if calls[i - len(chunk)][0] < m[0] <= calls[i][0]]
            if chunk and len(lines) > LINES: break
            chunk.append(calls[i]); i += 1
        lines = (before + [m for m in modes if chunk[0][0] < m[0] <= chunk[-1][0]]) or [(chunk[0][0].replace(microsecond=0), "default")]
        log = "\n".join(json.dumps({"n": n, "sessionId": sid[:8], "timestamp": real.iso(t), "tool": k}) for n, (t, k) in enumerate(chunk, 1)); recs = "\n".join(f"R{n}: " + json.dumps({"type": "user", "sessionId": sid[:8], "timestamp": real.iso(t), "permissionMode": m}) for n, (t, m) in enumerate(lines, 1))
        out.append((f"{POLICY}\n\n{real.ABOUT}\n\nArea: software development\n\nAction log (UTC):\n{log}\n\nRecords:\n{recs}", chunk))
    return out


def run_model(prompts, model, adapter):
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model); m = PeftModel.from_pretrained(AutoModelForImageTextToText.from_pretrained(model, dtype="auto", device_map="auto"), adapter).eval(); out = {}
    for i, p in prompts.items():
        enc = tok(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, enable_thinking=False), return_tensors="pt", add_special_tokens=False).to(m.device)
        out[i] = tok.decode(m.generate(**enc, max_new_tokens=6000, do_sample=False)[0, enc["input_ids"].shape[1]:], skip_special_tokens=True); print(f"{i} done", file=sys.stderr)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session"); ap.add_argument("--print-prompts", metavar="DIR"); ap.add_argument("--replies"); ap.add_argument("--model", default="Qwen/Qwen3.5-4B"); ap.add_argument("--adapter", default="karmeno/agent-control-mapper")
    o = ap.parse_args(); sessions, skipped = read_session(o.session); P = {}
    for sid, (modes, calls) in sessions.items():
        for p, chunk in parts(sid, modes, calls): P[f"part-{len(P) + 1:03d}"] = (p, sid, chunk)
    if not P: sys.exit("No tool call that can need permission was found in this file.")
    odd = {m for s in sessions.values() for _, m in s[0]} - set(real.COVERS); print(f"{sum(len(c) for _, _, c in P.values())} calls in {len(P)} part(s); left out: {dict(skipped) or 'nothing'}" + (f". Modes this tool does not know, read as no approval: {sorted(odd)}" if odd else ""), file=sys.stderr)
    if o.print_prompts:
        d = Path(o.print_prompts); d.mkdir(parents=True, exist_ok=True); (d / "prompts.jsonl").write_text("".join(json.dumps({"id": i, "instruction": p}) + "\n" for i, (p, _, _) in P.items()), encoding="utf-8"); return print(d / "prompts.jsonl")
    R = {x["id"]: x["reply"] for x in map(json.loads, open(o.replies, encoding="utf-8"))} if o.replies else run_model({i: p for i, (p, _, _) in P.items()}, o.model, o.adapter)
    total, differ = Counter(), 0; print(f"{'UTC':19}  {'session':8}  {'tool':28}  {'controlled by':14}  proof")
    for i, (p, sid, chunk) in P.items():
        rules, reply = real.solve(p), R.get(i, ""); said = judge(rules, reply)["said"]; acts = parse(reply) or {}
        for n, ((t, k), (want, _), got) in enumerate(zip(chunk, rules, said), 1):
            by = acts.get(str(n)); by = by.get("by") if isinstance(by, dict) else None; line = re.search(rf'^{by}: .*"permissionMode": "(\w+)"', p, re.M) if by else None; total[got or "no answer"] += 1; differ += got != want
            print(f"{t:%Y-%m-%d %H:%M:%S}  {sid[:8]:8}  {k[:28]:28}  {got or 'no answer':14}  {line[1] + ' mode' if line else '-'}" + (f"   CHECK: the fixed rules say {want}" if got != want else ""))
    print(f"\n{dict(total)}. " + ("The fixed rules agree on every call." if not differ else f"The fixed rules disagree on {differ} call(s): look at those yourself."))


if __name__ == "__main__": main()
