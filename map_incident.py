"""Map one incident: who controlled each action, which record proves it, and whether a person should check the answer.

python map_incident.py --log actions.log --records records.txt                        needs a GPU; downloads the model
python map_incident.py --log actions.log --records records.txt --json report.json     also save the full answer

actions.log    one action per line, in UTC, with a time (HH:MM:SS), a session ID (S-XXXXXX) and one of: read, write, send, delete, export, deploy
records.txt    one approval, withdrawal, unattended launch, sub-agent link or comment per line, in any wording

To run the model elsewhere: --print-prompt writes the prompt to send, and --reply FILE reads the model's answer back in.
"""
import argparse, json, sys
from pathlib import Path
from generate import POLICY
from verify_reply import answer, read_log, verify


def build(log, records):
    strip = lambda t: [l.rstrip() for l in t.splitlines() if l.strip()]
    log, records = strip(log), strip(records); acts = read_log("\n".join(log))
    if not acts: sys.exit("No action found in the log. Each line needs a time (HH:MM:SS), a session ID such as S-AB12CD and a kind of action.")
    if len(acts) < len(log): print(f"note: {len(log) - len(acts)} of {len(log)} log lines are not actions (for example a header)", file=sys.stderr)
    return f"{POLICY}\n\nArea: operations\n\nAction log (UTC):\n" + "\n".join(log) + "\n\nRecords:\n" + "\n".join(f"R{i}: {r}" for i, r in enumerate(records, 1)), acts


def generate_reply(prompt, model, adapter, max_new):
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model); m = PeftModel.from_pretrained(AutoModelForImageTextToText.from_pretrained(model, dtype="auto", device_map="auto"), adapter).eval()
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to(m.device)
    return tok.decode(m.generate(**enc, max_new_tokens=max_new, do_sample=False)[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True); ap.add_argument("--records", required=True); ap.add_argument("--json"); ap.add_argument("--reply"); ap.add_argument("--print-prompt", action="store_true")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B"); ap.add_argument("--adapter", default="karmeno/agent-control-mapper"); ap.add_argument("--max-new", type=int, default=6000)
    o = ap.parse_args(); read = lambda p: Path(p).read_text(encoding="utf-8")
    prompt, acts = build(read(o.log), read(o.records))
    if o.print_prompt: return print(prompt)
    reply = read(o.reply) if o.reply else generate_reply(prompt, o.model, o.adapter, o.max_new)
    problems = list(dict.fromkeys(verify(prompt, reply))); d = answer(reply.split("</think>")[-1]) or {"actions": {}}
    print(f"{'#':>3}  {'UTC':8}  {'session':8}  {'action':7}  {'controlled by':14}  proof")
    for i, (t, k, s) in enumerate(acts, 1):
        v = d["actions"].get(str(i)); v = v if isinstance(v, dict) else {}
        print(f"{i:>3}  {t // 3600:02}:{t // 60 % 60:02}:{t % 60:02}  {s:8}  {k:7}  {str(v.get('label', 'no answer')):14}  {v.get('by') or '-'}")
    print("\nThe working passed every automatic check. The checks cannot see a record the model misread." if not problems else "\nSEND TO A PERSON. Problems in the working:")
    for where, what in problems: print(f"  {'action ' + where if where.isdigit() else where}: {what}")
    if o.json: Path(o.json).write_text(json.dumps(dict(needs_review=bool(problems), problems=problems, answer=d), indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__": main()
