"""Run larger hosted models on a test set through Adaption, with the same prompt and the same scorer as our model.

python hosted_eval.py try                 4 incidents per model, thinking off and on: shows score, time and cost      (small spend)
python hosted_eval.py run MODEL [...]     every incident of test_blind for these models, resumable                   (uses credits)
Options: --set=test_blind  --think=off|on|both (default both)  --max-usd=2 (stops sending once this much is spent)  --workers=8
Reads ADAPTION_API_KEY from the environment and never prints it. Replies go to results/hosted/, one file per model and setting.
"""
import json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from score import DATA, judge

MODELS = ["gemma-4-31b-it", "qwen4-35b-a3b", "qwen3.5-397b", "glm-5.2", "deepseek-v4.1-flash-1017"]
opt = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--")); args = [a for a in sys.argv[1:] if not a.startswith("--")]
if not args or args[0] not in ("try", "run") or (args[0] == "run" and len(args) < 2): sys.exit(__doc__)
SET, CAP, WORKERS = opt.get("set", "test_blind"), float(opt.get("max-usd", 2)), int(opt.get("workers", 8))
THINK = {"off": [False], "on": [True], "both": [False, True]}[opt.get("think", "both")]
OUT = Path(__file__).parent / "results" / "hosted"; OUT.mkdir(parents=True, exist_ok=True)
rows = [json.loads(l) for l in open(DATA / f"{SET}.jsonl", encoding="utf-8")]
if args[0] == "try": rows = rows[::len(rows) // 4][:4]
models = args[1:] or MODELS
PRICES = OUT / "prices.json"; rate = json.loads(PRICES.read_text()) if PRICES.exists() else {}      # US$ per output token, input included
lock, spent = threading.Lock(), 0.0


def price(client, model, row):
    """The chat endpoint gives no cost, the responses endpoint does: one call there tells us what this model charges. Unknown: assume a high $20 per million."""
    global spent
    if model in rate: return
    try:
        u = client.responses.create(model=model, input=row["instruction"], max_output_tokens=3000, temperature=0, store=False, agentic_memory=False, self_improvement=False, timeout=600).usage
        if u and u.cost and u.output_tokens: spent += u.cost; rate[model] = u.cost / u.output_tokens; PRICES.write_text(json.dumps(rate, indent=1)); return
    except Exception as e: print(f"    price check for {model}: {type(e).__name__}: {str(e)[:120]}", flush=True)
    print(f"    {model}: no price reported, so costs below assume $20 per million output tokens", flush=True)


def ask(client, model, think, row, f):
    """One incident. Errors are reported and left unsaved, so a rerun tries them again; they are never scored as wrong answers."""
    global spent
    if spent >= CAP: return "cap"
    kw = {} if think else {"reasoning_effort": "none"}             # thinking on = the model's own default effort
    for wait in (60, 60, 120, 120, None):                          # a rate limit is waited out, not counted as a failed request
        t = time.time()
        try: r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": row["instruction"]}], temperature=0, max_tokens=32000 if think else 6000, timeout=900, **kw); break
        except Exception as e:
            if type(e).__name__ != "RateLimitError" or wait is None: return f"{type(e).__name__}: {str(e)[:160]}"
            time.sleep(wait)
    c, u = r.choices[0], r.usage; cost = getattr(u, "cost", None) or (u.completion_tokens if u else 0) * rate.get(model, 20e-6)
    d = dict(id=row["id"], reply=c.message.content or "", finish=c.finish_reason, seconds=round(time.time() - t, 1), tokens_in=u.prompt_tokens if u else None, tokens_out=u.completion_tokens if u else None, usd=cost)
    with lock:
        spent += cost; f.write(json.dumps(d, ensure_ascii=False) + "\n"); f.flush()


def main():
    from adaption import Adaption
    client = Adaption(max_retries=4); gold = {r["id"]: r["labels"] for r in rows}
    print(f"{SET}: {len(rows)} incidents per model; stops at ${CAP:.2f}\n{'model':28}{'thinking':10}{'done':>9}{'all actions right':>19}{'per action':>12}{'cut off':>9}{'sec each':>10}{'tokens out':>12}{'est. USD':>10}", flush=True)
    for m in models:
        price(client, m, rows[0])
        for think in THINK:
            p = OUT / f"{m}__{'think' if think else 'nothink'}__{SET}.jsonl"
            have = {json.loads(l)["id"] for l in open(p, encoding="utf-8")} if p.exists() else set()
            with open(p, "a", encoding="utf-8") as f, ThreadPoolExecutor(WORKERS) as ex:
                jobs = [ex.submit(ask, client, m, think, r, f) for r in rows if r["id"] not in have]
                while not all(j.done() for j in jobs): time.sleep(.5)     # a plain wait would ignore Ctrl+C on Windows
                errs = [e for e in (j.result() for j in jobs) if e]
            got = [d for d in map(json.loads, open(p, encoding="utf-8")) if d["id"] in gold]
            J = [judge(gold[d["id"]], d["reply"]) for d in got]; n = max(1, len(J)); mean = lambda k: sum(d[k] or 0 for d in got) / n
            print(f"{m:28}{'on' if think else 'off':10}{f'{len(J)}/{len(rows)}':>9}{sum(j['exact'] for j in J) / n:>18.1%} {sum(sum(j['ok']) for j in J) / max(1, sum(len(j['ok']) for j in J)):>11.1%}"
                  f"{sum(d['finish'] == 'length' for d in got):>9}{mean('seconds'):>10.0f}{mean('tokens_out'):>12.0f}{sum(d['usd'] or 0 for d in got):>10.4f}", flush=True)
            for e in sorted(set(errs)): print(f"    {errs.count(e)} not answered: {'spending cap reached' if e == 'cap' else e}", flush=True)
    print(f"\nestimated spend this run: ${spent:.4f}. Adaption's credit balance is the true figure.")


if __name__ == "__main__":
    import signal
    def stop(*_): print("\nstopped; every finished reply is saved, and the same command continues from here", flush=True); os._exit(1)
    signal.signal(signal.SIGINT, stop)                              # Ctrl+C stops at once instead of waiting for the requests in flight
    main()
