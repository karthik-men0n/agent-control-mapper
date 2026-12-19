"""Generate replies on a GPU (Colab or Kaggle). Base model first, then the trained adapter, with identical settings.

python evaluate.py --out results/base.jsonl
python evaluate.py --adapter best-checkpoint --out results/tuned.jsonl
"""
import argparse, json
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
from score import DATA, REAL, SETS

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3.5-4B"); ap.add_argument("--adapter"); ap.add_argument("--out", required=True)
ap.add_argument("--batch", type=int, default=16); ap.add_argument("--think", action="store_true", help="let the model reason first (base model only)"); ap.add_argument("--limit", type=int, help="quick smoke test only"); ap.add_argument("--max-new", type=int, help="reply length limit in tokens (default 2500, or 6000 with --think); test_large needs 6000"); ap.add_argument("--sets", nargs="+", default=SETS, choices=SETS + REAL)
o = ap.parse_args()

tok = AutoTokenizer.from_pretrained(o.model, padding_side="left")
if tok.pad_token is None: tok.pad_token = tok.eos_token


def load():
    err = None
    for cls in (AutoModelForImageTextToText, AutoModelForCausalLM):
        try:
            m = cls.from_pretrained(o.model, dtype="auto", device_map="auto")
            if o.adapter:
                from peft import PeftModel
                m = PeftModel.from_pretrained(m, o.adapter)
                b = [p for n, p in m.named_parameters() if "lora_B" in n]
                live = sum(bool(p.detach().abs().sum() > 0) for p in b)
                print(f"{cls.__name__}: {live}/{len(b)} adapter layers loaded")
                # Mismatched layer names leave lora_B at zero, which would silently test the base model again.
                if not b or live < len(b): raise RuntimeError("adapter did not load fully")
            return m.eval()
        except Exception as e: err = e; print(f"{cls.__name__} failed: {e}")
    raise SystemExit(f"could not load model: {err}")


model = load()
rows = [x for s in o.sets for x in map(json.loads, open(DATA / f"{s}.jsonl", encoding="utf-8"))]
if o.limit: rows = rows[::max(1, len(rows) // o.limit)][:o.limit]
Path(o.out).parent.mkdir(parents=True, exist_ok=True)
done = {}                                          # resume: keep finished replies if a previous run was cut off
if Path(o.out).exists():
    for line in open(o.out, encoding="utf-8"):
        try: d = json.loads(line); done[d["id"]] = line.rstrip("\n") + "\n"
        except json.JSONDecodeError: pass
    rows = [x for x in rows if x["id"] not in done]; print(f"resuming: {len(done)} replies already saved, {len(rows)} to go")
with open(o.out, "w", encoding="utf-8") as f, torch.inference_mode():
    f.writelines(done.values()); f.flush()
    for k in range(0, len(rows), o.batch):
        part = rows[k:k + o.batch]
        text = [tok.apply_chat_template([{"role": "user", "content": x["instruction"]}], tokenize=False,
                                        add_generation_prompt=True, enable_thinking=o.think) for x in part]
        enc = tok(text, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        out = model.generate(**enc, max_new_tokens=o.max_new or (6000 if o.think else 2500), do_sample=False, pad_token_id=tok.pad_token_id)
        for x, t in zip(part, tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
            f.write(json.dumps({"id": x["id"], "reply": t}) + "\n")
        f.flush(); print(f"{min(k + o.batch, len(rows))}/{len(rows)}", flush=True)
