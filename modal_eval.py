"""Score a trained version on Modal with vLLM: greedy, thinking off, same prompts as evaluate.py. The adapter is merged into the base model first.

VERSION=v7 modal run modal_eval.py            development sets: ten synthetic tests and the first real-session test -> results/modal/v7.jsonl
VERSION=base modal run modal_eval.py --final  the base model without an adapter; VERSION=mix50 blends versions 6 and 7 half and half
VERSION=v7 modal run modal_eval.py --final    test_real2_* only, once, for the final choice                        -> results/modal/v7_final.jsonl
Only incident IDs, prompts and the adapter are sent. Finished replies are kept.
"""
import json, os, time
from pathlib import Path
import modal

VERSION = os.environ.get("VERSION", "v7"); HERE = Path(__file__).parent; SHARDS = 3
DEV = ("test_seen", "test_unseen", "test_pairs", "test_reworded", "test_fresh", "test_formats", "test_lang", "test_large", "test_blind", "test_blind2", "test_real_plain", "test_real_raw"); FINAL = ("test_real2_plain", "test_real2_raw")
image = (modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12").entrypoint([])
         .uv_pip_install("vllm==0.35.0").env({"HF_XET_HIGH_PERFORMANCE": "1"}).uv_pip_install("peft"))
MIX = VERSION.startswith("mix")                                     # mix50 = 50% of version 6's change to the base model plus 50% of version 7's
image = image.env({"VERSION": VERSION})
if modal.is_local() and VERSION != "base":
    for v, where in ((("v6", "/adapter"), ("v7", "/adapter2")) if MIX else ((VERSION, "/adapter"),)): image = image.add_local_dir(HERE / f"best-checkpoint-{v}", where)
app = modal.App(f"score-{VERSION}", image=image); cache = modal.Volume.from_name("thinking-baseline-cache", create_if_missing=True)


def merge():
    """Fold the adapter into the base model, so that vLLM can load it like any other model."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor
    m = PeftModel.from_pretrained(AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-4B", dtype="auto", device_map="cuda"), "/adapter"); B = [p for n, p in m.named_parameters() if "lora_B" in n]
    assert B and all(bool(p.detach().abs().sum() > 0) for p in B), "the adapter did not load fully"
    if os.path.exists("/adapter2"):                                 # exact weighted sum of the two changes, as one adapter of rank 32
        w = int(VERSION[3:]) / 100; m.load_adapter("/adapter2", adapter_name="second"); m.add_weighted_adapter(["default", "second"], [w, 1 - w], "mix", combination_type="cat"); m.set_adapter("mix")
    m = m.merge_and_unload(); m.save_pretrained("/tmp/merged"); AutoProcessor.from_pretrained("Qwen/Qwen3.5-4B").save_pretrained("/tmp/merged"); n = len(B); del m, B; torch.cuda.empty_cache(); return n


@app.function(gpu="H100", timeout=25 * 60, volumes={"/root/.cache/huggingface": cache}, max_containers=SHARDS, retries=0)
def infer(rows):
    t = time.time(); trained = os.path.exists("/adapter"); layers = 0
    if trained: layers = merge()
    from vllm import LLM, SamplingParams
    llm = LLM(model="/tmp/merged" if trained else "Qwen/Qwen3.5-4B", max_model_len=16384, language_model_only=True, gpu_memory_utilization=0.85); ready = time.time()
    outs = llm.chat([[{"role": "user", "content": p}] for _, p in rows], SamplingParams(temperature=0, max_tokens=6000), chat_template_kwargs={"enable_thinking": False})
    print(f"{len(rows)} replies: {layers} adapter layers merged, loading {ready - t:.0f} s, writing {time.time() - ready:.0f} s")
    return [dict(id=i, reply=o.outputs[0].text, finish=o.outputs[0].finish_reason, tokens_out=len(o.outputs[0].token_ids)) for (i, _), o in zip(rows, outs)]


@app.local_entrypoint()
def main(final: bool = False):
    rows = [(x["id"], x["instruction"]) for s in (FINAL if final else DEV) for x in map(json.loads, open(HERE / "data" / f"{s}.jsonl", encoding="utf-8"))]; out = HERE / "results" / "modal" / f"{VERSION}{'_final' if final else ''}.jsonl"; out.parent.mkdir(exist_ok=True)
    done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")} if out.exists() else set(); todo = [r for r in rows if r[0] not in done]; parts = [p for p in (todo[k::SHARDS] for k in range(SHARDS)) if p]; print(f"{VERSION}: {len(done)} already done, {len(todo)} to go")
    with open(out, "a", encoding="utf-8", newline="\n") as f:
        for got in infer.map(parts, order_outputs=False, return_exceptions=True):
            if isinstance(got, BaseException): print("a part failed:", type(got).__name__, str(got)[:400]); continue
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in got); f.flush(); done |= {x["id"] for x in got}; print(f"{len(done)}/{len(rows)}")
    print("ALL DONE" if len(done) == len(rows) else "NOT FINISHED: run the same command again")
