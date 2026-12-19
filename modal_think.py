"""The base model with thinking on, with the settings its makers recommend and as much room as the larger models had. Runs on Modal.

modal run modal_think.py --smoke     2 incidents, short replies: proves the setup works (results are not kept)
modal run modal_think.py             all ten synthetic tests and the real-session tests, 2,150 replies -> results/base_think32k.jsonl

modal run modal_think.py --fresh     the second real-session test (test_real2_*) -> results/base_think32k_real2.jsonl

Fixed before the run: one sampled reply per incident, seed 0, reported whatever the score. An unfinished or unreadable reply counts as wrong, as for every model.
Only incident IDs and prompts are sent, never the answers. Finished replies are kept, so a rerun only does what is missing.
Cost limit: 8 GPUs x 30 minutes at most per run.
"""
import json, time
from pathlib import Path
import modal

MODEL = "Qwen/Qwen3.5-4B"
SAMPLING = dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0, max_tokens=32000, seed=0)     # model card, "thinking mode for general tasks"
HERE = Path(__file__).parent; SHARDS = 8; SETS = ("test_blind2", "test_real_plain", "test_real_raw",       # run first
                                                         "test_seen", "test_unseen", "test_pairs", "test_reworded", "test_fresh", "test_formats", "test_lang", "test_large", "test_blind")

image = (modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12").entrypoint([])
         .uv_pip_install("vllm==0.35.0").env({"HF_XET_HIGH_PERFORMANCE": "1"}))
app = modal.App("thinking-baseline", image=image)
cache = modal.Volume.from_name("thinking-baseline-cache", create_if_missing=True)


@app.function(gpu="H100", timeout=30 * 60, volumes={"/root/.cache/huggingface": cache}, max_containers=SHARDS, retries=0)
def think(rows, max_tokens):
    from vllm import LLM, SamplingParams
    t = time.time(); llm = LLM(model=MODEL, max_model_len=40960, language_model_only=True, gpu_memory_utilization=0.92); ready = time.time()
    outs = llm.chat([[{"role": "user", "content": p}] for _, p in rows], SamplingParams(**{**SAMPLING, "max_tokens": max_tokens}), chat_template_kwargs={"enable_thinking": True})
    print(f"{len(rows)} replies: loading {ready - t:.0f} s, writing {time.time() - ready:.0f} s")
    return [dict(id=i, reply=o.outputs[0].text, finish=o.outputs[0].finish_reason, tokens_in=len(o.prompt_token_ids), tokens_out=len(o.outputs[0].token_ids)) for (i, _), o in zip(rows, outs)]


def run(call, rows, out, max_tokens, shards):
    """Send what is missing in `shards` parts; write each part as soon as it comes back."""
    done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")} if out.exists() else set(); todo = [r for r in rows if r[0] not in done]
    parts = [p for p in (todo[k::shards] for k in range(shards)) if p]; print(f"{len(done)} already done, {len(todo)} to go in {len(parts)} parts")
    with open(out, "a", encoding="utf-8", newline="\n") as f:
        for got in call(parts, max_tokens):
            if isinstance(got, BaseException): print("a part failed:", type(got).__name__, str(got)[:300]); continue
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in got); f.flush(); done |= {x["id"] for x in got}; print(f"{len(done)}/{len(rows)} | finished thinking: {sum('</think>' in x['reply'] for x in got)} of {len(got)}")
    print("ALL DONE" if len(done) == len(rows) else "NOT FINISHED: run the same command again")


@app.local_entrypoint()
def main(smoke: bool = False, fresh: bool = False):
    rows = [(x["id"], x["instruction"]) for s in (("test_real2_plain", "test_real2_raw") if fresh else SETS) for x in map(json.loads, open(HERE / "data" / f"{s}.jsonl", encoding="utf-8"))]
    call = lambda parts, n: think.map(parts, kwargs={"max_tokens": n}, order_outputs=False, return_exceptions=True)
    if smoke:
        for x in think.remote([rows[0], rows[-1]], 1500): print(x["id"], x["finish"], x["tokens_in"], "in", x["tokens_out"], "out |", x["reply"][:200].replace("\n", " "))
        print("SMOKE TEST OK"); return
    run(call, rows, HERE / "results" / ("base_think32k_real2.jsonl" if fresh else "base_think32k.jsonl"), SAMPLING["max_tokens"], 4 if fresh else SHARDS)
