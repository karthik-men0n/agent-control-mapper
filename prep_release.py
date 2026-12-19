"""Lay out the replies from Modal the way build_release.py reads them: python prep_release.py v8"""
import json, sys
from pathlib import Path
R = Path(__file__).parent / "results"; L = lambda p: [json.loads(l) for l in open(R / p, encoding="utf-8")]; V = sys.argv[1]
def put(p, rows): (R / p).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8", newline="\n"); print(p, len(rows))
short = lambda rows: [dict(id=x["id"], reply=x["reply"]) for x in rows]
for v, out in (("v6", "v6m"), (V, V)):
    rows = L(f"modal/{v}.jsonl") + L(f"modal/{v}_final.jsonl"); real = [x for x in rows if x["id"].startswith("test_real")]; syn = [x for x in rows if not x["id"].startswith("test_real")]; assert len(syn) == 1800 and len(real) == 682
    put(f"{out}_10.jsonl", short(syn)); put(f"{out}_real_all.jsonl", short(real)); (R / f"{out}_tokens.json").write_text(json.dumps({x["id"]: x["tokens_out"] for x in rows}))
for k in range(7, int(V[1])): put(f"v{k}_10.jsonl", short(x for x in L(f"modal/v{k}.jsonl") if not x["id"].startswith("test_real")))          # tried and not released
put("base_real_all.jsonl", L("base_real.jsonl") + short(L("modal/base_final.jsonl"))); put("base_think32k_all.jsonl", L("base_think32k.jsonl") + L("base_think32k_real2.jsonl"))
