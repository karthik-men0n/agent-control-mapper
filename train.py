"""Train on Adaption AutoScientist. Reads ADAPTION_API_KEY from the environment and never prints it.

python train.py models      list models you can train (no training)
python train.py start       upload data/train_upload.csv and start one training run (uses credits)
python train.py status      show progress
python train.py wait        check every minute, then download when finished
python train.py download    save best-checkpoint.tgz and unpack it
"""
import json, os, sys, tarfile, time
from pathlib import Path
from adaption import Adaption

os.chdir(Path(__file__).resolve().parent)  # works from any folder
MODEL, STATE = "Qwen/Qwen3.5-4B", Path("run.json")
client = Adaption(); cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
state = json.loads(STATE.read_text()) if STATE.exists() else {}
def save(**k): state.update(k); STATE.write_text(json.dumps(state, indent=1))

if cmd == "models":
    for m in client.autoscientist.list_models().models: print(m.id, m.api_model_size, m.methods, m.training_types)
elif cmd == "start":
    if "run_id" in state: sys.exit(f"Run {state['run_id']} already started. Use: python train.py status")
    if "dataset_id" not in state:
        d = client.datasets.upload_file("data/train_upload.csv", processing_mode="raw",
                                        column_mapping={"prompt": "instruction", "completion": "response"})
        save(dataset_id=d.dataset_id)
    while True:
        s = client.datasets.get_status(state["dataset_id"])
        if s.status == "failed": sys.exit(f"Upload failed: {s.error_data}")
        if s.row_count is not None: break
        time.sleep(5)
    print("rows imported:", s.row_count)
    if s.row_count != 5000: sys.exit("Expected 5000 rows; stopping before any training is started.")
    # One iteration keeps the run short. The automatic learning rate (1e-5) barely trained the previous version, so it is set here.
    run = client.autoscientist.create(dataset_id=state["dataset_id"], model=MODEL, training_method="instruction", max_iterations=1,
                                      hyperparams={"n_epochs": 3, "learning_rate": 1e-4, "train_on_inputs": False}, idempotency_key=f"control-mapper-v3-{state['dataset_id']}")
    save(run_id=run.id, started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())); print("started", run.id, run.status)
elif cmd in ("status", "wait", "download"):
    if "run_id" not in state: sys.exit("No run yet. Use: python train.py start")
    run = client.autoscientist.get(state["run_id"])
    while cmd == "wait" and run.status in ("pending", "running"):
        print(time.strftime("%H:%M UTC", time.gmtime()), run.status, flush=True); time.sleep(60)
        try: run = client.autoscientist.get(state["run_id"])
        except Exception as e: print("check failed, retrying:", type(e).__name__, flush=True)
    print(run.status, "| iterations", run.iterations_completed, "/", run.max_iterations, "| win rate", run.best_win_rate, "| started", state["started_utc"])
    if run.status == "failed": print("error:", run.error)
    if cmd in ("wait", "download"):
        if run.status != "succeeded" or not run.download_available: sys.exit("Not ready to download yet.")
        with client.autoscientist.with_streaming_response.download(run.id) as r: r.stream_to_file("best-checkpoint.tgz")
        out = Path("best-checkpoint"); out.mkdir(exist_ok=True)
        import zstandard  # the archive is Zstandard-compressed despite the .tgz name
        root = out.resolve()
        with open("best-checkpoint.tgz", "rb") as raw, zstandard.ZstdDecompressor().stream_reader(raw) as z, tarfile.open(fileobj=z, mode="r|") as t:
            for m in t:
                if not (m.isfile() or m.isdir()) or not (root / m.name).resolve().is_relative_to(root): sys.exit(f"Unsafe path in archive: {m.name}")
                t.extract(m, out)
        print("unpacked:", sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file()))
else: sys.exit(__doc__)
