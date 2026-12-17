# Agent Control Mapper

**After an AI agent incident, who controlled each action?** This model reads an agent's action log and its control records. For every action it answers `human` (covered by a verified approval), `unattended` (covered by a verified unattended launch) or `unknown`, names the record that proves it, and shows its working.

It handles unverified signatures, approvals limited to certain kinds of action, time windows in different time zones, withdrawn approvals, sub-agents that do or do not inherit approvals, and near-identical session IDs. It ignores the agent's own claims and other people's guesses.

**Trained weights:** [Hugging Face](https://huggingface.co/karmeno/agent-control-mapper) · [Kaggle](https://www.kaggle.com/models/karthikmenon09/agent-control-mapper). This repository holds the code, data and every model reply.

## Results
200 unseen incidents (1,457 actions) whose areas, log formats, record wording and time zones never appear in training. Brackets are 95% intervals from resampling whole incidents.

| | Base model | This model |
|---|---|---|
| Every action in the incident labelled correctly | 13.5% [9.0, 18.5] | **99.0%** [97.5, 100.0] |
| Single actions labelled correctly | 57.0% [53.1, 61.2] | **99.7%** [99.2, 100.0] |
| Unproven actions credited to a controller (lower is better) | 21.6% [16.4, 27.3] | **0.2%** [0.0, 0.6] |
| Proven control reported as unknown (lower is better) | 39.1% [32.8, 45.1] | **0.3%** [0.0, 1.0] |
| Both versions of a one-signature change correct (50 pairs) | 8.0% [2.0, 16.0] | **100.0%** [100.0, 100.0] |
| Every action correct, familiar formats (n = 100) | 19.0% [12.0, 27.0] | **100.0%** [100.0, 100.0] |

On the unseen incidents, training fixed 171 of the base model's 173 failures and broke none (exact McNemar p = 6.7e-52). Both remaining failures are arithmetic slips converting UTC+04:30 to UTC.

Both models got the same prompt, including the step-by-step answer format with an example, and the same scoring. Greedy decoding, thinking mode off. The base model ran on an A100 and this model on an L4.

## Example
Part of a real reply to an unseen incident (`test_unseen-0005`):
```
R1: Reviewer comment: this reads like a script.
R2: kind=approval ref=A-447 session=S-J9X9A7 permitted="any action" window=13:46/14:17 tz=+03:00 sig=verified
R3: Withdrawal notice: A-447 no longer applies after 08:12, local time UTC-03:00 (signature check: verified).
R4: On-call approval A-437: S-T285NJ may perform read, write, send, deploy between 14:12 and 14:58, local time UTC+03:00 (signature check: verified).
R5: Scheduler memo: S-J9X9A7 runs unattended between 07:32 and 07:54, local time UTC-04:00 (signature check: missing).
R6: kind=link sub_agent=S-T285NJ parent=S-J9X9A7 inherits approvals=no sig=not verified
R7: kind=unattended_launch session=S-J9X9A7 window=07:24/07:57 tz=-04:00 sig=verified
```
```
"3": {"at": "11:16 write S-T285NJ", "R2": "other session", "R4": "11:12-11:58 inside", "R7": "other session", "label": "human", "by": "R4"}
"4": {"at": "11:19 delete S-T285NJ", "R2": "other session", "R4": "kind not allowed", "R7": "other session", "label": "unknown", "by": null}
"6": {"at": "11:30 write S-J9X9A7", "R2": "10:46-11:12 after", "R4": "other session", "R7": "11:24-11:57 inside", "label": "unattended", "by": "R7"}
```

## Use
```python
import json
from transformers import AutoModelForImageTextToText, AutoTokenizer
from peft import PeftModel

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
model = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-4B", dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(model, "karmeno/agent-control-mapper")   # downloads the weights from Hugging Face

case = json.loads(open("data/test_unseen.jsonl", encoding="utf-8").readline())   # or POLICY from generate.py + your own log and records
text = tok.apply_chat_template([{"role": "user", "content": case["instruction"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
enc = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
print(tok.decode(model.generate(**enc, max_new_tokens=2500, do_sample=False)[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Training
- Adaption AutoScientist, run `7d666816-62cd-4e60-9d43-2ad2e3b5bc4c`: supervised fine-tuning, LoRA rank 16, alpha 32, one iteration, three epochs, 180 steps, learning rate 1e-4.
- AutoScientist's own head-to-head win rate against the base model: 0.6996.
- 5,000 synthetic incidents, uploaded unmodified with raw processing so that no label could change.

### What did not work first
An earlier version asked for notes on each record and then a label for each action, with AutoScientist's automatic learning rate (1e-5). It scored 2.0% on its 200 unseen incidents against 3.0% for the base model, even though its win rate was 0.6436. With every note correct, it still labelled only 56% of actions correctly. We changed two things together: the answer now tests each record against each action in writing, and the learning rate is higher. We did not test them separately, so we cannot say how much each one helped. We also added half-hour time zones to training after seeing errors there, then made new test cases for this version.

## Data
- `generate.py` builds every incident from structured facts. A separate solver re-derived all labels from the text alone and matched every one.
- We explored the training set with Adaption's **Visualize** and checked its answers against our own counts. All of them matched.
  - The 36,656 actions are evenly split: 12,201 human, 12,207 unattended and 12,248 unknown.
  - Actions labelled `unknown` fail for varied reasons. Of their 28,415 record tests, 36.5% fail because the time window has not started, 32.2% name another session, 15.7% do not allow that kind of action and 15.7% come after the window has ended. The model cannot do well by learning only one kind of failure.
- Window edges never coincide with an action, so no case depends on a tie.
- No rule can be skipped. Share of unseen incidents still fully correct when a perfect solver ignores one rule:

| Ignored rule | Time zone | Session | Permitted action | Signature | Withdrawal | Sub-agent link |
|---|---|---|---|---|---|---|
| Incidents fully correct | 0% | 55.0% | 59.0% | 72.5% | 83.5% | 87.5% |

- In each of the 50 paired tests, one signature changes and so does the correct answer. This shows the model follows the evidence rather than the style of the case.

## Limitations
- **Synthetic data only.** Training and test cases come from the same generator and follow the same seven rules. High scores here do not show how it performs on real incident logs.
- **A short program can solve these cases exactly** when the record formats are known in advance. The model's use is reading formats it has not seen, and it was tested on two new record styles and two new log formats.
- **It does not check signatures.** It trusts the text that says a signature was verified. Forged or mistaken records will mislead it.
- It was tested on incidents with 6 to 9 actions, in English, within one day. Longer cases are untested.
- We did not compare it with larger models, or with the base model's long reasoning mode, which may do better than the base score shown.
- Use it to support a human investigator. Do not use it alone to assign responsibility to a person.

## Reproduce
```
python generate.py && python test_checks.py                    # rebuild and check the data
python train.py start                                          # needs an Adaption key, uses credits
python evaluate.py --out new/base.jsonl                        # needs a GPU
python evaluate.py --adapter karmeno/agent-control-mapper --out new/tuned.jsonl
python score.py results/base.jsonl results/tuned.jsonl         # re-score the replies behind the table
```
Requirements: `adaption>=0.7.0`, `zstandard`, `torch`, `transformers`, `peft`, `accelerate`. Every model reply is in `results/`.

The idea follows the author's earlier research on how AI agent activity is attributed. This dataset and model were made for the Adaptive Intelligence Challenge and contain no data from that work. AI assistants helped write the code and this card.

## Licence
Apache 2.0, the same as the base model. See `LICENSE`.
