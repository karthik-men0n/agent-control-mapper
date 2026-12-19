# Agent Control Mapper

**After an AI agent incident, who controlled each action?** Give this model an agent's action log and its control records. For every action it answers `human` (covered by a verified approval), `unattended` (covered by a verified unattended launch) or `unknown`, names the record that proves it, and shows its working. Ordinary code then checks that working and sends doubtful answers to a person.

On a blind test of 200 incidents, in wording it had never seen, it labelled every action correctly in **82.0%** of them. The base model managed 6.5% when it answered directly, as this model does. With thinking on it did less well than this model (72.5%), and it wrote about 16 times as much text to get there. On the other nine synthetic tests this model got 98.6% of incidents fully right, against 85.7% for the base model with thinking on.

On 166 incidents from real Claude Code sessions, set aside before this version was trained, it got **99.4%** fully right from the raw log lines (version 6: 23.5%; base model: 44.0%, or 95.8% with thinking on). With the settings written as sentences it got **98.2%** (base model: 50.6%, or 98.2% with thinking on). [Details below](#on-real-coding-agent-sessions).

**Use this model** when there are many or long incidents to read, or little computing power. **Use the base model with thinking on** when you can wait and the records are of a kind this card does not describe.

[**See the demo**](https://huggingface.co/spaces/karmeno/agent-control-mapper) · [Hugging Face](https://huggingface.co/karmeno/agent-control-mapper) · [Kaggle](https://www.kaggle.com/models/karthikmenon09/agent-control-mapper) · [Dataset](https://huggingface.co/datasets/karmeno/agent-control-incidents)

## What it is for
When several agents share one system, the log says what happened but not who was in control. The answer is spread over approvals, withdrawals, launch records and sub-agent links, each written by a different tool in its own words and time zone. An investigator has to match all of them to every action. This model does that first pass, and it answers `unknown` when nothing proves control.

It handles unverified signatures, approvals limited to certain kinds of action, time windows in different time zones, withdrawn approvals, sub-agents that do or do not inherit approvals, and near-identical session IDs. It ignores the agent's own claims and other people's guesses.

## Results
![Share of incidents with every action labelled correctly, by test and model. The tables below give the same numbers.](results_chart.png)

Share of incidents with **every** action labelled correctly. Brackets are 95% intervals from resampling whole incidents.

| Test | Incidents | Base model, thinking off | Base model, thinking on | This model |
|---|---|---|---|---|
| Blind test: new incidents in a fifth wording, locked before version 6's data was written | 200 | 6.5% [3.5, 10.0] | 72.5% [66.0, 78.0] | **82.0% [76.5, 87.0]** |
| A fourth wording, locked before version 5's data was written; its mistakes shaped version 6 | 200 | 4.5% [2.0, 7.5] | 78.0% [72.0, 83.5] | **97.5% [95.0, 99.5]** |
| New areas, log formats and record wording | 200 | 13.5% [9.0, 18.5] | 94.0% [90.5, 97.0] | **100.0% [100.0, 100.0]** |
| The same incidents in a second wording | 200 | 13.0% [8.5, 18.0] | 86.5% [81.5, 91.0] | **97.5% [95.5, 99.5]** |
| A third wording: chat, terse and story styles | 200 | 7.0% [3.5, 11.0] | 93.0% [89.0, 96.5] | **97.5% [95.5, 99.5]** |
| Cloud audit logs, web-server logs, emails and chat exports | 200 | 15.0% [10.5, 20.0] | 77.5% [72.0, 83.5] | **99.5% [98.5, 100.0]** |
| Records in Hindi, Spanish and German | 200 | 15.0% [10.0, 20.0] | 91.5% [87.5, 95.0] | **98.5% [96.5, 100.0]** |
| Long incidents: 10 to 30 actions, up to three sub-agents | 200 | 1.0% [0.0, 2.5] | 70.0% [63.5, 76.0] | **98.5% [96.5, 100.0]** |
| Familiar formats | 100 | 19.0% [12.0, 27.0] | 94.0% [89.0, 98.0] | **100.0% [100.0, 100.0]** |
| One-signature pairs, each case | 100 | 23.0% [15.0, 31.0] | 96.0% [92.0, 99.0] | **100.0% [100.0, 100.0]** |

Across these 10 synthetic tests, training fixed 1,552 incidents that the base model got wrong with thinking off, and broke 3. The gain is significant on each of them (largest exact McNemar p = 1e-23).

Against the base model with thinking on, this model is significantly better on 8 of the 10 tests (exact McNemar p < 0.05), or 6 after correcting for 10 comparisons. There is no significant difference on the other 2.

| All ten synthetic tests together (1,800 incidents, 15,490 actions) | Base model, thinking off | Base model, thinking on | This model |
|---|---|---|---|
| Single actions labelled correctly | 57.6% [56.3, 58.9] | 94.7% [93.9, 95.5] | **98.9% [98.6, 99.2]** |
| Unproven actions credited to a controller (lower is better) | 21.3% [19.5, 23.1] | 1.4% [1.0, 2.0] | **0.3% [0.1, 0.5]** |
| Proven control reported as unknown (lower is better) | 40.7% [38.7, 42.8] | 4.7% [3.8, 5.6] | **0.7% [0.4, 1.0]** |

Every column uses the same prompt, including the answer format with an example, and the same scoring. This model and the base model with thinking off used greedy decoding. The thinking run is [described below](#against-its-own-base-model-with-thinking-on).

### By language and length
| Slice | Incidents | Base model, thinking off | Base model, thinking on | This model |
|---|---|---|---|---|
| Hindi records | 67 | 16.4% [9.0, 25.4] | 95.5% [89.6, 100.0] | 97.0% [92.5, 100.0] |
| Spanish records | 67 | 14.9% [6.0, 23.9] | 92.5% [85.1, 98.5] | 100.0% [100.0, 100.0] |
| German records | 66 | 13.6% [6.1, 22.7] | 86.4% [77.3, 93.9] | 98.5% [95.5, 100.0] |
| 10 to 14 actions | 50 | 0.0% [0.0, 0.0] | 80.0% [68.0, 90.0] | 100.0% [100.0, 100.0] |
| 15 to 19 actions | 50 | 0.0% [0.0, 0.0] | 68.0% [54.0, 80.0] | 98.0% [94.0, 100.0] |
| 20 to 24 actions | 50 | 4.0% [0.0, 10.0] | 70.0% [58.0, 82.0] | 98.0% [94.0, 100.0] |
| 25 to 30 actions | 50 | 0.0% [0.0, 0.0] | 62.0% [48.0, 74.0] | 98.0% [94.0, 100.0] |

The model does not tire on long logs: on the long incidents its accuracy on single actions stays between 98.0% and 99.8% from the first five actions to the last.

### On real coding-agent sessions
These incidents are cut from public Claude Code session files: 332 from SWE-chat and 9 from Trace Commons. The actions, times, sessions and permission modes are real. The question is ours, and so is the reading of each mode: `acceptEdits` approves file edits, `bypassPermissions` is an unattended run, and `default` and `plan` approve nothing in advance. Every incident appears in two forms with the same right answers: the modes written as sentences with a start and an end, or the raw lines as they are in the file.

- **First set (175 incidents).** Version 6 failed on its raw lines: it took 160 of 165 `default` lines for an approval of any action, although the prompt says they are none, and it gave open-ended modes made-up end times. Versions 7 and 8 were trained to fix this, so this set is no longer blind.
- **Second set (166 incidents, 1,616 actions).** Other sessions, each with at least one call that the user refused. Refused calls never ran, so they are left out. This set was locked before version 7's training data was written and scored once.

| Every action right | Base model, thinking off | Base model, thinking on | Version 6 | This model |
|---|---|---|---|---|
| **Second set, raw lines** | 44.0% [36.7, 51.8] | 95.8% [92.8, 98.2] | 23.5% [17.5, 30.1] | **99.4% [98.2, 100.0]** |
| Second set, as sentences | 50.6% [43.4, 58.4] | 98.2% [95.8, 100.0] | 95.8% [92.8, 98.2] | **98.2% [95.8, 100.0]** |
| First set, raw lines | 47.4% [40.6, 54.9] | 96.0% [92.6, 98.9] | 16.0% [10.9, 21.7] | **100.0% [100.0, 100.0]** |
| First set, as sentences | 59.4% [52.0, 66.9] | 97.1% [94.3, 99.4] | 97.7% [95.4, 99.4] | **100.0% [100.0, 100.0]** |

| Second set, raw lines, by action | Base model, thinking off | Base model, thinking on | Version 6 | This model |
|---|---|---|---|---|
| Single actions right | 80.1% [76.2, 83.9] | 99.3% [98.6, 99.8] | 65.7% [61.3, 70.1] | **99.5% [98.5, 100.0]** |
| Unproven actions credited to a controller (lower is better) | 18.4% [13.7, 23.4] | 0.7% [0.1, 1.6] | 36.2% [30.3, 42.2] | **0.0% [0.0, 0.0]** |
| Proven control reported as unknown (lower is better) | 22.1% [15.7, 29.2] | 0.4% [0.0, 1.2] | 29.2% [21.8, 37.2] | **1.8% [0.0, 5.5]** |

On the raw lines of the second set, version 8 fixed 126 incidents that version 6 got wrong and broke 0 (exact McNemar p = 2e-38). It is better than the base model with thinking off (p = 9.6e-27) and not significantly different from the base model with thinking on (p = 0.07). Over the first set it now takes 0 of 165 `default` lines for proof of control.

The checker does not know these tools or record forms, so it sends every one of these answers to a person. These tests have limits: no failed signatures or time zones, few sessions running side by side, and only sessions with a change of mode. A short program that knows the format can solve them.

### Why version 8
We fixed the release rule before writing any training data for version 7: a new version replaces version 6 only if it gets significantly more raw-line incidents of the second real set fully right and is not significantly worse on any other test. Version 7 read raw lines well but was significantly worse on the blind test, so we did not release it. A blend of the weights of versions 6 and 7 failed the same way. Version 8 met the rule. Share of incidents with every action right:

| Test | Version 6 | Version 7 (not released) | Version 8 | 8 against 6: fixed / broke | Exact McNemar p |
|---|---|---|---|---|---|
| Real sessions, second set, raw lines | 23.5% | not run | 99.4% | 126 / 0 | 2.4e-38 |
| Real sessions, second set, as sentences | 95.8% | not run | 98.2% | 5 / 1 | 0.22 |
| Real sessions, first set, raw lines (studied) | 16.0% | 100.0% | 100.0% | 147 / 0 | 1.1e-44 |
| Real sessions, first set, as sentences (studied) | 97.7% | 100.0% | 100.0% | 4 / 0 | 0.12 |
| Blind test: new incidents in a fifth wording, locked before version 6's data was written | 74.0% | 65.5% | 82.0% | 22 / 6 | 0.0037 |
| A fourth wording, locked before version 5's data was written; its mistakes shaped version 6 | 97.5% | 94.5% | 97.5% | 2 / 2 | 1 |
| New areas, log formats and record wording | 99.0% | 100.0% | 100.0% | 2 / 0 | 0.5 |
| The same incidents in a second wording | 98.5% | 96.5% | 97.5% | 0 / 2 | 0.5 |
| A third wording: chat, terse and story styles | 96.5% | 95.0% | 97.5% | 5 / 3 | 0.73 |
| Cloud audit logs, web-server logs, emails and chat exports | 98.0% | 100.0% | 99.5% | 4 / 1 | 0.38 |
| Records in Hindi, Spanish and German | 96.5% | 98.5% | 98.5% | 5 / 1 | 0.22 |
| Long incidents: 10 to 30 actions, up to three sub-agents | 99.0% | 97.5% | 98.5% | 2 / 3 | 1 |
| Familiar formats | 100.0% | 100.0% | 100.0% | 0 / 0 | 1 |
| One-signature pairs, each case | 100.0% | 100.0% | 100.0% | 0 / 0 | 1 |

These versions ran on the same engine (vLLM, greedy decoding, adapter merged). Version 6 had first been scored with Transformers, and 2,087 of its 2,150 replies came out identical word for word. The base model with thinking off was scored with Transformers, except on the second real set.

## Compared with thinking and with larger models
The same 200 blind-test incidents, prompt and scoring, sent to the base model with thinking on and to larger models hosted on Adaption. A reply that is cut off or is not valid JSON counts as wrong, for every model.

| Model | Every action right | Single actions right | Unreadable replies |
|---|---|---|---|
| **This model (4B), thinking off** | **82.0% [76.5, 87.0]** | **92.4%** | 0 |
| qwen4-35b-a3b, thinking on | 82.5% [77.0, 87.5] | 92.6% | 5 |
| gemma-4-31b-it, thinking on | 76.5% [70.5, 82.0] | 91.8% | 0 |
| gemma-4-31b-it, thinking off | 73.0% [67.0, 79.0] | 91.8% | 0 |
| Base model (4B), thinking on | 72.5% [66.0, 78.0] | 90.9% | 2 |
| qwen4-35b-a3b, thinking off | 67.0% [60.5, 73.5] | 89.4% | 0 |

It beats gemma-4-31b-it with thinking off (exact McNemar p = 0.02), qwen4-35b-a3b with thinking off (exact McNemar p = 0.00029) and the base model with thinking on (exact McNemar p = 0.023). The gaps to the other 2 are not statistically significant.

### Against its own base model with thinking on
- **Blind test: ahead.** The gap is 9.5 points [2.0, 17.0], exact McNemar p = 0.023. Unproven actions credited to a controller there: 2.7% here, 2.5% with thinking.
- **The other nine synthetic tests: ahead,** with 98.6% of incidents fully right against 85.7%. We saw results on these nine while building the model, so the blind test is the fairer comparison.
- **Real sessions, second set: level on raw lines** (99.4% against 95.8%, p = 0.07) and level on sentences (98.2% against 98.2%, p = 1).
- **Length:** over the ten synthetic tests the typical reply is 707 tokens here and 10,390 with thinking, so this model writes about 13 times less text.

The thinking run used the settings Qwen recommends (sampling at temperature 1.0) and up to 32,000 tokens per reply, the same limit as the larger models with thinking on. It ran once on every test, and all 2,482 replies finished. An earlier run with greedy decoding and 12,000 tokens finished only 3 of 200, so we do not score it.

## Checked answers
The model reads the records; `verify_reply.py` checks what can be checked without understanding them. It confirms that each time window follows from the clock times written in the record, that each "before", "inside" or "after" is right, and that each label follows from the working. Anything that fails goes to a person.

| Test | Sent to a person | Wrong answers caught | Fully right among those passed |
|---|---|---|---|
| A fourth wording, locked before version 5's data was written; its mistakes shaped version 6 | 2 of 200 | 2 of 5 | 195 of 198 (98.5%) |
| New areas, log formats and record wording | 0 of 200 | 0 of 0 | 200 of 200 (100.0%) |
| The same incidents in a second wording | 5 of 200 | 3 of 5 | 193 of 195 (99.0%) |
| A third wording: chat, terse and story styles | 9 of 200 | 5 of 5 | 191 of 191 (100.0%) |
| Cloud audit logs, web-server logs, emails and chat exports | 5 of 200 | 1 of 1 | 195 of 195 (100.0%) |
| Records in Hindi, Spanish and German | 0 of 200 | 0 of 3 | 197 of 200 (98.5%) |
| Long incidents: 10 to 30 actions, up to three sub-agents | 7 of 200 | 3 of 3 | 193 of 193 (100.0%) |
| Familiar formats | 0 of 100 | 0 of 0 | 100 of 100 (100.0%) |
| One-signature pairs, each case | 0 of 100 | 0 of 0 | 100 of 100 (100.0%) |

The checker passed all 1,600 correct reference answers to these nine tests and caught every one of 9,597 deliberately broken copies (`test_verify.py`). Its rules were refined on version 4's replies and frozen before any fourth-wording reply was opened, so that row is the fair measure. It has two limits. It cannot see a record the model misread consistently, such as a failed signature taken as verified. And it can only check clock wordings it knows: it cannot read the times in the fifth-wording test ("1:50 after noon", "UTC plus 4h30"), so there it sends every answer to a person.

## Use
Map one incident from two text files. This needs a GPU:
```
pip install torch transformers accelerate peft
python map_incident.py --log actions.log --records records.txt
```
Check a real Claude Code session file. Only times, tool names and permission modes are read, and everything stays on your computer. Fixed rules answer the same question, and the tool marks every call where the two differ:
```
python map_session.py ~/.claude/projects/<project>/<session>.jsonl
```
Or call the model directly:
```python
import json
from transformers import AutoModelForImageTextToText, AutoTokenizer
from peft import PeftModel

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
model = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-4B", dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(model, "karmeno/agent-control-mapper")

case = json.loads(open("data/test_blind2.jsonl", encoding="utf-8").readline())
text = tok.apply_chat_template([{"role": "user", "content": case["instruction"]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
enc = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
print(tok.decode(model.generate(**enc, max_new_tokens=6000, do_sample=False)[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))
```
`demo/index.html` shows real replies on a timeline, mistakes included. Open it in a browser; it needs no GPU.

## Training
- **AutoScientist:** run `6fabc192-9aac-4dfc-9949-a991a3eec470`, supervised fine-tuning, LoRA rank 16, alpha 32, three epochs, 309 steps, learning rate 1e-4.
- **Data:** 7,800 synthetic incidents. Every label comes from structured facts. All training text is English, so Hindi, Spanish and German records were new to the model.
- **Adaptive Data:** Adaption rewrote 2,118 control records in new words. A fact checker compared every rewrite with the record's IDs, times, UTC offset, allowed actions, signature status and inheritance, and rejected 85, for example where a session ID had changed. We also left out 296 correct rewrites that used wording from a test, so 1,737 went into training.
- **More variety:** our own code rewrote further records in new layouts and clock styles, so 4,274 of the 5,000 original incidents changed, and we added 400 longer incidents.
- **Proof in any words:** version 5 had only ever seen the word "signature", so it trusted unsigned records that said "no seal". For version 6 our code names the proof in 33 ways (stamp, certificate, attestation and so on) with many ways to say it passed, failed, is missing or was never checked. We also added 300 pairs of incidents that are identical except that one record's proof passes in one and not in the other.
- **Settings that only say when they start:** version 6 failed on the raw lines of real sessions. So our code wrote 800 incidents where a record only says that a setting was switched on, and the prompt defines what each setting means: an approval for some kinds of action, an unattended launch, or neither. All tools and settings are invented; none of Claude Code's own names appear. Version 7 had 1,500 such incidents. In half of them the setting names were picked at random, so "autopilot" could stand for a setting that approves nothing, and version 7 then misread such words in ordinary records. In version 8 an everyday word always keeps its meaning, 400 incidents mix settings with ordinary records, and 600 more ordinary incidents were added.
- **Visualize:** we explored the version 3 training set, which this one builds on, and its answers matched our own counts.

| Version | What changed | AutoScientist win rate |
|---|---|---|
| 1 | A different task: one verdict for a whole incident instead of one for each action | 0.475 |
| 2 | Notes on each record, then labels; learning rate 1e-5. It failed our test (2.0% of incidents fully right, against 3.0% for the base model) even though it won most head-to-heads | 0.644 |
| 3 | Every record tested against every action in writing; learning rate 1e-4. First public release | 0.700 |
| 4 | Times also written in 12-hour form | 0.740 |
| 5 | Fact-checked Adaptive Data rewrites, more record layouts and clock styles, longer incidents | 0.786 |
| 6 | Proof of signature described in many different words, one-signature pairs of incidents, more time zones | 0.802 |
| 7 | Settings logs: records that only say when a setting starts, with its meaning defined in the prompt. Not released: it got worse on the blind test | 0.792 |
| 8 (this release) | The same idea with no misleading names, settings mixed with ordinary records, and more ordinary incidents | 0.819 |

AutoScientist's win rate compares each version with the base model on rows held back from that version's own training data, so it is not comparable between versions. Version 2 shows why we also test separately.

## How far to trust these numbers
- **Trained on synthetic data only.** The training incidents and the ten main tests follow the same seven rules and come from one generator, so those scores do not show how the model performs on real logs. The real-session tests do, for one kind of log.
- **What each test was used for.** The reworded test showed us that version 3 struggled with 12-hour times, which led to version 4. The third-wording, formats, language and long tests showed us version 4's weak spots, which led to the extra variety in version 5. The fourth-wording test was locked before version 5's data was written; its mistakes led to version 6, so for version 6 it is no longer blind. The fifth-wording test was locked before version 6's data was written. It was used to choose between versions 5 and 6, so that score may be slightly flattering, and again as a pass-or-fail check on version 7, on one blend of versions 6 and 7, and on version 8. We did not use its mistakes when we wrote data for these later versions. The first real-session set led to version 7, so it is no longer blind. The second was locked before any of that data was written. We kept the phrases and clock styles of every test out of training. One small overlap got through: in 18 training records, Adaption wrote a time range with an en dash (15:34–16:03), as the third-wording and audit-log tests do. We found it after training.
- **Known weak spots.** On the blind test it got the time wrong in 19 of 145 records on a half-hour offset, and it took 25 of 56 approvals worded "given leave to act without limits" for unattended runs.
- **Thinking copes better with new kinds of record.** Version 6 was far behind the base model with thinking on when it first met raw session lines. The later versions had to be trained on that kind of record, with other names. Expect the same trouble with kinds of record that it has never seen.
- **A short program can solve these cases** when the record formats are known in advance. The model's use is reading the same kinds of record in words it has not seen. It is not reliable on a new kind of record, as version 6 showed on raw session lines.
- **It does not check signatures.** It trusts text that says a signature was verified, so forged or mistaken records will mislead it.
- The synthetic tests have up to 30 actions within one day, six kinds of action and times to the minute.
- Use it to support a human investigator. Do not use it alone to assign responsibility to a person.

## Reproduce
```
python score.py results/base.jsonl results/tuned.jsonl          # re-score the saved replies, no GPU
python score.py results/real_base.jsonl results/real_tuned.jsonl   # the real-session tests
python score.py results/base_thinking.jsonl results/tuned.jsonl    # the base model with thinking on
python robustness.py base=results/base.jsonl ours=results/tuned.jsonl
python verify_reply.py results/tuned.jsonl                      # the checker
python test_verify.py                                           # tests of the checker
python evaluate.py --adapter karmeno/agent-control-mapper --max-new 6000 --out new/tuned.jsonl   # needs a GPU
```
Every reply behind these tables is in `results/`, including those of versions 5 to 7 and the larger models. For the base model with thinking on, `base_thinking.jsonl` holds the final answers and `base_thinking_full.jsonl.gz` the full text. The training data is `data/train.jsonl`. `real.py` and `real2.py` show how the real-session tests were built.

The real-session tests use times, tool names, permission modes and session IDs from [SWE-chat](https://arxiv.org/abs/2604.20779) (ODC-By, read from the copy at [cfahlgren1/SWE-chat](https://huggingface.co/datasets/cfahlgren1/SWE-chat)) and [Trace Commons](https://huggingface.co/datasets/trace-commons/agent-traces) (CC BY 4.0). They contain no prompts, code or file names.

The idea follows the author's earlier research on how AI agent activity is attributed. The dataset and model were made for the Adaptive Intelligence Challenge and contain no data from that work. AI assistants helped write the code and this card.

Licence: Apache 2.0, the same as the base model. The real-session test files stay under their sources' licences.
