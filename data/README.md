---
license: apache-2.0
language: [en, hi, es, de]
task_categories: [text-generation]
tags: [ai-safety, ai-agents, incident-response, audit, synthetic]
configs:
- config_name: train
  data_files: train.jsonl
- config_name: test_seen
  data_files: test_seen.jsonl
- config_name: test_unseen
  data_files: test_unseen.jsonl
- config_name: test_pairs
  data_files: test_pairs.jsonl
- config_name: test_reworded
  data_files: test_reworded.jsonl
- config_name: test_fresh
  data_files: test_fresh.jsonl
- config_name: test_formats
  data_files: test_formats.jsonl
- config_name: test_lang
  data_files: test_lang.jsonl
- config_name: test_large
  data_files: test_large.jsonl
- config_name: test_blind
  data_files: test_blind.jsonl
- config_name: test_blind2
  data_files: test_blind2.jsonl
- config_name: test_real_plain
  data_files: test_real_plain.jsonl
- config_name: test_real_raw
  data_files: test_real_raw.jsonl
- config_name: test_real2_plain
  data_files: test_real2_plain.jsonl
- config_name: test_real2_raw
  data_files: test_real2_raw.jsonl
- config_name: adaptive_rewrites
  data_files: adaptive_rewrites.jsonl
---
# Agent control incidents

7,800 synthetic training incidents, 1,800 synthetic test incidents and 341 incidents from real coding-agent sessions (each in two forms), for one question: after an AI agent incident, who controlled each action? Each incident is an action log plus control records (approvals, withdrawals, unattended launches, sub-agent links and distractions). The answer labels every action `human`, `unattended` or `unknown`, names the record that proves it and shows the working.

- `train`: what the [model](https://huggingface.co/karmeno/agent-control-mapper) was trained on. English only.
- `test_seen` to `test_blind2`: ten synthetic tests, described on the model card. `test_blind2` is the blind test: it was locked before version 6's training data was written.
- `test_real_plain`, `test_real_raw`: the same real Claude Code sessions, with the permission modes written as sentences or left as raw lines. They use only times, tool names, permission modes and session IDs from [SWE-chat](https://huggingface.co/datasets/cfahlgren1/SWE-chat) (ODC-By, [paper](https://arxiv.org/abs/2604.20779)) and [Trace Commons](https://huggingface.co/datasets/trace-commons/agent-traces) (CC BY 4.0), and stay under those licences. The question and the reading of each mode are ours.
- `test_real2_plain`, `test_real2_raw`: the same, from 166 other sessions that each have a refused call (left out of the log). Locked before version 7 was written.
- `adaptive_rewrites`: every control record that Adaption's Adaptive Data rewrote, with the original and the reasons our fact checker rejected it (an empty list means it kept every fact).

Labels come from structured facts, and separate code re-derived them from the text. Everything except the real-session files is synthetic, and all incidents follow the same seven rules, so good results on the synthetic tests do not show how a model performs on real logs.
