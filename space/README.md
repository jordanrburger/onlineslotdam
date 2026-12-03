---
title: OnlineSlotDAM Report
emoji: 🧠
colorFrom: blue
colorTo: green
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Write-once fact memory for frozen small LMs, with spikes
models:
  - jordanrburger/gemma3-270m-continual-memory
  - jordanrburger/qwen2.5-1.5b-continual-memory
  - google/gemma-3-270m
  - Qwen/Qwen2.5-1.5B-Instruct
  - google/gemma-3-1b-it
datasets:
  - roneneldan/TinyStories
---

Interactive technical report for OnlineSlotDAM, a one-slot-per-fact plastic memory attached to a
frozen language model. Every number in the report is read from the result JSONs in the code
repository: https://github.com/jordanrburger/onlineslotdam

A live demo (write a fact, ask with a paraphrase) runs locally from `demo/app.py` in that repository.
