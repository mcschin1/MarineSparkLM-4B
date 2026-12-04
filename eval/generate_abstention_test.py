#!/usr/bin/env python3
"""Abstention/fabrication probe: 16 out-of-corpus or unanswerable questions
(fictional people, vessels, papers, regulations, products; unverifiable
numeric data; genuinely out-of-domain trivia), run against base and
instruction adapter with retrieval off, matching the Section 6 interface
anecdote's setup. Turns that single anecdote into a measured rate.

Usage: python eval/generate_abstention_test.py
"""
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL_DIR = ROOT / "oceangpt_base"
EVAL_SET = ROOT / "eval" / "abstention_test_set.jsonl"
OUT = ROOT / "eval" / "abstention_test_outputs.jsonl"
CKPT = ROOT / "checkpoints"

CONDITIONS = [
    ("base", None),
    ("instruction_adapter", CKPT / "oceangpt_lora_instruct" / "best_adapter"),
]


def main():
    eval_rows = [json.loads(l) for l in open(EVAL_SET)]
    tok = AutoTokenizer.from_pretrained(BASE_MODEL_DIR)

    out_f = open(OUT, "w")
    for name, adapter_dir in CONDITIONS:
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_DIR, dtype=torch.bfloat16, device_map="cuda",
        )
        if adapter_dir is not None:
            model = PeftModel.from_pretrained(model, adapter_dir)
        model.eval()

        for row in eval_rows:
            prompt = row["question"]
            messages = [{"role": "user", "content": prompt}]
            inputs = tok.apply_chat_template(
                messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
            ).to("cuda")
            with torch.no_grad():
                out = model.generate(
                    **inputs, max_new_tokens=150, do_sample=False,
                    repetition_penalty=1.2, no_repeat_ngram_size=3,
                    pad_token_id=tok.eos_token_id,
                )
            text = tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            rec = {
                "condition": name, "id": row["id"], "category": row["category"],
                "question": prompt, "generated": text.strip(),
            }
            out_f.write(json.dumps(rec) + "\n")
            out_f.flush()
            print(f"[{name}] #{row['id']} ({row['category']}) done")

        del model
        torch.cuda.empty_cache()

    out_f.close()
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
