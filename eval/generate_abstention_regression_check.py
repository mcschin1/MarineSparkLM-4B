#!/usr/bin/env python3
"""Regression check: does the abstention-augmented instruction adapter still
answer real in-corpus questions, or has it started over-declining? Same
20-item set, same no-retrieval setting, and same decoding params as the
Round 2 comparison (eval/comparison_outputs_v3.jsonl's "instruction_adapter"
condition), so outputs are directly comparable.

Usage: python eval/generate_abstention_regression_check.py
"""
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL_DIR = ROOT / "oceangpt_base"
EVAL_SET = ROOT / "eval" / "fresh_test_set.jsonl"
OUT = ROOT / "eval" / "abstention_adapter_regression_check.jsonl"
ADAPTER_DIR = ROOT / "checkpoints" / "oceangpt_lora_instruct_abstention" / "best_adapter"


def main():
    eval_rows = [json.loads(l) for l in open(EVAL_SET)]
    tok = AutoTokenizer.from_pretrained(BASE_MODEL_DIR)

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_DIR, dtype=torch.bfloat16, device_map="cuda",
    )
    model = PeftModel.from_pretrained(model, ADAPTER_DIR)
    model.eval()

    out_f = open(OUT, "w")
    for row in eval_rows:
        messages = [{"role": "user", "content": row["question"]}]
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
        out_f.write(json.dumps({
            "condition": "instruction_adapter_abstention", "theme": row["theme"],
            "doc_id": row["doc_id"], "question": row["question"],
            "reference_answer": row["reference_answer"], "generated": text.strip(),
        }) + "\n")
        out_f.flush()
        print(f"#{row['doc_id']} done")

    out_f.close()
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
