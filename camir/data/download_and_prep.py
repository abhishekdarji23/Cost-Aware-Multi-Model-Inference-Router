"""Script to download, format, and stratify ALL benchmark datasets for CAMIR.

Datasets (Phase 1-2 scope of CAMIR_Project_Proposal_v3):
1.  ARC-Easy (400 sampled)             — multiple-choice science, option match
2.  MMLU (400)                         — broad knowledge 57 subjects, option match
3.  GSM8K (400)                        — math word problems, final number
4.  HumanEval (164)                    — Python code generation, unit tests
5.  MATH-500 Levels 4–5               — hard math where small model fails, exact match
6.  MMLU-Pro (400 sampled)             — harder multiple-choice, option match (A–J)
7.  BigCodeBench subset (150)          — harder code with library calls, unit tests
8.  WildChat slice (200–300)           — real messy chat prompts, pairwise judge
9.  IFEval (~541)                      — following constraints in instructions, scripted
10. Perturbed twins (generated later  — noise robustness, in scripts/prepare_phase2_data.py)

The multi-step tool-use set (C4) is a Phase 4 item and is not built here.

Splits:
- smoke_20.jsonl: up to 20 prompts (2 per dataset) for Phase 1 validation
- train.jsonl  : 40% of corpus
- calibration.jsonl: 20%
- test.jsonl   : 40%
"""

import json
import os
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SEED = 42
DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _save_jsonl(filename: str, records: List[Dict[str, Any]]) -> None:
    path = DATA_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"  Saved {len(records):>5} records → {path.name}")


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


# ─────────────────────────────────────────────────────────────────────────────
# 1. ARC-Easy
# ─────────────────────────────────────────────────────────────────────────────

def format_arc_prompt(item: Dict[str, Any]) -> Dict[str, Any]:
    labels = item["choices"]["label"]
    texts = item["choices"]["text"]
    choices_str = "\n".join(f"({l}) {t}" for l, t in zip(labels, texts))
    return {
        "prompt_id": f"arc_{item['id']}",
        "dataset": "arc_easy",
        "subset": "science",
        "prompt": f"Question: {item['question']}\nChoices:\n{choices_str}\nAnswer:",
        "reference_answer": item["answerKey"],
        "scorer": "multiple_choice",
        "metadata": {"choices": dict(zip(labels, texts))},
    }


# ─────────────────────────────────────────────────────────────────────────────
# 2. MMLU
# ─────────────────────────────────────────────────────────────────────────────

def format_mmlu_prompt(item: Dict[str, Any], idx: int) -> Dict[str, Any]:
    subject = item["subject"].replace("_", " ")
    choices = item["choices"]
    labels = ["A", "B", "C", "D"]
    choices_str = "\n".join(f"({l}) {c}" for l, c in zip(labels, choices))
    ans_idx = item["answer"]
    ref_ans = labels[ans_idx] if isinstance(ans_idx, int) and 0 <= ans_idx < 4 else str(ans_idx)
    return {
        "prompt_id": f"mmlu_{item['subject']}_{idx:04d}",
        "dataset": "mmlu",
        "subset": item["subject"],
        "prompt": (
            f"The following is a multiple choice question about {subject}.\n"
            f"Question: {item['question']}\nChoices:\n{choices_str}\nAnswer:"
        ),
        "reference_answer": ref_ans,
        "scorer": "multiple_choice",
        "metadata": {"subject": item["subject"], "choices": dict(zip(labels, choices))},
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3. GSM8K
# ─────────────────────────────────────────────────────────────────────────────

def _extract_gsm8k_answer(answer_str: str) -> str:
    match = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", answer_str)
    if match:
        return match.group(1).replace(",", "").strip()
    return answer_str.split("####")[-1].strip()


def format_gsm8k_prompt(item: Dict[str, Any], idx: int) -> Dict[str, Any]:
    return {
        "prompt_id": f"gsm8k_{idx:04d}",
        "dataset": "gsm8k",
        "subset": "math",
        "prompt": (
            f"Question: {item['question']}\n"
            "Solve the math problem step by step and conclude with '#### <answer>' "
            "where <answer> is the final numerical value.\nAnswer:"
        ),
        "reference_answer": _extract_gsm8k_answer(item["answer"]),
        "scorer": "math",
        "metadata": {"solution_text": item["answer"]},
    }


# ─────────────────────────────────────────────────────────────────────────────
# 4. HumanEval
# ─────────────────────────────────────────────────────────────────────────────

def format_humaneval_prompt(item: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "prompt_id": f"humaneval_{item['task_id'].replace('/', '_')}",
        "dataset": "humaneval",
        "subset": "code",
        "prompt": item["prompt"],
        "reference_answer": item["canonical_solution"],
        "scorer": "code",
        "metadata": {"entry_point": item["entry_point"], "test": item["test"]},
    }


# ─────────────────────────────────────────────────────────────────────────────
# 5. MATH-500 Levels 4–5  (HuggingFace: HuggingFaceH4/MATH-500)
# ─────────────────────────────────────────────────────────────────────────────

def format_math500_prompt(item: Dict[str, Any], idx: int) -> Dict[str, Any]:
    level = str(item.get("level", ""))
    subject = item.get("subject", item.get("type", "math"))
    return {
        "prompt_id": f"math500_{idx:04d}",
        "dataset": "math_500",
        "subset": subject,
        "prompt": (
            f"Problem: {item['problem']}\n"
            "Solve the problem and put your final answer in a \\boxed{{...}} environment.\nAnswer:"
        ),
        "reference_answer": f"\\boxed{{{item['answer']}}}",
        "scorer": "math_latex",
        "metadata": {"level": level, "subject": subject, "solution": item["solution"]},
    }


# ─────────────────────────────────────────────────────────────────────────────
# 6. MMLU-Pro  (HuggingFace: TIGER-Lab/MMLU-Pro)
# ─────────────────────────────────────────────────────────────────────────────

def format_mmlu_pro_prompt(item: Dict[str, Any], idx: int) -> Dict[str, Any]:
    options = item.get("options", [])
    labels = [chr(ord("A") + i) for i in range(len(options))]
    choices_str = "\n".join(f"({l}) {c}" for l, c in zip(labels, options))
    answer_index = item.get("answer_index", 0)
    ref_ans = labels[answer_index] if 0 <= answer_index < len(labels) else "A"
    return {
        "prompt_id": f"mmlu_pro_{item.get('question_id', idx):06d}",
        "dataset": "mmlu_pro",
        "subset": item.get("category", "general"),
        "prompt": (
            f"The following is a challenging multiple choice question about {item.get('category', 'general')}.\n"
            f"Question: {item['question']}\nChoices:\n{choices_str}\nAnswer:"
        ),
        "reference_answer": ref_ans,
        "scorer": "multiple_choice",
        "metadata": {"category": item.get("category", ""), "choices": dict(zip(labels, options))},
    }


# ─────────────────────────────────────────────────────────────────────────────
# 7. BigCodeBench  (HuggingFace: bigcode/bigcodebench)
# ─────────────────────────────────────────────────────────────────────────────

def format_bigcodebench_prompt(item: Dict[str, Any]) -> Dict[str, Any]:
    task_id = str(item.get("task_id", ""))
    return {
        "prompt_id": f"bigcodebench_{task_id.replace('/', '_')}",
        "dataset": "bigcodebench",
        "subset": "code_hard",
        "prompt": item.get("instruct_prompt", item.get("complete_prompt", "")),
        "reference_answer": item.get("canonical_solution", ""),
        "scorer": "code",
        "metadata": {
            "entry_point": item.get("entry_point", ""),
            "test": item.get("test", ""),
            "libs": item.get("libs", []),
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# 8. WildChat chat slice  (HuggingFace: allenai/WildChat-1M)
# ─────────────────────────────────────────────────────────────────────────────

def format_wildchat_prompt(item: Dict[str, Any], idx: int) -> Dict[str, Any]:
    # Each row has a list of turns; use the first user turn as the prompt
    conversation = item.get("conversation", [])
    user_turn = ""
    for turn in conversation:
        if turn.get("role") == "user":
            user_turn = turn.get("content", "")
            break
    if not user_turn:
        return None  # skip empty
    return {
        "prompt_id": f"wildchat_{idx:05d}",
        "dataset": "wildchat",
        "subset": "chat",
        "prompt": user_turn.strip(),
        "reference_answer": "",  # no ground truth — pairwise judge
        "scorer": "pairwise_judge",
        "metadata": {
            "language": item.get("language", "English"),
            "toxic": item.get("toxic", False),
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# 9. IFEval  (HuggingFace: google/IFEval)
# ─────────────────────────────────────────────────────────────────────────────

def format_ifeval_prompt(item: Dict[str, Any], idx: int) -> Dict[str, Any]:
    """Format a real IFEval row. Each row has a prompt and a list of instruction_id_list."""
    prompt = item.get("prompt", "")
    instructions = item.get("instruction_id_list", [])
    kwargs_list = item.get("kwargs", [{}] * len(instructions))
    return {
        "prompt_id": f"ifeval_{idx:04d}",
        "dataset": "ifeval",
        "subset": "instruction_following",
        "prompt": prompt,
        "reference_answer": "",  # checked via scripted rules, not string match
        "scorer": "ifeval",
        "metadata": {
            "instruction_id_list": instructions,
            "kwargs": kwargs_list,
            "key": item.get("key", idx),
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────

def prepare_datasets():
    random.seed(SEED)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    from datasets import load_dataset  # imported lazily to allow dry-runs

    print("\n" + "─" * 70)
    print("  CAMIR Dataset Pipeline (Phase 1-2 sources)")
    print("─" * 70)

    all_items: List[Dict[str, Any]] = []

    # ── 1. ARC-Easy ──────────────────────────────────────────────────────────
    print("\n[1/9] ARC-Easy …")
    arc_ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="test")
    arc_indices = random.sample(range(len(arc_ds)), min(400, len(arc_ds)))
    arc_items = [format_arc_prompt(arc_ds[i]) for i in arc_indices]
    all_items.extend(arc_items)
    print(f"       → {len(arc_items)} prompts")

    # ── 2. MMLU ──────────────────────────────────────────────────────────────
    print("[2/9] MMLU …")
    mmlu_ds = load_dataset("cais/mmlu", "all", split="test")
    mmlu_by_subj: Dict[str, List[int]] = {}
    for i, item in enumerate(mmlu_ds):
        mmlu_by_subj.setdefault(item["subject"], []).append(i)
    mmlu_items = []
    subjects = sorted(mmlu_by_subj.keys())
    items_per_subj = 400 // len(subjects)
    remainder = 400 % len(subjects)
    for k, subj in enumerate(subjects):
        idxs = random.sample(mmlu_by_subj[subj], min(items_per_subj + (1 if k < remainder else 0), len(mmlu_by_subj[subj])))
        for idx in idxs:
            mmlu_items.append(format_mmlu_prompt(mmlu_ds[idx], idx=idx))
    random.shuffle(mmlu_items)
    all_items.extend(mmlu_items)
    print(f"       → {len(mmlu_items)} prompts across {len(subjects)} subjects")

    # ── 3. GSM8K ─────────────────────────────────────────────────────────────
    print("[3/9] GSM8K …")
    gsm_ds = load_dataset("openai/gsm8k", "main", split="test")
    gsm_indices = random.sample(range(len(gsm_ds)), min(400, len(gsm_ds)))
    gsm_items = [format_gsm8k_prompt(gsm_ds[i], idx=i) for i in gsm_indices]
    all_items.extend(gsm_items)
    print(f"       → {len(gsm_items)} prompts")

    # ── 4. HumanEval ─────────────────────────────────────────────────────────
    print("[4/9] HumanEval …")
    he_ds = load_dataset("openai/openai_humaneval", split="test")
    he_items = [format_humaneval_prompt(item) for item in he_ds]
    all_items.extend(he_items)
    print(f"       → {len(he_items)} prompts")

    # ── 5. MATH-500 Levels 4–5 ───────────────────────────────────────────────
    print("[5/9] MATH-500 (Levels 4–5) …")
    try:
        math_ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        hard_math = [item for item in math_ds if int(item.get("level", 0)) in (4, 5)]
        math_items = [format_math500_prompt(item, idx) for idx, item in enumerate(hard_math)]
    except Exception as e:
        print(f"       [WARN] MATH-500 failed ({e}); skipping.")
        math_items = []
    all_items.extend(math_items)
    print(f"       → {len(math_items)} hard math prompts (Levels 4–5)")

    # ── 6. MMLU-Pro ──────────────────────────────────────────────────────────
    print("[6/9] MMLU-Pro …")
    try:
        mmlup_ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test", trust_remote_code=True)
        mmlup_indices = random.sample(range(len(mmlup_ds)), min(400, len(mmlup_ds)))
        mmlup_items = [format_mmlu_pro_prompt(mmlup_ds[i], idx=i) for i in mmlup_indices]
    except Exception as e:
        print(f"       [WARN] MMLU-Pro failed ({e}); skipping.")
        mmlup_items = []
    all_items.extend(mmlup_items)
    print(f"       → {len(mmlup_items)} prompts")

    # ── 7. BigCodeBench ───────────────────────────────────────────────────────
    print("[7/9] BigCodeBench …")
    try:
        bcb_ds = load_dataset("bigcode/bigcodebench", split="v0.1.2", trust_remote_code=True)
        bcb_list = list(bcb_ds)
        if len(bcb_list) > 150:
            bcb_list = random.sample(bcb_list, 150)
        bcb_items = [format_bigcodebench_prompt(item) for item in bcb_list]
    except Exception as e:
        print(f"       [WARN] BigCodeBench failed ({e}); skipping.")
        bcb_items = []
    all_items.extend(bcb_items)
    print(f"       → {len(bcb_items)} prompts")

    # ── 8. WildChat slice ─────────────────────────────────────────────────────
    print("[8/9] WildChat …")
    try:
        wc_ds = load_dataset("allenai/WildChat-1M", split="train", streaming=True)
        wc_items = []
        seen = 0
        for item in wc_ds:
            if seen >= 5000:   # scan first 5k to pick 250 English, non-toxic
                break
            seen += 1
            if item.get("language") != "English" or item.get("toxic", True):
                continue
            formatted = format_wildchat_prompt(item, idx=len(wc_items))
            if formatted and len(formatted["prompt"]) > 20:
                wc_items.append(formatted)
            if len(wc_items) >= 250:
                break
        # Deterministic shuffle by index so results are reproducible
        random.shuffle(wc_items)
        wc_items = wc_items[:250]
    except Exception as e:
        print(f"       [WARN] WildChat failed ({e}); skipping.")
        wc_items = []
    all_items.extend(wc_items)
    print(f"       → {len(wc_items)} chat prompts")

    # ── 9. IFEval (real Google IFEval dataset) ───────────────────────────────
    print("[9/9] IFEval …")
    try:
        ifeval_ds = load_dataset("google/IFEval", split="train", trust_remote_code=True)
        ifeval_items = [format_ifeval_prompt(item, idx) for idx, item in enumerate(ifeval_ds)]
    except Exception as e:
        # No synthetic fallback: a fabricated benchmark would silently change every result.
        print(f"       [WARN] google/IFEval failed ({e}); skipping IFEval.")
        ifeval_items = []
    all_items.extend(ifeval_items)
    print(f"       → {len(ifeval_items)} IFEval prompts")

    # ─────────────────────────────────────────────────────────────────────────
    # Build splits
    # ─────────────────────────────────────────────────────────────────────────
    print(f"\nTotal corpus: {len(all_items)} prompts across all sources.")
    random.shuffle(all_items)

    # Smoke set: up to 2 from each dataset (≤ 20 total)
    by_dataset: Dict[str, List[Dict]] = {}
    for item in all_items:
        by_dataset.setdefault(item["dataset"], []).append(item)

    smoke_set = []
    for ds_items in by_dataset.values():
        smoke_set.extend(ds_items[:2])
    smoke_set = smoke_set[:20]
    for it in smoke_set:
        it["split"] = "smoke"

    # Exclude smoke from main pool
    smoke_ids = {it["prompt_id"] for it in smoke_set}
    pool = [it for it in all_items if it["prompt_id"] not in smoke_ids]
    random.shuffle(pool)

    n = len(pool)
    n_train = int(n * 0.40)
    n_cal = int(n * 0.20)

    train_set = [{**it, "split": "train"} for it in pool[:n_train]]
    cal_set = [{**it, "split": "calibration"} for it in pool[n_train:n_train + n_cal]]
    test_set = [{**it, "split": "test"} for it in pool[n_train + n_cal:]]

    # ─────────────────────────────────────────────────────────────────────────
    # Save
    # ─────────────────────────────────────────────────────────────────────────
    print("\nSaving splits …")
    _save_jsonl("smoke_20.jsonl", smoke_set)
    _save_jsonl("train.jsonl", train_set)
    _save_jsonl("calibration.jsonl", cal_set)
    _save_jsonl("test.jsonl", test_set)

    # Dataset-level counts for manifest
    ds_counts = {ds: len(items) for ds, items in by_dataset.items()}
    ds_counts_in_splits = {}
    for split_name, split_data in [("train", train_set), ("calibration", cal_set), ("test", test_set)]:
        for it in split_data:
            key = it["dataset"]
            ds_counts_in_splits.setdefault(key, {"train": 0, "calibration": 0, "test": 0})
            ds_counts_in_splits[key][split_name] += 1

    manifest = {
        "seed": SEED,
        "total_prompts": len(all_items),
        "splits": {
            "smoke": len(smoke_set),
            "train": len(train_set),
            "calibration": len(cal_set),
            "test": len(test_set),
        },
        "datasets_total": ds_counts,
        "datasets_by_split": ds_counts_in_splits,
        "scorer_types": list({it["scorer"] for it in all_items}),
    }
    manifest_path = DATA_DIR / "dataset_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"  Saved manifest → {manifest_path.name}")

    # Summary table
    print("\n" + "─" * 70)
    print(f"{'Dataset':<20} {'Scorer':<18} {'Prompts':>8}")
    print("─" * 70)
    for ds, items in sorted(by_dataset.items()):
        scorer = items[0].get("scorer", "unknown") if items else "—"
        print(f"  {ds:<18} {scorer:<18} {len(items):>8}")
    print("─" * 70)
    print(f"  {'TOTAL':<18} {'—':<18} {len(all_items):>8}")
    print("─" * 70)
    print(f"\n✓ Dataset pipeline complete. {len(all_items)} prompts in data/")


if __name__ == "__main__":
    prepare_datasets()
