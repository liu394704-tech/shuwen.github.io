"""
Assignment 4 end-to-end pipeline for Colab:
1) Build a preference dataset with PairRM.
2) Fine-tune Qwen2.5-7B-Instruct with DPO.
3) Compare base vs DPO model on 10 unseen instructions.
4) Push both dataset and PEFT adapter to Hugging Face Hub.

Usage (in Colab):
    !python assignment4_colab.py
"""

import os
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from datasets import Dataset, load_dataset
from huggingface_hub import HfApi, login
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOConfig, DPOTrainer

@dataclass
class Config:
    base_model: str = "Qwen/Qwen2.5-7B-Instruct"
    lima_dataset: str = "GAIR/lima"
    pairrm_model: str = "llm-blender/PairRM"
    train_instruction_count: int = 50
    eval_instruction_count: int = 10
    responses_per_instruction: int = 5
    max_new_tokens: int = 256
    temperature: float = 0.9
    top_p: float = 0.95
    seed: int = 42
    output_dir: str = "qwen2p5_dpo_outputs"


CFG = Config()


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def hf_login() -> str:
    token = os.getenv("HF_TOKEN")
    if not token:
        raise ValueError(
            "HF_TOKEN is not set. In Colab run: "
            "import os; os.environ['HF_TOKEN']='your_hf_token'"
        )
    login(token=token)
    username = HfApi().whoami()["name"]
    return username


def get_compute_dtype() -> torch.dtype:
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def get_llm_blender_module():
    """
    llm-blender expects transformers.utils.hub.TRANSFORMERS_CACHE on older versions.
    Newer transformers removed this symbol, so patch it before importing llm_blender.
    """
    import transformers.utils.hub as hub

    if not hasattr(hub, "TRANSFORMERS_CACHE"):
        fallback_cache = getattr(hub, "HF_HUB_CACHE", None)
        if fallback_cache is None:
            fallback_cache = os.path.join(
                os.path.expanduser("~"), ".cache", "huggingface", "hub"
            )
        hub.TRANSFORMERS_CACHE = fallback_cache

    import llm_blender

    return llm_blender


def load_base_model_and_tokenizer(model_name: str):
    compute_dtype = get_compute_dtype()
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quant_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False
    return model, tokenizer


def extract_lima_instructions(
    dataset_name: str, train_n: int, eval_n: int, seed: int
) -> Tuple[List[str], List[str]]:
    try:
        ds = load_dataset(dataset_name, split="train")
    except RuntimeError as exc:
        if "Dataset scripts are no longer supported" not in str(exc):
            raise
        # datasets>=4 may reject script-based loading (e.g. GAIR/lima).
        # Fallback: load parquet files directly from the dataset repo.
        api = HfApi()
        repo_files = api.list_repo_files(repo_id=dataset_name, repo_type="dataset")
        train_parquet = [
            f
            for f in repo_files
            if f.endswith(".parquet") and ("train" in f or "/train-" in f)
        ]
        if not train_parquet:
            raise RuntimeError(
                f"Could not find parquet train files for dataset: {dataset_name}"
            ) from exc
        parquet_urls = [
            f"https://huggingface.co/datasets/{dataset_name}/resolve/main/{f}"
            for f in train_parquet
        ]
        ds = load_dataset("parquet", data_files=parquet_urls, split="train")
    instructions = []
    for row in ds:
        convo = row.get("conversations", [])
        if not convo:
            continue
        first_turn = convo[0]
        if isinstance(first_turn, str):
            instructions.append(first_turn.strip())
        elif isinstance(first_turn, dict):
            text = first_turn.get("value") or first_turn.get("content") or ""
            if isinstance(text, str) and text.strip():
                instructions.append(text.strip())

    # Preserve order while deduplicating.
    unique_instructions = list(dict.fromkeys(instructions))
    if len(unique_instructions) < train_n + eval_n:
        raise ValueError("Not enough unique instructions in LIMA dataset.")

    rng = random.Random(seed)
    sampled = rng.sample(unique_instructions, train_n + eval_n)
    train_instructions = sampled[:train_n]
    eval_instructions = sampled[train_n : train_n + eval_n]
    return train_instructions, eval_instructions


def build_generation_prompt(tokenizer, instruction: str) -> str:
    messages = [{"role": "user", "content": instruction}]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def generate_n_responses(
    model,
    tokenizer,
    instruction: str,
    n: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> List[str]:
    prompt_text = build_generation_prompt(tokenizer, instruction)
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    input_length = inputs["input_ids"].shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            num_return_sequences=n,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    decoded = tokenizer.batch_decode(
        outputs[:, input_length:], skip_special_tokens=True
    )
    return [text.strip() for text in decoded]


def generate_candidates_for_instructions(
    model, tokenizer, instructions: List[str], cfg: Config
) -> List[Dict]:
    rows = []
    for idx, instruction in enumerate(instructions, start=1):
        responses = generate_n_responses(
            model=model,
            tokenizer=tokenizer,
            instruction=instruction,
            n=cfg.responses_per_instruction,
            max_new_tokens=cfg.max_new_tokens,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
        )
        rows.append({"instruction": instruction, "responses": responses})
        print(f"[Candidate Generation] {idx}/{len(instructions)} done.")
    return rows


def rank_with_pairrm(candidate_rows: List[Dict], pairrm_model: str) -> Dataset:
    llm_blender = get_llm_blender_module()
    blender = llm_blender.Blender()
    blender.loadranker(pairrm_model)

    inputs = [r["instruction"] for r in candidate_rows]
    candidates = [r["responses"] for r in candidate_rows]

    # ranks: shape (num_instructions, num_candidates), lower rank value is better.
    ranks = blender.rank(inputs, candidates, return_scores=False, batch_size=8)

    preference_rows = []
    for i, row in enumerate(candidate_rows):
        rank_row = np.array(ranks[i])
        order = np.argsort(rank_row)  # best -> worst
        best_idx = int(order[0])
        best_response = row["responses"][best_idx]

        # Build multiple preference pairs per instruction (best vs each non-best).
        for rejected_idx in order[1:]:
            rejected_response = row["responses"][int(rejected_idx)]
            preference_rows.append(
                {
                    "prompt": row["instruction"],
                    "chosen": best_response,
                    "rejected": rejected_response,
                }
            )

    print(f"[PairRM] Built {len(preference_rows)} preference pairs.")
    return Dataset.from_list(preference_rows)


def push_preference_dataset(preference_ds: Dataset, username: str) -> str:
    repo_id = f"{username}/lima-qwen2p5-pairrm-preferences-assignment4"
    preference_ds.push_to_hub(repo_id)
    return f"https://huggingface.co/datasets/{repo_id}"


def create_lora_config() -> LoraConfig:
    return LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )


def create_dpo_args(cfg: Config) -> DPOConfig:
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    return DPOConfig(
        output_dir=cfg.output_dir,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=5e-6,
        warmup_ratio=0.1,
        logging_steps=5,
        save_steps=50,
        save_total_limit=2,
        max_prompt_length=1024,
        max_length=1536,
        beta=0.1,
        remove_unused_columns=False,
        report_to="none",
        bf16=use_bf16,
        fp16=not use_bf16,
    )


def generate_single_completion(
    model, tokenizer, instruction: str, max_new_tokens: int = 256
) -> str:
    prompt_text = build_generation_prompt(tokenizer, instruction)
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    input_length = inputs["input_ids"].shape[1]
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(output[0, input_length:], skip_special_tokens=True).strip()


def generate_eval_completions(
    model, tokenizer, instructions: List[str], max_new_tokens: int = 256
) -> List[str]:
    completions = []
    for idx, instruction in enumerate(instructions, start=1):
        completion = generate_single_completion(
            model=model,
            tokenizer=tokenizer,
            instruction=instruction,
            max_new_tokens=max_new_tokens,
        )
        completions.append(completion)
        print(f"[Eval Generation] {idx}/{len(instructions)} done.")
    return completions


def maybe_build_dpo_trainer(model, tokenizer, train_dataset, dpo_args, peft_config):
    # TRL versions differ in whether they expect tokenizer=... or processing_class=...
    try:
        trainer = DPOTrainer(
            model=model,
            ref_model=None,
            args=dpo_args,
            train_dataset=train_dataset,
            tokenizer=tokenizer,
            peft_config=peft_config,
        )
    except TypeError:
        trainer = DPOTrainer(
            model=model,
            ref_model=None,
            args=dpo_args,
            train_dataset=train_dataset,
            processing_class=tokenizer,
            peft_config=peft_config,
        )
    return trainer


def push_adapter(model, tokenizer, username: str) -> str:
    repo_id = f"{username}/qwen2p5-7b-instruct-dpo-assignment4"
    model.push_to_hub(repo_id)
    tokenizer.push_to_hub(repo_id)
    return f"https://huggingface.co/{repo_id}"


def main():
    set_all_seeds(CFG.seed)
    username = hf_login()
    print(f"[HF] Logged in as: {username}")

    print("[Step 1] Loading model and tokenizer...")
    model, tokenizer = load_base_model_and_tokenizer(CFG.base_model)

    print("[Step 2] Sampling instructions from LIMA...")
    train_instructions, eval_instructions = extract_lima_instructions(
        dataset_name=CFG.lima_dataset,
        train_n=CFG.train_instruction_count,
        eval_n=CFG.eval_instruction_count,
        seed=CFG.seed,
    )
    print(f"[LIMA] Train instructions: {len(train_instructions)}")
    print(f"[LIMA] Eval instructions: {len(eval_instructions)}")

    print("[Step 3] Generating baseline completions on unseen eval instructions...")
    baseline_completions = generate_eval_completions(
        model=model,
        tokenizer=tokenizer,
        instructions=eval_instructions,
        max_new_tokens=CFG.max_new_tokens,
    )

    print("[Step 4] Generating 5 responses per training instruction...")
    candidate_rows = generate_candidates_for_instructions(
        model=model, tokenizer=tokenizer, instructions=train_instructions, cfg=CFG
    )

    print("[Step 5] Ranking with PairRM and creating preference dataset...")
    preference_ds = rank_with_pairrm(candidate_rows, CFG.pairrm_model)

    print("[Step 6] Pushing preference dataset to Hugging Face...")
    dataset_link = push_preference_dataset(preference_ds, username)
    print(f"Preference dataset link: {dataset_link}")

    print("[Step 7] Running DPO fine-tuning...")
    dpo_args = create_dpo_args(CFG)
    peft_config = create_lora_config()
    dpo_trainer = maybe_build_dpo_trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=preference_ds.shuffle(seed=CFG.seed),
        dpo_args=dpo_args,
        peft_config=peft_config,
    )
    dpo_trainer.train()

    print("[Step 8] Pushing DPO PEFT adapter to Hugging Face...")
    adapter_link = push_adapter(dpo_trainer.model, tokenizer, username)
    print(f"DPO adapter link: {adapter_link}")

    print("[Step 9] Generating DPO model completions on unseen eval instructions...")
    dpo_completions = generate_eval_completions(
        model=dpo_trainer.model,
        tokenizer=tokenizer,
        instructions=eval_instructions,
        max_new_tokens=CFG.max_new_tokens,
    )

    print("[Step 10] Building and printing comparison dataframe...")
    df = pd.DataFrame(
        {
            "instruction": eval_instructions,
            "original_model_completion": baseline_completions,
            "dpo_finetuned_completion": dpo_completions,
        }
    )
    print(df.to_string(index=False))

    print("\n=== Submission Links ===")
    print(f"Preference dataset: {dataset_link}")
    print(f"DPO adapter: {adapter_link}")


if __name__ == "__main__":
    main()
