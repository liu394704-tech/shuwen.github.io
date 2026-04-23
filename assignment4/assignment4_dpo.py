"""DSA 6000Q - Assignment 4

PairRM preference dataset + DPO fine-tuning of Qwen/Qwen2.5-7B-Instruct.

Author: Shuwen LIU (50029587)

This script is a 1:1 port of `assignment4_dpo.ipynb` for environments where a
plain `.py` file is preferred over a notebook.

Before running:
    export HF_TOKEN=<your hugging face token with write access>
    # Accept the gated LIMA dataset terms on huggingface.co/datasets/GAIR/lima

Hardware: a single T4 (16 GB) or better is sufficient; Qwen2.5-7B-Instruct is
loaded in 4-bit (bitsandbytes NF4) for both generation and DPO training.
"""

from __future__ import annotations

import gc
import os
import random
import warnings

import pandas as pd
import torch
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")
random.seed(42)
torch.manual_seed(42)


BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"
SYSTEM_PROMPT = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
N_RESPONSES = 5
MAX_NEW_TOKENS = 512
EVAL_MAX_NEW_TOKENS = 512
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "./dpo_qwen2_5_7b")


def get_hf_token() -> str:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if token:
        return token
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "Set HF_TOKEN in the environment or Kaggle Secrets."
        ) from exc


def main() -> None:
    hf_token = get_hf_token()

    from huggingface_hub import login, whoami

    login(token=hf_token, add_to_git_credential=False)
    hf_user = whoami()["name"]
    pref_repo_id = f"{hf_user}/lima-qwen2.5-7b-pairrm-prefs"
    adapter_repo_id = f"{hf_user}/qwen2.5-7b-instruct-dpo-lima-pairrm"
    print("Logged in as:", hf_user)
    print("Preference dataset repo:", pref_repo_id)
    print("PEFT adapter repo:      ", adapter_repo_id)

    # ------------------------------------------------------------------
    # 1. Load LIMA, split 50 train / 10 eval
    # ------------------------------------------------------------------
    from datasets import Dataset, DatasetDict, load_dataset

    lima = load_dataset("GAIR/lima", split="train", token=hf_token)
    all_instructions = [
        ex["conversations"][0]
        for ex in lima
        if ex["conversations"] and isinstance(ex["conversations"][0], str)
    ]
    rng = random.Random(42)
    shuffled = all_instructions.copy()
    rng.shuffle(shuffled)
    train_instructions = shuffled[:50]
    eval_instructions = shuffled[50:60]
    print(f"Train: {len(train_instructions)} | Eval: {len(eval_instructions)}")

    # ------------------------------------------------------------------
    # 2. Generate 5 responses per instruction with Qwen2.5-7B-Instruct
    # ------------------------------------------------------------------
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL, token=hf_token, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    gen_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        token=hf_token,
    )
    gen_model.eval()

    def build_prompt_ids(instruction: str):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": instruction},
        ]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return tokenizer(text, return_tensors="pt").to(gen_model.device)

    @torch.inference_mode()
    def sample_n_responses(instruction: str, n: int = N_RESPONSES):
        inputs = build_prompt_ids(instruction)
        out = gen_model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=0.9,
            top_p=0.95,
            num_return_sequences=n,
            pad_token_id=tokenizer.pad_token_id,
        )
        prompt_len = inputs["input_ids"].shape[1]
        completions = tokenizer.batch_decode(
            out[:, prompt_len:], skip_special_tokens=True
        )
        return [c.strip() for c in completions]

    generations = []
    for instr in tqdm(train_instructions, desc="Generating responses"):
        generations.append(
            {"prompt": instr, "responses": sample_n_responses(instr)}
        )

    del gen_model
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 3. Rank with PairRM and build preference records
    # ------------------------------------------------------------------
    import llm_blender

    blender = llm_blender.Blender()
    blender.loadranker("llm-blender/PairRM")

    prompts_list = [g["prompt"] for g in generations]
    candidates_list = [g["responses"] for g in generations]
    ranks = blender.rank(
        prompts_list, candidates_list, return_scores=False, batch_size=1
    )

    preference_records = []
    for prompt, cands, rk in zip(prompts_list, candidates_list, ranks):
        rk = list(rk)
        best_idx = rk.index(min(rk))
        worst_idx = rk.index(max(rk))
        if best_idx == worst_idx:
            continue
        preference_records.append(
            {
                "prompt": prompt,
                "chosen": cands[best_idx],
                "rejected": cands[worst_idx],
                "candidates": cands,
                "ranks": [int(r) for r in rk],
            }
        )
    print("Preference pairs:", len(preference_records))

    pref_ds = Dataset.from_list(preference_records)
    eval_ds = Dataset.from_list([{"prompt": p} for p in eval_instructions])
    dsdict = DatasetDict({"train": pref_ds, "eval": eval_ds})
    dsdict.push_to_hub(pref_repo_id, token=hf_token, private=False)
    print(
        "Preference dataset pushed to: "
        f"https://huggingface.co/datasets/{pref_repo_id}"
    )

    del blender
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 4. DPO training with LoRA
    # ------------------------------------------------------------------
    from peft import LoraConfig, prepare_model_for_kbit_training
    from trl import DPOConfig, DPOTrainer

    policy = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        token=hf_token,
    )
    policy = prepare_model_for_kbit_training(policy)
    policy.config.use_cache = False

    lora_config = LoraConfig(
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

    def format_for_dpo(example):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": example["prompt"]},
        ]
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return {
            "prompt": prompt_text,
            "chosen": example["chosen"],
            "rejected": example["rejected"],
        }

    dpo_train = pref_ds.map(
        format_for_dpo, remove_columns=pref_ds.column_names
    )

    dpo_args = DPOConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        gradient_checkpointing=True,
        learning_rate=5e-5,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        logging_steps=1,
        save_strategy="no",
        bf16=True,
        report_to="none",
        beta=0.1,
        max_length=1024,
        max_prompt_length=512,
        remove_unused_columns=False,
        optim="paged_adamw_32bit",
    )

    trainer = DPOTrainer(
        model=policy,
        ref_model=None,
        args=dpo_args,
        train_dataset=dpo_train,
        tokenizer=tokenizer,
        peft_config=lora_config,
    )
    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    trainer.model.push_to_hub(adapter_repo_id, token=hf_token)
    tokenizer.push_to_hub(adapter_repo_id, token=hf_token)
    print(
        "PEFT adapter pushed to: "
        f"https://huggingface.co/{adapter_repo_id}"
    )

    del trainer
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 5. Compare base vs DPO on 10 held-out instructions
    # ------------------------------------------------------------------
    from peft import PeftModel

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        token=hf_token,
    )
    base.eval()
    dpo_model = PeftModel.from_pretrained(base, OUTPUT_DIR)
    dpo_model.eval()

    @torch.inference_mode()
    def generate_completion(model, instruction: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": instruction},
        ]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        out = model.generate(
            **inputs,
            max_new_tokens=EVAL_MAX_NEW_TOKENS,
            do_sample=False,
            temperature=1.0,
            top_p=1.0,
            pad_token_id=tokenizer.pad_token_id,
        )
        prompt_len = inputs["input_ids"].shape[1]
        return tokenizer.decode(
            out[0, prompt_len:], skip_special_tokens=True
        ).strip()

    rows = []
    for instr in tqdm(eval_instructions, desc="Comparing base vs DPO"):
        with dpo_model.disable_adapter():
            base_out = generate_completion(dpo_model, instr)
        dpo_out = generate_completion(dpo_model, instr)
        rows.append(
            {
                "instruction": instr,
                "base_model_completion": base_out,
                "dpo_model_completion": dpo_out,
            }
        )

    compare_df = pd.DataFrame(rows)
    pd.set_option("display.max_colwidth", None)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", None)
    print(compare_df.to_string(index=False))
    compare_df.to_csv("base_vs_dpo_comparison.csv", index=False)

    print("=" * 60)
    print("DELIVERABLES")
    print("=" * 60)
    print(
        "Preference dataset : "
        f"https://huggingface.co/datasets/{pref_repo_id}"
    )
    print(
        "PEFT adapter       : "
        f"https://huggingface.co/{adapter_repo_id}"
    )


if __name__ == "__main__":
    main()
