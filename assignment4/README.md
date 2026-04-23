# DSA 6000Q — Assignment 4

**Name:** Shuwen LIU  
**Student ID:** 50029587

This folder contains a complete, end-to-end Kaggle notebook implementing
Assignment 4 (PairRM preference dataset + DPO fine-tuning of
`Qwen/Qwen2.5-7B-Instruct`).

## Files

| File | Purpose |
|---|---|
| `assignment4_dpo.ipynb` | Main notebook. Run top-to-bottom on Kaggle. |
| `assignment4_dpo.py`    | Script version of the same pipeline (optional). |
| `README.md`             | This file. |

## How to run on Kaggle

1. Create a new Kaggle notebook and upload `assignment4_dpo.ipynb`.
2. **Accelerator:** select `GPU T4 x2` (or `GPU P100` / A100 if available).
3. **Internet:** turn **Internet ON** (needed to download the model and to push
   to the Hugging Face Hub).
4. In *Add-ons → Secrets*, add a secret named **`HF_TOKEN`** with a
   Hugging Face access token that has **write** permission to your account.
5. Make sure your Hugging Face account has accepted the terms for
   [`GAIR/lima`](https://huggingface.co/datasets/GAIR/lima) (gated dataset) and
   [`Qwen/Qwen2.5-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct).
6. Run all cells.

## What the notebook does

### Part 1 — Preference dataset (40 pts)

1. Loads LIMA (`GAIR/lima`), extracts instructions, shuffles with seed 42, and
   splits into **50 training** + **10 held-out evaluation** instructions.
2. Loads `Qwen/Qwen2.5-7B-Instruct` in 4-bit (bitsandbytes NF4, bf16 compute),
   applies the **Qwen chat template** with the official system prompt, and
   samples **5 responses per instruction** with
   `temperature=0.9, top_p=0.95, max_new_tokens=512`.
3. Loads **PairRM** (`llm-blender/PairRM`) via `llm-blender`.
4. For each `(prompt, 5 candidates)` tuple, ranks with PairRM, picks the best
   candidate as `chosen` and the worst as `rejected`.
5. Pushes the dataset (with both the `train` preference split and an `eval`
   split containing the 10 held-out instructions) to:

   `https://huggingface.co/datasets/<your-user>/lima-qwen2.5-7b-pairrm-prefs`

### Part 2 — DPO fine-tuning (60 pts)

1. Reloads Qwen in 4-bit and wraps it with a LoRA PEFT adapter
   (`r=16, alpha=32`, all attention + MLP projections, dropout 0.05).
2. Formats the preference data with Qwen's chat template
   (`add_generation_prompt=True`).
3. Trains with TRL's `DPOTrainer`: `beta=0.1`, `lr=5e-5`, cosine schedule,
   3 epochs, `batch_size=1 × grad_accum=8`, gradient checkpointing, bf16,
   `paged_adamw_32bit`. No explicit reference model is used — PEFT lets the
   trainer obtain the reference distribution by disabling the adapter.
4. Pushes the PEFT adapter to:

   `https://huggingface.co/<your-user>/qwen2.5-7b-instruct-dpo-lima-pairrm`

5. Re-loads the base model + adapter, generates **greedy** completions for the
   **10 held-out instructions** under both (a) the base model (adapter disabled
   via `disable_adapter()`) and (b) the DPO-tuned model, and builds a
   `pandas.DataFrame` with columns:

   - `instruction`
   - `base_model_completion`
   - `dpo_model_completion`

   The DataFrame is printed to stdout via `print(df.to_string(index=False))`.

## Deliverables

After running the notebook, fill these in for your submission:

- **Preference dataset:** `https://huggingface.co/datasets/<your-user>/lima-qwen2.5-7b-pairrm-prefs`
- **PEFT adapter:**       `https://huggingface.co/<your-user>/qwen2.5-7b-instruct-dpo-lima-pairrm`

The final notebook cell prints the exact URLs for your account.

## Notes on reproducibility / resources

- Seeds: `random.seed(42)`, `torch.manual_seed(42)`.
- The 4-bit quantized Qwen2.5-7B-Instruct + LoRA adapter trains comfortably on
  one 16 GB T4. On a T4 x2 setup `device_map="auto"` will shard across both.
- `PairRM` uses ~1.5 GB and is only loaded after the generation model is freed.
- End-to-end wall-clock on a single T4 is roughly:
  - response generation (50 × 5, 512 new tokens): ~25–35 min
  - PairRM ranking: ~2–3 min
  - DPO training (3 epochs, 50 pairs): ~15–25 min
  - Comparison generation (10 × 2): ~3–5 min
