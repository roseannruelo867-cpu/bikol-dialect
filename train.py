"""
Train the Viracnon–Caramoranon NMT LoRA adapter.
Expected input files:
  data/train_directional.csv
  data/validation_directional.csv

These files are produced by the preprocessing cells in Ruelo_Zuniga_ipynb.ipynb.
Run from the project root:
  python train.py
Optional:
  python train.py --data-dir data --output-dir artifacts/nllb-lora --epochs 15
"""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)

MODEL_NAME = "facebook/nllb-200-distilled-600M"
LANG_CODES = {
    "English": "eng_Latn",
    "Viracnon": "tgl_Latn",
    "Caramoranon": "tgl_Latn",
}
REQUIRED_COLUMNS = {"source_lang", "target_lang", "source_text", "reference"}


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune NLLB with LoRA.")
    parser.add_argument("--data-dir", default="data", help="Folder containing directional CSV files.")
    parser.add_argument("--output-dir", default="artifacts/nllb-lora", help="Where to save the adapter.")
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--max-source-length", type=int, default=128)
    parser.add_argument("--max-target-length", type=int, default=128)
    parser.add_argument("--train-batch-size", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_directional_csv(path: Path, split_name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run the notebook preprocessing/splitting cells first "
            "to create train_directional.csv and validation_directional.csv."
        )
    frame = pd.read_csv(path).fillna("")
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    frame = frame[
        frame["source_lang"].isin(LANG_CODES)
        & frame["target_lang"].isin(LANG_CODES)
        & frame["source_text"].astype(str).str.strip().ne("")
        & frame["reference"].astype(str).str.strip().ne("")
    ].copy()
    if frame.empty:
        raise ValueError(f"{split_name} dataset has no usable rows: {path}")
    return frame.reset_index(drop=True)


def main():
    args = parse_args()
    set_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df = load_directional_csv(data_dir / "train_directional.csv", "training")
    val_df = load_directional_csv(data_dir / "validation_directional.csv", "validation")
    print(f"Training examples: {len(train_df):,}")
    print(f"Validation examples: {len(val_df):,}")
    print(f"Device: {'CUDA - ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    vocab = tokenizer.get_vocab()
    for code in ("eng_Latn", "tgl_Latn"):
        if code not in vocab:
            raise ValueError(f"Required NLLB language token is missing: {code}")

    def tokenize_batch(batch):
        result = {"input_ids": [], "attention_mask": [], "labels": []}
        for source, source_lang, reference, target_lang in zip(
            batch["source_text"],
            batch["source_lang"],
            batch["reference"],
            batch["target_lang"],
        ):
            tokenizer.src_lang = LANG_CODES[source_lang]
            tokenizer.tgt_lang = LANG_CODES[target_lang]
            encoded_source = tokenizer(
                str(source),
                max_length=args.max_source_length,
                truncation=True,
            )
            encoded_target = tokenizer(
                text_target=str(reference),
                max_length=args.max_target_length,
                truncation=True,
            )
            result["input_ids"].append(encoded_source["input_ids"])
            result["attention_mask"].append(encoded_source["attention_mask"])
            result["labels"].append(encoded_target["input_ids"])
        return result

    train_ds = Dataset.from_pandas(train_df, preserve_index=False).map(
        tokenize_batch, batched=True, remove_columns=list(train_df.columns)
    )
    val_ds = Dataset.from_pandas(val_df, preserve_index=False).map(
        tokenize_batch, batched=True, remove_columns=list(val_df.columns)
    )

    # NLLB-200 600M is memory-intensive. A CUDA GPU is strongly recommended.
    use_fp16 = torch.cuda.is_available()
    model_dtype = torch.float16 if use_fp16 else torch.float32
    base_model = AutoModelForSeq2SeqLM.from_pretrained(
        args.model_name,
        torch_dtype=model_dtype,
    )
    base_model.config.use_cache = False

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        target_modules=["q_proj", "v_proj"],
        bias="none",
    )
    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        label_pad_token_id=-100,
    )

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        optim="adamw_torch",
        lr_scheduler_type="linear",
        warmup_ratio=0.06,
        weight_decay=0.01,
        fp16=use_fp16,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=args.seed,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        tokenizer=tokenizer,
    )

    print("Starting fine-tuning...")
    train_result = trainer.train()
    print("Training finished.")
    print("Training metrics:", train_result.metrics)

    # Save only the PEFT adapter plus tokenizer assets.
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    trainer.save_metrics("train", train_result.metrics)
    trainer.save_state()

    adapter_config = output_dir / "adapter_config.json"
    adapter_weights = output_dir / "adapter_model.safetensors"
    if not adapter_config.exists():
        raise FileNotFoundError(f"Adapter config was not saved in {output_dir}")
    if not adapter_weights.exists() and not (output_dir / "adapter_model.bin").exists():
        raise FileNotFoundError(f"Adapter weights were not saved in {output_dir}")

    print(f"\nLoRA adapter and tokenizer saved to: {output_dir.resolve()}")
    print("Saved files:", sorted(p.name for p in output_dir.iterdir()))


if __name__ == "__main__":
    main()
