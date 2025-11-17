#!/usr/bin/env python
# train_sql_slm.py
#
# Train a small GPT-2–style SLM on Apple Silicon (MPS) to:
#  - schema + question -> SQL query
#  - schema + question + simulated_result -> NL answer

import json
from pathlib import Path
from typing import List, Dict

import torch
from datasets import Dataset
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    GPT2TokenizerFast,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

DATA_PATH = Path("sql_traces.jsonl")
OUTPUT_DIR = Path("small_sql_slm")


def load_traces(path: Path) -> List[Dict]:
    traces = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            traces.append(json.loads(line))
    return traces


def build_text_samples(traces: List[Dict]) -> List[str]:
    samples = []
    for t in traces:
        schema_ddl = t.get("schema_ddl", "").strip()
        question = t.get("question", "").strip()
        sql_query = t.get("sql_query", "").strip()
        simulated_result = t.get("simulated_result", [])
        answer = t.get("answer", "").strip()

        sql_sample = (
            "<|bos|>\n"
            "[SCHEMA]\n"
            f"{schema_ddl}\n\n"
            "[QUESTION]\n"
            f"{question}\n\n"
            "[INSTRUCTION]\n"
            "Write a valid SQL SELECT query that correctly answers the question "
            "using the schema above. Include all necessary JOIN and WHERE clauses.\n\n"
            "[OUTPUT]\n"
            f"{sql_query}\n"
            "<|eos|>"
        )
        samples.append(sql_sample)

        answer_sample = (
            "<|bos|>\n"
            "[SCHEMA]\n"
            f"{schema_ddl}\n\n"
            "[QUESTION]\n"
            f"{question}\n\n"
            "[SQL_RESULT]\n"
            f"{json.dumps(simulated_result, indent=2)}\n\n"
            "[INSTRUCTION]\n"
            "Based only on the SQL_RESULT above, answer the question concisely in natural language.\n\n"
            "[OUTPUT]\n"
            f"{answer}\n"
            "<|eos|>"
        )
        samples.append(answer_sample)

    return samples


def build_tokenizer() -> GPT2TokenizerFast:
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    special_tokens = {
        "bos_token": "<|bos|>",
        "eos_token": "<|eos|>",
    }
    tokenizer.add_special_tokens(special_tokens)
    tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def build_model(tokenizer: GPT2TokenizerFast) -> GPT2LMHeadModel:
    config = GPT2Config(
        vocab_size=len(tokenizer),
        n_positions=512,
        n_ctx=512,
        n_embd=384,
        n_layer=8,
        n_head=6,
    )
    model = GPT2LMHeadModel(config)
    model.resize_token_embeddings(len(tokenizer))
    return model


def tokenize_function(examples, tokenizer: GPT2TokenizerFast, max_length: int = 512):
    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=max_length,
    )


def prepare_dataset(text_samples: List[str], tokenizer: GPT2TokenizerFast) -> Dataset:
    ds = Dataset.from_dict({"text": text_samples})
    ds = ds.map(
        lambda x: tokenize_function(x, tokenizer),
        batched=True,
        remove_columns=["text"],
    )
    ds = ds.map(lambda x: {"labels": x["input_ids"]}, batched=True)
    return ds


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"{DATA_PATH} not found. Run generate_sql_training_data.py first.")

    traces = load_traces(DATA_PATH)
    print(f"Loaded {len(traces)} traces from {DATA_PATH}")
    text_samples = build_text_samples(traces)
    print(f"Built {len(text_samples)} text samples (2 per trace).")

    tokenizer = build_tokenizer()
    model = build_model(tokenizer)

    dataset = prepare_dataset(text_samples, tokenizer)

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")
    model.to(device)

    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        overwrite_output_dir=True,
        num_train_epochs=5,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=5e-4,
        weight_decay=0.01,
        warmup_ratio=0.05,
        logging_steps=10,
        save_steps=200,
        save_total_limit=2,
        fp16=False,
        bf16=False,
        no_cuda=True,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
    )

    trainer.train()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Saved small SQL SLM to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
