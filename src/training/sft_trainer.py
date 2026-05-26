"""
SFT Trainer for CanonExportBench schema-mapping models.

Supports LoRA and QLoRA fine-tuning of small language models (Qwen2.5-1.5B/3B,
Llama-3.2-3B) on conversational SFT data in JSONL format.

Required packages:
    transformers>=4.40.0
    peft>=0.10.0
    bitsandbytes>=0.43.0
    datasets>=2.19.0
    accelerate>=0.29.0
    torch>=2.1.0
    trl>=0.8.0

Usage:
    from training.config import TrainingConfig
    from training.sft_trainer import SFTTrainerPipeline

    config = TrainingConfig(model_name="Qwen/Qwen2.5-3B", use_qlora=True)
    pipeline = SFTTrainerPipeline(config)
    pipeline.run()
"""

import json
import logging
import os
import sys
from pathlib import Path
from typing import Optional

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForSeq2Seq,
    TrainingArguments,
    Trainer,
    set_seed,
)

from .config import TrainingConfig

logger = logging.getLogger(__name__)


class SFTTrainerPipeline:
    """End-to-end SFT training pipeline with LoRA/QLoRA support.

    Handles model loading, data preprocessing, training, and checkpoint
    management for conversational schema-mapping fine-tuning tasks.
    """

    def __init__(self, config: TrainingConfig):
        self.config = config
        self.tokenizer: Optional[AutoTokenizer] = None
        self.model: Optional[AutoModelForCausalLM] = None
        self.train_dataset: Optional[Dataset] = None
        self.eval_dataset: Optional[Dataset] = None

    def run(self) -> str:
        """Execute the full training pipeline.

        Returns:
            Path to the final saved model directory.
        """
        self._setup_logging()
        self._set_seed()

        logger.info("=" * 60)
        logger.info("SFT Training Pipeline - CanonExportBench")
        logger.info("=" * 60)
        logger.info(f"Model: {self.config.model_name}")
        logger.info(f"LoRA rank: {self.config.lora_rank}")
        logger.info(f"QLoRA: {self.config.use_qlora}")
        logger.info(f"Effective batch size: {self.config.effective_batch_size}")
        logger.info(f"Learning rate: {self.config.learning_rate}")
        logger.info(f"Max sequence length: {self.config.max_length}")
        logger.info("=" * 60)

        self._load_tokenizer()
        self._load_model()
        self._apply_lora()
        self._load_data()

        trainer = self._build_trainer()
        self._train(trainer)

        output_path = self._save_final_model(trainer)
        logger.info(f"Training complete. Model saved to: {output_path}")
        return output_path

    def _setup_logging(self):
        """Configure logging with both console and file handlers."""
        log_dir = Path(self.config.output_dir) / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
            handlers=[
                logging.StreamHandler(sys.stdout),
                logging.FileHandler(log_dir / "training.log", mode="a"),
            ],
        )

    def _set_seed(self):
        """Set random seed for reproducibility."""
        set_seed(self.config.seed)
        logger.info(f"Random seed set to {self.config.seed}")

    def _resolve_torch_dtype(self) -> torch.dtype:
        """Map string dtype config to torch dtype."""
        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        dtype = dtype_map.get(self.config.torch_dtype)
        if dtype is None:
            raise ValueError(
                f"Unsupported torch_dtype: {self.config.torch_dtype}. "
                f"Choose from: {list(dtype_map.keys())}"
            )
        return dtype

    def _get_quantization_config(self) -> Optional[BitsAndBytesConfig]:
        """Build BitsAndBytesConfig for QLoRA 4-bit quantization."""
        if not self.config.use_qlora:
            return None

        compute_dtype = self._resolve_torch_dtype()
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_quant_type=self.config.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=self.config.bnb_4bit_use_double_quant,
        )
        logger.info(f"QLoRA enabled: 4-bit quantization with {self.config.bnb_4bit_quant_type}")
        return bnb_config

    def _load_tokenizer(self):
        """Load and configure the tokenizer."""
        logger.info(f"Loading tokenizer: {self.config.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_name,
            trust_remote_code=self.config.trust_remote_code,
            padding_side="right",
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            logger.info("Set pad_token to eos_token")

    def _load_model(self):
        """Load the base model with optional quantization."""
        logger.info(f"Loading model: {self.config.model_name}")

        model_kwargs = {
            "pretrained_model_name_or_path": self.config.model_name,
            "trust_remote_code": self.config.trust_remote_code,
            "torch_dtype": self._resolve_torch_dtype(),
            "device_map": "auto",
        }

        quantization_config = self._get_quantization_config()
        if quantization_config is not None:
            model_kwargs["quantization_config"] = quantization_config

        if self.config.attn_implementation:
            model_kwargs["attn_implementation"] = self.config.attn_implementation

        try:
            self.model = AutoModelForCausalLM.from_pretrained(**model_kwargs)
        except Exception as e:
            if "flash_attention" in str(e).lower() or "flash attn" in str(e).lower():
                logger.warning(
                    "Flash Attention 2 not available, falling back to eager attention."
                )
                model_kwargs.pop("attn_implementation", None)
                self.model = AutoModelForCausalLM.from_pretrained(**model_kwargs)
            else:
                raise

        if self.config.use_qlora:
            self.model = prepare_model_for_kbit_training(
                self.model,
                use_gradient_checkpointing=self.config.gradient_checkpointing,
            )
        elif self.config.gradient_checkpointing:
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

        trainable_params, total_params = self._count_parameters()
        logger.info(
            f"Model loaded: {total_params / 1e6:.1f}M total params, "
            f"{trainable_params / 1e6:.1f}M trainable (before LoRA)"
        )

    def _apply_lora(self):
        """Apply LoRA adapters to the model."""
        if not self.config.use_lora:
            logger.info("LoRA disabled, training full model")
            return

        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.config.lora_rank,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            target_modules=self.config.lora_target_modules,
            bias="none",
        )

        self.model = get_peft_model(self.model, lora_config)

        trainable_params, total_params = self._count_parameters()
        logger.info(
            f"LoRA applied (rank={self.config.lora_rank}, "
            f"alpha={self.config.lora_alpha}): "
            f"{trainable_params / 1e6:.2f}M / {total_params / 1e6:.1f}M "
            f"trainable params ({100 * trainable_params / total_params:.2f}%)"
        )

    def _count_parameters(self) -> tuple[int, int]:
        """Count trainable and total model parameters."""
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.model.parameters())
        return trainable, total

    def _load_data(self):
        """Load and preprocess training/evaluation datasets from JSONL."""
        logger.info(f"Loading training data: {self.config.train_data}")
        self.train_dataset = self._load_jsonl_dataset(self.config.train_data)
        logger.info(f"Training samples: {len(self.train_dataset)}")

        if self.config.eval_data:
            logger.info(f"Loading eval data: {self.config.eval_data}")
            self.eval_dataset = self._load_jsonl_dataset(self.config.eval_data)
            logger.info(f"Eval samples: {len(self.eval_dataset)}")

    def _load_jsonl_dataset(self, path: str) -> Dataset:
        """Load a JSONL file with chat messages and tokenize.

        Expected format per line:
            {"messages": [
                {"role": "system", "content": "..."},
                {"role": "user", "content": "..."},
                {"role": "assistant", "content": "..."}
            ]}
        """
        data_path = Path(path)
        if not data_path.exists():
            raise FileNotFoundError(f"Data file not found: {data_path.absolute()}")

        records = []
        with open(data_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as e:
                    logger.warning(f"Skipping malformed JSON at line {line_num}: {e}")
                    continue

                messages = record.get("messages")
                if not messages or not isinstance(messages, list):
                    logger.warning(f"Skipping line {line_num}: missing or invalid 'messages' field")
                    continue
                records.append({"messages": messages})

        if not records:
            raise ValueError(f"No valid records found in {path}")

        logger.info(f"Loaded {len(records)} valid records from {path}")
        dataset = Dataset.from_list(records)
        dataset = dataset.map(
            self._tokenize_messages,
            batched=False,
            num_proc=self.config.num_proc,
            remove_columns=["messages"],
            desc="Tokenizing",
        )
        dataset = dataset.filter(
            lambda x: len(x["input_ids"]) > 0,
            desc="Filtering empty sequences",
        )
        return dataset

    def _tokenize_messages(self, example: dict) -> dict:
        """Tokenize a chat conversation using the model's chat template.

        Masks system and user tokens so loss is only computed on assistant responses.
        """
        messages = example["messages"]

        full_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        full_ids = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.config.max_length,
            padding=False,
            return_tensors=None,
        )

        input_ids = full_ids["input_ids"]
        attention_mask = full_ids["attention_mask"]

        labels = self._build_labels_with_masking(messages, input_ids)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    def _build_labels_with_masking(self, messages: list[dict], input_ids: list[int]) -> list[int]:
        """Build labels with non-assistant turns masked to -100.

        Strategy: tokenize the conversation up to each assistant turn boundary,
        then unmask only the assistant portion.
        """
        labels = [-100] * len(input_ids)

        assistant_messages = [
            (i, m) for i, m in enumerate(messages) if m["role"] == "assistant"
        ]

        for msg_idx, _ in assistant_messages:
            prefix_messages = messages[: msg_idx]
            full_up_to = messages[: msg_idx + 1]

            prefix_text = self.tokenizer.apply_chat_template(
                prefix_messages, tokenize=False, add_generation_prompt=True
            ) if prefix_messages else ""
            full_text = self.tokenizer.apply_chat_template(
                full_up_to, tokenize=False, add_generation_prompt=False
            )

            if prefix_text:
                prefix_ids = self.tokenizer(
                    prefix_text, truncation=True,
                    max_length=self.config.max_length, padding=False,
                )["input_ids"]
            else:
                prefix_ids = []

            full_ids = self.tokenizer(
                full_text, truncation=True,
                max_length=self.config.max_length, padding=False,
            )["input_ids"]

            start_idx = len(prefix_ids)
            end_idx = min(len(full_ids), len(input_ids))

            for i in range(start_idx, end_idx):
                labels[i] = input_ids[i]

        return labels

    def _build_trainer(self) -> Trainer:
        """Construct the HuggingFace Trainer with training arguments."""
        training_args = TrainingArguments(
            output_dir=self.config.output_dir,
            num_train_epochs=self.config.num_epochs,
            per_device_train_batch_size=self.config.batch_size,
            per_device_eval_batch_size=self.config.batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            learning_rate=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            warmup_ratio=self.config.warmup_ratio,
            lr_scheduler_type=self.config.lr_scheduler_type,
            max_grad_norm=self.config.max_grad_norm,
            bf16=self.config.bf16,
            fp16=self.config.fp16,
            eval_strategy=self.config.eval_strategy if self.eval_dataset else "no",
            eval_steps=self.config.eval_steps if self.eval_dataset else None,
            save_steps=self.config.save_steps,
            save_total_limit=self.config.save_total_limit,
            logging_steps=self.config.logging_steps,
            logging_dir=str(Path(self.config.output_dir) / "logs" / "tensorboard"),
            load_best_model_at_end=self.config.load_best_model_at_end and self.eval_dataset is not None,
            metric_for_best_model=self.config.metric_for_best_model if self.eval_dataset else None,
            greater_is_better=self.config.greater_is_better if self.eval_dataset else None,
            report_to=self.config.report_to,
            run_name=self.config.run_name,
            seed=self.config.seed,
            dataloader_num_workers=self.config.dataloader_num_workers,
            dataloader_pin_memory=self.config.dataloader_pin_memory,
            remove_unused_columns=False,
            gradient_checkpointing=self.config.gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False} if self.config.gradient_checkpointing else None,
        )

        data_collator = DataCollatorForSeq2Seq(
            tokenizer=self.tokenizer,
            padding=True,
            pad_to_multiple_of=8,
            return_tensors="pt",
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            data_collator=data_collator,
            tokenizer=self.tokenizer,
        )

        return trainer

    def _train(self, trainer: Trainer):
        """Run training with optional checkpoint resumption."""
        logger.info("Starting training...")
        resume_path = self.config.resume_from_checkpoint

        if resume_path and not Path(resume_path).exists():
            logger.warning(
                f"Checkpoint path not found: {resume_path}. Training from scratch."
            )
            resume_path = None

        train_result = trainer.train(resume_from_checkpoint=resume_path)

        metrics = train_result.metrics
        metrics["train_samples"] = len(self.train_dataset)
        trainer.log_metrics("train", metrics)
        trainer.save_metrics("train", metrics)

        if self.eval_dataset:
            logger.info("Running final evaluation...")
            eval_metrics = trainer.evaluate()
            eval_metrics["eval_samples"] = len(self.eval_dataset)
            trainer.log_metrics("eval", eval_metrics)
            trainer.save_metrics("eval", eval_metrics)

    def _save_final_model(self, trainer: Trainer) -> str:
        """Save the final model, tokenizer, and adapter weights."""
        final_dir = str(Path(self.config.output_dir) / "final")
        os.makedirs(final_dir, exist_ok=True)

        logger.info(f"Saving final model to {final_dir}")
        trainer.save_model(final_dir)
        self.tokenizer.save_pretrained(final_dir)

        config_path = Path(final_dir) / "training_config.json"
        import dataclasses
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(dataclasses.asdict(self.config), f, indent=2, ensure_ascii=False)

        logger.info(f"Training config saved to {config_path}")
        return final_dir
