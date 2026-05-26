#!/usr/bin/env python3
"""
CLI entry point for SFT fine-tuning on CanonExportBench data.

Trains small language models (Qwen2.5-1.5B/3B, Llama-3.2-3B) using LoRA/QLoRA
on schema-mapping conversation data.

Required packages:
    transformers>=4.40.0
    peft>=0.10.0
    bitsandbytes>=0.43.0
    datasets>=2.19.0
    accelerate>=0.29.0
    torch>=2.1.0
    trl>=0.8.0

Example usage:
    python scripts/train_sft.py \\
        --model_name Qwen/Qwen2.5-3B \\
        --train_data generated/train/sft_train.jsonl \\
        --eval_data generated/dev/benchmark.jsonl \\
        --output_dir models/sft/qwen25_3b \\
        --lora_rank 16 \\
        --learning_rate 2e-4 \\
        --num_epochs 3 \\
        --batch_size 4 \\
        --max_length 4096 \\
        --use_qlora
"""

import argparse
import sys
from pathlib import Path

# Ensure the src directory is on the path
_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root / "src"))

from training.config import TrainingConfig
from training.sft_trainer import SFTTrainerPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SFT fine-tuning for schema-mapping models (LoRA/QLoRA)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Model
    model_group = parser.add_argument_group("Model")
    model_group.add_argument(
        "--model_name", type=str, default="Qwen/Qwen2.5-3B",
        help="HuggingFace model name or local path",
    )
    model_group.add_argument(
        "--torch_dtype", type=str, default="bfloat16",
        choices=["float32", "float16", "bfloat16"],
        help="Model precision dtype",
    )
    model_group.add_argument(
        "--attn_implementation", type=str, default="flash_attention_2",
        help="Attention implementation (flash_attention_2, eager, sdpa). "
             "Set to empty string to use model default.",
    )

    # Data
    data_group = parser.add_argument_group("Data")
    data_group.add_argument(
        "--train_data", type=str, required=True,
        help="Path to training JSONL file (messages format)",
    )
    data_group.add_argument(
        "--eval_data", type=str, default=None,
        help="Path to evaluation JSONL file (optional)",
    )
    data_group.add_argument(
        "--max_length", type=int, default=4096,
        help="Maximum sequence length for tokenization",
    )
    data_group.add_argument(
        "--num_proc", type=int, default=4,
        help="Number of processes for data preprocessing",
    )

    # LoRA
    lora_group = parser.add_argument_group("LoRA")
    lora_group.add_argument(
        "--lora_rank", type=int, default=16,
        help="LoRA rank (r)",
    )
    lora_group.add_argument(
        "--lora_alpha", type=int, default=32,
        help="LoRA alpha scaling factor",
    )
    lora_group.add_argument(
        "--lora_dropout", type=float, default=0.05,
        help="LoRA dropout probability",
    )
    lora_group.add_argument(
        "--use_qlora", action="store_true",
        help="Enable QLoRA (4-bit quantization)",
    )
    lora_group.add_argument(
        "--no_lora", action="store_true",
        help="Disable LoRA entirely (full fine-tuning)",
    )

    # Training
    train_group = parser.add_argument_group("Training")
    train_group.add_argument(
        "--output_dir", type=str, default="models/sft/qwen25_3b",
        help="Directory for checkpoints and final model",
    )
    train_group.add_argument(
        "--num_epochs", type=int, default=3,
        help="Number of training epochs",
    )
    train_group.add_argument(
        "--batch_size", type=int, default=4,
        help="Per-device training batch size",
    )
    train_group.add_argument(
        "--gradient_accumulation_steps", type=int, default=4,
        help="Gradient accumulation steps",
    )
    train_group.add_argument(
        "--learning_rate", type=float, default=2e-4,
        help="Peak learning rate",
    )
    train_group.add_argument(
        "--weight_decay", type=float, default=0.01,
        help="Weight decay coefficient",
    )
    train_group.add_argument(
        "--warmup_ratio", type=float, default=0.05,
        help="Warmup ratio of total training steps",
    )
    train_group.add_argument(
        "--lr_scheduler_type", type=str, default="cosine",
        choices=["linear", "cosine", "cosine_with_restarts", "constant", "constant_with_warmup"],
        help="Learning rate scheduler type",
    )
    train_group.add_argument(
        "--max_grad_norm", type=float, default=1.0,
        help="Maximum gradient norm for clipping",
    )
    train_group.add_argument(
        "--gradient_checkpointing", action="store_true", default=True,
        help="Enable gradient checkpointing to save memory",
    )
    train_group.add_argument(
        "--no_gradient_checkpointing", action="store_true",
        help="Disable gradient checkpointing",
    )

    # Evaluation & Logging
    log_group = parser.add_argument_group("Logging")
    log_group.add_argument(
        "--eval_steps", type=int, default=100,
        help="Evaluate every N steps",
    )
    log_group.add_argument(
        "--save_steps", type=int, default=200,
        help="Save checkpoint every N steps",
    )
    log_group.add_argument(
        "--logging_steps", type=int, default=10,
        help="Log metrics every N steps",
    )
    log_group.add_argument(
        "--save_total_limit", type=int, default=3,
        help="Maximum number of checkpoints to keep",
    )
    log_group.add_argument(
        "--report_to", type=str, default="tensorboard",
        choices=["tensorboard", "wandb", "none"],
        help="Experiment tracker to report to",
    )
    log_group.add_argument(
        "--run_name", type=str, default=None,
        help="Run name for experiment tracking (auto-generated if not set)",
    )

    # Hardware
    hw_group = parser.add_argument_group("Hardware")
    hw_group.add_argument(
        "--bf16", action="store_true", default=True,
        help="Use bfloat16 mixed precision",
    )
    hw_group.add_argument(
        "--fp16", action="store_true",
        help="Use float16 mixed precision (use bf16 if hardware supports it)",
    )

    # Misc
    misc_group = parser.add_argument_group("Misc")
    misc_group.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility",
    )
    misc_group.add_argument(
        "--resume_from_checkpoint", type=str, default=None,
        help="Path to checkpoint directory to resume from",
    )

    return parser.parse_args()


def build_config(args: argparse.Namespace) -> TrainingConfig:
    """Convert CLI args to TrainingConfig dataclass."""
    config = TrainingConfig(
        model_name=args.model_name,
        torch_dtype=args.torch_dtype,
        attn_implementation=args.attn_implementation or None,
        train_data=args.train_data,
        eval_data=args.eval_data,
        max_length=args.max_length,
        num_proc=args.num_proc,
        use_lora=not args.no_lora,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        use_qlora=args.use_qlora,
        output_dir=args.output_dir,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type=args.lr_scheduler_type,
        max_grad_norm=args.max_grad_norm,
        gradient_checkpointing=args.gradient_checkpointing and not args.no_gradient_checkpointing,
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        logging_steps=args.logging_steps,
        save_total_limit=args.save_total_limit,
        report_to=args.report_to,
        run_name=args.run_name,
        bf16=args.bf16 and not args.fp16,
        fp16=args.fp16,
        seed=args.seed,
        resume_from_checkpoint=args.resume_from_checkpoint,
    )
    return config


def main():
    args = parse_args()

    print(f"\n{'='*60}")
    print(f"  CanonExportBench SFT Training")
    print(f"{'='*60}")
    print(f"  Model:          {args.model_name}")
    print(f"  Train data:     {args.train_data}")
    print(f"  Eval data:      {args.eval_data or '(none)'}")
    print(f"  Output:         {args.output_dir}")
    print(f"  LoRA rank:      {args.lora_rank}")
    print(f"  QLoRA:          {args.use_qlora}")
    print(f"  LR:             {args.learning_rate}")
    print(f"  Epochs:         {args.num_epochs}")
    print(f"  Batch size:     {args.batch_size} x {args.gradient_accumulation_steps} (accum)")
    print(f"  Max length:     {args.max_length}")
    print(f"{'='*60}\n")

    config = build_config(args)
    pipeline = SFTTrainerPipeline(config)

    try:
        output_path = pipeline.run()
        print(f"\nTraining complete! Final model saved to: {output_path}")
    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\nTraining failed: {e}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
