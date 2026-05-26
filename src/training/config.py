"""
Training configuration dataclass for SFT fine-tuning.

Defines all hyperparameters, paths, and training options with sensible defaults
tuned for small LMs (1.5B-3B parameters) on schema-mapping tasks.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TrainingConfig:
    """Configuration for SFT training with LoRA/QLoRA."""

    # === Model ===
    model_name: str = "Qwen/Qwen2.5-3B"
    trust_remote_code: bool = True
    torch_dtype: str = "bfloat16"
    attn_implementation: Optional[str] = "flash_attention_2"

    # === Data ===
    train_data: str = "generated/train/sft_train.jsonl"
    eval_data: Optional[str] = None
    max_length: int = 4096
    num_proc: int = 4

    # === LoRA ===
    use_lora: bool = True
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj",
                                  "gate_proj", "up_proj", "down_proj"]
    )

    # === QLoRA ===
    use_qlora: bool = False
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True

    # === Training ===
    output_dir: str = "models/sft/qwen25_3b"
    num_epochs: int = 3
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    lr_scheduler_type: str = "cosine"
    max_grad_norm: float = 1.0

    # === Evaluation & Logging ===
    eval_steps: int = 100
    save_steps: int = 200
    logging_steps: int = 10
    save_total_limit: int = 3
    eval_strategy: str = "steps"
    metric_for_best_model: str = "eval_loss"
    greater_is_better: bool = False
    load_best_model_at_end: bool = True

    # === Hardware ===
    bf16: bool = True
    fp16: bool = False
    gradient_checkpointing: bool = True
    dataloader_num_workers: int = 4
    dataloader_pin_memory: bool = True

    # === Misc ===
    seed: int = 42
    report_to: str = "tensorboard"
    run_name: Optional[str] = None
    resume_from_checkpoint: Optional[str] = None

    def __post_init__(self):
        if self.use_qlora:
            self.use_lora = True
        if self.fp16 and self.bf16:
            raise ValueError("Cannot enable both fp16 and bf16 simultaneously.")
        if self.run_name is None:
            model_short = self.model_name.split("/")[-1].lower().replace("-", "_")
            self.run_name = f"sft_{model_short}_r{self.lora_rank}_lr{self.learning_rate}"

    @property
    def effective_batch_size(self) -> int:
        return self.batch_size * self.gradient_accumulation_steps
