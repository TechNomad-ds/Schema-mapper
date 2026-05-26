"""
Training module for Schema-mapper SFT fine-tuning.

Provides LoRA/QLoRA-based supervised fine-tuning for small language models
on the CanonExportBench dataset.

Required packages:
    transformers>=4.40.0
    peft>=0.10.0
    bitsandbytes>=0.43.0
    datasets>=2.19.0
    accelerate>=0.29.0
    torch>=2.1.0
    trl>=0.8.0
"""

from .config import TrainingConfig
from .sft_trainer import SFTTrainerPipeline

__all__ = ["TrainingConfig", "SFTTrainerPipeline"]
