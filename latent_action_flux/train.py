import argparse
import shutil
import time
from pathlib import Path

import lightning as L
import torch
import yaml
from torch.utils.data import DataLoader

from .data import LatentActionDataset, UltrasoundPairLatentAdapter
from .model import LatentActionFluxLoraModel


class SaveLatentActionLoraCallback(L.Callback):
    def __init__(self, save_dir: Path, save_interval: int):
        self.save_dir = save_dir
        self.save_interval = save_interval

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        step = trainer.global_step
        if self.save_interval > 0 and step > 0 and step % self.save_interval == 0:
            pl_module.save_lora(str(self.save_dir / f"step-{step}"))

    def on_train_end(self, trainer, pl_module):
        pl_module.save_lora(str(self.save_dir / "final"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    seed = config.get("seed", 666)
    L.seed_everything(seed)
    torch.set_float32_matmul_precision(config.get("float32_matmul_precision", "high"))

    dataset_config = config["dataset"].copy()
    dataset_type = dataset_config.pop("type", "manifest")
    if dataset_type == "manifest":
        dataset = LatentActionDataset(**dataset_config)
    elif dataset_type == "ultrasound_pair_latent":
        dataset = UltrasoundPairLatentAdapter(**dataset_config)
    else:
        raise ValueError(f"Unsupported dataset type: {dataset_type}")
    loader = DataLoader(
        dataset,
        batch_size=config["train"]["batch_size"],
        shuffle=True,
        num_workers=config["train"].get("dataloader_workers", 4),
        pin_memory=True,
    )

    model = LatentActionFluxLoraModel(
        flux_path=config["flux_path"],
        icedit_train_path=config["icedit_train_path"],
        action_embedding_dim=config["action_embedding_dim"],
        pipeline_class=config.get("pipeline_class", "FluxPipeline"),
        dtype=config.get("dtype", "bfloat16"),
        lora_config=config["train"]["lora_config"],
        optimizer_config=config["train"]["optimizer"],
        model_config=config.get("model", {}),
        gradient_checkpointing=config["train"].get("gradient_checkpointing", False),
        target_token_grid=config.get("target_token_grid"),
        condition_token_grid=config.get("condition_token_grid"),
        raw_vae_latents=config.get("raw_vae_latents", True),
        use_offset_noise=config.get("use_offset_noise", False),
    )

    run_name = time.strftime("%Y%m%d-%H%M%S")
    save_dir = Path(config["train"].get("save_path", "runs")) / run_name
    save_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, save_dir / "config.yaml")

    callbacks = [SaveLatentActionLoraCallback(save_dir, config["train"].get("save_interval", 1000))]
    trainer = L.Trainer(
        accelerator=config["train"].get("accelerator", "gpu"),
        devices=config["train"].get("devices", 1),
        accumulate_grad_batches=config["train"].get("accumulate_grad_batches", 1),
        callbacks=callbacks,
        logger=False,
        enable_checkpointing=False,
        max_steps=config["train"].get("max_steps", -1),
        max_epochs=config["train"].get("max_epochs", -1),
        gradient_clip_val=config["train"].get("gradient_clip_val", 0.5),
        precision=config["train"].get("precision", "bf16-mixed"),
    )
    trainer.fit(model, loader)


if __name__ == "__main__":
    main()
