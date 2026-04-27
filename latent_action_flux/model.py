import importlib
import math
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import lightning as L
import torch
import torch.nn as nn
from diffusers.pipelines import FluxPipeline, FluxFillPipeline
from peft import LoraConfig, get_peft_model_state_dict


PIPELINES = {
    "FluxPipeline": FluxPipeline,
    "FluxFillPipeline": FluxFillPipeline,
}


class LatentActionFluxLoraModel(L.LightningModule):
    """LoRA trains FLUX on target latent prediction conditioned by latent tokens and action embeddings."""

    def __init__(
        self,
        flux_path: str,
        icedit_train_path: str,
        action_embedding_dim: int,
        lora_config: Dict,
        optimizer_config: Dict,
        pipeline_class: str = "FluxPipeline",
        dtype: str = "bfloat16",
        model_config: Optional[Dict] = None,
        gradient_checkpointing: bool = False,
        target_token_grid: Optional[Tuple[int, int]] = None,
        condition_token_grid: Optional[Tuple[int, int]] = None,
        raw_vae_latents: bool = True,
        use_offset_noise: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["lora_config", "optimizer_config"])
        self.model_config = model_config or {}
        self.optimizer_config = optimizer_config
        self.target_token_grid = tuple(target_token_grid) if target_token_grid else None
        self.condition_token_grid = tuple(condition_token_grid) if condition_token_grid else None
        self.raw_vae_latents = raw_vae_latents
        self.use_offset_noise = use_offset_noise

        train_path = Path(icedit_train_path)
        if str(train_path) not in sys.path:
            sys.path.insert(0, str(train_path))
        self.transformer_forward = importlib.import_module("src.flux.transformer").tranformer_forward

        torch_dtype = getattr(torch, dtype)
        pipeline_cls = PIPELINES[pipeline_class]
        self.pipe = pipeline_cls.from_pretrained(flux_path).to(dtype=torch_dtype)
        self.transformer = self.pipe.transformer
        self.transformer.gradient_checkpointing = gradient_checkpointing
        self.transformer.train()

        if hasattr(self.pipe, "text_encoder") and self.pipe.text_encoder is not None:
            self.pipe.text_encoder.requires_grad_(False)
        if hasattr(self.pipe, "text_encoder_2") and self.pipe.text_encoder_2 is not None:
            self.pipe.text_encoder_2.requires_grad_(False)
        if hasattr(self.pipe, "vae") and self.pipe.vae is not None:
            self.pipe.vae.requires_grad_(False).eval()

        joint_attention_dim = self.transformer.config.joint_attention_dim
        pooled_projection_dim = self.transformer.config.pooled_projection_dim
        self.action_token_projector = nn.Linear(action_embedding_dim, joint_attention_dim)
        self.action_pooled_projector = nn.Linear(action_embedding_dim, pooled_projection_dim)

        self.transformer.add_adapter(LoraConfig(**lora_config))
        self.lora_layers = [param for param in self.transformer.parameters() if param.requires_grad]
        self.to(dtype=torch_dtype)

    def configure_optimizers(self):
        self.transformer.requires_grad_(False)
        for param in self.lora_layers:
            param.requires_grad_(True)

        params = list(self.lora_layers)
        params += list(self.action_token_projector.parameters())
        params += list(self.action_pooled_projector.parameters())

        opt_config = self.optimizer_config
        if opt_config["type"] == "AdamW":
            return torch.optim.AdamW(params, **opt_config["params"])
        if opt_config["type"] == "SGD":
            return torch.optim.SGD(params, **opt_config["params"])
        if opt_config["type"] == "Prodigy":
            import prodigyopt

            return prodigyopt.Prodigy(params, **opt_config["params"])
        raise NotImplementedError(f"Unsupported optimizer: {opt_config['type']}")

    def training_step(self, batch, batch_idx):
        loss = self.step(batch)
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=False)
        return loss

    def step(self, batch):
        target_latents, target_ids = self._prepare_latents_and_ids(
            batch["target_latents"],
            batch.get("target_ids"),
            self.target_token_grid,
        )
        condition_latents, condition_ids = self._prepare_latents_and_ids(
            batch["condition_latents"],
            batch.get("condition_ids"),
            self.condition_token_grid,
        )
        action_tokens, pooled_action, action_ids = self._prepare_action(batch["action_embedding"])

        target_latents = target_latents.to(device=self.device, dtype=self.dtype)
        condition_latents = condition_latents.to(device=self.device, dtype=self.dtype)
        target_ids = target_ids.to(device=self.device, dtype=self.dtype)
        condition_ids = condition_ids.to(device=self.device, dtype=self.dtype)
        action_ids = action_ids.to(device=self.device, dtype=self.dtype)

        batch_size = target_latents.shape[0]
        t = torch.sigmoid(torch.randn((batch_size,), device=self.device))
        noise = torch.randn_like(target_latents)
        if self.use_offset_noise:
            noise = noise + 0.1 * torch.randn(noise.shape[0], 1, noise.shape[2], device=self.device, dtype=noise.dtype)

        t_view = t[:, None, None]
        noisy_latents = ((1 - t_view) * target_latents + t_view * noise).to(self.dtype)
        guidance = torch.ones_like(t) if self.transformer.config.guidance_embeds else None

        pred = self.transformer_forward(
            self.transformer,
            condition_latents=condition_latents,
            condition_ids=condition_ids,
            condition_type_ids=None,
            model_config=self.model_config,
            hidden_states=noisy_latents,
            encoder_hidden_states=action_tokens,
            pooled_projections=pooled_action,
            timestep=t,
            img_ids=target_ids,
            txt_ids=action_ids,
            guidance=guidance,
            joint_attention_kwargs=None,
            return_dict=False,
        )[0]
        return torch.nn.functional.mse_loss(pred, noise - target_latents, reduction="mean")

    def save_lora(self, path: str):
        Path(path).mkdir(parents=True, exist_ok=True)
        self.pipe.save_lora_weights(
            save_directory=path,
            transformer_lora_layers=get_peft_model_state_dict(self.transformer),
            safe_serialization=True,
        )
        torch.save(
            {
                "action_token_projector": self.action_token_projector.state_dict(),
                "action_pooled_projector": self.action_pooled_projector.state_dict(),
            },
            Path(path) / "action_projectors.pt",
        )

    def _prepare_action(self, action_embedding):
        action_embedding = action_embedding.to(device=self.device, dtype=self.dtype)
        if action_embedding.ndim == 2:
            action_embedding = action_embedding[:, None, :]
        if action_embedding.ndim != 3:
            raise ValueError(f"action_embedding must be [B,D] or [B,L,D], got {action_embedding.shape}")

        action_tokens = self.action_token_projector(action_embedding)
        pooled_action = self.action_pooled_projector(action_embedding.mean(dim=1))
        action_ids = torch.zeros(action_tokens.shape[1], 3, device=self.device, dtype=self.dtype)
        return action_tokens, pooled_action, action_ids

    def _prepare_latents_and_ids(self, latents, ids, configured_grid):
        latents = latents.to(device=self.device, dtype=self.dtype)
        latents = self._normalize_vae_latents(latents)
        if latents.ndim == 4:
            batch_size, channels, height, width = latents.shape
            tokens = self.pipe._pack_latents(latents, batch_size, channels, height, width)
            token_ids = self._prepare_ids_for_unpacked_latents(tokens.shape[1], batch_size, height, width)
            return tokens, token_ids

        if latents.ndim != 3:
            raise ValueError(f"Latents must be packed [B,T,D] or unpacked [B,C,H,W], got {latents.shape}")

        if ids is not None:
            token_ids = ids[0] if ids.ndim == 3 else ids
            return latents, token_ids

        token_ids = self._prepare_ids_for_packed_latents(latents.shape[1], configured_grid)
        return latents, token_ids

    def _prepare_ids_for_unpacked_latents(self, token_count, batch_size, height, width):
        ids = self.pipe._prepare_latent_image_ids(batch_size, height, width, self.device, self.dtype)
        if ids.shape[0] != token_count:
            ids = self.pipe._prepare_latent_image_ids(batch_size, height // 2, width // 2, self.device, self.dtype)
        if ids.shape[0] != token_count:
            raise ValueError(f"Could not create {token_count} image ids from unpacked latent shape {(height, width)}")
        return ids

    def _prepare_ids_for_packed_latents(self, token_count, configured_grid):
        if configured_grid is None:
            side = int(math.sqrt(token_count))
            if side * side != token_count:
                raise ValueError(
                    "Packed latents need target_token_grid/condition_token_grid in config "
                    f"when token count is not square. Got {token_count} tokens."
                )
            rows, cols = side, side
        else:
            rows, cols = configured_grid
            if rows * cols != token_count:
                raise ValueError(f"Configured token grid {(rows, cols)} does not match {token_count} tokens")

        return self.pipe._prepare_latent_image_ids(1, rows, cols, self.device, self.dtype)

    def _normalize_vae_latents(self, latents):
        if not self.raw_vae_latents:
            return latents
        vae_config = getattr(self.pipe, "vae", None).config if getattr(self.pipe, "vae", None) is not None else None
        shift = getattr(vae_config, "shift_factor", 0.0)
        scale = getattr(vae_config, "scaling_factor", 1.0)
        return (latents - shift) * scale
