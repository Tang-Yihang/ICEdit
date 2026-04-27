# Latent Action FLUX LoRA

Standalone training code for:

```text
condition latent tokens + action embedding -> target latent tokens
```

The code is intentionally outside the cloned `ICEdit/` git repository. It reuses ICEdit's FLUX transformer wrapper from:

```text
C:/yihang/GitHub项目/ICEdit/ICEdit/train
```

## Existing Ultrasound Pair Dataset

The default config reuses the outer `ultrasound_pair.py` directly:

```yaml
dataset:
  type: "ultrasound_pair_latent"
  dataset_file: "C:/yihang/GitHub项目/ICEdit/ultrasound_pair.py"
  data_root: "C:/path/to/your/ultrasound_dataset"
  latent_root: "C:/path/to/your/vae_latents"
```

It expects the latent layout already documented in `ultrasound_pair.py`:

```text
{latent_root}/images/{case_id}/{stem}.pt
```

The dataset returns:

```text
z_cond -> condition_latents
z_target -> target_latents
relative_pose -> action_embedding
```

Because `relative_pose` is 6D, set:

```yaml
action_embedding_dim: 6
```

## Optional Manifest

You can still use a `csv`, `json`, `jsonl`, or `parquet` manifest by setting `dataset.type: "manifest"`. Default columns:

```csv
target_latent,condition_latent,action_embedding,target_ids,condition_ids
latents/case001_target.pt,latents/case001_cond.pt,actions/case001_action.pt,,
```

`target_ids` and `condition_ids` are optional. If your latents are unpacked VAE grids shaped `[C,H,W]`, token ids are inferred automatically. If your latents are already packed as `[T,D]`, either provide ids files or set `target_token_grid` and `condition_token_grid` in `latent_action_flux_config.yaml`.

Action embeddings can be saved tensor files (`.pt`, `.pth`, `.npy`, `.npz`, `.safetensors`) or inline JSON lists.

## Tensor Shapes

Supported latent shapes per sample:

```text
[T, D]       packed FLUX latent tokens
[C, H, W]    unpacked VAE latent grid
```

Supported action shapes per sample:

```text
[D]          one action embedding
[L, D]       action token sequence
```

## Train

Edit `C:/yihang/GitHub项目/ICEdit/latent_action_flux_config.yaml`, then run from the outer main directory:

```bash
python -m latent_action_flux.train --config latent_action_flux_config.yaml
```

The trainable parameters are:

```text
FLUX transformer LoRA
action_token_projector
action_pooled_projector
```

The base FLUX transformer, VAE, and text encoders are frozen.
