import csv
import importlib.util
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None


class LatentActionDataset(Dataset):
    """Dataset for precomputed condition/target VAE latents and action embeddings."""

    def __init__(
        self,
        manifest_path: str,
        target_column: str = "target_latent",
        condition_column: str = "condition_latent",
        action_column: str = "action_embedding",
        target_ids_column: str = "target_ids",
        condition_ids_column: str = "condition_ids",
        target_key: Optional[str] = None,
        condition_key: Optional[str] = None,
        action_key: Optional[str] = None,
        ids_key: Optional[str] = None,
    ):
        self.manifest_path = Path(manifest_path)
        self.base_dir = self.manifest_path.parent
        self.target_column = target_column
        self.condition_column = condition_column
        self.action_column = action_column
        self.target_ids_column = target_ids_column
        self.condition_ids_column = condition_ids_column
        self.target_key = target_key
        self.condition_key = condition_key
        self.action_key = action_key
        self.ids_key = ids_key
        self.rows = self._load_manifest(self.manifest_path)

        if not self.rows:
            raise ValueError(f"No samples found in manifest: {self.manifest_path}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        sample = {
            "target_latents": self._load_tensor(row[self.target_column], self.target_key).float(),
            "condition_latents": self._load_tensor(row[self.condition_column], self.condition_key).float(),
            "action_embedding": self._load_action(row[self.action_column]).float(),
        }

        if self.target_ids_column in row and row[self.target_ids_column]:
            sample["target_ids"] = self._load_tensor(row[self.target_ids_column], self.ids_key).float()
        if self.condition_ids_column in row and row[self.condition_ids_column]:
            sample["condition_ids"] = self._load_tensor(row[self.condition_ids_column], self.ids_key).float()

        return sample

    def _load_manifest(self, path: Path) -> List[Dict[str, Any]]:
        suffix = path.suffix.lower()
        if suffix == ".jsonl":
            return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
            return data["data"] if isinstance(data, dict) and "data" in data else data
        if suffix == ".csv":
            with path.open("r", encoding="utf-8", newline="") as f:
                return list(csv.DictReader(f))
        if suffix == ".parquet":
            if load_dataset is None:
                raise ImportError("Install datasets to read parquet manifests.")
            return list(load_dataset("parquet", data_files=str(path), split="train"))
        raise ValueError(f"Unsupported manifest type: {path}")

    def _load_action(self, value):
        path = self._resolve_path(value)
        if path.exists():
            return self._load_tensor(value, self.action_key)
        try:
            return torch.tensor(json.loads(value))
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Action embedding must be a tensor path or JSON list, got: {value}"
            ) from exc

    def _load_tensor(self, value, key: Optional[str] = None):
        path = self._resolve_path(value)
        suffix = path.suffix.lower()
        if suffix in {".pt", ".pth"}:
            data = torch.load(path, map_location="cpu")
            return self._select_tensor(data, key, path)
        if suffix == ".npy":
            return torch.from_numpy(np.load(path))
        if suffix == ".npz":
            data = np.load(path)
            selected_key = key or next(iter(data.keys()))
            return torch.from_numpy(data[selected_key])
        if suffix == ".safetensors":
            from safetensors.torch import load_file

            data = load_file(str(path), device="cpu")
            return self._select_tensor(data, key, path)
        raise ValueError(f"Unsupported tensor file type: {path}")

    def _select_tensor(self, data, key: Optional[str], path: Path):
        if isinstance(data, torch.Tensor):
            return data
        if not isinstance(data, dict):
            raise TypeError(f"Expected tensor or dict in {path}, got {type(data)}")
        selected_key = key or next(iter(data.keys()))
        return data[selected_key]

    def _resolve_path(self, value) -> Path:
        path = Path(str(value))
        return path if path.is_absolute() else self.base_dir / path


class UltrasoundPairLatentAdapter(Dataset):
    """Adapter for the existing ultrasound_pair.py dataset with latent_root enabled."""

    def __init__(
        self,
        dataset_file: str,
        data_root: str,
        latent_root: str,
        split: str = "train",
        image_size: int = 224,
        max_pair_distance: int = 60,
        val_case_file: Optional[str] = None,
        normalize_pose_flag: bool = True,
        max_cases: Optional[int] = None,
        cache_dir: Optional[str] = None,
        sampling_strategy: Optional[Dict[str, float]] = None,
    ):
        module = self._load_dataset_module(dataset_file)
        base_dataset = module.UltrasoundPairDataset
        self.dataset = base_dataset(
            data_root=data_root,
            split=split,
            image_size=image_size,
            max_pair_distance=max_pair_distance,
            val_case_file=val_case_file,
            normalize_pose_flag=normalize_pose_flag,
            max_cases=max_cases,
            cache_dir=cache_dir,
            sampling_strategy=sampling_strategy,
            latent_root=latent_root,
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = self.dataset[index]
        return {
            "target_latents": sample["z_target"],
            "condition_latents": sample["z_cond"],
            "action_embedding": sample["relative_pose"],
        }

    def _load_dataset_module(self, dataset_file: str):
        path = Path(dataset_file).resolve()
        spec = importlib.util.spec_from_file_location("external_ultrasound_pair", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not import ultrasound dataset from {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
