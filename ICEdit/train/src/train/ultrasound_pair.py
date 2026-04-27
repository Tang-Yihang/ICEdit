import csv
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from torch.utils.data import Dataset
import torchvision.transforms as T

try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


class UltrasoundPairDataset(Dataset):
    """
    Paired ultrasound dataset for condition-image + instruction -> target-image training.

    Each sample returns the same fields as the ICEdit edit datasets:
    - image: left condition image and right target image concatenated horizontally
    - condition: mask with the target/right half set to 1
    - description: condition-to-target instruction
    """

    def __init__(
        self,
        path,
        condition_size: int = 512,
        target_size: int = 512,
        drop_text_prob: float = 0.1,
        condition_dir: str = "condition",
        target_dir: str = "target",
        instruction: str = "predict the target ultrasound image from the condition ultrasound image",
        action_column: str = "action",
        instruction_column: str = "instruction",
        condition_column: str = "condition_image",
        target_column: str = "target_image",
        prompt_template: str = "A diptych with two side-by-side ultrasound images. On the right, the ultrasound image is the target result corresponding to the condition image on the left: {instruction}",
        return_pil_image: bool = False,
    ):
        self.root = Path(path)
        self.condition_size = condition_size
        self.target_size = target_size
        self.drop_text_prob = drop_text_prob
        self.default_instruction = instruction
        self.action_column = action_column
        self.instruction_column = instruction_column
        self.condition_column = condition_column
        self.target_column = target_column
        self.prompt_template = prompt_template
        self.return_pil_image = return_pil_image
        self.to_tensor = T.ToTensor()

        self.samples = self._load_samples(condition_dir, target_dir)
        if not self.samples:
            raise ValueError(f"No ultrasound pairs found at {self.root}")

        print(f"THIS IS ULTRASOUND_PAIR! Loaded {len(self.samples)} paired samples from {self.root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        condition_image = self._load_image(sample["condition_image"])
        target_image = self._load_image(sample["target_image"])

        condition_image = condition_image.resize((self.condition_size, self.condition_size)).convert("RGB")
        target_image = target_image.resize((self.target_size, self.target_size)).convert("RGB")

        combined_image = Image.new("RGB", (self.condition_size + self.target_size, self.condition_size))
        combined_image.paste(condition_image, (0, 0))
        combined_image.paste(target_image, (self.condition_size, 0))

        mask = Image.new("L", (self.condition_size + self.target_size, self.condition_size), 0)
        draw = ImageDraw.Draw(mask)
        draw.rectangle([self.condition_size, 0, self.condition_size + self.target_size, self.condition_size], fill=255)

        instruction = sample.get("instruction") or self.default_instruction
        description = self.prompt_template.format(instruction=instruction)
        if random.random() < self.drop_text_prob:
            description = " "

        return {
            "image": self.to_tensor(combined_image),
            "condition": self.to_tensor(mask),
            "condition_type": "edit",
            "description": description,
            "position_delta": np.array([0, 0]),
            **({"pil_image": [target_image, combined_image]} if self.return_pil_image else {}),
        }

    def _load_samples(self, condition_dir, target_dir):
        if self.root.is_file():
            return self._load_manifest(self.root)

        manifest = self._find_manifest(self.root)
        if manifest is not None:
            return self._load_manifest(manifest)

        return self._load_from_pair_dirs(self.root / condition_dir, self.root / target_dir)

    def _find_manifest(self, root):
        for name in ("metadata.jsonl", "metadata.json", "metadata.csv", "metadata.parquet", "pairs.jsonl", "pairs.json", "pairs.csv", "pairs.parquet"):
            candidate = root / name
            if candidate.exists():
                return candidate
        return None

    def _load_manifest(self, manifest_path):
        suffix = manifest_path.suffix.lower()
        if suffix == ".jsonl":
            rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        elif suffix == ".json":
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            rows = data["data"] if isinstance(data, dict) and "data" in data else data
        elif suffix == ".csv":
            with manifest_path.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
        elif suffix == ".parquet":
            if load_dataset is None:
                raise ImportError("datasets is required to load parquet ultrasound manifests")
            rows = list(load_dataset("parquet", data_files=str(manifest_path), split="train"))
        else:
            raise ValueError(f"Unsupported ultrasound manifest type: {manifest_path}")

        base_dir = manifest_path.parent
        samples = []
        for row in rows:
            condition_path = self._pick_first(row, self.condition_column, "condition", "source", "source_img", "src_img", "input_image", "input")
            target_path = self._pick_first(row, self.target_column, "target", "target_img", "edited_img", "output_image", "output")
            if condition_path is None or target_path is None:
                raise KeyError(
                    f"Manifest rows must contain condition/target columns. "
                    f"Expected '{self.condition_column}' and '{self.target_column}' or common aliases."
                )
            samples.append(
                {
                    "condition_image": self._resolve_path(condition_path, base_dir),
                    "target_image": self._resolve_path(target_path, base_dir),
                    "instruction": self._pick_first(
                        row,
                        self.action_column,
                        self.instruction_column,
                        "prompt",
                        "description",
                        "text",
                        default=self.default_instruction,
                    ),
                }
            )
        return samples

    def _load_from_pair_dirs(self, condition_dir, target_dir):
        if not condition_dir.exists() or not target_dir.exists():
            raise FileNotFoundError(
                f"Expected either a manifest file or paired directories: {condition_dir} and {target_dir}"
            )

        target_by_stem = {
            path.stem: path
            for path in target_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        }

        samples = []
        for condition_path in sorted(condition_dir.iterdir()):
            if not condition_path.is_file() or condition_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            target_path = target_by_stem.get(condition_path.stem)
            if target_path is not None:
                samples.append(
                    {
                        "condition_image": condition_path,
                        "target_image": target_path,
                        "instruction": self.default_instruction,
                    }
                )
        return samples

    def _load_image(self, value):
        if isinstance(value, Image.Image):
            return value
        return Image.open(value)

    def _resolve_path(self, value, base_dir):
        if isinstance(value, Image.Image):
            return value
        path = Path(value)
        return path if path.is_absolute() else base_dir / path

    def _pick_first(self, row, *keys, default=None):
        for key in keys:
            if key in row and row[key] not in (None, ""):
                return row[key]
        return default
