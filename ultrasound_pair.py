"""
Ultrasound World Model - Paired Frame Dataset

Constructs (I1, I2, relative_pose) training triplets from cardiac ultrasound sequences.

Data layout (modified_dataset):
    {root}/{split}/images/{case_id}/*.jpg
    {root}/{split}/labels/{case_id}/*.txt
    {root}/{split}/idealx_image_prefixes.json

Data layout (total_data, no train/val subdirs):
    {root}/images/{case_id}/*.jpg
    {root}/labels/{case_id}/*.txt
    {root}/idealx_image_prefixes.json  (optional)
    + external val_case.txt for split

Label format:
    Each .txt has one line: a list of 10 sub-lists, one per standard view (plane).
    Each sub-list: [tx, ty, tz, rx, ry, rz]
        - tx/ty/tz in meters (global coord system)
        - rx/ry/rz in degrees, 'xyz' Euler convention
        - Semantics: motion FROM this frame TO the given standard view, expressed in GLOBAL frame.
    Invalid pose marker: rotation part is [-1, -1, -1].

Pair construction (A, B) with relative pose A -> B:
    Each frame is a sample (keyed only by (case, frame_idx)).
    The partner frame is sampled from the same case, requiring at least one
    COMMON valid plane with the anchor frame.
    Relative pose is computed by:
        - Translation: (pose_A[:3] - pose_B[:3]) averaged over all common valid planes.
          (In global frame, this equals t_B - t_A; plane_i terms cancel out.)
        - Rotation:    ΔR = M_B^{-1} * M_A per plane, averaged via Rotation.mean().
          (Euler subtraction is only valid for small angles; use SO(3) composition.)
"""

import os
import re
import ast
import json
import glob
import random
import hashlib
import pickle
import logging

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation as R
from torch.utils.data import Dataset
from tqdm import tqdm

logger = logging.getLogger(__name__)

NUM_PLANES = 10
# Cache format version — bump when the pickle schema changes to force rebuild.
CACHE_VERSION = 'v2'
# Standard-view frames are encoded in filenames as `..._idealN.jpg` (N = plane idx).
IDEAL_RE = re.compile(r'_ideal\d+')


# ---------------------------------------------------------------------------
# Pose utilities
# ---------------------------------------------------------------------------

def is_valid_pose(pose_list):
    """Check if a single pose [tx, ty, tz, rx, ry, rz] is valid."""
    if pose_list is None:
        return False
    arr = np.array(pose_list, dtype=np.float32)
    # Invalid marker: rotation part is [-1, -1, -1]
    if (arr[3:] == -1.0).all():
        return False
    if not np.isfinite(arr).all():
        return False
    return True


def compute_relative_pose(poses_A_all, poses_B_all, mask_A, mask_B):
    """
    Averaged relative pose from A to B, using all planes where both A and B are valid.

    Args:
        poses_A_all, poses_B_all: (10, 6) arrays, each row [tx, ty, tz, rx, ry, rz]
                                  in global frame (motion from that frame to plane i).
        mask_A, mask_B:           (10,) bool arrays indicating valid planes.

    Returns:
        (6,) np.float32 averaged relative pose [t_rel, euler_rel_xyz_degrees].
    """
    common = mask_A & mask_B
    if not common.any():
        raise ValueError("Pair has no common valid plane.")

    # --- Translation: average of (pose_A[:3] - pose_B[:3]) gives t_B - t_A (A→B) ---
    t_rels = poses_A_all[common, :3] - poses_B_all[common, :3]   # (n, 3)
    t_avg = t_rels.mean(axis=0)

    # --- Rotation: per-plane ΔR = M_B^{-1} * M_A, averaged via Rotation.mean() ---
    M_A = R.from_euler('xyz', poses_A_all[common, 3:], degrees=True)
    M_B = R.from_euler('xyz', poses_B_all[common, 3:], degrees=True)
    dR = M_B.inv() * M_A
    euler_avg = dR.mean().as_euler('xyz', degrees=True)

    return np.concatenate([t_avg, euler_avg]).astype(np.float32)


def normalize_pose(pose):
    """
    Normalize pose: convert translation from meters to millimeters (x1000),
    keep rotation in degrees as is.
    """
    result = pose.copy()
    result[:3] = result[:3] * 1000.0
    return result


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class UltrasoundPairDataset(Dataset):
    """
    Paired-frame dataset for ultrasound world model training.

    Each sample returns:
        img_cond:      (3, H, W) condition image I1 (RGB, normalized to [-1, 1])
        img_target:    (3, H, W) target image I2
        relative_pose: (6,) relative pose from I1 to I2 (averaged across common valid planes)
    """

    def __init__(
        self,
        data_root,
        split='train',
        image_size=224,
        max_pair_distance=60,
        val_case_file=None,
        num_planes=NUM_PLANES,
        normalize_pose_flag=True,
        max_cases=None,
        accelerator=None,
        cache_dir=None,
        sampling_strategy=None,
        latent_root=None,
    ):
        """
        Args:
            data_root: root directory of dataset
            split: 'train' or 'val'
            image_size: resize images to this size
            max_pair_distance: max frame index distance for 'near' mode pair sampling
            val_case_file: path to val_case.txt (for total_data without train/val subdirs)
            num_planes: number of standard views (default 10)
            normalize_pose_flag: whether to normalize the relative pose
            max_cases: if set, only use this many cases (for debugging)
            accelerator: optional accelerate.Accelerator for multi-rank coordination.
                         When given, only the main process builds the index; others wait
                         and all load from the same cache file.
            cache_dir: directory for sample-index cache pkls. Default: {data_root}/.uswm_cache
            latent_root: if set, load pre-computed VAE latents (.pt) from this dir
                instead of raw images. Layout mirrors image dir:
                    {latent_root}/images/{case_id}/{stem}.pt
                When latent_root is set, __getitem__ returns 'z_cond' and 'z_target'
                (raw VAE latents, scale_factor NOT applied) instead of 'img_cond'/'img_target'.
            sampling_strategy: dict with keys 'near_prob', 'far_prob', 'ideal_prob' that
                sum to 1. Controls partner-frame sampling:
                  - near:  partner within max_pair_distance frames (small motion, dense supervision)
                  - far:   partner anywhere in same case           (full pose distribution)
                  - ideal: partner is another standard-view frame  (aligns with stage-2 target)
                Default: {'near_prob': 0.6, 'far_prob': 0.25, 'ideal_prob': 0.15}
                When anchor is not an ideal frame, 'ideal' mode silently falls back to 'far'.
        """
        super().__init__()
        self.data_root = data_root
        self.split = split
        self.image_size = image_size
        self.max_pair_distance = max_pair_distance
        self.num_planes = num_planes
        self.normalize_pose_flag = normalize_pose_flag
        self.max_cases = max_cases
        self.cache_dir = cache_dir or os.path.join(data_root, '.uswm_cache')
        self.latent_root = latent_root

        if sampling_strategy is None:
            sampling_strategy = {'near_prob': 0.6, 'far_prob': 0.25, 'ideal_prob': 0.15}
        s = sum(sampling_strategy.values())
        assert abs(s - 1.0) < 1e-6, f'sampling_strategy probs must sum to 1, got {s}: {sampling_strategy}'
        self.sampling_strategy = sampling_strategy

        # Determine directory layout
        has_split_dirs = os.path.isdir(os.path.join(data_root, 'train'))

        if has_split_dirs:
            # modified_dataset layout
            self.img_dir = os.path.join(data_root, split, 'images')
            self.label_dir = os.path.join(data_root, split, 'labels')
            idealx_path = os.path.join(data_root, split, 'idealx_image_prefixes.json')
        else:
            # total_data layout
            self.img_dir = os.path.join(data_root, 'images')
            self.label_dir = os.path.join(data_root, 'labels')
            idealx_path = os.path.join(data_root, 'idealx_image_prefixes.json')

        # Load standard-view frame IDs (optional)
        if os.path.exists(idealx_path):
            with open(idealx_path, 'r') as f:
                self.idealx_prefix = json.load(f)
        else:
            self.idealx_prefix = None
            logger.info(f'idealx_image_prefixes.json not found at {idealx_path}, using all cases')

        # Determine case list
        all_cases = sorted(os.listdir(self.img_dir))

        if has_split_dirs:
            self.case_list = all_cases
        else:
            # Use val_case_file to split
            val_cases = set()
            if val_case_file and os.path.exists(val_case_file):
                with open(val_case_file, 'r') as f:
                    content = f.read().strip()
                    if content.startswith('['):
                        val_cases = set(str(c).strip() for c in ast.literal_eval(content))
                    else:
                        val_cases = {line.strip() for line in content.splitlines() if line.strip()}

            if split == 'train':
                self.case_list = [c for c in all_cases if c not in val_cases]
            else:
                self.case_list = [c for c in all_cases if c in val_cases]

        if self.max_cases is not None:
            self.case_list = self.case_list[: self.max_cases]

        logger.info(f'[{split}] Found {len(self.case_list)} cases in {self.img_dir}')

        # Build or load cached sample index
        self._load_or_build_samples(accelerator)

    # ------------------------------------------------------------------
    # Label IO
    # ------------------------------------------------------------------
    def _read_all_poses(self, case_id, filename):
        """
        Read all 10 poses for a frame.
        Returns:
            poses: (num_planes, 6) np.float32, invalid rows filled with 0.
            mask:  (num_planes,)   np.bool, True where pose is valid.
        """
        poses = np.zeros((self.num_planes, 6), dtype=np.float32)
        mask = np.zeros(self.num_planes, dtype=bool)

        label_path = os.path.join(
            self.label_dir, case_id, filename.replace('.jpg', '.txt')
        )
        if not os.path.exists(label_path):
            return poses, mask
        try:
            with open(label_path, 'r') as f:
                line = f.readline()
            if not line or 'nan' in line:
                return poses, mask
            all_poses = eval(line)   # list of 10 sub-lists
            for i in range(self.num_planes):
                if i < len(all_poses) and is_valid_pose(all_poses[i]):
                    poses[i] = np.array(all_poses[i], dtype=np.float32)
                    mask[i] = True
        except Exception:
            pass
        return poses, mask

    # ------------------------------------------------------------------
    # Index cache
    # ------------------------------------------------------------------
    def _cache_path(self):
        """Deterministic cache path derived from the configuration fields that
        affect the sample index (NOT image_size / max_pair_distance /
        sampling_strategy — those are applied at __getitem__ time)."""
        key_parts = [
            CACHE_VERSION,
            os.path.abspath(self.label_dir),
            self.split,
            str(self.num_planes),
            str(self.max_cases),
            ','.join(self.case_list),
        ]
        h = hashlib.md5('|'.join(key_parts).encode('utf-8')).hexdigest()[:16]
        return os.path.join(self.cache_dir, f'samples_{self.split}_{CACHE_VERSION}_{h}.pkl')

    def _save_cache(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = {
            'version': CACHE_VERSION,
            'samples': self.samples,
            'frame_poses': self.frame_poses,
            'case_frame_indices': self.case_frame_indices,
            'case_frames': self.case_frames,
            'case_ideal_frames': self.case_ideal_frames,
        }
        tmp = path + '.tmp'
        with open(tmp, 'wb') as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)  # atomic rename

    def _load_cache(self, path):
        with open(path, 'rb') as f:
            data = pickle.load(f)
        self.samples = data['samples']
        self.frame_poses = data['frame_poses']
        self.case_frame_indices = data['case_frame_indices']
        self.case_frames = data['case_frames']
        self.case_ideal_frames = data.get('case_ideal_frames', {})

    def _load_or_build_samples(self, accelerator):
        """Build the index on the main process only, write to a pkl cache, then
        have all ranks read from that cache. This avoids every rank redundantly
        re-reading millions of label files on startup."""
        cache_path = self._cache_path()
        is_main = (accelerator is None) or accelerator.is_main_process

        if is_main:
            if os.path.exists(cache_path):
                logger.info(f'[{self.split}] Loading cached sample index from {cache_path}')
            else:
                logger.info(f'[{self.split}] No cache at {cache_path}, building index...')
                self._build_samples()
                self._save_cache(cache_path)
                logger.info(f'[{self.split}] Wrote cache to {cache_path}')

        if accelerator is not None:
            accelerator.wait_for_everyone()

        # All ranks (including main) load from the same pkl for a consistent view
        self._load_cache(cache_path)

        logger.info(
            f'[{self.split}] Ready: {len(self.samples)} samples across '
            f'{len(self.case_frame_indices)} cases'
        )

    # ------------------------------------------------------------------
    # Index construction
    # ------------------------------------------------------------------
    def _build_samples(self):
        """
        Build sample index keyed only by (case, frame).

        Stores:
            self.samples:             list of (case_id, frame_idx)
            self.frame_poses:         {(case_id, frame_idx): (poses_10x6, mask_10)}
            self.case_frame_indices:  {case_id: [frame_idx, ...]}
            self.case_frames:         {case_id: [frame_filename, ...]}
            self.case_ideal_frames:   {case_id: [frame_idx, ...]}  # subset that is a standard view
        """
        self.samples = []
        self.frame_poses = {}
        self.case_frame_indices = {}
        self.case_frames = {}
        self.case_ideal_frames = {}

        pbar = tqdm(self.case_list, desc=f'[{self.split}] Building index', dynamic_ncols=True)
        total_ideal = 0
        for case_id in pbar:
            if self.idealx_prefix is not None and case_id not in self.idealx_prefix:
                continue

            case_img_dir = os.path.join(self.img_dir, case_id)
            frames = sorted(glob.glob(os.path.join(case_img_dir, '*.jpg')))
            if not frames:
                continue

            frame_names = [os.path.basename(f) for f in frames]
            self.case_frames[case_id] = frame_names

            valid_frame_indices = []
            ideal_frame_indices = []
            for fidx, fname in enumerate(frame_names):
                poses, mask = self._read_all_poses(case_id, fname)
                if mask.any():
                    self.frame_poses[(case_id, fidx)] = (poses, mask)
                    valid_frame_indices.append(fidx)
                    # Standard-view detection via filename, e.g. "000840_ideal2.jpg"
                    if IDEAL_RE.search(fname):
                        ideal_frame_indices.append(fidx)

            # Need at least 2 frames in the case to form any pair
            if len(valid_frame_indices) >= 2:
                self.case_frame_indices[case_id] = valid_frame_indices
                if ideal_frame_indices:
                    self.case_ideal_frames[case_id] = ideal_frame_indices
                    total_ideal += len(ideal_frame_indices)
                for fidx in valid_frame_indices:
                    self.samples.append((case_id, fidx))

            pbar.set_postfix(samples=len(self.samples), cases=len(self.case_frame_indices))

        pbar.close()
        logger.info(
            f'[{self.split}] Built {len(self.samples)} samples across '
            f'{len(self.case_frame_indices)} cases ({total_ideal} ideal frames)'
        )

    # ------------------------------------------------------------------
    # Image / Latent IO
    # ------------------------------------------------------------------
    def _load_image(self, case_id, filename):
        """Load image, resize, and normalize to [-1, 1]."""
        path = os.path.join(self.img_dir, case_id, filename)
        img = Image.open(path).convert('RGB')
        if img.size != (self.image_size, self.image_size):
            img = img.resize((self.image_size, self.image_size), Image.BILINEAR)
        img = np.array(img, dtype=np.float32) / 255.0  # [0, 1]
        img = img * 2.0 - 1.0  # [-1, 1]
        img = torch.from_numpy(img).permute(2, 0, 1)  # (3, H, W)
        return img

    def _load_latent(self, case_id, filename):
        """Load pre-computed VAE latent from disk."""
        stem = os.path.splitext(filename)[0]
        # Mirror the image directory structure under latent_root
        pt_path = os.path.join(self.latent_root, 'images', case_id, f'{stem}.pt')
        return torch.load(pt_path, map_location='cpu')

    # ------------------------------------------------------------------
    # Dataset API
    # ------------------------------------------------------------------
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        case_id, idx1 = self.samples[index]
        poses_A, mask_A = self.frame_poses[(case_id, idx1)]
        frame_names = self.case_frames[case_id]
        case_frames = self.case_frame_indices[case_id]
        ideal_frames = self.case_ideal_frames.get(case_id, [])

        # --- Pick partner frame with at least one common valid plane ---
        def _has_common_plane(i):
            return bool((self.frame_poses[(case_id, i)][1] & mask_A).any())

        def _near_candidates():
            return [i for i in case_frames
                    if i != idx1
                    and abs(i - idx1) <= self.max_pair_distance
                    and _has_common_plane(i)]

        def _far_candidates():
            return [i for i in case_frames if i != idx1 and _has_common_plane(i)]

        def _ideal_candidates():
            # Stage-2-aligned: anchor and partner are both standard views.
            # If anchor itself is not ideal, this mode is skipped (falls through to far).
            if idx1 not in ideal_frames or len(ideal_frames) < 2:
                return []
            return [i for i in ideal_frames if i != idx1 and _has_common_plane(i)]

        # Layered sampling: near / far / ideal with configurable probabilities.
        r = random.random()
        p_near = self.sampling_strategy['near_prob']
        p_far = self.sampling_strategy['far_prob']
        if r < p_near:
            candidates = _near_candidates()
        elif r < p_near + p_far:
            candidates = _far_candidates()
        else:
            candidates = _ideal_candidates()

        # Fallback cascade: ideal -> far -> near -> any
        if not candidates:
            candidates = _far_candidates()
        if not candidates:
            candidates = _near_candidates()
        if not candidates:
            # Shouldn't happen given the anchor has mask_A.any() and case has >=2 valid frames,
            # but guard anyway: fall back to any other valid frame.
            candidates = [i for i in case_frames if i != idx1]
        idx2 = random.choice(candidates)

        poses_B, mask_B = self.frame_poses[(case_id, idx2)]

        # --- Load images or pre-computed latents ---
        if self.latent_root is not None:
            z1 = self._load_latent(case_id, frame_names[idx1])
            z2 = self._load_latent(case_id, frame_names[idx2])
        else:
            img1 = self._load_image(case_id, frame_names[idx1])
            img2 = self._load_image(case_id, frame_names[idx2])

        # --- Compute averaged relative pose (I1 -> I2) ---
        rel_pose = compute_relative_pose(poses_A, poses_B, mask_A, mask_B)

        if self.normalize_pose_flag:
            rel_pose = normalize_pose(rel_pose)

        rel_pose = torch.from_numpy(rel_pose).float()

        if self.latent_root is not None:
            return {
                'z_cond': z1,           # pre-computed VAE latent for I1
                'z_target': z2,         # pre-computed VAE latent for I2
                'relative_pose': rel_pose,
            }
        return {
            'img_cond': img1,       # I1: condition
            'img_target': img2,     # I2: target (to be diffused)
            'relative_pose': rel_pose,
        }
