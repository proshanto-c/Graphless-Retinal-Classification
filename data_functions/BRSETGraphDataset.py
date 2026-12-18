from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from utils.feature_engineering import canonical_categorical_token


def collate_graph_batch(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    """
    Collates dense multimodal samples into batched tensors.
    Supports both uniform image counts (fast stack) and variable per-patient
    image counts (zero-padded tensor + boolean image_mask).
    """
    bs = len(batch)
    max_imgs = max(int(item["num_images"]) for item in batch)

    if all(int(item["num_images"]) == max_imgs for item in batch):
        raw_images = torch.stack([item["raw_images"] for item in batch], dim=0)
        image_mask = torch.ones((bs, max_imgs), dtype=torch.bool)
    else:
        first_imgs = batch[0]["raw_images"]
        _, c, h, w = first_imgs.shape
        raw_images = torch.zeros((bs, max_imgs, c, h, w), dtype=first_imgs.dtype)
        image_mask = torch.zeros((bs, max_imgs), dtype=torch.bool)
        for i, item in enumerate(batch):
            n_i = int(item["num_images"])
            raw_images[i, :n_i] = item["raw_images"]
            image_mask[i, :n_i] = True

    collated = {
        "raw_images": raw_images,
        "image_mask": image_mask,
        "demo_field_idx": torch.stack([item["demo_field_idx"] for item in batch], dim=0),
        "demo_kind": torch.stack([item["demo_kind"] for item in batch], dim=0),
        "demo_num_value": torch.stack([item["demo_num_value"] for item in batch], dim=0),
        "demo_cat_value": torch.stack([item["demo_cat_value"] for item in batch], dim=0),
        "demo_missing": torch.stack([item["demo_missing"] for item in batch], dim=0),
        "y": torch.stack([item["y"] for item in batch], dim=0),
    }
    if "sample_idx" in batch[0]:
        collated["sample_idx"] = torch.tensor([int(item["sample_idx"]) for item in batch], dtype=torch.long)
        collated["is_flipped"] = torch.tensor([bool(item["is_flipped"]) for item in batch], dtype=torch.bool)
    return collated


class BRSETGraphDataset(Dataset):
    """
    Dense Multimodal Dataset for Image-Level or Patient-Level BRSET classification
    using full-graph SDPA without PyG graph construction overhead.
    """

    collate_fn = staticmethod(collate_graph_batch)

    def __init__(
        self,
        data: Union[Path, str, pd.DataFrame],
        image_dir: Path,
        target_cols: List[str],
        demo_cols: List[str],
        demo_specs: List[Any],
        image_size: int = 256,
        patch_size: int = 32,
        connectivity: Any = "fc",
        transform: Optional[Callable] = None,
        validate_paths: bool = True,
        prediction_level: str = "image",
        train_frame: Optional[pd.DataFrame] = None,
        label_corr_matrix: Optional[torch.Tensor] = None,
        demo_corr_matrix: Optional[torch.Tensor] = None,
        load_images: bool = True,
        return_sample_meta: bool = False,
        random_hflip: bool = False,
        always_hflip: bool = False,
    ) -> None:
        if prediction_level not in ("image", "patient"):
            raise ValueError("prediction_level must be either 'image' or 'patient'")

        if isinstance(data, (Path, str)):
            self.frame = pd.read_csv(data)
        elif isinstance(data, pd.DataFrame):
            self.frame = data.copy()
        else:
            raise ValueError("data must be a path-like string/Path or a pandas DataFrame.")

        self.image_dir = Path(image_dir)
        self.target_cols = list(target_cols)
        self.demo_cols = list(demo_cols)
        self.demo_specs = list(demo_specs)
        self.train_frame = train_frame
        self.preset_label_corr = label_corr_matrix
        self.preset_demo_corr = demo_corr_matrix
        self.load_images = load_images
        self.return_sample_meta = return_sample_meta
        self.random_hflip = random_hflip
        self.always_hflip = always_hflip

        self._exam_eye_idx: Optional[int] = None
        self._exam_eye_spec: Optional[Any] = None
        for idx_spec, spec in enumerate(self.demo_specs):
            if getattr(spec, "name", None) == "exam_eye":
                self._exam_eye_idx = idx_spec
                self._exam_eye_spec = spec
                break

        self.image_size = image_size
        self.patch_size = patch_size
        self.connectivity = connectivity
        self.transform = transform
        self.prediction_level = prediction_level

        num_demo = len(self.demo_specs)
        self.demo_field_idx = torch.arange(num_demo, dtype=torch.long)
        self.demo_kind = torch.tensor(
            [0 if s.kind == "numeric" else 1 for s in self.demo_specs],
            dtype=torch.long,
        )

        self._cache_correlations()
        self.samples: List[Dict[str, Any]] = []
        self._build_samples(validate_paths)

    def _cache_correlations(self) -> None:
        """Calculates Pearson correlation matrices for labels and demographics strictly from the training split."""
        if self.preset_label_corr is not None and self.preset_demo_corr is not None:
            self.label_corr_matrix = self.preset_label_corr
            self.demo_corr_matrix = self.preset_demo_corr
            return

        ref_df = self.train_frame
        if ref_df is None:
            raise ValueError(
                "BRSETGraphDataset strictly requires `train_frame` to compute Pearson correlation matrices "
                "from the training split. Passing non-training data without `train_frame` is strictly forbidden."
            )

        # 1. Label correlation
        if self.preset_label_corr is not None:
            self.label_corr_matrix = self.preset_label_corr
        else:
            if len(self.target_cols) > 1:
                lbl_df = ref_df[self.target_cols].astype(float)
                corr = lbl_df.corr(method="pearson").fillna(0.0).values
            else:
                corr = np.array([[1.0]])
            self.label_corr_matrix = torch.tensor(corr, dtype=torch.float32)

        # 2. Demographic correlation
        if self.preset_demo_corr is not None:
            self.demo_corr_matrix = self.preset_demo_corr
        else:
            demo_names = [s.name for s in self.demo_specs]
            if len(demo_names) == 0:
                demo_corr = np.empty((0, 0), dtype=np.float32)
            elif len(demo_names) == 1:
                demo_corr = np.array([[1.0]], dtype=np.float32)
            else:
                parsed_cols: List[tuple[str, np.ndarray]] = []
                for s in self.demo_specs:
                    col_series = ref_df[s.name]
                    if s.kind == "categorical":
                        cat_arr = col_series.map(canonical_categorical_token).to_numpy(dtype=object)
                        parsed_cols.append(("categorical", cat_arr))
                    else:
                        if col_series.dtype == object or pd.api.types.is_string_dtype(col_series):
                            col_series = col_series.astype(str).str.replace(",", ".", regex=False)
                        num_arr = pd.to_numeric(col_series, errors="coerce").to_numpy(dtype=np.float64)
                        parsed_cols.append(("numeric", num_arr))

                n_demo = len(demo_names)
                demo_corr = np.eye(n_demo, dtype=np.float32)
                for i in range(n_demo):
                    kind_i, arr_i = parsed_cols[i]
                    for j in range(i + 1, n_demo):
                        kind_j, arr_j = parsed_cols[j]
                        assoc = 0.0
                        if kind_i == "numeric" and kind_j == "numeric":
                            valid = np.isfinite(arr_i) & np.isfinite(arr_j)
                            if int(valid.sum()) >= 2:
                                xi = arr_i[valid] - arr_i[valid].mean()
                                xj = arr_j[valid] - arr_j[valid].mean()
                                denom = float(np.sqrt(np.sum(xi * xi) * np.sum(xj * xj)))
                                if denom > 1e-12:
                                    assoc = float(np.clip(np.sum(xi * xj) / denom, -1.0, 1.0))
                        elif kind_i == "categorical" and kind_j == "categorical":
                            valid = (arr_i != "__UNK__") & (arr_j != "__UNK__")
                            if int(valid.sum()) >= 2:
                                ct = pd.crosstab(arr_i[valid], arr_j[valid])
                                if ct.shape[0] > 1 and ct.shape[1] > 1:
                                    obs = ct.to_numpy(dtype=np.float64)
                                    n_obs = float(obs.sum())
                                    expected = (obs.sum(axis=1, keepdims=True) @ obs.sum(axis=0, keepdims=True)) / n_obs
                                    with np.errstate(divide="ignore", invalid="ignore"):
                                        chi2 = float(np.sum(np.where(expected > 0.0, ((obs - expected) ** 2) / expected, 0.0)))
                                    k_min = min(obs.shape[0] - 1, obs.shape[1] - 1)
                                    if k_min > 0 and n_obs > 0.0:
                                        assoc = float(np.clip(np.sqrt(max(0.0, chi2 / (n_obs * k_min))), 0.0, 1.0))
                        else:
                            cat_arr = arr_i if kind_i == "categorical" else arr_j
                            num_arr = arr_j if kind_i == "categorical" else arr_i
                            valid = (cat_arr != "__UNK__") & np.isfinite(num_arr)
                            if int(valid.sum()) >= 2:
                                y = num_arr[valid]
                                ss_total = float(np.sum((y - y.mean()) ** 2))
                                if ss_total > 1e-12:
                                    grouped = pd.Series(y).groupby(cat_arr[valid])
                                    if grouped.ngroups > 1:
                                        counts = grouped.size().to_numpy(dtype=np.float64)
                                        means = grouped.mean().to_numpy(dtype=np.float64)
                                        ss_between = float(np.sum(counts * ((means - y.mean()) ** 2)))
                                        assoc = float(np.clip(np.sqrt(max(0.0, ss_between / ss_total)), 0.0, 1.0))
                        demo_corr[i, j] = assoc
                        demo_corr[j, i] = assoc
            self.demo_corr_matrix = torch.tensor(demo_corr, dtype=torch.float32)

    def _encode_sample_demographics(self, demo_dict: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        num_demo = len(self.demo_specs)
        num_value = torch.zeros((num_demo, 1), dtype=torch.float32)
        cat_value = torch.zeros((num_demo,), dtype=torch.long)
        missing = torch.zeros((num_demo, 1), dtype=torch.float32)

        for i, spec in enumerate(self.demo_specs):
            value = demo_dict.get(spec.name, None)
            if spec.kind == "numeric":
                if isinstance(value, str):
                    value = value.replace(",", ".")
                num = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
                if pd.isna(num):
                    missing[i, 0] = 1.0
                else:
                    num_value[i, 0] = (float(num) - spec.mean) / spec.std
            else:
                token = canonical_categorical_token(value)
                cat_value[i] = spec.vocab.get(token, 0) if spec.vocab else 0
                if token == "__UNK__":
                    missing[i, 0] = 1.0

        return {
            "demo_num_value": num_value,
            "demo_cat_value": cat_value,
            "demo_missing": missing,
        }

    def _resolve_image_path(self, row: pd.Series, validate: bool) -> Path:
        raw_path = row.get("image_path", f"{row['image_id']}.jpg")
        filename = Path(raw_path).name
        if self.image_dir and (self.image_dir / filename).is_file():
            p = self.image_dir / filename
        else:
            p = Path(raw_path) if Path(raw_path).is_absolute() else self.image_dir / filename

        if validate and not p.is_file():
            raise FileNotFoundError(f"Missing image: {p}")
        return p

    def _build_samples(self, validate: bool) -> None:
        """Constructs either multi-image patient samples or single-image samples."""
        if self.prediction_level == "patient":
            for patient_id, group in self.frame.groupby("patient_id", sort=True):
                image_paths = [self._resolve_image_path(row, validate) for _, row in group.iterrows()]
                label_vector = group[self.target_cols].max().to_numpy(dtype=np.float32)
                demographic_values = {
                    col: group[col].dropna().mode()[0] if not group[col].dropna().empty else None
                    for col in self.demo_cols
                }
                demo_tensors = self._encode_sample_demographics(demographic_values)

                self.samples.append({
                    "patient_id": str(patient_id),
                    "image_paths": image_paths,
                    "label_vector": label_vector,
                    **demo_tensors,
                })
        else:
            for _, row in self.frame.iterrows():
                p = self._resolve_image_path(row, validate)
                label_vector = row[self.target_cols].to_numpy(dtype=np.float32)
                demographic_values = {
                    col: row[col] if pd.notna(row[col]) else None
                    for col in self.demo_cols
                }
                demo_tensors = self._encode_sample_demographics(demographic_values)

                self.samples.append({
                    "patient_id": str(row["patient_id"]),
                    "image_id": str(row["image_id"]),
                    "image_paths": [p],
                    "label_vector": label_vector,
                    **demo_tensors,
                })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = self.samples[index]
        num_images = len(sample["image_paths"])
        is_flipped = bool(self.always_hflip or (self.random_hflip and (torch.rand(1).item() < 0.5)))

        if self.load_images:
            image_tensors = []
            for path in sample["image_paths"]:
                with Image.open(path) as img:
                    img = img.convert("RGB")
                    if is_flipped:
                        img = transforms.functional.hflip(img)
                    if self.transform:
                        img = self.transform(img)
                    if not isinstance(img, torch.Tensor):
                        img = transforms.ToTensor()(img)
                image_tensors.append(img)
            raw_images = torch.stack(image_tensors, dim=0)
        else:
            raw_images = torch.empty((num_images, 3, 1, 1), dtype=torch.float32)

        demo_num_value = sample["demo_num_value"]
        demo_cat_value = sample["demo_cat_value"]
        demo_missing = sample["demo_missing"]
        if is_flipped and self._exam_eye_idx is not None and float(demo_missing[self._exam_eye_idx, 0].item()) < 0.5:
            eye_i = self._exam_eye_idx
            spec = self._exam_eye_spec
            if spec.kind == "numeric":
                demo_num_value = demo_num_value.clone()
                demo_num_value[eye_i, 0] = (
                    (3.0 - 2.0 * float(spec.mean)) / float(spec.std)
                ) - demo_num_value[eye_i, 0]
            else:
                vocab = getattr(spec, "vocab", None) or {}
                id1, id2 = vocab.get("1"), vocab.get("2")
                if id1 is not None and id2 is not None:
                    cur_id = int(demo_cat_value[eye_i].item())
                    if cur_id in (id1, id2):
                        demo_cat_value = demo_cat_value.clone()
                        demo_cat_value[eye_i] = id2 if cur_id == id1 else id1

        item = {
            "raw_images": raw_images,
            "num_images": num_images,
            "demo_field_idx": self.demo_field_idx,
            "demo_kind": self.demo_kind,
            "demo_num_value": demo_num_value,
            "demo_cat_value": demo_cat_value,
            "demo_missing": demo_missing,
            "y": torch.tensor(sample["label_vector"], dtype=torch.float32),
        }
        if self.return_sample_meta:
            item["sample_idx"] = index
            item["is_flipped"] = is_flipped
        return item
