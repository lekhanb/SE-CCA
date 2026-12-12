import os
from dataclasses import dataclass
import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn.functional as F

try:
    import optree._C  # noqa: F401
except (ImportError, OSError):
    import torch.utils._pytree as _pytree
    _pytree._cxx_pytree_dynamo_traceable = False

import timm

MODEL_ARCH = "convnext_small.fb_in22k_ft_in1k_384"
DEFAULT_STATS_PATH = os.path.join("models", "ood_stats.pt")

_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def pil_to_tensor(pil_img: Image.Image) -> torch.Tensor:
    """Convert an RGB PIL image to a float32 CHW tensor in [0, 1]."""
    arr = np.asarray(pil_img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def build_tta_views(image: Image.Image, img_size: int) -> list[Image.Image]:
    """Center-crop/resize to img_size and generate the 6 geometric TTA views."""
    img = ImageOps.fit(
        image.convert("RGB"),
        (img_size, img_size),
        method=Image.Resampling.BILINEAR,
    )
    return [
        img,
        ImageOps.mirror(img),
        ImageOps.flip(img),
        img.rotate(90),
        img.rotate(180),
        img.rotate(270),
    ]


def gpu_color_constancy_and_norm(
    batch_tensor: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    power: int = 6,
) -> torch.Tensor:
    """Apply Shades-of-Gray color constancy and ImageNet normalization."""
    img_255 = batch_tensor * 255.0
    rgb_vec = img_255.pow(power).mean(dim=(2, 3), keepdim=True).pow(1.0 / power)
    rgb_norm = rgb_vec.pow(2.0).sum(dim=1, keepdim=True).sqrt()
    rgb_vec = rgb_vec / (rgb_norm + 1e-6)
    scale = 1.0 / (rgb_vec * np.sqrt(3.0) + 1e-6)
    corrected = torch.clamp(img_255 * scale, 0.0, 255.0) / 255.0
    return (corrected - mean) / std


def gpu_standard_norm(
    batch_tensor: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """Apply standard ImageNet normalization without color constancy."""
    return (batch_tensor - mean) / std


def load_general_backbone(device: torch.device) -> torch.nn.Module | None:
    """Load the pretrained ImageNet ConvNeXt backbone for general-domain OOD scoring."""
    prev_offline = os.environ.get("HF_HUB_OFFLINE")
    try:
        # Prefer local HF cache first to avoid startup network delays or offline failures.
        os.environ["HF_HUB_OFFLINE"] = "1"
        gen_model = timm.create_model(MODEL_ARCH, pretrained=True, num_classes=0)
        return gen_model.to(device).eval()
    except Exception:
        if prev_offline is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = prev_offline
        try:
            gen_model = timm.create_model(MODEL_ARCH, pretrained=True, num_classes=0)
            return gen_model.to(device).eval()
        except Exception:
            return None
    finally:
        if prev_offline is None:
            os.environ.pop("HF_HUB_OFFLINE", None)
        else:
            os.environ["HF_HUB_OFFLINE"] = prev_offline


@dataclass
class OODResult:
    is_in_distribution: bool
    reason: str
    probs: np.ndarray | None
    metrics: dict[str, float]


class SkinLesionClassifierWithOOD:
    """Wraps the fine-tuned lesion ConvNeXt classifier with a calibrated OOD gate."""

    def __init__(
        self,
        ft_model: torch.nn.Module,
        classes: list[str],
        img_size: int,
        device: torch.device,
        stats_path: str = DEFAULT_STATS_PATH,
        gen_model: torch.nn.Module | None = None,
    ):
        self.ft_model = ft_model
        self.classes = classes
        self.img_size = img_size
        self.device = device
        self.mean = torch.tensor(_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(_STD, device=device).view(1, 3, 1, 1)

        if not os.path.exists(stats_path):
            raise FileNotFoundError(
                f"OOD calibration file not found at '{stats_path}'. Run calibrate_ood.py first."
            )
        stats = torch.load(stats_path, map_location="cpu", weights_only=False)
        self.stats = {
            k: v.numpy().astype(np.float64) if isinstance(v, torch.Tensor) else v
            for k, v in stats.items()
        }
        self.thresholds = dict(self.stats["thresholds"])
        self.gen_model = gen_model if gen_model is not None else load_general_backbone(device)

    @staticmethod
    def _min_mahalanobis(feats: np.ndarray, class_means: np.ndarray, precision: np.ndarray) -> float:
        dists = []
        for c_idx in range(class_means.shape[0]):
            diff = feats - class_means[c_idx]
            dists.append(float(np.sqrt(max(diff @ precision @ diff, 0.0))))
        return min(dists)

    def score_embeddings(
        self,
        ft_feat: np.ndarray,
        ft_logit: np.ndarray,
        gen_feat: np.ndarray | None,
    ) -> dict[str, float]:
        """Compute OOD scores for a single image's TTA-averaged embeddings/logits."""
        ft_cmaha = self._min_mahalanobis(
            ft_feat, self.stats["ft_class_means"], self.stats["ft_precision"]
        )
        max_l = float(np.max(ft_logit))
        lse = max_l + float(np.log(np.sum(np.exp(ft_logit - max_l))))
        res_norm = float(np.linalg.norm((ft_feat - self.stats["u_vim"]) @ self.stats["ns_vim"]))
        ft_vim = float(self.stats["alpha_vim"]) * res_norm - lse

        metrics = {
            "ft_cmaha": ft_cmaha,
            "ft_vim": ft_vim,
        }
        if gen_feat is not None:
            gen_cmaha = self._min_mahalanobis(
                gen_feat, self.stats["gen_class_means"], self.stats["gen_precision"]
            )
            gen_u = gen_feat / (np.linalg.norm(gen_feat) + 1e-12)
            gen_ccos = float(np.max(self.stats["gen_class_norm_means"] @ gen_u))
            metrics["gen_cmaha"] = gen_cmaha
            metrics["gen_ccos"] = gen_ccos
        return metrics

    def evaluate_metrics(self, metrics: dict[str, float]) -> tuple[bool, str]:
        """Check computed OOD scores against calibrated thresholds."""
        if "gen_cmaha" in metrics and "gen_ccos" in metrics:
            if metrics["gen_ccos"] < self.thresholds["min_gen_ccos"]:
                return False, (
                    "Visual content does not match dermoscopic skin lesion features "
                    f"(domain similarity {metrics['gen_ccos']:.2f} < {self.thresholds['min_gen_ccos']:.2f})."
                )
            if metrics["gen_cmaha"] > self.thresholds["max_gen_cmaha"]:
                return False, (
                    "Image lies far outside the dermoscopic skin lesion distribution "
                    f"(domain distance {metrics['gen_cmaha']:.1f} > {self.thresholds['max_gen_cmaha']:.1f})."
                )

        if metrics["ft_vim"] > self.thresholds["max_ft_vim"] and (
            "gen_cmaha" not in metrics or metrics["gen_cmaha"] > self.thresholds["soft_gen_cmaha"]
        ):
            return False, (
                "Lesion classifier feature residual exceeds the in-distribution boundary "
                f"(ViM score {metrics['ft_vim']:.1f} > {self.thresholds['max_ft_vim']:.1f})."
            )

        if "gen_cmaha" not in metrics:
            if metrics["ft_vim"] > self.thresholds["fallback_ft_vim"]:
                return False, (
                    "Image features fall outside the trained skin lesion manifold "
                    f"(ViM score {metrics['ft_vim']:.1f} > {self.thresholds['fallback_ft_vim']:.1f})."
                )
            if metrics["ft_cmaha"] > self.thresholds["fallback_ft_cmaha"]:
                return False, (
                    "Image distance to skin lesion classes is too large "
                    f"(Mahalanobis {metrics['ft_cmaha']:.1f} > {self.thresholds['fallback_ft_cmaha']:.1f})."
                )

        return True, "In-distribution dermoscopic skin lesion image."

    def predict(self, image: Image.Image) -> OODResult:
        """Run OOD rejection gate and 6-view TTA lesion classification."""
        w, h = image.size
        if min(w, h) < 32:
            return OODResult(
                is_in_distribution=False,
                reason=f"Image resolution ({w}x{h}) is too small for reliable dermoscopic analysis.",
                probs=None,
                metrics={},
            )

        rgb_img = image.convert("RGB")
        arr_check = np.asarray(rgb_img, dtype=np.float32)
        if float(arr_check.std()) < 4.0:
            return OODResult(
                is_in_distribution=False,
                reason="Image appears blank or uniform with no visible skin lesion structure.",
                probs=None,
                metrics={},
            )

        views = build_tta_views(rgb_img, self.img_size)
        raw_batch = torch.stack([pil_to_tensor(v) for v in views], dim=0).to(self.device)
        cc_batch = gpu_color_constancy_and_norm(raw_batch, self.mean, self.std)

        with torch.no_grad():
            if self.device.type == "cuda":
                with torch.amp.autocast("cuda"):
                    ft_x = self.ft_model.forward_features(cc_batch)
                    ft_feats = self.ft_model.forward_head(ft_x, pre_logits=True)
                    ft_logits = self.ft_model.head.fc(ft_feats)
                    probs = F.softmax(ft_logits, dim=-1).mean(dim=0).float().cpu().numpy()

                    gen_feat_mean = None
                    if self.gen_model is not None:
                        std_batch = gpu_standard_norm(raw_batch, self.mean, self.std)
                        gen_feats = self.gen_model(std_batch)
                        gen_feat_mean = gen_feats.float().mean(dim=0).cpu().numpy().astype(np.float64)
            else:
                ft_x = self.ft_model.forward_features(cc_batch)
                ft_feats = self.ft_model.forward_head(ft_x, pre_logits=True)
                ft_logits = self.ft_model.head.fc(ft_feats)
                probs = F.softmax(ft_logits, dim=-1).mean(dim=0).float().cpu().numpy()

                gen_feat_mean = None
                if self.gen_model is not None:
                    std_batch = gpu_standard_norm(raw_batch, self.mean, self.std)
                    gen_feats = self.gen_model(std_batch)
                    gen_feat_mean = gen_feats.float().mean(dim=0).cpu().numpy().astype(np.float64)

        ft_feat_mean = ft_feats.float().mean(dim=0).cpu().numpy().astype(np.float64)
        ft_logit_mean = ft_logits.float().mean(dim=0).cpu().numpy().astype(np.float64)

        metrics = self.score_embeddings(ft_feat_mean, ft_logit_mean, gen_feat_mean)
        is_id, reason = self.evaluate_metrics(metrics)

        return OODResult(
            is_in_distribution=is_id,
            reason=reason,
            probs=probs if is_id else None,
            metrics=metrics,
        )
