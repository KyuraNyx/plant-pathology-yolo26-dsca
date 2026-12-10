"""Core module for YOLO26 + Dynamic Spatial-Coordinate Attention (DSCA) inference,
Grad-CAM explainability, and field-robustness stress testing.
"""

from pathlib import Path
import sys
import time
from typing import Callable, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import ultralytics.nn.modules as ul_modules
import ultralytics.nn.tasks as ul_tasks


class DynamicAttention(nn.Module):
    """Dynamic Spatial-Coordinate Attention (DSCA) block used in Layer 9."""

    def __init__(self, c1: int = 256, c2: int | None = None, groups: int = 8) -> None:
        super().__init__()
        c2 = c1 if c2 is None else c2
        self.c1 = c1
        self.c2 = c2
        self.groups = groups
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        inter_channels = max(16, c1 // groups)
        self.conv_shared = nn.Sequential(
            nn.Conv2d(c1, inter_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(inter_channels),
            nn.SiLU(),
        )
        self.conv_h = nn.Conv2d(inter_channels, c1, kernel_size=1, stride=1, padding=0, bias=False)
        self.conv_w = nn.Conv2d(inter_channels, c1, kernel_size=1, stride=1, padding=0, bias=False)
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(c1, 1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        _, _, h, w = x.shape
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)
        feat = self.conv_shared(torch.cat([x_h, x_w], dim=2))
        f_h, f_w = torch.split(feat, [h, w], dim=2)
        f_w = f_w.permute(0, 1, 3, 2)
        attn_h = self.sigmoid(self.conv_h(f_h))
        attn_w = self.sigmoid(self.conv_w(f_w))
        out = identity * attn_h * attn_w
        return out * self.spatial_gate(out)


def register_dynamic_attention() -> None:
    """Register DynamicAttention into Ultralytics and __main__ for checkpoint loading."""
    setattr(ul_tasks, "DynamicAttention", DynamicAttention)
    setattr(ul_modules, "DynamicAttention", DynamicAttention)
    if "__main__" in sys.modules:
        setattr(sys.modules["__main__"], "DynamicAttention", DynamicAttention)


register_dynamic_attention()
from ultralytics import YOLO  # noqa: E402  # Must import after module registration


BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = BASE_DIR / "yolo26_dynamic_attention_results" / "outputs" / "weights"

MODEL_CONFIGS: Dict[str, dict] = {
    "Lightweight (YOLO26n + DSCA)": {
        "key": "light",
        "path": WEIGHTS_DIR / "lightweight__yolo26n___dsca.pt",
        "size_mb": 2.82,
        "badge": "2.82 MB | Hemat 14% Parameter vs Baseline | Akurasi 99.84%",
        "desc": "Model seimbang optimal dengan efisiensi tinggi dan akurasi puncak.",
    },
    "Ultra-Lightweight (YOLO26u + DSCA)": {
        "key": "ultra",
        "path": WEIGHTS_DIR / "ultra_lightweight__yolo26u___dsca.pt",
        "size_mb": 1.22,
        "badge": "1.22 MB | Hemat 65% Parameter | Throughput >5.200 FPS",
        "desc": "Sangat cocok untuk perangkat Edge/IoT/Mobile dengan memori terbatas.",
    },
    "Baseline (C2PSA)": {
        "key": "baseline",
        "path": WEIGHTS_DIR / "baseline__c2psa.pt",
        "size_mb": 3.28,
        "badge": "3.28 MB | Arsitektur Referensi Standar C2PSA",
        "desc": "Model acuan pembanding standar tanpa modul DSCA.",
    },
}


FIELD_STRESS_CONDITIONS: Dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "Cuaca Normal (Kondisi Bersih)": lambda x: x,
    "Cuaca Terik Siang Hari (+0.3 Terang)": lambda x: (x + 0.3).clamp(0.0, 1.0),
    "Cuaca Mendung / Bayangan (-0.3 Gelap)": lambda x: (x - 0.3).clamp(0.0, 1.0),
    "Cuaca Kabut Pagi / Embun (Kontras x0.5)": lambda x: ((x - x.mean()) * 0.5 + x.mean()).clamp(0.0, 1.0),
    "Derau Sensor Kamera HP (Gaussian Noise s=0.05)": lambda x: (x + torch.randn_like(x) * 0.05).clamp(0.0, 1.0),
    "Getaran Drone (Gaussian Blur k=9)": lambda x: TF.gaussian_blur(x, [9, 9], [2.5, 2.5]),
}


def load_yolo_model(weight_path: Path, device: torch.device) -> dict:
    """Load a YOLO classification checkpoint and prepare it for inference."""
    if not weight_path.exists():
        raise FileNotFoundError(f"Berkas bobot model tidak ditemukan di: {weight_path}")
    register_dynamic_attention()
    yolo_obj = YOLO(str(weight_path))
    net = yolo_obj.model.to(device).float().eval()
    return {"yolo": yolo_obj, "net": net, "names": yolo_obj.names}


def preprocess_image(input_img, size: Tuple[int, int] = (224, 224)) -> Tuple[Image.Image, torch.Tensor]:
    """Convert an image array or PIL Image to a resized RGB PIL Image and normalized tensor."""
    pil_img = input_img if isinstance(input_img, Image.Image) else Image.fromarray(input_img)
    pil_resized = pil_img.convert("RGB").resize(size, Image.Resampling.BILINEAR)
    img_tensor = torch.from_numpy(np.asarray(pil_resized, dtype=np.float32) / 255.0).permute(2, 0, 1)
    return pil_resized, img_tensor


def predict_probs(net: nn.Module, img_tensor: torch.Tensor, device: torch.device) -> Tuple[np.ndarray, float]:
    """Run forward inference and return class probabilities alongside latency in milliseconds."""
    t0 = time.perf_counter()
    with torch.no_grad():
        x = img_tensor.unsqueeze(0).to(device)
        out = net(x)
        logits = out[1] if isinstance(out, (tuple, list)) else out
        probs = logits.softmax(1)[0].cpu().numpy()
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return probs, latency_ms


def compute_gradcam(
    net: nn.Module,
    img_tensor: torch.Tensor,
    device: torch.device,
    layer_idx: int = 9,
) -> Tuple[np.ndarray, int, float]:
    """Compute Grad-CAM heatmap on the target backbone/attention layer."""
    net.eval()
    layer = net.model[layer_idx]
    store: Dict[str, torch.Tensor] = {}

    def f_hook(module, inp, out):
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))

    handle = layer.register_forward_hook(f_hook)
    try:
        x = img_tensor.unsqueeze(0).to(device).float()
        x.requires_grad_(True)
        with torch.enable_grad():
            out = net(x)
            logits = out[1] if isinstance(out, (tuple, list)) else out
            cls = int(logits.argmax(1))
            conf = float(logits.detach().softmax(1)[0, cls])
            net.zero_grad(set_to_none=True)
            logits[0, cls].backward()

        weights = store["grad"].detach().mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * store["act"].detach()).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.cpu().numpy(), cls, conf
    finally:
        handle.remove()


def generate_gradcam_overlay(pil_img: Image.Image, cam_np: np.ndarray, alpha: float = 0.55) -> Image.Image:
    """Blend a resized RGB image with a Jet-colormapped Grad-CAM heatmap."""
    pil_resized = pil_img.resize((224, 224), Image.Resampling.BILINEAR)
    cmap = plt.colormaps["jet"]
    cam_colored_uint8 = (cmap(cam_np)[:, :, :3] * 255).astype(np.uint8)
    img_np = np.array(pil_resized)
    blended = (img_np * (1.0 - alpha) + cam_colored_uint8 * alpha).astype(np.uint8)
    return Image.fromarray(blended)


def run_field_stress_test(
    net: nn.Module,
    names: Dict[int, str],
    img_tensor: torch.Tensor,
    baseline_idx: int,
    device: torch.device,
) -> Tuple[List[dict], int]:
    """Evaluate prediction consistency across simulated weather and camera noise conditions."""
    results = []
    consistent_count = 0
    for cond_name, perturb_fn in FIELD_STRESS_CONDITIONS.items():
        perturbed = perturb_fn(img_tensor.clone())
        p_probs, _ = predict_probs(net, perturbed, device)
        p_top1 = int(np.argmax(p_probs))
        is_same = p_top1 == baseline_idx
        if is_same:
            consistent_count += 1
        results.append(
            {
                "condition": cond_name,
                "pred_name": names[p_top1],
                "conf_pct": float(p_probs[p_top1] * 100.0),
                "is_consistent": is_same,
            }
        )
    return results, consistent_count
