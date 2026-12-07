"""
Export awsaf49/sonics-spectttra-alpha-120s (or 5s) from HuggingFace PyTorch weights
to ONNX and optionally quantize to INT8 (QUInt8).

Produces: models/sonics_spectttra_120s_int8.onnx (~19.7 MB)
Input:    mel_spectrogram [batch, 1, 128, time_frames] (float32, 16kHz 128-mel dB mean-std normalized)
Output:   logits [batch, 1] (float32, sigmoid(logit) = synthetic probability)
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import urllib.request
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HF_BASE = "https://huggingface.co/awsaf49/sonics-spectttra-alpha-120s/resolve/main"
GH_RAW = "https://raw.githubusercontent.com/awsaf49/sonics/main"

SONICS_FILES = [
    "sonics/layers/embedding.py",
    "sonics/layers/tokenizer.py",
    "sonics/layers/transformer.py",
    "sonics/models/spectttra.py",
]


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return
    print(f"Downloading {url} -> {dest}")
    urllib.request.urlretrieve(url, str(dest))


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    out_onnx = repo_root / "models" / "sonics_spectttra_120s.onnx"
    out_int8 = repo_root / "models" / "sonics_spectttra_120s_int8.onnx"
    out_onnx.parent.mkdir(parents=True, exist_ok=True)

    cache_dir = Path(os.getenv("SONICS_EXPORT_CACHE", tempfile.gettempdir())) / "sonics_spectttra_120s_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Fetch minimal pure-PyTorch SONICS source files (no torchaudio/timm needed)
    for rel in SONICS_FILES:
        _download(f"{GH_RAW}/{rel}", cache_dir / rel)

    # Create minimal __init__.py files that don't import torchaudio/timm
    (cache_dir / "sonics" / "__init__.py").write_text("", encoding="utf-8")
    (cache_dir / "sonics" / "models" / "__init__.py").write_text("", encoding="utf-8")
    (cache_dir / "sonics" / "layers" / "__init__.py").write_text(
        "from .transformer import Transformer\nfrom .tokenizer import STTokenizer\n",
        encoding="utf-8",
    )

    sys.path.insert(0, str(cache_dir))

    # Provide a pure-PyTorch shim for the 3 tiny timm.layers helpers used by transformer.py
    # (avoids pulling in timm/torchvision and forces non-fused attention for clean ONNX export)
    import types
    if "timm" not in sys.modules:
        timm_mod = types.ModuleType("timm")
        timm_layers = types.ModuleType("timm.layers")

        class _Mlp(nn.Module):
            def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0, **_kw):
                super().__init__()
                out_features = out_features or in_features
                hidden_features = hidden_features or in_features
                self.fc1 = nn.Linear(in_features, hidden_features)
                self.act = act_layer()
                self.drop1 = nn.Dropout(drop)
                self.fc2 = nn.Linear(hidden_features, out_features)
                self.drop2 = nn.Dropout(drop)

            def forward(self, x):
                x = self.fc1(x)
                x = self.act(x)
                x = self.drop1(x)
                x = self.fc2(x)
                x = self.drop2(x)
                return x

        class _DropPath(nn.Module):
            def __init__(self, drop_prob: float = 0.0, **_kw):
                super().__init__()
                self.drop_prob = drop_prob

            def forward(self, x):
                return x

        timm_layers.Mlp = _Mlp
        timm_layers.DropPath = _DropPath
        timm_layers.use_fused_attn = lambda: False
        timm_mod.layers = timm_layers
        sys.modules["timm"] = timm_mod
        sys.modules["timm.layers"] = timm_layers

    from sonics.models.spectttra import SpecTTTra  # type: ignore

    cfg_path = cache_dir / "config.json"
    bin_path = cache_dir / "pytorch_model.bin"
    _download(f"{HF_BASE}/config.json", cfg_path)
    _download(f"{HF_BASE}/pytorch_model.bin", bin_path)

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    mcfg = cfg["model"]

    class SpecTTTraOnnxWrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_shape = tuple(mcfg["input_shape"])
            self.encoder = SpecTTTra(
                input_spec_dim=mcfg["input_shape"][0],
                input_temp_dim=mcfg["input_shape"][1],
                embed_dim=mcfg["embed_dim"],
                t_clip=mcfg["t_clip"],
                f_clip=mcfg["f_clip"],
                num_heads=mcfg["num_heads"],
                num_layers=mcfg["num_layers"],
                pre_norm=mcfg["pre_norm"],
                pe_learnable=mcfg["pe_learnable"],
                pos_drop_rate=0.0,
                attn_drop_rate=0.0,
                proj_drop_rate=0.0,
                mlp_ratio=mcfg["mlp_ratio"],
            )
            self.classifier = nn.Linear(mcfg["embed_dim"], cfg["num_classes"])

        def forward(self, mel_spec: torch.Tensor) -> torch.Tensor:
            spec = F.interpolate(mel_spec, size=self.input_shape, mode="bilinear", align_corners=False)
            features = self.encoder(spec)
            embeds = features.mean(dim=1)
            return self.classifier(embeds)

    wrapper = SpecTTTraOnnxWrapper()
    raw_state = torch.load(str(bin_path), map_location="cpu", weights_only=False)
    filtered_state = {
        k: v for k, v in raw_state.items()
        if k.startswith("encoder.") or k.startswith("classifier.")
    }
    missing, unexpected = wrapper.load_state_dict(filtered_state, strict=True)
    print(f"Loaded weights strictly: {len(filtered_state)} tensors (missing={missing}, unexpected={unexpected})")
    wrapper.eval()

    dummy = torch.randn(1, 1, 128, 3751, dtype=torch.float32)
    with torch.no_grad():
        pt_out = wrapper(dummy).numpy()
    print("PyTorch dummy output:", pt_out)

    torch.onnx.export(
        wrapper,
        dummy,
        str(out_onnx),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
        input_names=["mel_spectrogram"],
        output_names=["logits"],
        dynamic_axes={
            "mel_spectrogram": {0: "batch_size", 3: "time_frames"},
            "logits": {0: "batch_size"},
        },
    )

    import onnx
    model_proto = onnx.load(str(out_onnx))
    onnx.checker.check_model(model_proto)
    size_mb = out_onnx.stat().st_size / (1024 * 1024)
    print(f"SUCCESS: Exported and verified {out_onnx} ({size_mb:.2f} MB)")

    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(str(out_onnx), str(out_int8), weight_type=QuantType.QUInt8)
        int8_mb = out_int8.stat().st_size / (1024 * 1024)
        print(f"SUCCESS: Quantized INT8 model {out_int8} ({int8_mb:.2f} MB)")
    except Exception as exc:
        print(f"Skipping INT8 quantization (onnxruntime not installed): {exc}")


if __name__ == "__main__":
    main()
