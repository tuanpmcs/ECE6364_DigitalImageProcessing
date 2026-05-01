from __future__ import annotations

from xbd_project.models.segformer import SegFormerB0
from xbd_project.models.unet import ResNet34UNet


def build_model(model_name: str, config: dict) -> object:
    num_classes = int(config["data"]["num_classes"])
    encoder_pretrained = bool(config["model"].get("encoder_pretrained", False))
    if model_name == "unet":
        return ResNet34UNet(num_classes=num_classes, encoder_pretrained=encoder_pretrained)
    if model_name == "segformer":
        return SegFormerB0(
            num_classes=num_classes,
            decoder_dim=int(config["model"].get("segformer_decoder_dim", 256)),
            dropout=float(config["model"].get("segformer_dropout", 0.1)),
        )
    raise ValueError(f"Unsupported model: {model_name}")
