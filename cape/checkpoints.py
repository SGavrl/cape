from __future__ import annotations

import torch

from .cape_model import CROSS_ENCODER, SHARED_CONTEXT, build_model


def checkpoint_architecture(checkpoint: dict) -> str:
    return checkpoint.get("architecture", CROSS_ENCODER)


def checkpoint_backbone(checkpoint: dict) -> str:
    model_name = checkpoint.get("backbone", checkpoint.get("model_name"))
    if not model_name:
        raise ValueError("checkpoint is missing backbone/model_name")
    return model_name


def build_model_from_checkpoint(checkpoint: dict, *, backbone_files=None):
    model = build_model(
        backbone_files or checkpoint_backbone(checkpoint),
        checkpoint_architecture(checkpoint),
        pooling=checkpoint.get("pooling", "first_token"),
        load_pretrained=False,
    )
    model_state = checkpoint.get("model")
    if model_state is None:
        raise ValueError("checkpoint is missing model")
    encoder_layers = checkpoint.get("encoder_layers")
    if encoder_layers is not None:
        if checkpoint_architecture(checkpoint) != CROSS_ENCODER:
            raise ValueError("encoder_layers metadata requires a cross-encoder")
        layers = model.encoder.encoder.layer
        if not isinstance(encoder_layers, int) or not 1 <= encoder_layers <= len(layers):
            raise ValueError("invalid encoder_layers checkpoint metadata")
        layer_ids = checkpoint.get("encoder_layer_ids", list(range(encoder_layers)))
        if layer_ids != list(range(encoder_layers)):
            raise ValueError("only consecutive prefix encoder layers are supported")
        model.encoder.encoder.layer = torch.nn.ModuleList(list(layers[:encoder_layers]))
    model.load_state_dict(model_state)
    return model


def initialize_from_checkpoint(model, checkpoint: dict):
    """Load all compatible parameters and report intentionally new keys."""
    source = checkpoint.get("model")
    if source is None:
        raise ValueError("checkpoint is missing model")
    target = model.state_dict()
    compatible = {
        key: value
        for key, value in source.items()
        if key in target and target[key].shape == value.shape
    }
    result = model.load_state_dict(compatible, strict=False)
    if not compatible:
        raise ValueError("checkpoint has no parameters compatible with model")
    return {
        "loaded": sorted(compatible),
        "missing": sorted(result.missing_keys),
        "unexpected": sorted(result.unexpected_keys),
    }


def supports_context_cache(checkpoint: dict) -> bool:
    return checkpoint_architecture(checkpoint) == SHARED_CONTEXT
