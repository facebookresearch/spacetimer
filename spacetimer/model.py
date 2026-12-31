# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Spacetimer: Cosmos 3 with target-view token positions and a timestep-conditioned generation pathway."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from cosmos_framework.data.generator.sequence_packing import PackedSequence
from cosmos_framework.model.generator.mot.cosmos3_vfm_network import Cosmos3VFMNetwork, Cosmos3VFMNetworkConfig
from cosmos_framework.model.generator.omni_mot_model import OmniMoTModel
from cosmos_framework.model.generator.utils.data_and_condition import GenerationDataClean
from torch import nn

# Width of the generation condition. The first half is an unused (always zero) slot kept for the trained
# projection shapes; the second half is the projected timestep embedding of each noisy vision token.
CONDITION_DIM = 512


class TokenAffineModulation(nn.Module):
    """Token-wise scale and shift of normalized generation-pathway states."""

    def __init__(self, condition_dim: int, hidden_size: int) -> None:
        super().__init__()
        self.projection = nn.Linear(condition_dim, 2 * hidden_size, bias=False)
        nn.init.zeros_(self.projection.weight)

    def forward(self, hidden: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        scale, shift = self.projection(condition).chunk(2, dim=-1)
        return hidden * (1.0 + scale) + shift


class SpacetimerNetwork(Cosmos3VFMNetwork):
    def __init__(self, language_model: nn.Module, config: Cosmos3VFMNetworkConfig) -> None:
        super().__init__(language_model=language_model, config=config)
        self.time_embedder.projection = nn.Linear(self.hidden_size, CONDITION_DIM // 2, bias=False)
        for layer in self.language_model.model.layers:
            layer.input_generation_modulation = TokenAffineModulation(CONDITION_DIM, self.hidden_size)
            layer.mlp_generation_modulation = TokenAffineModulation(CONDITION_DIM, self.hidden_size)

    def build_generation_condition(self, packed_seq: PackedSequence, packed_sequence: torch.Tensor) -> torch.Tensor:
        condition = packed_sequence.new_zeros((packed_seq.sequence_length, CONDITION_DIM))
        vision = packed_seq.vision
        if vision is not None and vision.mse_loss_indexes.numel():
            with torch.autocast("cuda", enabled=True, dtype=torch.float32):
                embedding = self.time_embedder(vision.timesteps.to(torch.float32) * self.timestep_scale)
            projected = self.time_embedder.projection(embedding.to(packed_sequence.dtype))
            condition[vision.mse_loss_indexes, CONDITION_DIM // 2 :] = projected
        return condition


class SpacetimerModel(OmniMoTModel):
    """Re-renders a source video from an anchor video whose tokens carry their target-view positions.

    A request packs three vision items: the anchor, the source, then the generated target. The anchor's
    ``token_positions`` ``[2, T, h, w]`` replace its (height, width) mRoPE coordinates.
    """

    def build_network(self, *, language_model: nn.Module, network_config: Cosmos3VFMNetworkConfig) -> SpacetimerNetwork:
        return SpacetimerNetwork(language_model=language_model, config=network_config)

    def get_data_and_condition(self, data_batch: Mapping[str, Any], *args: Any, **kwargs: Any) -> GenerationDataClean:
        clean = super().get_data_and_condition(data_batch, *args, **kwargs)
        positions = data_batch.get("token_positions")
        if positions is not None:
            counts = clean.num_vision_items_per_sample
            if counts is None or len(positions) != len(counts):
                raise ValueError("token_positions needs one entry per multi-item sample")
            clean.spatial_positions_vision = [
                item
                for p, n in zip(positions, counts, strict=True)
                for item in (p.reshape(p.shape[-4:]), *[None] * (n - 1))
            ]
        return clean


class SpacetimerPositionsModel(SpacetimerModel):
    """Spacetimer trained without timestep modulation: its generation condition is all zeros, so the modulation is the
    identity and the network is plain Cosmos 3; only the anchor's target-view token positions remain."""

    def build_network(self, *, language_model: nn.Module, network_config: Cosmos3VFMNetworkConfig) -> Cosmos3VFMNetwork:
        return Cosmos3VFMNetwork(language_model=language_model, config=network_config)
