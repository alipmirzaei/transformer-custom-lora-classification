"""
Custom Low-Rank Adaptation (LoRA) Implementation from Scratch for Transformer Models.
Paper: "LoRA: Low-Rank Adaptation of Large Language Models" (Hu et al., 2021)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """
    LoRA Parameter-Efficient Adaptation wrapper for standard nn.Linear layers.
    W_out = W_0(x) + (alpha / r) * B(A(x))
    where W_0 is frozen, A is initialized with Gaussian noise, and B is initialized to 0.
    """
    def __init__(
        self,
        linear_layer: nn.Linear,
        r: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.05
    ):
        super().__init__()
        self.in_features = linear_layer.in_features
        self.out_features = linear_layer.out_features
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = lora_alpha / r if r > 0 else 1.0

        # Freeze the original pretrained linear layer
        self.pretrained = linear_layer
        self.pretrained.weight.requires_grad = False
        if self.pretrained.bias is not None:
            self.pretrained.bias.requires_grad = False

        if r > 0:
            self.lora_A = nn.Parameter(torch.zeros((r, self.in_features)))
            self.lora_B = nn.Parameter(torch.zeros((self.out_features, r)))
            self.dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0.0 else nn.Identity()
            self.reset_parameters()
        else:
            self.register_parameter('lora_A', None)
            self.register_parameter('lora_B', None)

    def reset_parameters(self):
        if self.r > 0:
            # Initialize A with Kaiming uniform and B to zero
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = self.pretrained(x)
        if self.r > 0:
            # x: (batch, seq_len, in_features)
            # lora_A: (r, in_features) -> x @ A.T -> (batch, seq_len, r)
            # lora_B: (out_features, r) -> (x @ A.T) @ B.T -> (batch, seq_len, out_features)
            lora_out = (self.dropout(x) @ self.lora_A.t()) @ self.lora_B.t()
            result = result + lora_out * self.scaling
        return result


def apply_lora_to_distilbert(model, r: int = 8, lora_alpha: float = 16.0, lora_dropout: float = 0.05):
    """
    Applies LoRA layers to the Query and Value linear projections in all DistilBERT transformer blocks.
    Freezes all other backbone weights while leaving the classification head trainable.
    """
    # 1. Freeze all backbone parameters
    for param in model.parameters():
        param.requires_grad = False

    # 2. Inject LoRA into Q and V attention projections
    for layer in model.distilbert.transformer.layer:
        # DistilBERT Multi-Head Attention projections: q_lin, k_lin, v_lin, out_lin
        layer.attention.q_lin = LoRALinear(layer.attention.q_lin, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout)
        layer.attention.v_lin = LoRALinear(layer.attention.v_lin, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout)

    # 3. Keep classification head fully trainable
    if hasattr(model, 'pre_classifier'):
        for param in model.pre_classifier.parameters():
            param.requires_grad = True
    if hasattr(model, 'classifier'):
        for param in model.classifier.parameters():
            param.requires_grad = True

    return model


def count_parameters(model):
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params = sum(p.numel() for p in model.parameters())
    trainable_ratio = 100 * trainable_params / all_params
    return trainable_params, all_params, trainable_ratio
