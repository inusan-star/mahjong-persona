import math
from pathlib import Path
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F

import src.config as config


class LoRALinear(nn.Module):
    """Linear layer with a low-rank adapter."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        self.linear = linear
        self.lora_a = nn.Parameter(torch.empty(config.LORA_RANK, linear.in_features, device=linear.weight.device))
        self.lora_b = nn.Parameter(torch.zeros(linear.out_features, config.LORA_RANK, device=linear.weight.device))
        self.scaling = config.LORA_ALPHA / config.LORA_RANK
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the frozen layer and the adapter."""
        return self.linear(x) + F.linear(F.linear(x, self.lora_a) * self.scaling, self.lora_b)


class TransformerBlock(nn.Module):
    """Pre-norm Transformer encoder block."""

    def __init__(self):
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.MODEL_DIM)
        self.query = nn.Linear(config.MODEL_DIM, config.MODEL_DIM)
        self.key = nn.Linear(config.MODEL_DIM, config.MODEL_DIM)
        self.value = nn.Linear(config.MODEL_DIM, config.MODEL_DIM)
        self.output = nn.Linear(config.MODEL_DIM, config.MODEL_DIM)
        self.ffn_norm = nn.LayerNorm(config.MODEL_DIM)
        self.ffn_in = nn.Linear(config.MODEL_DIM, config.FFN_DIM)
        self.ffn_out = nn.Linear(config.FFN_DIM, config.MODEL_DIM)
        self.dropout = nn.Dropout(config.DROPOUT)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply self-attention and the feed-forward network."""
        batch_size, token_count, _ = x.shape

        # Self-attention.
        h = self.attention_norm(x)
        q, k, v = (layer(h).view(batch_size, token_count, config.NUM_HEADS, -1).transpose(1, 2) for layer in [self.query, self.key, self.value])
        h = F.scaled_dot_product_attention(q, k, v, dropout_p=config.DROPOUT if self.training else 0.0)
        x = x + self.dropout(self.output(h.transpose(1, 2).reshape(batch_size, token_count, -1)))

        # Feed-forward network.
        return x + self.dropout(self.ffn_out(F.gelu(self.ffn_in(self.ffn_norm(x)))))


class PolicyNetwork(nn.Module):
    """Policy network."""

    def __init__(self, state_shape: list[int]):
        super().__init__()
        token_count, feature_count = state_shape
        self.input_projection = nn.Linear(feature_count, config.MODEL_DIM)
        self.class_token = nn.Parameter(torch.zeros(1, 1, config.MODEL_DIM))
        self.position_embedding = nn.Parameter(torch.zeros(1, token_count + 1, config.MODEL_DIM))
        self.dropout = nn.Dropout(config.DROPOUT)
        self.blocks = nn.ModuleList([TransformerBlock() for _ in range(config.NUM_LAYERS)])
        self.final_norm = nn.LayerNorm(config.MODEL_DIM)
        self.action_head = nn.Linear(config.MODEL_DIM, config.NUM_ACTIONS)
        nn.init.normal_(self.class_token, std=0.02)
        nn.init.normal_(self.position_embedding, std=0.02)

    def forward(self, states: torch.Tensor, legal_actions: torch.Tensor) -> torch.Tensor:
        """Predict action logits masked by legal actions."""
        # Embed tile tokens with a class token.
        x = self.input_projection(states.float())
        x = torch.cat([self.class_token.expand(len(x), -1, -1), x], dim=1)
        x = self.dropout(x + self.position_embedding)

        for block in self.blocks:
            x = block(x)

        # Predict actions from the class token.
        logits = self.action_head(self.final_norm(x[:, 0]))

        return logits.masked_fill(~legal_actions, float("-inf"))

    def add_lora(self) -> None:
        """Freeze the network and add LoRA to the linear layers of the Transformer blocks."""
        self.requires_grad_(False)

        for block in self.blocks:
            for name, child in block.named_children():
                if isinstance(child, nn.Linear):
                    setattr(block, name, LoRALinear(child))


def load_policy_network(
    state_shape: list[int],
    device: torch.device,
    method: Optional[str] = None,
    persona_id: Optional[str] = None,
) -> PolicyNetwork:
    """Load the base model or a fine-tuned persona model."""
    model = PolicyNetwork(state_shape).to(device)
    model.load_state_dict(torch.load(config.BASE_CHECKPOINT_PATH, map_location=device))

    if method == "lora":
        model.add_lora()

    # Load the fine-tuned parameters of the persona.
    if method is not None:
        checkpoint_path = Path(str(config.FINETUNE_CHECKPOINT_PATH).format(method=method, persona_id=persona_id))
        model.load_state_dict(torch.load(checkpoint_path, map_location=device), strict=False)

    return model.eval()
