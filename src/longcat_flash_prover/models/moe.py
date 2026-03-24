"""Mixture-of-Experts Transformer for LongCat-Flash-Prover.

560B parameter MoE model with ~27B active parameters.
Architecture follows Mixtral/DeepSeek-V2 style:
  - Grouped Query Attention (GQA) with Rotary Position Embeddings (RoPE)
  - Top-k expert routing with auxiliary load-balancing loss
  - SwiGLU feed-forward experts
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from longcat_flash_prover.config import ModelConfig

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def _resolve_dtype(name: str) -> torch.dtype:
    return _DTYPE_MAP.get(name, torch.bfloat16)


# ---------------------------------------------------------------------------
# RMSNorm
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019)."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: Tensor) -> Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


# ---------------------------------------------------------------------------
# Rotary Position Embedding (RoPE)
# ---------------------------------------------------------------------------


def _build_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float = 1_000_000.0,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, Tensor]:
    """Pre-compute cosine and sine tables for RoPE."""
    pos = torch.arange(seq_len, device=device, dtype=dtype)
    dim_pairs = head_dim // 2
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=dtype) / head_dim))
    # Outer product: (seq_len, dim_pairs)
    angles = torch.outer(pos, freqs)
    cos = angles.cos()
    sin = angles.sin()
    return cos, sin


def _apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Apply rotary embeddings to *x* of shape (B, n_heads, S, head_dim).

    cos/sin may be:
      - (S, half) when no position_ids are used
      - (B, S, half) when position_ids are provided
    """
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    if cos.dim() == 2:
        # (S, half) -> (1, 1, S, half)
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
    elif cos.dim() == 3:
        # (B, S, half) -> (B, 1, S, half)
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    return torch.cat([out1, out2], dim=-1)


# ---------------------------------------------------------------------------
# Grouped Query Attention (GQA)
# ---------------------------------------------------------------------------


class GroupedQueryAttention(nn.Module):
    """Multi-head attention with grouped KV heads (GQA).

    When ``num_kv_heads < num_heads`` the KV projections are shared across
    groups, reducing memory and compute while preserving model quality.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.hidden_size // config.num_heads
        self.num_groups = self.num_heads // self.num_kv_heads

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)

        self.rope_theta = config.rope_theta
        self.max_seq_length = config.max_seq_length

        # Pre-computed RoPE cache (registered as buffer so it moves with .to())
        cos, sin = _build_rope_cache(config.max_seq_length, self.head_dim, theta=config.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    # ------------------------------------------------------------------

    def forward(
        self,
        x: Tensor,
        attention_mask: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
    ) -> Tensor:
        B, S, _ = x.shape

        q = self.q_proj(x).view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # --- RoPE ---
        if position_ids is not None:
            cos = self.rope_cos[position_ids]  # (B, S, half)
            sin = self.rope_sin[position_ids]
        else:
            cos = self.rope_cos[:S]
            sin = self.rope_sin[:S]

        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        # --- Expand KV heads to match Q heads (GQA) ---
        if self.num_groups > 1:
            # (B, num_kv_heads, S, head_dim) -> (B, num_heads, S, head_dim)
            k = k.unsqueeze(2).expand(-1, -1, self.num_groups, -1, -1).reshape(B, self.num_heads, S, self.head_dim)
            v = v.unsqueeze(2).expand(-1, -1, self.num_groups, -1, -1).reshape(B, self.num_heads, S, self.head_dim)

        # --- Scaled dot-product attention ---
        # Use PyTorch 2.0 SDPA when available for fused kernels / Flash Attention
        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attention_mask,
            is_causal=(attention_mask is None),
        )

        attn_out = attn_out.transpose(1, 2).contiguous().view(B, S, -1)
        return self.o_proj(attn_out)


# ---------------------------------------------------------------------------
# SwiGLU Feed-Forward Network (single expert)
# ---------------------------------------------------------------------------


class SwiGLUFFN(nn.Module):
    """SwiGLU gated feed-forward network (Shazeer, 2020).

    ``out = W_down( SiLU(W_gate(x)) * W_up(x) )``
    """

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


# ---------------------------------------------------------------------------
# TopKRouter
# ---------------------------------------------------------------------------


class TopKRouter(nn.Module):
    """Softmax gating router that selects the top-k experts per token.

    Computes an auxiliary load-balancing loss (Switch Transformer style) that
    encourages each expert to receive roughly the same fraction of tokens.

    Attributes:
        aux_loss: The most recently computed load-balancing loss scalar.  This
            is stored so the caller can add it to the total training loss
            without threading it through every return value.
    """

    def __init__(self, hidden_size: int, num_experts: int, top_k: int):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.aux_loss: Tensor = torch.tensor(0.0)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Route tokens to experts.

        Args:
            x: Hidden states of shape ``(B*S, D)``.

        Returns:
            top_k_weights: Normalised gating weights ``(B*S, top_k)``.
            top_k_indices: Expert indices ``(B*S, top_k)`` (int64).
            aux_loss: Scalar load-balancing loss for the current batch.
        """
        # Gating logits -> probabilities
        logits = self.gate(x)  # (N, E)
        probs = F.softmax(logits, dim=-1)  # (N, E)

        # Select top-k experts
        top_k_weights, top_k_indices = torch.topk(probs, self.top_k, dim=-1)  # (N, k)

        # Re-normalise the selected weights so they sum to 1
        top_k_weights = top_k_weights / (top_k_weights.sum(dim=-1, keepdim=True) + 1e-9)

        # ---- Auxiliary load-balancing loss ----
        # f_i = fraction of tokens dispatched to expert i
        # P_i = mean routing probability for expert i
        # loss = num_experts * sum_i(f_i * P_i)
        N = x.shape[0]
        # One-hot mask of selected experts -> count per expert
        # Using scatter_add for efficiency
        mask = torch.zeros(N, self.num_experts, device=x.device, dtype=x.dtype)
        mask.scatter_add_(1, top_k_indices, torch.ones_like(top_k_weights))
        # Fraction of token-expert assignments per expert
        f = mask.sum(dim=0) / (N * self.top_k)  # (E,)
        # Mean probability per expert across all tokens
        P = probs.mean(dim=0)  # (E,)
        aux_loss = (self.num_experts * (f * P).sum())

        self.aux_loss = aux_loss

        return top_k_weights, top_k_indices, aux_loss


# ---------------------------------------------------------------------------
# MoE Layer
# ---------------------------------------------------------------------------


class MoELayer(nn.Module):
    """Mixture-of-Experts feed-forward layer.

    Contains *num_experts* independent :class:`SwiGLUFFN` modules and a
    :class:`TopKRouter`.  During the forward pass each token is dispatched to
    its top-k experts and the weighted outputs are summed.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        self.hidden_size = config.hidden_size

        self.router = TopKRouter(config.hidden_size, config.num_experts, config.top_k)
        self.experts = nn.ModuleList(
            [SwiGLUFFN(config.hidden_size, config.intermediate_size) for _ in range(config.num_experts)]
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """
        Args:
            x: ``(B, S, D)``

        Returns:
            output: ``(B, S, D)``
            aux_loss: scalar load-balancing loss
        """
        B, S, D = x.shape
        flat = x.view(-1, D)  # (N, D) where N = B*S

        # Route
        weights, indices, aux_loss = self.router(flat)  # (N, k), (N, k)

        # Dispatch to experts and aggregate
        output = torch.zeros_like(flat)

        for expert_idx in range(self.num_experts):
            # Mask of (token, slot) pairs routed to this expert
            expert_mask = (indices == expert_idx)  # (N, k) bool

            if not expert_mask.any():
                continue

            # Gather the token indices assigned to this expert (across any slot)
            token_mask = expert_mask.any(dim=-1)  # (N,)
            token_indices = token_mask.nonzero(as_tuple=True)[0]  # (n_tokens,)

            # Collect the corresponding gating weights (sum across slots if a
            # token is routed to the same expert in multiple top-k slots, which
            # is rare but must be handled correctly).
            token_weights = (weights * expert_mask.float()).sum(dim=-1)  # (N,)
            selected_weights = token_weights[token_indices].unsqueeze(-1)  # (n_tokens, 1)

            expert_input = flat[token_indices]  # (n_tokens, D)
            expert_output = self.experts[expert_idx](expert_input)  # (n_tokens, D)

            output.index_add_(0, token_indices, expert_output * selected_weights)

        return output.view(B, S, D), aux_loss


# ---------------------------------------------------------------------------
# Transformer Block
# ---------------------------------------------------------------------------


class TransformerBlock(nn.Module):
    """Pre-norm Transformer block: RMSNorm -> GQA -> residual -> RMSNorm -> MoE -> residual."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.attn = GroupedQueryAttention(config)
        self.ffn_norm = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.ffn = MoELayer(config)

    def forward(
        self,
        x: Tensor,
        attention_mask: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        """
        Returns:
            hidden_states: ``(B, S, D)``
            aux_loss: scalar load-balancing loss from the MoE layer
        """
        # Self-attention with residual
        h = self.attn_norm(x)
        h = self.attn(h, attention_mask=attention_mask, position_ids=position_ids)
        x = x + h

        # MoE feed-forward with residual
        h = self.ffn_norm(x)
        h, aux_loss = self.ffn(h)
        x = x + h

        return x, aux_loss


# ---------------------------------------------------------------------------
# Full MoE Transformer
# ---------------------------------------------------------------------------


class MoETransformer(nn.Module):
    """Full MoE Transformer for LongCat-Flash-Prover.

    560B total parameters / ~27B active parameters per forward pass.

    Architecture
    ------------
    - Token embedding + 48 Transformer blocks + RMSNorm + LM head
    - Each block: GQA attention (with RoPE) + MoE feed-forward (SwiGLU experts)
    - Router: top-8 out of 64 experts with softmax gating
    """

    def __init__(self, config: ModelConfig | None = None):
        super().__init__()
        if config is None:
            config = ModelConfig()
        self.config = config
        self.dtype = _resolve_dtype(config.dtype)

        # Token embeddings
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

        # Transformer layers
        self.layers = nn.ModuleList([TransformerBlock(config) for _ in range(config.num_layers)])

        # Final norm + language-model head
        self.norm = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Tie input and output embeddings
        self.lm_head.weight = self.embed_tokens.weight

        # Initialise weights
        self.apply(self._init_weights)

    # ------------------------------------------------------------------
    # Weight initialisation
    # ------------------------------------------------------------------

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Optional[Tensor] = None,
        position_ids: Optional[Tensor] = None,
        labels: Optional[Tensor] = None,
        aux_loss_coeff: float = 1e-2,
    ) -> dict[str, Tensor]:
        """
        Args:
            input_ids: ``(B, S)`` token ids.
            attention_mask: Optional boolean / float mask broadcastable to
                ``(B, 1, S, S)`` for SDPA.  If *None*, causal masking is used.
            position_ids: Optional ``(B, S)`` position indices for RoPE.
                Defaults to ``arange(S)`` when not provided.
            labels: Optional ``(B, S)`` target token ids for language-modelling
                loss.  Positions with value ``-100`` are ignored.
            aux_loss_coeff: Coefficient for the auxiliary load-balancing loss.

        Returns:
            Dictionary with keys ``logits``, ``loss`` (if labels given),
            ``aux_loss``.
        """
        B, S = input_ids.shape
        h = self.embed_tokens(input_ids)  # (B, S, D)

        total_aux_loss = torch.tensor(0.0, device=h.device, dtype=h.dtype)

        for layer in self.layers:
            h, aux = layer(h, attention_mask=attention_mask, position_ids=position_ids)
            total_aux_loss = total_aux_loss + aux

        h = self.norm(h)
        logits = self.lm_head(h)  # (B, S, V)

        result: dict[str, Tensor] = {
            "logits": logits,
            "aux_loss": total_aux_loss,
        }

        if labels is not None:
            # Shift logits and labels for next-token prediction
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            lm_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            result["loss"] = lm_loss + aux_loss_coeff * total_aux_loss

        return result

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        max_new_tokens: int = 512,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        eos_token_id: int | None = None,
    ) -> Tensor:
        """Auto-regressive token generation.

        Args:
            input_ids: ``(B, S)`` prompt token ids.
            max_new_tokens: Maximum number of tokens to generate.
            temperature: Sampling temperature (1.0 = no change).
            top_p: Nucleus sampling probability threshold.
            top_k: Top-k filtering (0 = disabled).
            eos_token_id: If provided, stop generating when every sequence in
                the batch has produced this token.

        Returns:
            ``(B, S + generated)`` tensor of token ids including the prompt.
        """
        generated = input_ids.clone()
        B = input_ids.shape[0]
        finished = torch.zeros(B, dtype=torch.bool, device=input_ids.device)

        for _ in range(max_new_tokens):
            # Truncate context to max_seq_length if needed
            ctx = generated
            if ctx.shape[1] > self.config.max_seq_length:
                ctx = ctx[:, -self.config.max_seq_length:]

            outputs = self.forward(ctx)
            logits = outputs["logits"][:, -1, :]  # (B, V)

            # Temperature
            if temperature != 1.0:
                logits = logits / temperature

            # Top-k filtering
            if top_k > 0:
                top_k_vals = torch.topk(logits, min(top_k, logits.size(-1)), dim=-1)
                threshold = top_k_vals.values[:, -1].unsqueeze(-1)
                logits = logits.masked_fill(logits < threshold, float("-inf"))

            # Top-p (nucleus) filtering
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
                sorted_probs = F.softmax(sorted_logits, dim=-1)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                # Remove tokens with cumulative probability above threshold
                # Shift right so the token that crosses the threshold is kept
                remove_mask = (cumulative_probs - sorted_probs) >= top_p
                sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
                # Scatter back to original ordering
                logits = torch.zeros_like(logits).scatter(1, sorted_indices, sorted_logits)

            # Sample
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)  # (B, 1)

            # Replace tokens for finished sequences with eos (or pad)
            if eos_token_id is not None:
                next_token = next_token.masked_fill(finished.unsqueeze(-1), eos_token_id)

            generated = torch.cat([generated, next_token], dim=1)

            # Check for EOS
            if eos_token_id is not None:
                finished = finished | (next_token.squeeze(-1) == eos_token_id)
                if finished.all():
                    break

        return generated

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def num_parameters(self, only_trainable: bool = True) -> int:
        """Return the total number of (trainable) parameters."""
        return sum(p.numel() for p in self.parameters() if (not only_trainable or p.requires_grad))

    def num_active_parameters(self) -> int:
        """Estimate active parameters per forward pass.

        Active params = embedding + attention + router + (top_k / num_experts)
        fraction of expert params + norms + lm_head.
        """
        expert_fraction = self.config.top_k / self.config.num_experts
        total = 0
        for name, param in self.named_parameters():
            if ".experts." in name:
                total += int(param.numel() * expert_fraction)
            else:
                total += param.numel()
        return total
