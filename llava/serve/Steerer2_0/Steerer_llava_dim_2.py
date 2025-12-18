import torch

import numpy as np
import torch.nn as nn
import torch.nn.functional as F

import einops
from einops import rearrange

import llava.serve.Steerer2_0.config as config

"""
Note to self, there is also code adapted from: einops.rocks/pytorch-examples.html (Transformer's attention needs more attention)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaledDotProductAttention(nn.Module):
    """Scaled Dot-Product Attention __author__ = 'Yu-Hsiang Huang'"""

    def __init__(self, temperature):
        super().__init__()
        self.temperature = temperature

    def forward(self, q, k, v, mask=None):
        attn = torch.matmul(q / self.temperature, k.transpose(2, 3))

        if mask is not None:
            x = float("-inf")
            attn = attn.masked_fill(
                mask == 0, x
            ) # Masked fill where mask is 0 with -inf

        attn = F.softmax(attn, dim=-1)
        output = torch.matmul(attn, v)

        return output, attn


class MultiHeadAttention(nn.Module):
    """Multi-Head Attention module"""

    def __init__(self, n_head, d_model, d_k, d_v):
        super().__init__()

        self.n_head = n_head
        self.d_k = d_k // n_head
        self.d_v = d_v // n_head
        self.d_model = d_model

        self.w_qs = nn.Linear(d_model, n_head * self.d_k, bias=False)
        self.w_ks = nn.Linear(d_model, n_head * self.d_k, bias=False)
        self.w_vs = nn.Linear(d_model, n_head * self.d_v, bias=False)
        self.fc_proj = nn.Linear(n_head * self.d_v, d_model, bias=False)

        self.attention = ScaledDotProductAttention(temperature=d_k**0.5)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)

    def forward(self, q, k, v, mask=None):

        d_k, d_v, n_head = self.d_k, self.d_v, self.n_head
        sz_b, len_q, len_k, len_v = q.size(0), q.size(1), k.size(1), v.size(1)

        # no RoPE here since tokens dont interact with tokens in different positions
        # Pass through the pre-attention projection: b x lq x (n*dv)
        # Separate different heads: b x lq x n x dv
        q = self.w_qs(q).view(sz_b, len_q, n_head, d_k)
        k = self.w_ks(k).view(sz_b, len_k, n_head, d_k)
        v = self.w_vs(v).view(sz_b, len_v, n_head, d_v)

        # Transpose for attention dot product: b x n x lq x dv
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        mask = mask.to(q.device)
        q, attn = self.attention(q, k, v, mask=mask)

        # Transpose to move the head dimension back: b x lq x n x dv
        # Combine the last two dimensions to concatenate all the heads together: b x lq x (n*dv)
        q = q.transpose(1, 2).contiguous().view(sz_b, len_q, -1)
        q = self.fc_proj(q)

        return q, attn


class ModifiedMHA(MultiHeadAttention):
    def __init__(
        self,
        embed_dim,
        num_heads,
        q_proj_dim,
        k_proj_dim,
        v_proj_dim,
        W0_proj_dim,
        **kwargs,
    ):
        super().__init__(
            n_head=num_heads, d_model=embed_dim, d_k=k_proj_dim, d_v=v_proj_dim
        )

        self.fc_proj = nn.Linear(self.n_head * self.d_v, W0_proj_dim, bias=False)

        # ensure that the layer weights are intialized
        self._init_weights_()

    def _init_weights_(self):

        for m in self.modules():
            if isinstance(m, nn.Linear):
                torch.nn.init.normal_(m.weight, mean=0.0, std=1e-3)
                if m.bias is not None:
                    torch.nn.init.zeros_(m.bias)

        for pn, p in self.named_parameters():
            if pn.endswith("fc_proj.weight"):
                torch.nn.init.xavier_normal_(p)

def construct_bool_mask(rows, n):
    """
    Construct a boolean mask of size (rows, 2n+2) based on the given pattern.

    Args:
        rows (int): Number of rows in the mask. i.e. q.shape[1]
        n (int): Half the size of the columns (2n+2 columns in total). i.e q.shape[1]

    Returns:
        np.ndarray: Boolean mask of size (rows, 2n+2).
    """

    """
    example: n = 4, rows = 4
    [[ True False False False  True False False False  True  True]
    [False  True False False False  True False False  True  True]
    [False False  True False False False  True False  True  True]
    [False False False  True False False False  True  True  True]]
    """
    cols = 2 * n + 2  # for s, u, p, n
    mask = torch.zeros((rows, cols), dtype=torch.bool)

    # Set the last two columns to True for all rows
    mask[:, -2:] = True

    # Apply the specific pattern for other columns
    for i in range(rows):
        mask[i, i] = True  # Column 0, 1, 2, ..., depending on the row
        mask[i, n + i] = True  # Column n, n+1, n+2, ..., depending on the row

    return mask


class BaseSteerer(nn.Module):
    def __init__(
        self,
        input_dimension,
        hidden_dimension,
        output_dimension,
        num_heads=8,
        rms_norm1=None,
        rms_norm2=None
    ):
        super().__init__()

        if rms_norm1 is None:
            rms_norm1 = torch.nn.LayerNorm(hidden_dimension, eps=1e-05)
            rms_norm2 = torch.nn.LayerNorm(hidden_dimension, eps=1e-05)

        self.rms_norm1 = rms_norm1
        self.rms_norm2 = rms_norm2
        self.num_heads = num_heads

        # Multi-head attention layers
        # Minimum one layer
        self.mha_layer1 = ModifiedMHA(
            embed_dim=hidden_dimension,
            num_heads=num_heads,
            q_proj_dim=hidden_dimension,
            k_proj_dim=hidden_dimension,
            v_proj_dim=hidden_dimension,
            W0_proj_dim=hidden_dimension,
        )
        
        # Projection layers
        self.down_proj = nn.Linear(input_dimension, hidden_dimension, bias=False)
        self.up_proj = nn.Linear(hidden_dimension, output_dimension, bias=False)

    def _apply_attention(self, q, k, v, attn_mask):
        """
        Applies the multi-head attention layers sequentially with residual connections and optional non-linearity.
        """
        # down_project to required dimension
        q_, k_, v_ = self.down_proj(q), self.down_proj(k), self.down_proj(v)      

        # rms_norm
        q_ = self.rms_norm1(q_)
        k_ = self.rms_norm1(k_)
        v_ = self.rms_norm1(v_)

        # first layer residual connection
        residual = q_

        # First attention layer
        output1 = self.mha_layer1(q_, k_, v_, mask=attn_mask)
        q_ = output1[0] + residual

        # second layer residual connection
        residual = q_
        # non-linearity
        q_ = F.silu(q_)

        # updating steerer activations in k_/v_ with new values from q_: k, v contain s, u, p, n
        k_ = torch.cat((q_, k_[:, q.shape[1]:, :]), dim=1)
        v_ = torch.cat((q_, v_[:, q.shape[1]:, :]), dim=1)

        # rms_norm
        q_ = self.rms_norm2(q_)
        k_ = self.rms_norm2(k_)
        v_ = self.rms_norm2(v_)

        # Second attention layer
        output2 = self.mha_layer2(q_, k_, v_, attn_mask)
        q_ = output2[0] + residual

        # # add residual connection
        final_output = output2[0] + residual

        # up_projection to required dimension
        final_output = self.up_proj(final_output)

        return final_output


class Steerer(BaseSteerer):
    def __init__(
        self,
        input_dimension,
        hidden_dimension,
        output_dimension,
        num_heads=8,
        rms_norm=None,
    ):
        super().__init__(
            input_dimension, hidden_dimension, output_dimension, num_heads, rms_norm
        )
        self.type_embeddings = nn.Embedding(
            num_embeddings=5, embedding_dim=input_dimension
        )
        self.mha_layer2 = ModifiedMHA(
            embed_dim=hidden_dimension,
            num_heads=num_heads,
            q_proj_dim=hidden_dimension,
            k_proj_dim=hidden_dimension,
            v_proj_dim=hidden_dimension,
            W0_proj_dim=hidden_dimension,
        )

        self.positive_attn, self.negative_attn = None, None
        # Projection layers
        self.down_proj = nn.Linear(input_dimension, hidden_dimension, bias=False)
        self.up_proj = nn.Linear(hidden_dimension, output_dimension, bias=False)

    def _init_weights_(self):
        torch.nn.init.xavier_normal_(self.down_proj.weight)
        torch.nn.init.xavier_normal_(self.up_proj.weight)

    def forward(self, q, k, v):
        if self.positive_attn is None:
            self.positive_attn = torch.zeros((q.shape[0], q.shape[1]), requires_grad=False, device=q.device)
            self.negative_attn = torch.zeros((q.shape[0], q.shape[1]), requires_grad=False, device=q.device)

        attn_mask = construct_bool_mask(q.shape[1], q.shape[1])
        attn_mask = (
            attn_mask.unsqueeze(0)
            .unsqueeze(1)
            .expand(q.shape[0], self.num_heads, -1, -1)
        )
        final_output = self._apply_attention(q, k, v, attn_mask)
        return final_output


class SteeringGate(torch.nn.Module):
    def __init__(self, input_dimension, hidden_dimension, output_dimension, gate_hidden_dim=256, num_tokens=3):
        super().__init__()
        self.input_dimension = input_dimension
        self.hidden_dimension = hidden_dimension
        self.output_dimension = output_dimension
        self.num_tokens = num_tokens
        # a simple MLP based gating architecture

        self.gate_proj_down = nn.Linear(input_dimension, hidden_dimension, bias=False)  # Reduce to 256
        self.gate_mlp = nn.Linear(hidden_dimension * self.num_tokens, hidden_dimension, bias=False)
        self.gate_proj_up = nn.Linear(hidden_dimension, output_dimension, bias=False)  # Expand back
        self.sigmoid = nn.Sigmoid()

    def __init_weights__(self):
        torch.nn.init.xavier_normal_(self.gate_mlp.weight)
        nn.init.xavier_normal_(self.gate_proj_down.weight)
        nn.init.xavier_normal_(self.gate_proj_up.weight)

    def forward(self, steered, e_tensor, c_tensor):
        tensors_gate = [self.gate_proj_down(tensor) for tensor in (steered, e_tensor, c_tensor)]
        input_gate = torch.cat(tensors_gate, dim=-1).to(steered.device)
        gate_hidden = self.gate_mlp(input_gate)  # Reduce dimensionality -> reduced to 256
        gate = self.sigmoid(self.gate_proj_up(gate_hidden))
        return gate


if __name__ == "__main__":

    steerer_model = Steerer(
        input_dimension=4096, hidden_dimension=512, output_dimension=4096
    )
    steerer_model._init_weights_()
    torch.save(
        steerer_model.state_dict(),
        "/Steerer2_0/model_init/Steerer_2_layer.pth", # path to save the model
    )

    steeringGate_model = SteeringGate(
        input_dimension=4096, hidden_dimension=512, output_dimension=4096
    )
    steeringGate_model.__init_weights__()
    torch.save(
        steeringGate_model.state_dict(),
        "/Steerer2_0/model_init/SteeringGate_mlp.pth", # path to save the model
    )

    print("Model with initialized weights saved")
