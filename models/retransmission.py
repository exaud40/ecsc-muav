# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 17:01:16 2026

@author: Exaud
"""


import torch
import torch.nn as nn
import torch.nn.functional as F


def split_packets(w, T):
    """(B, K, D) -> (B, K, T, D/T)."""
    B, K, D = w.shape
    assert D % T == 0, "num_packets must divide the feature dimension"
    return w.view(B, K, T, D // T)


class ActivationPolicy(nn.Module):
    """
    Input  : R  (B, K, D)  received features, zero if nothing received
             M  (B, K, T)  1 where packet t of UAV k was received
             tau            0-based index of the round that is about to start
    Output : a  (B, K)     hard 0/1 activation with straight-through gradient
             p  (B, K)     the underlying probabilities
    One token per UAV, self-attention lets the decision for UAV k depend on what the other UAVs have
    already delivered, fo instance do not ask a second view that repeats the first one."""

    def __init__(self, K, T, D, dim=64, heads=4, threshold=0.5):
        super().__init__()
        self.K, self.T, self.threshold = K, T, threshold
        self.inp = nn.Linear(D + T, dim)
        self.uav_emb = nn.Embedding(K, dim)          # identifies g_k
        self.round_emb = nn.Embedding(T, dim)        # identifies g_{.,tau-1}
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim), nn.ReLU())
        self.norm2 = nn.LayerNorm(dim)
        self.score = nn.Linear(dim, 1)
        # Start with every UAV active here p = sigmoid(2) = 0.88 so that all encoders get gradient from the first step
        # the rate R_bit then removes activations that do not pay for themselves. 
        # Starting at p = 0.5 activate only the tie-broken first UAV and leave the others untrained.
        nn.init.zeros_(self.score.weight)
        nn.init.constant_(self.score.bias, 2.0)

    def forward(self, R, M, tau):
        B = R.size(0)
        ids = torch.arange(self.K, device=R.device)
        tok = self.inp(torch.cat([R, M], dim=-1)) + self.uav_emb(ids)[None] \
            + self.round_emb(torch.tensor(tau, device=R.device))[None, None]
        att, _ = self.attn(tok, tok, tok, need_weights=False)
        tok = self.norm1(tok + att)
        tok = self.norm2(tok + self.ff(tok))
        p = torch.sigmoid(self.score(tok).squeeze(-1))                    # (B, K)
        hard = (p > self.threshold).float()
        none = hard.sum(dim=1, keepdim=True) == 0                          # nobody chosen -> take the best one
        best = F.one_hot(p.argmax(dim=1), self.K).float()
        hard = torch.where(none, best, hard)
        a = hard + p - p.detach()                                          # straight-through
        return a, p


class RoundDecoder(nn.Module):
    """
    The FD is shared, each round has its own classification head omega_tau.
    The received-packet mask is an input, so the server knows which parts are missing.
    `proj` used during training only maps the fused feature into the teacher space."""

    def __init__(self, K, T, D, num_classes, teacher_dim=None):
        super().__init__()
        self.fusion = nn.Sequential(
            nn.Linear(K * D + K * T, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.ReLU())
        self.heads = nn.ModuleList([nn.Linear(128, num_classes) for _ in range(T)])
        self.proj = nn.Linear(128, teacher_dim) if teacher_dim else None

    def forward(self, R, M, tau):
        h = self.fusion(torch.cat([R.flatten(1), M.flatten(1)], dim=1))
        proj = self.proj(h) if self.proj is not None else None
        return self.heads[tau](h), proj


def comp_loss(packets):
    """L_comp = 1/(K T) sum_k sum_t ||W_{k,t}||_1 / |W_{k,t}|   (averaged over the batch).
    packets: (B, K, T, p), the power-normalised packets BEFORE the channel."""
    return packets.abs().mean()


def rate_loss(act):
    """R_bit summed over k,t, expressed as the FRACTION of all packets that were sent:
    (1/(K T)) sum_k sum_t a_{k,t}  in [0, 1]. Every packet has the same size, so this is
    bits_sent / bits_full. act: (B, T, K), gradients reach the policy through the straight-through a."""
    return act.mean()

def stop_round(logits, delta):
    conf = logits.softmax(-1).max(-1).values
    ok = conf >= delta
    ok[:, -1] = True
    return (ok.long().cumsum(1) == 0).sum(1) + 1
