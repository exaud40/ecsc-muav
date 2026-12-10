# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 17:11:35 2026

@author: Exaud
"""
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.channel import Channel
from models.encoder import UAVEncoder
from models.energy import EnergyNet, contrastive_energy_loss
from models.feature_extractor import CLIPTeacher
from models.retransmission import (ActivationPolicy, RoundDecoder, comp_loss, rate_loss,
                                       split_packets)
from models.views import make_views


class MultiUAV(nn.Module):
    def __init__(self, cfg, num_classes):
        super().__init__()
        self.cfg, self.K, self.T = cfg, cfg.K, cfg.num_packets
        D = cfg.bottleneck_dim
        self.use_teacher = cfg.variant in ("ecsc_muav", "cosine_distill")
        self.encoders = nn.ModuleList([UAVEncoder(D) for _ in range(cfg.K)])
        self.channel = Channel(cfg.rician_k_lin)
        self.policy = (ActivationPolicy(cfg.K, self.T, D, cfg.attn_dim, cfg.attn_heads, cfg.act_threshold)
                       if cfg.activation == "attention" else None)
        self.decoder = RoundDecoder(cfg.K, self.T, D, num_classes,
                                    cfg.teacher_dim if self.use_teacher else None)
        self.clip = CLIPTeacher(cfg.clip_name, cfg.teacher_dim) if self.use_teacher else None
        self.energy_net = EnergyNet(cfg.teacher_dim) if cfg.variant == "ecsc_muav" else None

    # keep the frozen teacher in eval mode
    def train(self, mode=True):
        super().train(mode)
        if self.clip is not None:
            self.clip.eval()
        return self

    # checkpoints exclude the teacher
    def trainable_state_dict(self):
        return {k: v for k, v in self.state_dict().items() if not k.startswith("clip.")}

    def load_trainable_state_dict(self, sd):
        missing, unexpected = self.load_state_dict(sd, strict=False)
        assert not unexpected and all(k.startswith("clip.") for k in missing), (missing, unexpected)

    
    def _views(self, x, view_seed):
        gen = None
        if view_seed is not None:
            gen = torch.Generator(device=x.device)
            gen.manual_seed(int(view_seed))
        return make_views(x, self.K, self.cfg.view_mode, generator=gen)

    def _encode(self, views):
        """(B, K, D): power-normalised features W_k, unit power per real element"""
        return torch.stack([Channel.power_normalize(enc(v)) for enc, v in zip(self.encoders, views)], dim=1)

    def _send(self, packet, snr, ratio, chan):
        """packet (B, K, p) -> received (B, K, p). One fading coefficient per UAV per round. we use block fading."""
        B, K, p = packet.shape
        return self.channel(packet.reshape(B * K, p), snr, ratio, chan).view(B, K, p)

    # our T-round strategy
    @staticmethod
    def _state(rec, acts, T, like):
        """Server state after len(rec) rounds. 
        R (B,K,D): received packets, zero where nothing arrived
        M (B,K,T): 1 where a packet was requested and received. 
        please note...`like` is the packet tensor (B,K,T,p)"""
        B, K, _, p = like.shape
        R = torch.cat(rec + [like.new_zeros(B, K, p)] * (T - len(rec)), dim=2)
        M = torch.stack(acts, dim=2) if acts else like.new_zeros(B, K, 0)
        M = torch.cat([M, like.new_zeros(B, K, T - M.size(2))], dim=2)
        return R, M

    def rollout(self, x, snr, ratio=1.0, chan="awgn", view_seed=None):
        """Runs all T rounds on ONE channel realisation. 
        The policy looks at rounds < tau, so stopping at round tau gives exactly the tau-round prefix of this rollout
        the stopping rule can therefore be applied to any threshold.
        Returns dict: logits (B,T,C), act (B,T,K) hard 0/1, prob (B,T,K), packets (B,K,T,p), proj (B,Dt)|None."""
        w = self._encode(self._views(x, view_seed))                      # (B, K, D)
        pk = split_packets(w, self.T)                                    # (B, K, T, p)
        T = self.T
        rec, acts, probs, logits = [], [], [], []                        # rec[t]: (B, K, p)
        proj = None
        for t in range(T):
            if self.policy is not None:
                R_prev, M_prev = self._state(rec, acts, T, pk)           # what g(.) sees: W^(t-1)
                a, prob = self.policy(R_prev, M_prev, t)                 # (B, K)
            else:
                a, prob = pk.new_ones(pk.shape[:2]), pk.new_ones(pk.shape[:2])
            y = self._send(pk[:, :, t], snr, ratio, chan) * a.unsqueeze(-1)   # not requested -> zero-filled
            rec.append(y)
            acts.append(a)
            probs.append(prob)
            R, M = self._state(rec, acts, T, pk)
            lg, pj = self.decoder(R, M, t)                               # predictor of round t
            logits.append(lg)
            if t == T - 1:
                proj = pj                                                # teacher term uses the last round
        return {"logits": torch.stack(logits, 1), "act": torch.stack(acts, 1),
                "prob": torch.stack(probs, 1), "packets": pk, "proj": proj}

   
    def round_logits(self, x, snr, ratio=1.0, chan="awgn", view_seed=None):
        """(B, T, C) logits after every round."""
        return self.rollout(x, snr, ratio, chan, view_seed)["logits"]

    # training and plain evaluation
    def forward(self, x, labels=None, snr=None, ratio=None, chan=None, view_seed=None):
        cfg = self.cfg
        if self.training:
            snr = snr if snr is not None else torch.empty(1).uniform_(*cfg.train_snr).item()
            ratio = ratio if ratio is not None else random.choice(cfg.train_ratios)
            chan = chan or random.choice(cfg.train_channels)
        else:
            if snr is None:
                raise ValueError("please pass snr at evaluation time")
            ratio = 1.0 if ratio is None else ratio
            chan = chan or cfg.train_channels[0]
        # training samples the symbol-keep ratio rho, so the bit-budget sweep at evaluation
        # packet selection and symbol dropping are independent processes

        r = self.rollout(x, snr, ratio, chan, view_seed)
        out = {"logits": r["logits"][:, -1], "round_logits": r["logits"], "act": r["act"],
               "snr": snr, "ratio": ratio, "chan": chan}

        if labels is not None and self.training:
            loss_task = sum(F.cross_entropy(r["logits"][:, t], labels) for t in range(self.T))   # sum over tau
            loss_rate = rate_loss(r["act"])
            loss_comp = comp_loss(r["packets"])
            loss_teacher = torch.zeros((), device=x.device)
            if self.use_teacher:
                z = self.clip(x)                                          # frozen, no grad
                if cfg.variant == "ecsc_muav":
                    loss_teacher = contrastive_energy_loss(self.energy_net(z, r["proj"]), cfg.margin)
                else:
                    loss_teacher = (1.0 - F.cosine_similarity(r["proj"], z, dim=-1)).mean()

            out["loss"] = (loss_task + cfg.eta * loss_rate
                           + cfg.lam_teacher * loss_teacher + cfg.lam_comp * loss_comp)
            out["parts"] = {"task": float(loss_task.item()), "rate": float(loss_rate.item()),
                            "comp": float(loss_comp.item()), "teacher": float(loss_teacher.item())}
        return out
