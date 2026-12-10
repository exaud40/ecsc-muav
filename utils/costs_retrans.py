# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 17:39:10 2026

@author: Exaud
"""
import torch
from utils.costs import C_LIGHT, _count_params, _macs, _time_ms, capacity_bps


def packet_bits(cfg, ratio=1.0):
    return cfg.bits_per_element * (cfg.bottleneck_dim // cfg.num_packets) * ratio


def feedback_bits(cfg):
    return cfg.K + 1


def sent_bits(act, rounds, cfg, ratio=1.0):
    N, T, K = act.shape
    upto = (torch.arange(T)[None, :] < rounds[:, None]).float()         
    return packet_bits(cfg, ratio) * (act.sum(-1) * upto).sum(1)


def latency_ms(rounds, cfg, snr_db, ratio, t_enc_s, t_srv_s):
    cap = capacity_bps(cfg, snr_db)
    prop = cfg.distance_m / C_LIGHT
    t_up = packet_bits(cfg, ratio) / cap
    t_fb = feedback_bits(cfg) / cap
    r = rounds.float()
    return 1e3 * (t_enc_s + r * (t_up + prop + t_srv_s) + (r - 1.0) * (t_fb + prop))


@torch.no_grad()
def complexity_report(model, cfg, device):
    model.eval()
    hw = (256, max(1, 256 // cfg.K)) if cfg.view_mode == "patch" else (128, 128)
    view = torch.rand(1, 3, *hw, device=device)
    enc = model.encoders[0]
    R = torch.zeros(1, cfg.K, cfg.bottleneck_dim, device=device)
    M = torch.zeros(1, cfg.K, cfg.num_packets, device=device)

    def server_round():
        if model.policy is not None:
            model.policy(R, M, 0)
        model.decoder(R, M, 0)

    macs_enc = _macs(enc, view)
    proj = _count_params(model.decoder.proj) if model.decoder.proj is not None else 0
    return {
        "view_hw": list(hw),
        "params_encoder_per_uav": _count_params(enc),
        "macs_encoder_per_uav": macs_enc,
        "onboard_energy_estimate_J": None if macs_enc is None else macs_enc * cfg.joule_per_mac,
        "params_decoder": _count_params(model.decoder),
        "params_decoder_inference_only": _count_params(model.decoder) - proj,
        "params_teacher_projection_training_only": proj,
        "params_policy": _count_params(model.policy) if model.policy is not None else 0,
        "params_energy_net_training_only": _count_params(model.energy_net) if model.energy_net else 0,
        "params_clip_teacher_training_only": _count_params(model.clip) if model.clip else 0,
        "t_enc_ms": _time_ms(lambda: enc(view), device=device),
        "t_srv_ms": _time_ms(server_round, device=device),
        "note": "times measured on our local computer, not on UAV hardware",
    }
