# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 17:37:34 2026

@author: Exaud
"""

import os
from dataclasses import asdict

import torch

from config import run_name
from data.dataloader import get_loaders
from models.net import MultiUAV
from models.retransmission import stop_round
from utils.common import get_device, git_commit, save_json
from utils.costs_retrans import complexity_report, latency_ms, sent_bits
from utils.evaluate import accuracy


@torch.no_grad()
def collect_rollouts(model, loader, snr, ratio, chan, device, seed=0):
    model.eval()
    torch.manual_seed(seed)
    L, A, Y = [], [], []
    for i, (x, y) in enumerate(loader):
        r = model.rollout(x.to(device), snr, ratio, chan, view_seed=seed * 100003 + i)
        L.append(r["logits"].cpu()); A.append(r["act"].cpu()); Y.append(y)
    return torch.cat(L), torch.cat(A), torch.cat(Y)


def select_delta(early, full, cfg):
    """Smallest delta whose validation accuracy is within delta_eps of full transmission."""
    def at_ref(r):
        return r["split"] == "val" and r["chan"] == cfg.ref_chan and r["snr"] == cfg.ref_snr and r["ratio"] == 1.0
    acc_full = [r["acc"] for r in full if at_ref(r)][0]
    ok = sorted(r["delta"] for r in early if at_ref(r) and r["acc"] >= acc_full - cfg.delta_eps)
    return ok[0] if ok else max(cfg.deltas)


def run_eval(cfg):
    device = get_device(cfg.device)
    loaders, num_classes = get_loaders(cfg)
    model = MultiUAV(cfg, num_classes).to(device)
    ckpt_path = os.path.join(cfg.ckpt_dir, f"{run_name(cfg)}.pt")
    ck = torch.load(ckpt_path, map_location=device)
    model.load_trainable_state_dict(ck["model"])
    model.eval()

    comp = complexity_report(model, cfg, device)
    t_enc, t_srv = comp["t_enc_ms"] / 1e3, comp["t_srv_ms"] / 1e3

    combos = {(c, s, 1.0) for c in cfg.eval_channels for s in cfg.eval_snrs}
    combos |= {(cfg.ref_chan, cfg.ref_snr, r) for r in cfg.eval_ratios}   # bit-budget sweep at ref point
    combos.add((cfg.ref_chan, cfg.ref_snr, 1.0))

    full, early, act_stats = [], [], []
    for split in ("val", "test"):
        for chan, snr, ratio in sorted(combos):
            if split == "val" and (chan, snr, ratio) != (cfg.ref_chan, cfg.ref_snr, 1.0):
                continue                                   # validation only needed to choose delta*
            logits, act, y = collect_rollouts(model, loaders[split], snr, ratio, chan, device, seed=cfg.seed)
            full.append({"split": split, "chan": chan, "snr": snr, "ratio": ratio,
                         "acc": accuracy(logits[:, -1].argmax(-1), y),
                         "round_acc": [accuracy(logits[:, t].argmax(-1), y) for t in range(cfg.num_packets)]})
            act_stats.append({"split": split, "chan": chan, "snr": snr, "ratio": ratio,
                              "act_mean": act.mean(0).tolist()})                    # (T, K)
            for delta in cfg.deltas:
                rounds = stop_round(logits, delta)
                preds = logits[torch.arange(len(y)), rounds - 1].argmax(-1)
                lat = latency_ms(rounds, cfg, snr, ratio, t_enc, t_srv)
                early.append({"split": split, "chan": chan, "snr": snr, "ratio": ratio, "delta": delta,
                              "acc": accuracy(preds, y),
                              "rounds": rounds.float().mean().item(),
                              "bits": sent_bits(act, rounds, cfg, ratio).mean().item(),
                              "latency_ms": lat.mean().item()})
            print(f"[eval] {split} {chan} snr={snr} ratio={ratio}: full acc {full[-1]['acc']:.4f}")

    result = {"meta": {**asdict(cfg), "commit": git_commit(), "num_classes": num_classes,
                       "n_test": len(loaders["test"].dataset), "best_val_epoch": ck["epoch"],
                       "best_val_acc": ck["val_acc"]},
              "delta_star": select_delta(early, full, cfg),
              "complexity": comp, "full": full, "early": early, "act": act_stats}
    out = os.path.join(cfg.results_dir, f"{run_name(cfg)}.json")
    save_json(result, out)
    print(f"[eval] delta* = {result['delta_star']} | wrote {out}")
    return out
