"""Value network: predicts the score still to come from a game state (AlphaGo-style value net).

Input: the same observation as the agents (tile tokens, map channels incl. the rule information,
scalars). Output: one number, the remaining weighted value until the end of the game, in units of
SCALE. Trained on states labelled by rule playouts (scripts/make_value_data.py).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import constants as C
from .dqn import TileEncoder
from .env import OBS_ITEMS, MindustryEnv, n_dyn, n_scalars

SCALE = 100_000.0
OBS_W = np.array([C.REWARD_WEIGHT[C.ITEMS[i]] for i in OBS_ITEMS])


def naive_to_go(sc) -> np.ndarray:
    """Simple estimate from the observation scalars: current income x time left (no growth).
    Scalars: log inventory (6), income / 10 (6), time / horizon, ... (see env._obs)."""
    sc = np.asarray(sc, dtype=np.float64)
    k = len(OBS_ITEMS)
    rates = sc[..., k:2 * k] * C.CONVEYOR_CAPACITY * 2
    left = (1.0 - sc[..., 2 * k]) * C.HORIZON_SECONDS
    return (rates @ OBS_W) * left


class ValueNet(nn.Module):
    def __init__(self, mode: str = "learned", dim: int = 16, width: int = 32, rule_info: bool = True):
        super().__init__()
        self.rule_info = rule_info
        nd, ns = n_dyn(rule_info), n_scalars(rule_info)
        self.enc = TileEncoder(mode, dim)
        self.stem = nn.Conv2d(self.enc.dim + nd + ns, width, 3, padding=1)
        self.blocks = nn.ModuleList(
            [nn.Conv2d(width, width, 3, padding=d, dilation=d) for d in (1, 2, 4, 8, 1)])
        self.head = nn.Sequential(nn.Linear(2 * width + ns, 128), nn.ReLU(), nn.Dropout(0.1),
                                  nn.Linear(128, 1))

    def forward(self, tiles, dyn, scalars):
        B, _, H, W = dyn.shape
        x = torch.cat([self.enc(tiles), dyn, scalars[:, :, None, None].expand(-1, -1, H, W)], 1)
        x = F.relu(self.stem(x))
        for conv in self.blocks:
            x = x + F.relu(conv(x))
        g = torch.cat([x.mean((2, 3)), x.amax((2, 3)), scalars], 1)
        return self.head(g).squeeze(1)


def load_data(paths):
    data = [np.load(p) for p in paths]
    return {k: np.concatenate([d[k] for d in data]) for k in data[0].files}


class ValueModel:
    """A trained ValueNet plus the static map tensors, for use in search."""

    def __init__(self, net: ValueNet, device, residual: bool = False):
        self.net, self.device, self.residual = net.eval(), device, residual
        self._tiles = {}

    def tiles(self, env, seed):
        if seed not in self._tiles:
            self._tiles[seed] = torch.tensor(env.static_obs(seed), device=self.device)
        return self._tiles[seed]

    @torch.no_grad()
    def predict(self, env, obs_list) -> np.ndarray:
        """Remaining value for a batch of observations of the same map (in game units)."""
        t = self.tiles(env, env.map_seed)
        dyn = torch.tensor(np.stack([o["dyn"] for o in obs_list]), device=self.device)
        sc = torch.tensor(np.stack([o["scalars"] for o in obs_list]), device=self.device)
        v = self.net(t[None].expand(len(obs_list), -1, -1, -1), dyn, sc)
        base = naive_to_go(np.stack([o["scalars"] for o in obs_list])) if self.residual else 0.0
        return base + v.float().cpu().numpy() * SCALE


def train_value(train_paths, val_paths, out, mode="learned", epochs=40, batch=64, lr=3e-4,
                weight_decay=1e-4, seed=0, device=None, log=print, residual=True, sib_paths=(),
                pair_weight=1.0, groups_per_step=16):
    """residual=True: the network learns only the correction to naive_to_go (income x time left)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    tr, va = load_data(train_paths), load_data(val_paths)
    sib = None
    if sib_paths:  # states after each candidate move from the same position (same "group")
        parts = [np.load(p) for p in sib_paths]
        sib = {k: np.concatenate([d[k] for d in parts]) for k in parts[0].files}
        sib["group"] = np.concatenate([d["group"] + 10 ** 7 * i for i, d in enumerate(parts)])
        sib["base"] = naive_to_go(sib["sc"]) if residual else np.zeros(len(sib["seed"]))
        order = np.argsort(sib["group"], kind="stable")
        _, starts, counts = np.unique(sib["group"][order], return_index=True, return_counts=True)
        sib_groups = [order[a:a + c] for a, c in zip(starts, counts) if c >= 2]
        log(f"{len(sib_groups)} sibling groups, {sum(len(g) for g in sib_groups)} states")
    for d in (tr, va):
        d["base"] = naive_to_go(d["sc"]) if residual else np.zeros(len(d["seed"]))
    env = MindustryEnv([0])
    seeds = sorted(set(tr["seed"].tolist()) | set(va["seed"].tolist()) | (set(sib["seed"].tolist()) if sib else set()))
    tiles = {s: torch.tensor(env.static_obs(s), device=device) for s in seeds}
    net = ValueNet(mode).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)

    def batches(d, idx):
        for i in range(0, len(idx), batch):
            j = idx[i:i + batch]
            t = torch.stack([tiles[int(s)] for s in d["seed"][j]])
            yield (t, torch.tensor(d["dyn"][j], device=device).float() / 255,
                   torch.tensor(d["sc"][j], device=device), torch.tensor((d["to_go"][j] - d["base"][j]) / SCALE, device=device).float())

    def evaluate(d):
        net.eval()
        pred = []
        with torch.no_grad():
            for t, dyn, sc, _ in batches(d, np.arange(len(d["seed"]))):
                pred.append(net(t, dyn, sc).cpu().numpy())
        net.train()
        return np.concatenate(pred) * SCALE + d["base"]

    best, rows, t0 = 1e18, [], time.time()
    for ep in range(epochs):
        idx = np.random.permutation(len(tr["seed"]))
        losses = []
        for t, dyn, sc, y in batches(tr, idx):
            loss = F.smooth_l1_loss(net(t, dyn, sc), y, beta=0.02)
            if sib is not None:
                gs = [sib_groups[i] for i in np.random.randint(0, len(sib_groups), groups_per_step)]
                j = np.concatenate(gs)
                tt = torch.stack([tiles[int(x)] for x in sib["seed"][j]])
                dd = torch.tensor(sib["dyn"][j], device=device).float() / 255
                ss = torch.tensor(sib["sc"][j], device=device)
                pred = net(tt, dd, ss)
                # final score = so far + base + network; compare within each group
                tot_p = pred + torch.tensor((sib["so_far"][j] + sib["base"][j]) / SCALE, device=device).float()
                tot_t = torch.tensor((sib["so_far"][j] + sib["to_go"][j]) / SCALE, device=device).float()
                gid = torch.tensor(np.repeat(np.arange(len(gs)), [len(g) for g in gs]), device=device)
                same = (gid[:, None] == gid[None, :]).float()
                dp = tot_p[:, None] - tot_p[None, :]
                dt = tot_t[:, None] - tot_t[None, :]
                pl = (F.smooth_l1_loss(dp, dt, beta=0.005, reduction="none") * same).sum() / same.sum().clamp(min=1)
                loss = loss + pair_weight * pl
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        pred = evaluate(va)
        mae = float(np.mean(np.abs(pred - va["to_go"])))
        rows.append((ep, float(np.mean(losses)), mae))
        log(f"epoch {ep} train_loss {np.mean(losses):.4f} val_MAE {mae:.0f} ({(time.time() - t0) / 60:.1f} min)")
        if mae < best:
            best = mae
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": net.state_dict(), "mode": mode, "val_mae": mae, "epoch": ep,
                        "residual": residual}, out)
    return out, rows


def load_value(path, device=None) -> ValueModel:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(path, map_location=device)
    net = ValueNet(ck["mode"]).to(device)
    net.load_state_dict(ck["model"])
    return ValueModel(net, device, residual=ck.get("residual", False))


class NaiveValue:
    """Leaf judge without learning: current income x time left."""

    def predict(self, env, obs_list) -> np.ndarray:
        return naive_to_go(np.stack([o["scalars"] for o in obs_list]))
