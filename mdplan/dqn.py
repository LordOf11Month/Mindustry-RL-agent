"""DQN agent: fully convolutional Q-network over the tile map with tile embeddings (PLAN.md 4)."""
from __future__ import annotations

import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import constants as C
from .env import MAX_WAIT_STREAK, N_DYN, N_SCALARS, MindustryEnv, n_dyn, n_scalars

R_MAX = 40  # maximum number of regions per map the network output is padded to
N_ACT = R_MAX + 2  # regions, wait, press
A_WAIT, A_PRESS = R_MAX, R_MAX + 1


class TileEncoder(nn.Module):
    """Tile tokens (B, 3, H, W) -> (B, dim, H, W). The three layers of a tile are summed.

    mode  "feature": embedding = MLP(game features of the tile type). Types never seen in
                     training still get a meaningful vector.
          "learned": free nn.Embedding per tile type.
          "hybrid":  feature MLP + a learned residual that starts at zero (stays zero for
                     types that never occur in training).
          "onehot":  fixed one-hot (multi-hot over the three layers), no parameters.
    """

    def __init__(self, mode: str = "feature", dim: int = 16):
        super().__init__()
        self.mode = mode
        V = len(C.VOCAB)
        self.dim = V if mode == "onehot" else dim
        if mode in ("feature", "hybrid"):
            self.register_buffer("feats", torch.tensor(C.tile_features()))
            self.mlp = nn.Sequential(nn.Linear(self.feats.shape[1], 32), nn.ReLU(), nn.Linear(32, dim))
        if mode == "learned":
            self.emb = nn.Embedding(V, dim)
        if mode == "hybrid":
            self.emb = nn.Embedding(V, dim)
            nn.init.zeros_(self.emb.weight)
        if mode == "onehot":
            self.register_buffer("eye", torch.eye(V))

    def table(self) -> torch.Tensor:
        """Embedding vector of every vocabulary entry, (V, dim)."""
        if self.mode == "feature":
            return self.mlp(self.feats)
        if self.mode == "learned":
            return self.emb.weight
        if self.mode == "hybrid":
            return self.mlp(self.feats) + self.emb.weight
        return self.eye

    def forward(self, tiles):
        e = self.table()[tiles]  # (B, 3, H, W, dim)
        return e.sum(1).permute(0, 3, 1, 2)


class QNet(nn.Module):
    """Outputs one Q-value per tile, pooled to one per ore region, plus wait and press."""

    def __init__(self, mode: str = "feature", dim: int = 16, width: int = 32, n_dyn: int = N_DYN,
                 n_sc: int = N_SCALARS):
        super().__init__()
        self.enc = TileEncoder(mode, dim)
        cin = self.enc.dim + n_dyn + n_sc
        self.stem = nn.Conv2d(cin, width, 3, padding=1)
        self.blocks = nn.ModuleList(
            [nn.Conv2d(width, width, 3, padding=d, dilation=d) for d in (1, 2, 4, 8, 1)])
        self.q_map = nn.Conv2d(width, 1, 1)
        self.head = nn.Sequential(nn.Linear(2 * width + n_sc, 128), nn.ReLU(), nn.Linear(128, 2))

    def forward(self, tiles, dyn, scalars, region_map):
        """region_map: (B, H, W) long, region id or -1. Returns (Q (B, N_ACT), q_map (B, H, W))."""
        B, _, H, W = dyn.shape
        x = torch.cat([self.enc(tiles), dyn, scalars[:, :, None, None].expand(-1, -1, H, W)], 1)
        x = F.relu(self.stem(x))
        for conv in self.blocks:
            x = x + F.relu(conv(x))
        qm = self.q_map(x).squeeze(1).float()  # pooling in full precision (mixed-precision safe)
        idx = torch.where(region_map < 0, R_MAX, region_map).reshape(B, -1)
        sums = torch.zeros(B, R_MAX + 1, device=x.device).scatter_add_(1, idx, qm.reshape(B, -1))
        cnt = torch.zeros(B, R_MAX + 1, device=x.device).scatter_add_(1, idx, torch.ones_like(idx, dtype=torch.float))
        q_reg = (sums / cnt.clamp(min=1))[:, :R_MAX]
        g = torch.cat([x.mean((2, 3)), x.amax((2, 3)), scalars], 1)
        return torch.cat([q_reg, self.head(g).float()], 1), qm


def valid_mask(env, safe: bool | None = None) -> np.ndarray:
    m = np.zeros(N_ACT, dtype=bool)
    rm = env.agent_region_mask(safe)
    m[:len(rm)] = rm
    m[A_WAIT] = True
    m[A_PRESS] = env.world.press_possible()
    if (env.safe if safe is None else safe) and getattr(env, "wait_streak", 0) >= MAX_WAIT_STREAK and m[:A_WAIT].any():
        m[A_WAIT] = False  # no endless waiting while something can be built
    return m


def to_env_action(env, a: int) -> int:
    return env.WAIT if a == A_WAIT else env.PRESS if a == A_PRESS else env.region_action(a)


def from_env_action(env, a: int) -> int:
    if a == env.WAIT:
        return A_WAIT
    if a == env.PRESS:
        return A_PRESS
    return int(env.md.region_map[a // env.size, a % env.size])


class Agent:
    """Wraps a QNet for acting; caches the static tensors of each map."""

    def __init__(self, net: QNet, device, rule_info: bool = False, safe: bool = False, rule_params=None):
        self.net, self.device = net, device
        self.rule_params = rule_params
        self.rule_info, self.safe = rule_info, safe
        self._static = {}

    def static(self, env, seed):
        key = (seed, tuple(sorted(env.map_kw.items())))
        if key not in self._static:
            md = env.mapdata(seed)
            assert len(md.regions) <= R_MAX
            self._static[key] = (torch.tensor(env.static_obs(seed), device=self.device),
                                 torch.tensor(md.region_map.astype(np.int64), device=self.device))
        return self._static[key]

    @torch.no_grad()
    def q_values(self, env, obs):
        tiles, rmap = self.static(env, env.map_seed)
        dyn = torch.tensor(obs["dyn"], device=self.device)[None]
        sc = torch.tensor(obs["scalars"], device=self.device)[None]
        q, qm = self.net(tiles[None], dyn, sc, rmap[None])
        return q[0].cpu().numpy(), qm[0].cpu().numpy()

    def act(self, env, obs, eps: float = 0.0, rng=random) -> int:
        mask = valid_mask(env, self.safe)
        if rng.random() < eps:
            return int(rng.choice(np.nonzero(mask)[0].tolist()))
        q, _ = self.q_values(env, obs)
        q[~mask] = -1e9
        return int(q.argmax())

    def policy(self, env):
        """Greedy policy in the form used by baselines.run_episode."""
        env.rule_params = self.rule_params  # the rule information this network was trained with
        return to_env_action(env, self.act(env, env.obs_for(self.rule_info)))


class Replay:
    def __init__(self, cap: int, size: int, nd: int = N_DYN, ns: int = N_SCALARS):
        self.cap, self.n, self.i = cap, 0, 0
        self.dyn = np.zeros((cap, nd, size, size), dtype=np.uint8)
        self.dyn2 = np.zeros((cap, nd, size, size), dtype=np.uint8)
        self.sc = np.zeros((cap, ns), dtype=np.float32)
        self.sc2 = np.zeros((cap, ns), dtype=np.float32)
        self.mask = np.zeros((cap, N_ACT), dtype=bool)
        self.mask2 = np.zeros((cap, N_ACT), dtype=bool)
        self.ae = np.full(cap, -1, dtype=np.int64)  # teacher's action (demonstrations), else -1
        self.a = np.zeros(cap, dtype=np.int64)
        self.r = np.zeros(cap, dtype=np.float32)
        self.d = np.zeros(cap, dtype=np.float32)
        self.m = np.zeros(cap, dtype=np.int64)

    def add(self, mi, obs, a, r, obs2, done, mask2, mask=None, ae=-1):
        i = self.i
        if mask is not None:
            self.mask[i] = mask
        self.ae[i] = ae
        self.dyn[i] = np.round(obs["dyn"] * 255)
        self.dyn2[i] = np.round(obs2["dyn"] * 255)
        self.sc[i], self.sc2[i], self.mask2[i] = obs["scalars"], obs2["scalars"], mask2
        self.a[i], self.r[i], self.d[i], self.m[i] = a, r, done, mi
        self.i = (i + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, bs, device):
        idx = np.random.randint(0, self.n, bs)
        t = lambda x, dt=torch.float32: torch.as_tensor(x[idx], device=device).to(dt)
        return (t(self.m, torch.long), t(self.dyn) / 255, t(self.sc), t(self.a, torch.long), t(self.r),
                t(self.dyn2) / 255, t(self.sc2), t(self.d), t(self.mask2, torch.bool),
                t(self.mask, torch.bool), t(self.ae, torch.long))

    @classmethod
    def from_demos(cls, paths, seed_idx, size):
        """Demonstration buffer from files written by scripts/make_demos.py (never overwritten)."""
        data = [np.load(p) for p in paths]
        n = sum(len(d["a"]) for d in data)
        rb = cls(n, size, data[0]["dyn"].shape[1], data[0]["sc"].shape[1])
        for d in data:
            k = len(d["a"])
            sl = slice(rb.i, rb.i + k)
            rb.m[sl] = [seed_idx[int(s)] for s in d["seed"]]
            for name in ("dyn", "dyn2", "sc", "sc2", "mask", "mask2", "a", "r", "d", "ae"):
                getattr(rb, name)[sl] = d[name]
            rb.i += k
        rb.n, rb.i = n, 0
        return rb


def evaluate(agent: Agent, env: MindustryEnv, seeds) -> float:
    vals = []
    for s in seeds:
        obs, _ = env.reset(options={"map_seed": s})
        done = False
        while not done:
            obs, _, done, _, _ = env.step(to_env_action(env, agent.act(env, obs)))
        vals.append(env.total_value)
    return float(np.mean(vals))


def train(train_seeds, val_seeds, out_dir, mode="feature", steps=60000, map_kw=None, seed=0,
          gamma=0.99, lr=3e-4, batch=32, buffer=30000, eps_end=0.05, eps_frac=0.6, target_every=1000,
          update_every=2, warmup=2000, eval_every=5000, dim=16, device=None, log=print,
          n_envs=8, amp=True, rule_info=False, safe=False, demos=None, pretrain_steps=0,
          demo_frac=0.25, margin=0.8, lam=1.0, eps_start=1.0, init=None, rule_params=None,
          pretrain_eval_every=0, bc=False, augment=False, width=32):
    """Double DQN with experience replay and a target network.

    Vectorized: n_envs environments run in one process and share the map data and layout cache.
    Each iteration picks the actions of all environments with one network call, steps them in
    parallel threads (the optimizer's solver releases the interpreter lock), then does
    n_envs / update_every gradient updates. `steps` counts environment steps in total.

    Learning from demonstrations (DQfD, Hester et al. 2018) when `demos` is given: first
    `pretrain_steps` updates on the demonstrations alone, then every batch mixes `demo_frac`
    demonstrations into the agent's own experience. On demonstrations a large-margin loss
    (weight `lam`) keeps the teacher's action at least `margin` above every other valid action.
    """
    from concurrent.futures import ThreadPoolExecutor

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    amp = amp and device == "cuda"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    maps: dict = {}
    flags = dict(rule_info=rule_info, safe=safe, rule_params=rule_params)
    envs = [MindustryEnv(train_seeds, map_kw=map_kw, maps=maps, **flags) for _ in range(n_envs)]
    val_env = MindustryEnv(val_seeds, map_kw=map_kw, **flags)
    nd, ns = n_dyn(rule_info), n_scalars(rule_info)
    net, tgt = (QNet(mode, dim, width, n_dyn=nd, n_sc=ns).to(device), QNet(mode, dim, width, n_dyn=nd, n_sc=ns).to(device))
    if init is not None:  # continue from an earlier checkpoint (same mode and inputs)
        net.load_state_dict(torch.load(init, map_location=device)["model"])
    tgt.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    agent = Agent(net, device, **flags)
    seed_idx = {s: i for i, s in enumerate(train_seeds)}
    stat = [agent.static(envs[0], s) for s in train_seeds]
    tiles_all = torch.stack([a for a, _ in stat])
    rmap_all = torch.stack([b for _, b in stat])
    rb = Replay(buffer, envs[0].size, nd, ns)
    demo = Replay.from_demos(demos, seed_idx, envs[0].size) if demos else None
    meta = {"mode": mode, "dim": dim, "rule_info": rule_info, "safe": safe, "n_dyn": nd, "n_sc": ns,
            "rule_params": rule_params, "width": width}
    rng = random.Random(seed)
    rows, best_val, ep_vals, losses, accs = [], -1.0, [], [], []
    obs = [e.reset(seed=seed + i)[0] for i, e in enumerate(envs)]
    masks = [valid_mask(e) for e in envs]

    def update(parts):
        """One gradient step on a list of (batch, is_demo) parts."""
        cols = [torch.cat(c) for c in zip(*[b for b, _ in parts])]
        m, dyn, sc, act, rew, dyn2, sc2, dn, mask2, mask, ae = cols
        is_demo = torch.cat([torch.full((len(b[0]),), d, device=device) for b, d in parts])
        tiles_b, rmap_b = tiles_all[m], rmap_all[m]
        if augment:  # the game has no preferred direction: random rotation / mirror of the whole map
            k, flip = random.randrange(4), random.random() < 0.5
            def tf(x):
                x = torch.rot90(x, k, (-2, -1))
                return torch.flip(x, (-1,)) if flip else x
            tiles_b, dyn, rmap_b, dyn2 = tf(tiles_b), tf(dyn), tf(rmap_b), tf(dyn2)
        with torch.autocast("cuda", enabled=amp):
            q_all = net(tiles_b, dyn, sc, rmap_b)[0].float()
            qv = q_all.gather(1, act[:, None]).squeeze(1)
            with torch.no_grad():
                qn = net(tiles_b, dyn2, sc2, rmap_b)[0].float().masked_fill(~mask2, -1e9)
                qt = tgt(tiles_b, dyn2, sc2, rmap_b)[0].float()
                y = rew + gamma * (1 - dn) * qt.gather(1, qn.argmax(1, keepdim=True)).squeeze(1)
        sel = is_demo & (ae >= 0)
        if bc:  # behaviour cloning: classify the teacher's move (network outputs used as logits)
            logits = q_all[sel].masked_fill(~mask[sel], -1e9)
            loss = F.cross_entropy(logits, ae[sel])
            accs.append((logits.argmax(1) == ae[sel]).float().mean().item())
            sel = sel & False
        else:
            loss = F.smooth_l1_loss(qv, y)
        if sel.any():
            q_d, ae_d = q_all[sel], ae[sel]
            l = torch.full_like(q_d, margin).scatter_(1, ae_d[:, None], 0.0)
            best = (q_d + l).masked_fill(~mask[sel], -1e9).amax(1)
            loss = loss + lam * (best - q_d.gather(1, ae_d[:, None]).squeeze(1)).mean()
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(), 10.0)
        scaler.step(opt)
        scaler.update()
        return loss.item()

    def checkpoint(step, eps):
        nonlocal best_val
        val = evaluate(agent, val_env, val_seeds)
        row = {"step": step, "eps": round(eps, 3), "train_value": float(np.mean(ep_vals[-50:])) if ep_vals else 0.0,
               "val_value": val, "loss": float(np.mean(losses[-500:])) if losses else 0.0,
               "teacher_agree": float(np.mean(accs[-500:])) if accs else 0.0,
               "minutes": (time.time() - t0) / 60}
        rows.append(row)
        log(" ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
        if val > best_val:
            best_val = val
            torch.save({"model": net.state_dict(), "step": step, "val": val, **meta}, out_dir / "best.pt")
        with open(out_dir / "curve.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(row))
            wr.writeheader()
            wr.writerows(rows)
        envs[0].save_caches()
        val_env.save_caches()
    pool = ThreadPoolExecutor(n_envs)
    t0 = time.time()
    step, next_eval, next_target, owed = 0, eval_every, target_every, 0.0
    if demo is not None and pretrain_steps > 0:
        for k in range(pretrain_steps):
            losses.append(update([(demo.sample(batch, device), True)]))
            if (k + 1) % target_every == 0:
                tgt.load_state_dict(net.state_dict())
            if pretrain_eval_every and (k + 1) % pretrain_eval_every == 0 and k + 1 < pretrain_steps:
                checkpoint(-(pretrain_steps - k - 1), eps_start)  # negative: before the agent's own play
        tgt.load_state_dict(net.state_dict())
        checkpoint(0, eps_start)

    def step_env(args):
        e, a = args
        o2, r, done, _, _ = e.step(to_env_action(e, a))
        value = e.total_value
        if done:
            o_next = e.reset()[0]
        else:
            o_next = o2
        return o2, r, done, value, o_next, valid_mask(e)

    while step < steps:
        eps = max(eps_end, eps_start - (eps_start - eps_end) * step / (eps_frac * steps))
        mi = [seed_idx[e.map_seed] for e in envs]
        with torch.no_grad(), torch.autocast("cuda", enabled=amp):
            m_t = torch.as_tensor(mi, device=device)
            dyn = torch.as_tensor(np.stack([o["dyn"] for o in obs]), device=device)
            sc = torch.as_tensor(np.stack([o["scalars"] for o in obs]), device=device)
            q = net(tiles_all[m_t], dyn, sc, rmap_all[m_t])[0].float().cpu().numpy()
        acts = []
        for i in range(n_envs):
            if rng.random() < eps:
                acts.append(int(rng.choice(np.nonzero(masks[i])[0].tolist())))
            else:
                qi = q[i].copy()
                qi[~masks[i]] = -1e9
                acts.append(int(qi.argmax()))
        results = list(pool.map(step_env, zip(envs, acts)))
        for i, (o2, r, done, value, o_next, mask_next) in enumerate(results):
            # after a terminal step the stored next mask is unused (done = 1)
            rb.add(mi[i], obs[i], acts[i], r, o2, done, mask_next, masks[i])
            if done:
                ep_vals.append(value)
            obs[i], masks[i] = o_next, mask_next
        step += n_envs
        owed += n_envs / update_every if step >= warmup else 0.0
        while owed >= 1.0:
            owed -= 1.0
            if demo is None:
                parts = [(rb.sample(batch, device), False)]
            else:
                nd_b = max(1, round(batch * demo_frac))
                parts = [(demo.sample(nd_b, device), True), (rb.sample(batch - nd_b, device), False)]
            losses.append(update(parts))
        if step >= next_target:
            next_target += target_every
            tgt.load_state_dict(net.state_dict())
        if step >= next_eval or step >= steps:
            next_eval += eval_every
            checkpoint(step, eps)
    pool.shutdown()
    return out_dir / "best.pt"


def load_agent(path, device=None) -> Agent:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(path, map_location=device)
    net = QNet(ck["mode"], ck["dim"], ck.get("width", 32), n_dyn=ck.get("n_dyn", N_DYN), n_sc=ck.get("n_sc", N_SCALARS)).to(device)
    net.load_state_dict(ck["model"])
    net.eval()
    return Agent(net, device, rule_info=ck.get("rule_info", False), safe=ck.get("safe", False),
                 rule_params=ck.get("rule_params"))
