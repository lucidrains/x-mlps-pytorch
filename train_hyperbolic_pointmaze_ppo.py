# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "x-mlps-pytorch",
#   "x-ppo>=0.1.5",
#   "env-ssl-wrapper>=0.7.5",
#   "memmap-replay-buffer>=0.3.0",
#   "torch-einops-utils",
#   "einops",
#   "gymnasium",
#   "gymnasium-robotics",
#   "mujoco",
#   "torch",
#   "numpy",
#   "pandas",
#   "seaborn",
#   "matplotlib",
#   "imageio",
#   "imageio-ffmpeg",
#   "fire",
# ]
#
# [tool.uv.sources]
# x-mlps-pytorch = { path = "." }
# ///
#
# ppo benchmark on PointMaze_LargeDense-v3: regular mlp vs hyperbolic mlp
#   uv run train_hyperbolic_pointmaze_ppo.py

from __future__ import annotations

import json
import math
import time
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from shutil import rmtree

warnings.filterwarnings('ignore')

import fire
import gymnasium as gym
import gymnasium_robotics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import torch
from torch import nn, Tensor
from torch.distributions import Independent, Normal
from torch.nn import Module, Parameter
from torch.optim import Adam
from torch.optim.lr_scheduler import LinearLR

from einops import rearrange
from torch_einops_utils import log_table, temp_eval
from torch_einops_utils.nn import count_parameters

from memmap_replay_buffer import EpisodeCollector, ReplayBuffer
from env_ssl_wrapper import RunningMeanStd, StandardizeEnvWrapper, evaluate_actor, record_actor_video
from x_ppo import calc_gae, clipped_value_loss_fn, ppo_actor_loss

from x_mlps_pytorch import HyperbolicMLP, MLP

gym.register_envs(gymnasium_robotics)

ENV_ID = 'PointMaze_LargeDense-v3'
OUTPUT_DIR = Path(__file__).resolve().parent / 'recordings' / 'hyperbolic_pointmaze_ppo'
CAM_CONFIG = dict(distance = 16.5, elevation = -80., azimuth = 90., lookat = [0., 0., 0.])

# helpers

def exists(v):
    return v is not None

def parse_seeds(seeds) -> list[int]:
    if isinstance(seeds, str):
        return [int(item.strip()) for item in seeds.split(',') if item.strip()]
    if isinstance(seeds, (list, tuple)):
        return [int(item) for item in seeds]
    return [int(seeds)]

def orthogonal_init_mlp(mlp: MLP, hidden_gain: float = math.sqrt(2.), last_gain: float = 1.) -> MLP:
    linears = [mod for mod in mlp.modules() if isinstance(mod, nn.Linear)]
    for layer_index, linear in enumerate(linears):
        gain = last_gain if layer_index == len(linears) - 1 else hidden_gain
        nn.init.orthogonal_(linear.weight, gain = gain)
        if exists(linear.bias):
            nn.init.zeros_(linear.bias)
    return mlp

def resolve_device(device: str) -> torch.device:
    if device == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        if torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    return torch.device(device)

def read_curvature(module: Module) -> float:
    return float(module.curvature.item()) if hasattr(module, 'curvature') else 0.

def build_optimizer(actor: Module, critic: Module, lr: float, curv_lr_mult: float = 5.) -> Adam:
    curv_params = [
        param
        for net in (actor.net, critic)
        if hasattr(net, 'curvature_parameters')
        for param in net.curvature_parameters()
    ]
    curv_ids = {id(param) for param in curv_params}
    base_params = [param for param in (*actor.parameters(), *critic.parameters()) if id(param) not in curv_ids]

    param_groups = [dict(params = base_params, lr = lr)]
    if curv_params:
        param_groups.append(dict(params = curv_params, lr = lr * curv_lr_mult))

    return Adam(param_groups, eps = 1e-5)

# config

@dataclass
class RunConfig:
    arm: str
    seed: int
    total_steps: int
    hidden_dim: int
    init_curvature: float
    lr: float
    out_dir: str
    num_envs: int = 8
    rollout_len: int = 256
    ppo_epochs: int = 5
    minibatch_size: int = 256
    gamma: float = 0.99
    lam: float = 0.95
    eps_clip: float = 0.2
    entropy_coef: float = 0.
    max_grad_norm: float = 0.5
    eval_episodes: int = 16
    device: str = 'cpu'
    use_fused_kernel: bool = True

# reward scaling

class DiscountedReturnScaler:
    def __init__(self, num_envs: int, gamma: float = 0.99, clip: float = 10.):
        self.gamma = gamma
        self.clip = clip
        self.returns = torch.zeros(num_envs)
        self.stats = RunningMeanStd(shape = (), prior_count = 1e-4)

    def __call__(self, reward: Tensor, done: Tensor) -> Tensor:
        self.returns = self.returns * self.gamma + reward
        self.stats.update(self.returns)
        scaled = (reward / self.stats.std.float()).clamp(-self.clip, self.clip)
        self.returns = torch.where(done, torch.zeros_like(self.returns), self.returns)
        return scaled

# actor and critic

class Actor(Module):
    def __init__(self, net: Module, action_dim: int, action_bounds: np.ndarray):
        super().__init__()
        self.net = net
        self.log_std = Parameter(torch.zeros(action_dim))
        self.register_buffer('action_low', torch.as_tensor(action_bounds[:, 0], dtype = torch.float32))
        self.register_buffer('action_high', torch.as_tensor(action_bounds[:, 1], dtype = torch.float32))

    @temp_eval
    def forward_eval(self, state: Tensor):
        with torch.no_grad():
            return self.forward(state)

    def forward(self, state: Tensor):
        mean = self.net(state)
        std = self.log_std.clamp(-5., 2.).exp().expand_as(mean)
        return Independent(Normal(mean, std), 1)

def build_arm(
    arm: str,
    obs_dim: int,
    action_dim: int,
    action_bounds: np.ndarray,
    hidden_dim: int = 32,
    init_curvature: float = 0.25,
    use_fused_kernel: bool = True
) -> tuple[Actor, Module]:
    if arm == 'mlp':
        actor_net = orthogonal_init_mlp(MLP(obs_dim, hidden_dim, hidden_dim, action_dim, activation = nn.SiLU()), last_gain = 0.01)
        critic_net = orthogonal_init_mlp(MLP(obs_dim, hidden_dim, hidden_dim, 1, activation = nn.SiLU(), squeeze_out = True), last_gain = 1.)
    elif arm in ('hyp_hyperplane', 'hyp_antipodal'):
        is_hyperplane = arm == 'hyp_hyperplane'
        kwargs = dict(
            mode = 'hyperplane' if is_hyperplane else 'antipodal',
            activation = nn.SiLU() if is_hyperplane else nn.Tanh(),
            curvature = init_curvature,
            learnable_curvature = True,
            feature_scaling = is_hyperplane,
            use_fused_kernel = use_fused_kernel
        )
        actor_net = HyperbolicMLP(obs_dim, hidden_dim, hidden_dim, action_dim, output_init_scale = 0.01, **kwargs)
        critic_net = HyperbolicMLP(obs_dim, hidden_dim, hidden_dim, 1, output_init_scale = 1., squeeze_out = True, **kwargs)
    else:
        raise ValueError(f'unknown arm {arm!r}')

    return Actor(actor_net, action_dim, action_bounds), critic_net

# environment and replay buffer

def make_env(eval_mode: bool, num_envs: int, render_mode: str | None = None):
    if num_envs > 1:
        raw = gym.vector.SyncVectorEnv([lambda: gym.make(ENV_ID) for _ in range(num_envs)])
    else:
        raw = gym.make(ENV_ID, render_mode = render_mode)
        if render_mode == 'rgb_array':
            raw.unwrapped.point_env.mujoco_renderer.default_cam_config = dict(CAM_CONFIG)

    return StandardizeEnvWrapper(
        raw,
        flatten_obs = True,
        normalize_state = dict(update_mode = 'frozen' if eval_mode else 'deferred', clip = 10.)
    )

def make_replay_buffer(folder: Path, num_envs: int, rollout_len: int, obs_dim: int, action_dim: int) -> ReplayBuffer:
    return ReplayBuffer(
        folder,
        max_episodes = num_envs,
        max_timesteps = rollout_len,
        fields = dict(
            state = ('float', obs_dim),
            action = ('float', action_dim),
            action_log_prob = 'float',
            reward = 'float',
            terminated = 'bool',
            truncated = 'bool',
            value = 'float',
            returns = 'float',
            advantages = 'float'
        ),
        circular = True,
        overwrite = True
    )

# agent

class PPOAgent:
    def __init__(self, cfg: RunConfig, obs_dim: int, action_dim: int, action_bounds: np.ndarray, buffer_dir: Path):
        self.cfg = cfg
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.action_bounds = action_bounds

        self.device = resolve_device(cfg.device)
        actor, critic = build_arm(
            cfg.arm, obs_dim, action_dim, action_bounds,
            hidden_dim = cfg.hidden_dim,
            init_curvature = cfg.init_curvature,
            use_fused_kernel = cfg.use_fused_kernel
        )
        self.actor = actor.to(self.device)
        self.critic = critic.to(self.device)
        self.all_params = list(self.actor.parameters()) + list(self.critic.parameters())
        self.num_params = count_parameters(self.actor, requires_grad = True) + count_parameters(self.critic, requires_grad = True)

        self.optimizer = build_optimizer(self.actor, self.critic, lr = cfg.lr)
        self.num_updates = cfg.total_steps // (cfg.num_envs * cfg.rollout_len)
        self.scheduler = LinearLR(self.optimizer, start_factor = 1., end_factor = 1e-3, total_iters = max(self.num_updates, 1))
        self.reward_scaler = DiscountedReturnScaler(cfg.num_envs, gamma = cfg.gamma)

        replay_buffer = make_replay_buffer(buffer_dir, cfg.num_envs, cfg.rollout_len, obs_dim, action_dim)
        self.collector = EpisodeCollector(replay_buffer, num_groups = cfg.num_envs)

    def collect_rollout(self, env, obs: Tensor) -> Tensor:
        self.collector.clear()

        for _ in range(self.cfg.rollout_len):
            with torch.no_grad():
                obs_dev = obs.to(self.device)
                dist = self.actor.forward_eval(obs_dev)
                action = dist.sample()
                log_prob = dist.log_prob(action)
                value = self.critic(obs_dev)
                env_action = action.clamp(self.actor.action_low, self.actor.action_high).cpu()

            next_obs, reward, terminated, truncated, _ = env.step(env_action)
            term_bool, trunc_bool = terminated.bool(), truncated.bool()
            scaled_reward = self.reward_scaler(reward, term_bool | trunc_bool)

            self.collector.append(
                state = obs,
                action = action.cpu(),
                action_log_prob = log_prob.cpu(),
                reward = scaled_reward,
                terminated = term_bool,
                truncated = trunc_bool,
                value = value.cpu()
            )
            obs = next_obs

        return obs

    def learn(self, next_obs: Tensor):
        with torch.no_grad():
            next_value = self.critic(next_obs.to(self.device)).cpu()

        gae = calc_gae(
            self.collector.env_major('reward'),
            self.collector.env_major('value'),
            next_value = next_value,
            terminated = self.collector.env_major('terminated'),
            truncated = self.collector.env_major('truncated'),
            gamma = self.cfg.gamma,
            lam = self.cfg.lam,
            return_advantages = True
        )
        self.collector.extend(
            returns = rearrange(gae.returns, 'env time -> time env'),
            advantages = rearrange(gae.advantages, 'env time -> time env')
        )

        dataloader = self.collector.dataloader(
            batch_size = self.cfg.minibatch_size,
            shuffle = True,
            to_named_tuple = ('state', 'action', 'action_log_prob', 'value', 'returns', 'advantages')
        )

        for _ in range(self.cfg.ppo_epochs):
            for batch in dataloader:
                state, action, old_log_prob, old_value, returns, advantages = (
                    t.to(self.device)
                    for t in (batch.state, batch.action, batch.action_log_prob, batch.value, batch.returns, batch.advantages)
                )
                dist = self.actor(state)
                action_log_prob = dist.log_prob(action)

                actor_loss = ppo_actor_loss(
                    action_log_prob,
                    old_log_prob,
                    advantages,
                    eps_clip = self.cfg.eps_clip,
                    normalize_advantages = True
                ).mean()
                value_loss = clipped_value_loss_fn(self.critic(state), old_value, returns, clip = self.cfg.eps_clip)
                loss = actor_loss + 0.5 * value_loss - self.cfg.entropy_coef * dist.entropy().mean()

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.all_params, self.cfg.max_grad_norm)
                self.optimizer.step()

        self.scheduler.step()
        self.collector.store()

    def evaluate(self, eval_env, seed: int) -> tuple[float, float]:
        successes = []

        def track_success(episode_data: dict):
            reached = any(isinstance(info, dict) and bool(info.get('success', False)) for info in episode_data['infos'])
            successes.append(float(reached))

        stats = evaluate_actor(
            self.actor,
            eval_env,
            episodes = self.cfg.eval_episodes,
            seed = seed,
            deterministic = True,
            on_episode = track_success
        )
        return stats.mean, float(np.mean(successes)) if successes else 0.

    def save(self, ckpt_path: Path, env_state: dict):
        torch.save(dict(
            arm = self.cfg.arm,
            seed = self.cfg.seed,
            hidden_dim = self.cfg.hidden_dim,
            init_curvature = self.cfg.init_curvature,
            action_bounds = self.action_bounds,
            obs_dim = self.obs_dim,
            action_dim = self.action_dim,
            actor_state = {k: v.cpu() for k, v in self.actor.state_dict().items()},
            env_state = env_state
        ), ckpt_path)

# training

def train_one(cfg: RunConfig) -> dict:
    torch.set_num_threads(1)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    out_dir = Path(cfg.out_dir)
    buffer_dir = out_dir / 'replay' / f'{cfg.arm}_seed{cfg.seed}'

    env = make_env(eval_mode = False, num_envs = cfg.num_envs)
    eval_env = make_env(eval_mode = True, num_envs = cfg.num_envs)
    obs, _ = env.reset(seed = cfg.seed)

    action_bounds = np.stack([env.action_space.low, env.action_space.high], axis = -1)
    agent = PPOAgent(cfg, obs.shape[-1], env.action_space.shape[-1], action_bounds, buffer_dir)

    eval_every = max(1, agent.num_updates // 8)
    eval_steps = set(range(eval_every, agent.num_updates + 1, eval_every)) | {agent.num_updates}
    history = [dict(steps = 0, ret = np.nan, success_rate = np.nan, k_actor = read_curvature(agent.actor.net), k_critic = read_curvature(agent.critic))]
    start_time = time.time()

    for update in range(1, agent.num_updates + 1):
        obs = agent.collect_rollout(env, obs)
        agent.learn(obs)
        env.commit_stats()

        if update in eval_steps:
            eval_env.load_state_dict(env.state_dict())
            mean_return, success_rate = agent.evaluate(eval_env, seed = 2000 + cfg.seed * 100)
            history.append(dict(
                steps = int(update * cfg.num_envs * cfg.rollout_len),
                ret = mean_return,
                success_rate = success_rate,
                k_actor = read_curvature(agent.actor.net),
                k_critic = read_curvature(agent.critic)
            ))

    ckpt_path = out_dir / 'checkpoints' / f'{cfg.arm}_seed{cfg.seed}.pt'
    agent.save(ckpt_path, env.state_dict())

    env.close()
    eval_env.close()
    rmtree(buffer_dir, ignore_errors = True)

    eval_history = [entry for entry in history if entry['steps'] > 0]
    return dict(
        arm = cfg.arm,
        seed = cfg.seed,
        num_params = agent.num_params,
        history = history,
        auc_return = float(np.mean([entry['ret'] for entry in eval_history])),
        final_return = eval_history[-1]['ret'],
        final_sr = eval_history[-1]['success_rate'],
        k_actor_final = eval_history[-1]['k_actor'],
        k_critic_final = eval_history[-1]['k_critic'],
        ckpt_path = str(ckpt_path),
        elapsed_s = time.time() - start_time
    )

# plotting and video

def plot_curves(results: list[dict], out_path: Path):
    sns.set_theme(style = 'whitegrid')

    rows = [
        dict(
            arm = result['arm'],
            steps_k = entry['steps'] / 1000.,
            eval_return = entry['ret'],
            success_pct = 100. * entry['success_rate'],
            actor = entry['k_actor'],
            critic = entry['k_critic']
        )
        for result in results
        for entry in result['history']
    ]
    frame = pd.DataFrame(rows)
    eval_frame = frame.dropna(subset = ['eval_return'])
    curv_frame = frame[frame['arm'] != 'mlp'].melt(
        id_vars = ('arm', 'steps_k'),
        value_vars = ('actor', 'critic'),
        var_name = 'network',
        value_name = 'curvature'
    )

    fig, axes = plt.subplots(1, 3, figsize = (15, 4.2), dpi = 150)

    sns.lineplot(data = eval_frame, x = 'steps_k', y = 'eval_return', hue = 'arm', errorbar = 'sd', ax = axes[0])
    sns.lineplot(data = eval_frame, x = 'steps_k', y = 'success_pct', hue = 'arm', errorbar = 'sd', ax = axes[1], legend = False)
    sns.lineplot(data = curv_frame, x = 'steps_k', y = 'curvature', hue = 'arm', style = 'network', errorbar = 'sd', ax = axes[2])

    axes[0].set(title = 'Eval Return', xlabel = 'Steps (k)', ylabel = 'Return')
    axes[1].set(title = 'Goal Success Rate', xlabel = 'Steps (k)', ylabel = 'Success (%)', ylim = (-3, 103))
    axes[2].set(title = 'Learned Curvature', xlabel = 'Steps (k)', ylabel = 'Curvature')

    fig.suptitle(f'{ENV_ID}: Regular MLP vs Hyperbolic MLP (PPO)')
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches = 'tight')
    plt.close(fig)

def record_arm_video(ckpt_path: str, video_path: Path, episodes: int = 3, seed: int = 2000) -> Path:
    ckpt = torch.load(ckpt_path, map_location = 'cpu', weights_only = False)
    eval_env = make_env(eval_mode = True, num_envs = 1, render_mode = 'rgb_array')
    eval_env.load_state_dict(ckpt['env_state'])

    actor, _ = build_arm(
        ckpt['arm'], ckpt['obs_dim'], ckpt['action_dim'], ckpt['action_bounds'],
        hidden_dim = ckpt['hidden_dim'], init_curvature = ckpt['init_curvature']
    )
    actor.load_state_dict(ckpt['actor_state'])

    saved = record_actor_video(
        actor,
        eval_env,
        video_path = video_path,
        episodes = episodes,
        seed = seed,
        deterministic = True,
        save_gif = True,
        contact_sheet_frames = 6,
        video_select = 'best',
        success_threshold = 'success',
        stop_on_success = True
    )
    eval_env.close()
    return saved

# main

def main(
    steps: int = 262_144,
    hidden_dim: int = 32,
    init_curvature: float = 0.25,
    lr: float = 3e-3,
    seeds = (0, 1, 2),
    workers: int = 6,
    device: str = 'cpu',
    use_fused_kernel: bool = True,
    output_dir: str = str(OUTPUT_DIR)
):
    out_dir = Path(output_dir)
    (out_dir / 'checkpoints').mkdir(parents = True, exist_ok = True)

    resolved_device = resolve_device(device)
    seed_list = parse_seeds(seeds)
    arms = ('mlp', 'hyp_hyperplane', 'hyp_antipodal')
    jobs = [
        RunConfig(
            arm = arm,
            seed = seed,
            total_steps = int(steps),
            hidden_dim = hidden_dim,
            init_curvature = init_curvature,
            lr = lr,
            out_dir = str(out_dir),
            device = str(resolved_device),
            use_fused_kernel = use_fused_kernel
        )
        for arm in arms
        for seed in seed_list
    ]

    max_workers = 1 if resolved_device.type != 'cpu' else min(workers, len(jobs))
    print(f'Running {len(jobs)} PPO jobs on {ENV_ID} ({int(steps):,} steps, hidden = {hidden_dim}, device = {resolved_device}, fused = {use_fused_kernel}, seeds = {seed_list})', flush = True)
    start_time, results = time.time(), []

    def record_result(result: dict):
        results.append(result)
        log_table(dict(
            done = f'{len(results)}/{len(jobs)}',
            arm = result['arm'],
            seed = result['seed'],
            params = result['num_params'],
            ret = f"{result['final_return']:.1f}",
            sr = f"{100. * result['final_sr']:.1f}%",
            curv = f"({result['k_actor_final']:.3f}, {result['k_critic_final']:.3f})",
            sec = f"{result['elapsed_s']:.1f}"
        ))

    if max_workers == 1:
        for job in jobs:
            record_result(train_one(job))
    else:
        with ProcessPoolExecutor(max_workers = max_workers) as executor:
            for future in as_completed([executor.submit(train_one, job) for job in jobs]):
                record_result(future.result())

    by_arm = defaultdict(list)
    for result in results:
        by_arm[result['arm']].append(result)

    summary, table_rows = {}, []
    for arm in arms:
        runs = sorted(by_arm[arm], key = lambda run: run['final_return'])
        median_run = runs[len(runs) // 2]
        rets = [run['final_return'] for run in runs]
        aucs = [run['auc_return'] for run in runs]
        srs = [100. * run['final_sr'] for run in runs]

        video_path = record_arm_video(median_run['ckpt_path'], out_dir / f'{arm}.mp4')
        summary[arm] = dict(
            num_params = runs[0]['num_params'],
            final_return = dict(mean = float(np.mean(rets)), std = float(np.std(rets))),
            auc_return = dict(mean = float(np.mean(aucs)), std = float(np.std(aucs))),
            success_rate = dict(mean = float(np.mean(srs)), std = float(np.std(srs))),
            video = str(video_path)
        )
        table_rows.append(dict(
            arm = arm,
            params = runs[0]['num_params'],
            ret = f'{np.mean(rets):.1f} +- {np.std(rets):.1f}',
            auc = f'{np.mean(aucs):.1f}',
            sr = f'{np.mean(srs):.1f}% +- {np.std(srs):.1f}%',
            video = video_path.name
        ))

    print()
    log_table(table_rows, title = f'{ENV_ID} Summary ({time.time() - start_time:.1f}s)')

    curves_path = out_dir / 'pointmaze_ppo_curves.png'
    plot_curves(results, curves_path)

    summary_path = out_dir / 'summary.json'
    summary_path.write_text(json.dumps(summary, indent = 2))
    print(f'\nSaved curves: {curves_path}\nSaved summary: {summary_path}')

if __name__ == '__main__':
    fire.Fire(main)
