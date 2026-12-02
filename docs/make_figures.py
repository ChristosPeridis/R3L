"""Reproduce the figures and evaluation results reported in the README.

Run from the repository root with the R3L conda environment:

    MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa python docs/make_figures.py

Training curves are read from the logs already stored in the repository.
The evaluation reloads the saved SAC + HER and PPO policies and runs them on
the layouts they were trained on, on EVAL_EPISODES new layouts, and on
layouts in which the block or the goal is moved by a known distance.
"""

import json
import os
import re
import tempfile
import zipfile
from math import sqrt
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

import gymnasium as gym
import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, PercentFormatter
from PIL import Image, ImageDraw
from stable_baselines3 import SAC
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
NB = ROOT / "Notebooks"
EVAL_EPISODES = 100
EVAL_SEED = 10_000
# Seed of the fixed layout used by the repeated-layout notebook's wrapper.
REPEATED_LAYOUT_SEED = 960
# Goals sampled above this height are "in the air"; table goals lie at about 0.425 m.
TABLE_HEIGHT = 0.43
# The block counts as lifted when it rises more than this above its starting height.
LIFT_THRESHOLD = 0.02
# Offsets start above zero: with deterministic actions, a zero offset repeats one episode in every direction.
DIRECTIONS = np.linspace(0, 2 * np.pi, 16, endpoint=False)
BLOCK_OFFSETS = [0.01, 0.02, 0.03, 0.05, 0.08, 0.12]
GOAL_OFFSETS = [0.02, 0.05, 0.08, 0.12]
GOAL_HEIGHTS = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2]

COLOURS = {
    "reach": "#0072B2",
    "push": "#E69F00",
    "repeated": "#009E73",
    "varying": "#CC79A7",
    "ppo": "#D55E00",
}

PPO_SPARSE_RUNS = [
    ROOT / "Gymnasium_Pick_Place_0/PPO/PPO_Gymnasium_Pick_Place_0_1498a_00000_0_2023-07-25_13-30-46",
    ROOT / "Gymnasium_Pick_Place_0/PPO/PPO_Gymnasium_Pick_Place_0_d144a_00000_0_2023-07-25_15-52-03",
]
PPO_POLICIES = {
    "ppo_sparse": ("sparse", PPO_SPARSE_RUNS[0] / "checkpoint_001000", "PPO\nsparse reward\n512k steps"),
    "ppo_dense_1": (
        "dense",
        ROOT / "R3L-LOGS/PPO/PPO_Gymnasium_Pick_Place_0_Dense_ad38a_00000_0_2023-07-27_17-50-22/checkpoint_005000",
        "PPO\ndense reward\n2.56M steps\nrun 1",
    ),
    "ppo_dense_2": (
        "dense",
        ROOT / "R3L-LOGS/PPO/PPO_Gymnasium_Pick_Place_0_Dense_df6f8_00000_0_2023-07-28_10-19-37/checkpoint_005000",
        "PPO\ndense reward\n2.56M steps\nrun 2",
    ),
}
PPO_EPISODE_STEPS = 100
SAC_EPISODE_STEPS = 50


# ---------------------------------------------------------------- training logs


def notebook_records(source):
    """Return one dict per SB3 stdout table printed in a notebook (path or JSON text)."""
    text = source if isinstance(source, str) else source.read_text()
    cells = json.loads(text)["cells"]
    output = "".join("".join(o.get("text", [])) for c in cells for o in c.get("outputs", []))
    records, current = [], {}
    for line in output.splitlines():
        if m := re.match(r"\|\s+(\w+)\s+\|\s+(-?[\d.e+-]+)\s+\|", line):
            current[m.group(1)] = float(m.group(2))
            # total_timesteps is the last row of the "time/" block in every table.
            if m.group(1) == "total_timesteps":
                records.append(current)
                current = {}
    return records


def curve(records, key):
    rows = [(r["total_timesteps"], r[key]) for r in records if key in r]
    return np.array([s for s, _ in rows], dtype=int), np.array([v for _, v in rows])


def zipped_notebook_records(zip_path):
    with zipfile.ZipFile(zip_path) as archive:
        [member] = [n for n in archive.namelist() if n.endswith(".ipynb")]
        return notebook_records(archive.read(member).decode())


def tensorboard_success_curve(zip_path):
    with zipfile.ZipFile(zip_path) as archive, tempfile.TemporaryDirectory() as tmp:
        [member] = [n for n in archive.namelist() if "events.out.tfevents" in n]
        event_file = Path(tmp) / Path(member).name
        event_file.write_bytes(archive.read(member))
        events = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
        events.Reload()
        scalars = events.Scalars("rollout/success_rate")
    return np.array([s.step for s in scalars]), np.array([s.value for s in scalars])


def first_step_at(steps, rates, level):
    reached = np.nonzero(rates >= level)[0]
    return int(steps[reached[0]]) if len(reached) else None


def value_at(steps, values, step):
    return float(values[np.searchsorted(steps, step, side="right") - 1])


# ---------------------------------------------------------------- plotting helpers


def steps_formatter():
    def fmt(x, _):
        if x >= 1e6:
            return f"{x / 1e6:g}M"
        if x >= 1e3:
            return f"{x / 1e3:g}k"
        return f"{x:g}"

    return FuncFormatter(fmt)


def style(ax, xlabel, x_steps=True):
    ax.set_xlabel(xlabel)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    if x_steps:
        ax.xaxis.set_major_formatter(steps_formatter())
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)


def wilson_interval(successes, n, z=1.96):
    p = successes / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def rate(outcomes):
    n, k = len(outcomes), int(sum(outcomes))
    return {"successes": k, "episodes": n, "rate": k / n, "ci95": [round(v, 3) for v in wilson_interval(k, n)]}


def bar_with_ci(ax, x, result, width, colour, **kwargs):
    lo, hi = result["ci95"]
    err = [[max(result["rate"] - lo, 0)], [max(hi - result["rate"], 0)]]
    ax.bar(x, result["rate"], width, yerr=err, capsize=3, color=colour, **kwargs)
    ax.text(x, hi + 0.02, f"{result['rate']:.0%}", ha="center", fontsize=8, weight="bold")


def bar_axes(ax):
    ax.set_ylim(0, 1.2)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)


# ---------------------------------------------------------------- environments and policies


class FixedLayout(gym.Wrapper):
    """Reset to the same goal and object layout, as in the repeated-layout notebook."""

    def __init__(self, env, seed):
        super().__init__(env)
        self.layout_seed = seed

    def reset(self, seed=None, options=None):
        return self.env.reset(seed=self.layout_seed)


class RLlibPolicy:
    """Give a restored RLlib policy the predict() interface of SB3."""

    def __init__(self, checkpoint, observation_space):
        from ray.rllib.policy.policy import Policy

        self.policy = Policy.from_checkpoint(str(checkpoint / "policies" / "default_policy"))
        self.observation_space = observation_space

    def predict(self, obs, deterministic=True):
        # RLlib flattens the Dict observation in sorted key order before the network.
        flat = gym.spaces.flatten(self.observation_space, obs)
        return self.policy.compute_single_action(flat, explore=not deterministic)[0], None


def make_env(env_id, reward_type, fixed_seed=None, render=False, steps=SAC_EPISODE_STEPS):
    kwargs = {"render_mode": "rgb_array", "width": 320, "height": 320} if render else {}
    env = gym.make(env_id, reward_type=reward_type, max_episode_steps=steps, **kwargs)
    return FixedLayout(env, fixed_seed) if fixed_seed is not None else env


def object_position(env):
    u = env.unwrapped
    return u._utils.get_joint_qpos(u.model, u.data, "object0:joint")[:3].copy()


def move_layout(env, block_offset=None, goal_offset=None):
    """Shift the block and/or the goal of the current layout and return the new observation."""
    u = env.unwrapped
    if block_offset is not None:
        qpos = u._utils.get_joint_qpos(u.model, u.data, "object0:joint").copy()
        qpos[:2] += block_offset
        u._utils.set_joint_qpos(u.model, u.data, "object0:joint", qpos)
        u._mujoco.mj_forward(u.model, u.data)
    if goal_offset is not None:
        u.goal = u.goal + np.asarray(goal_offset)
        u._render_callback()
    return u._get_obs()


def run_episode(model, env, seed, frames=None, deterministic=True, block_offset=None, goal_offset=None):
    """Return (success at the final step, maximum rise of the block in metres)."""
    obs, _ = env.reset(seed=seed)
    if block_offset is not None or goal_offset is not None:
        obs = move_layout(env, block_offset, goal_offset)
    has_object = getattr(env.unwrapped, "has_object", False)
    start_z = object_position(env)[2] if has_object else 0.0
    max_rise = 0.0
    if frames is not None:
        frames.append(env.render())
    done, info = False, {}
    while not done:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        if has_object:
            max_rise = max(max_rise, object_position(env)[2] - start_z)
        if frames is not None:
            frames.append(env.render())
    # SB3 reports training success from the final step of each episode.
    return bool(info["is_success"]), float(max_rise)


def new_layouts(model, env, deterministic=True):
    torch.manual_seed(0)
    return [run_episode(model, env, EVAL_SEED + i, deterministic=deterministic) for i in range(EVAL_EPISODES)]


def training_layout(model, env, deterministic=True):
    torch.manual_seed(0)
    return [run_episode(model, env, None, deterministic=deterministic) for _ in range(EVAL_EPISODES)]


def no_action_successes(env, seeds):
    """Count layouts that already satisfy the goal when the arm does not move."""
    successes = 0
    for seed in seeds:
        env.reset(seed=seed)
        done = False
        while not done:
            _, _, terminated, truncated, info = env.step(np.zeros(env.action_space.shape))
            done = terminated or truncated
        successes += bool(info["is_success"])
    return successes


def goal_heights(env):
    heights = []
    for i in range(EVAL_EPISODES):
        env.reset(seed=EVAL_SEED + i)
        heights.append(float(env.unwrapped.goal[2]))
    return np.array(heights)


# ---------------------------------------------------------------- animations


def label_frame(frame, text, colour):
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, image.width, 18], fill=(255, 255, 255))
    draw.text((5, 3), text, fill=colour)
    return image


def save_rollout_gif(model, episodes, path, title):
    """Render (env, seed, caption) episodes into one labelled, looping GIF."""
    images = []
    for env, seed, caption in episodes:
        frames = []
        success, _ = run_episode(model, env, seed, frames)
        images += [label_frame(f, f"{title} | {caption}", (0, 0, 0)) for f in frames[::2]]
        outcome, colour = ("SUCCESS", (0, 130, 60)) if success else ("MISS", (190, 30, 30))
        images += [label_frame(frames[-1], f"{title} | {caption}: {outcome}", colour)] * 10
    images[0].save(path, save_all=True, append_images=images[1:], duration=80, loop=0, optimize=True)


def gif_episodes(key, heights, render_env, fixed_env):
    """Choose GIF episodes by a fixed rule, so that the examples are not hand-picked."""
    layout = lambda i: (render_env, EVAL_SEED + i, f"new layout {i + 1}")
    if key == "repeated":
        return [(fixed_env, None, "training layout"), layout(0)]
    if key == "varying":
        on_table = int(np.argmax(heights < TABLE_HEIGHT))
        in_air = int(np.argmax(heights >= TABLE_HEIGHT))
        return [
            (render_env, EVAL_SEED + on_table, f"new layout {on_table + 1}, goal on table"),
            (render_env, EVAL_SEED + in_air, f"new layout {in_air + 1}, goal in the air"),
        ]
    return [layout(0), layout(1)]


# ---------------------------------------------------------------- figures


def ppo_vs_sac_figure(ppo_curves, sac_curve, evaluation, baseline):
    fig, (ax_curve, ax_eval) = plt.subplots(1, 2, figsize=(12, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})
    for (label, (steps, values)), ls in zip(ppo_curves, ["-", "--"]):
        ax_curve.plot(steps, values, color=COLOURS["ppo"], lw=1.0, ls=ls, label=label)
    ax_curve.plot(*sac_curve, color=COLOURS["varying"], lw=1.2, label="SAC + HER")
    ax_curve.set_title("(a) Training: share of steps with the block at the goal", fontsize=10)
    ax_curve.set_ylabel("Steps with the block at the goal\n(training episodes)")
    style(ax_curve, "Environment steps")
    ax_curve.legend(fontsize=8, frameon=False, loc="upper left")

    x = np.arange(len(evaluation))
    for xi, (label, result, colour) in zip(x, evaluation):
        bar_with_ci(ax_eval, xi, result, 0.6, colour)
    ax_eval.hlines(baseline, -0.4, len(x) - 0.6, colors="black", linestyles="--", lw=1, label="No-action baseline")
    ax_eval.set_xticks(x, [label for label, _, _ in evaluation], fontsize=8)
    ax_eval.set_title(f"(b) Evaluation: success on {EVAL_EPISODES} new layouts (95% CI)", fontsize=10)
    ax_eval.set_ylabel("Success rate")
    bar_axes(ax_eval)
    ax_eval.legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "ppo_vs_sac_her.png", dpi=150)
    plt.close(fig)


def learning_curves(curves):
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.4), sharey=True)
    for ax, (key, title, (steps, rates)) in zip(axes, curves):
        ax.plot(steps, rates, color=COLOURS[key], lw=1.0)
        ax.text(
            0.97,
            0.04,
            f"last: {rates[-1]:.0%}",
            transform=ax.transAxes,
            ha="right",
            color=COLOURS[key],
            weight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9},
        )
        ax.set_title(title, fontsize=10)
        style(ax, "Environment steps")
    axes[0].set_ylabel("Training success rate\n(last 100 episodes)")
    fig.tight_layout()
    fig.savefig(OUT / "learning_curves.png", dpi=150)
    plt.close(fig)


def in_distribution_figure(rows):
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(rows))
    width = 0.27
    for i, (xi, r) in enumerate(zip(x, rows)):
        first = i == 0
        ax.bar(xi - width, r["training"], width, color="#BBBBBB", label="Training success when the policy was saved" if first else None)
        ax.text(xi - width, r["training"] + 0.02, f"{r['training']:.0%}", ha="center", fontsize=8)
        bar_with_ci(ax, xi, r["deterministic"], width, r["colour"], label="Evaluation, deterministic actions" if first else None)
        bar_with_ci(
            ax,
            xi + width,
            r["sampled"],
            width,
            "white",
            edgecolor=r["colour"],
            hatch="///",
            label="Evaluation, sampled actions" if first else None,
        )
        ax.hlines(r["baseline"], xi - 1.5 * width, xi + 1.5 * width, colors="black", linestyles="--", lw=1, label="No-action baseline" if first else None)
    ax.set_xticks(x, [r["label"] for r in rows], fontsize=9)
    ax.set_ylabel("Success rate (95% CI)")
    bar_axes(ax)
    ax.legend(fontsize=8, frameon=False, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    fig.savefig(OUT / "in_distribution.png", dpi=150)
    plt.close(fig)


def generalisation_figure(groups, sweeps):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    ax = axes[0]
    keys = list(groups)
    group_names = list(groups[keys[0]])
    x = np.arange(len(group_names))
    width = 0.38
    for j, key in enumerate(keys):
        for xi, name in zip(x, group_names):
            bar_with_ci(ax, xi + (j - 0.5) * width, groups[key][name], width, COLOURS[key], label=sweeps[key]["label"] if xi == 0 else None)
    ax.set_xticks(x, group_names, fontsize=8)
    ax.set_ylabel("Success rate (95% CI)")
    ax.set_title("(a) Success by layout", fontsize=10)
    bar_axes(ax)
    ax.legend(fontsize=8, frameon=False, loc="upper right")

    for key in keys:
        s = sweeps[key]
        axes[1].plot(np.array(BLOCK_OFFSETS) * 100, s["block"], "o-", color=COLOURS[key], lw=1.2, ms=4)
        axes[2].plot(np.array(GOAL_OFFSETS) * 100, s["goal"], "o-", color=COLOURS[key], lw=1.2, ms=4, label=f"{s['short']}, goal moved sideways")
        axes[2].plot(np.array(GOAL_HEIGHTS) * 100, s["height"], "s--", color=COLOURS[key], lw=1.0, ms=4, label=f"{s['short']}, goal raised (and moved 1 cm sideways)")
    axes[1].set_title("(b) Block moved from the training layout", fontsize=10)
    axes[2].set_title("(c) Goal moved from the training layout", fontsize=10)
    style(axes[1], "Distance moved (cm)", x_steps=False)
    style(axes[2], "Distance moved (cm)", x_steps=False)
    axes[1].set_ylabel(f"Success rate ({len(DIRECTIONS)} directions)")
    axes[2].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "generalisation.png", dpi=150)
    plt.close(fig)


def parallel_environments(single, parallel):
    fig, (ax_steps, ax_updates) = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    runs = [(label, c, 32, 3500, "#777777", 0.8, ls, 1) for (label, c), ls in zip(parallel, ["-", "--", ":"])]
    runs += [("1 environment, seed not fixed", single, 1, 100, COLOURS["varying"], 1.2, "-", 3)]
    for label, (steps, rates), n_envs, starts, colour, lw, ls, z in runs:
        # SAC defaults (train_freq=1, gradient_steps=1) give one update per vectorised step.
        updates = np.maximum(steps - starts, 0) / n_envs
        ax_steps.plot(steps, rates, color=colour, lw=lw, ls=ls, label=label, zorder=z)
        ax_updates.plot(updates, rates, color=colour, lw=lw, ls=ls, zorder=z)
    ax_steps.set_title("(a) Progress per collected environment step", fontsize=10)
    ax_updates.set_title("(b) Progress per gradient update", fontsize=10)
    style(ax_steps, "Environment steps")
    style(ax_updates, "Gradient updates")
    ax_updates.set_xscale("log")
    ax_updates.set_xlim(1e3, 2e6)
    ax_updates.xaxis.set_major_formatter(steps_formatter())
    ax_steps.set_ylabel("Training success rate\n(last 100 episodes)")
    handles, labels = ax_steps.get_legend_handles_labels()
    ax_steps.legend(handles[::-1], labels[::-1], fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "parallel_environments.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- experiments


def ppo_progress(run):
    df = pd.read_csv(run / "progress.csv")
    # Sparse reward is -1 for every step on which the block is not at the goal.
    return df["timesteps_total"].to_numpy(), 1 + df["episode_reward_mean"].to_numpy() / PPO_EPISODE_STEPS


def compare_ppo_sac(varying_records, results):
    sac_steps, sac_reward = curve(varying_records, "ep_rew_mean")
    sac_at_goal = (sac_steps, 1 + sac_reward / SAC_EPISODE_STEPS)
    ppo_curves = [(f"PPO, run {i + 1}", ppo_progress(run)) for i, run in enumerate(PPO_SPARSE_RUNS)]
    success_steps, success_rates = curve(varying_records, "success_rate")

    evaluation, summary = [], {}
    for key, (reward_type, checkpoint, label) in PPO_POLICIES.items():
        env = make_env("FetchPickAndPlace-v2", reward_type, steps=PPO_EPISODE_STEPS)
        policy = RLlibPolicy(checkpoint, env.observation_space)
        outcomes = [s for s, _ in new_layouts(policy, env)]
        summary[key] = {"checkpoint": str(checkpoint.relative_to(ROOT)), "episode_steps": PPO_EPISODE_STEPS, **rate(outcomes)}
        evaluation.append((label, summary[key], COLOURS["ppo"]))
        print(key, summary[key], flush=True)
    sac_env = make_env("FetchPickAndPlace-v2", "sparse")
    sac = SAC.load(NB / "her_Fetch-PickAndPlace_env", env=sac_env, device="cpu")
    summary["sac_her"] = {"model": "Notebooks/her_Fetch-PickAndPlace_env.zip", "episode_steps": SAC_EPISODE_STEPS, **rate([s for s, _ in new_layouts(sac, sac_env)])}
    evaluation.append(("SAC + HER\nsparse reward\n2M steps", summary["sac_her"], COLOURS["varying"]))
    sparse_budget = int(ppo_curves[0][1][0][-1])
    summary["ppo_sparse"]["training_timesteps"] = sparse_budget
    summary["ppo_sparse"]["last_share_of_steps_at_goal"] = round(float(ppo_curves[0][1][1][-1]), 3)
    summary["ppo_sparse"]["max_share_of_steps_at_goal"] = round(float(np.nanmax(ppo_curves[0][1][1])), 3)
    summary["sac_her_at_ppo_budget"] = {
        "timesteps": sparse_budget,
        "training_success": value_at(success_steps, success_rates, sparse_budget),
        "share_of_steps_at_goal": round(value_at(*sac_at_goal, sparse_budget), 3),
    }
    summary["sac_her_last_share_of_steps_at_goal"] = round(float(sac_at_goal[1][-1]), 3)
    baseline_env = make_env("FetchPickAndPlace-v2", "sparse", steps=PPO_EPISODE_STEPS)
    baseline = no_action_successes(baseline_env, [EVAL_SEED + i for i in range(EVAL_EPISODES)])
    summary["no_action_baseline_successes_100_steps"] = baseline
    results["ppo_vs_sac_her"] = summary
    return ppo_curves, sac_at_goal, evaluation, baseline / EVAL_EPISODES


def perturbation_sweep(model, env):
    block = [np.mean([run_episode(model, env, REPEATED_LAYOUT_SEED, block_offset=d * np.array([np.cos(a), np.sin(a)]))[0] for a in DIRECTIONS]) for d in BLOCK_OFFSETS]
    goal = [np.mean([run_episode(model, env, REPEATED_LAYOUT_SEED, goal_offset=(d * np.cos(a), d * np.sin(a), 0))[0] for a in DIRECTIONS]) for d in GOAL_OFFSETS]
    # Raised goals are also shifted 1 cm sideways in each direction so that every height has 16 episodes.
    height = [np.mean([run_episode(model, env, REPEATED_LAYOUT_SEED, goal_offset=(0.01 * np.cos(a), 0.01 * np.sin(a), h))[0] for a in DIRECTIONS]) for h in GOAL_HEIGHTS]
    return [float(v) for v in block], [float(v) for v in goal], [float(v) for v in height]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}

    reach_records = notebook_records(NB / "SAC-HER_Fetch-Reach-Multi-Task-environment-Tensorboard-logging02.ipynb")
    push_records = zipped_notebook_records(NB / "SAC-HER_Fetch_Push_Multi-Task_environment_32-MPIs.zip")
    repeated_records = notebook_records(NB / "SAC-HER_Fetch-PickAndPlace-Single-Task-environment_Dense.ipynb")
    varying_records = notebook_records(NB / "SAC-HER_Fetch-PickAndPlace-Multi-Task-environment_GOLD.ipynb")
    curves = {
        "reach": curve(reach_records, "success_rate"),
        "push": curve(push_records, "success_rate"),
        "repeated": curve(repeated_records, "success_rate"),
        "varying": curve(varying_records, "success_rate"),
    }

    # 1. PPO against SAC + HER on pick-and-place with varying layouts and sparse reward.
    ppo_vs_sac_figure(*compare_ppo_sac(varying_records, results))

    # 2. Learning curves ordered by task difficulty.
    titles = {
        "reach": "FetchReach, varying layouts",
        "push": "FetchPush, varying layouts (32 environments)",
        "repeated": "FetchPickAndPlace, repeated layout",
        "varying": "FetchPickAndPlace, varying layouts",
    }
    learning_curves([(key, titles[key], curves[key]) for key in titles])

    policies = {
        "reach": ("FetchReach-v2", "sparse", NB / "her_Fetch-Reach_env02", "FetchReach\nvarying layouts", "FetchReach"),
        "push": ("FetchPush-v2", "sparse", ROOT / "SAC+HER_Multi-Task_Fetch-Push_32-MPI" / "best_model", "FetchPush\nvarying layouts", "FetchPush"),
        "repeated": ("FetchPickAndPlace-v2", "dense", NB / "her_Fetch-PickAndPlace-Single-Task_Dense_env", "PickAndPlace\nrepeated layout", "Repeated-layout policy"),
        "varying": ("FetchPickAndPlace-v2", "sparse", NB / "her_Fetch-PickAndPlace_env", "PickAndPlace\nvarying layouts", "Varying-layout policy"),
    }
    models, rows = {}, []
    fixed_env = make_env("FetchPickAndPlace-v2", "sparse", fixed_seed=REPEATED_LAYOUT_SEED)
    for key, (env_id, reward_type, path, label, gif_title) in policies.items():
        env = make_env(env_id, reward_type)
        model = SAC.load(path, env=env, device="cpu")
        models[key] = model
        steps, rates = curves[key]
        # The saved FetchPush model is the best checkpoint, so compare it with the training rate at that point.
        training = value_at(steps, rates, model.num_timesteps)
        own_env = make_env(env_id, reward_type, fixed_seed=REPEATED_LAYOUT_SEED) if key == "repeated" else env
        evaluate = training_layout if key == "repeated" else new_layouts
        deterministic = [s for s, _ in evaluate(model, own_env)]
        sampled = [s for s, _ in evaluate(model, own_env, deterministic=False)]
        seeds = [REPEATED_LAYOUT_SEED] if key == "repeated" else [EVAL_SEED + i for i in range(EVAL_EPISODES)]
        baseline = no_action_successes(make_env(env_id, reward_type), seeds) / len(seeds)
        results[key] = {
            "model": str(Path(path).relative_to(ROOT)) + ".zip",
            "training_timesteps": int(model.num_timesteps),
            "training_success_at_saved_model": training,
            "last_recorded_training_timesteps": int(steps[-1]),
            "last_recorded_training_success": float(rates[-1]),
            "first_step_training_success_50": first_step_at(steps, rates, 0.5),
            "first_step_training_success_90": first_step_at(steps, rates, 0.9),
            "evaluated_on": "training layout (seed 960)" if key == "repeated" else f"new layouts, seeds {EVAL_SEED}-{EVAL_SEED + EVAL_EPISODES - 1}",
            "own_distribution_deterministic": rate(deterministic),
            "own_distribution_sampled": rate(sampled),
            "no_action_baseline": baseline,
        }
        rows.append({"label": label, "training": training, "deterministic": rate(deterministic), "sampled": rate(sampled), "baseline": baseline, "colour": COLOURS[key]})
        print(key, results[key], flush=True)

        render_env = make_env(env_id, reward_type, render=True)
        fixed_render_env = make_env(env_id, reward_type, fixed_seed=REPEATED_LAYOUT_SEED, render=True)
        heights = goal_heights(env) if key == "varying" else None
        save_rollout_gif(model, gif_episodes(key, heights, render_env, fixed_render_env), OUT / f"rollout_{key}.gif", gif_title)

    # 3. Policy evaluated on the layouts it was trained on, ordered by task difficulty.
    in_distribution_figure(rows)

    # 4. Generalisation of the two pick-and-place policies.
    env = make_env("FetchPickAndPlace-v2", "sparse")
    heights = goal_heights(env)
    on_table = heights < TABLE_HEIGHT
    groups, sweeps = {}, {}
    for key, label, short in [
        ("repeated", "Trained on a repeated layout", "Repeated"),
        ("varying", "Trained on varying layouts", "Varying"),
    ]:
        model = models[key]
        episodes = new_layouts(model, env)
        outcomes = np.array([s for s, _ in episodes])
        lifted = np.array([r > LIFT_THRESHOLD for _, r in episodes])
        groups[key] = {
            "Training layout\n(sampled\nactions)": rate([s for s, _ in training_layout(model, fixed_env, deterministic=False)]),
            f"New layouts,\ngoal on table\n({on_table.sum()})": rate(outcomes[on_table]),
            f"New layouts,\ngoal in the air\n({(~on_table).sum()})": rate(outcomes[~on_table]),
            f"All new\nlayouts\n({EVAL_EPISODES})": rate(outcomes),
        }
        block, goal, height = perturbation_sweep(model, env)
        sweeps[key] = {"label": label, "short": short, "block": block, "goal": goal, "height": height}
        results[key]["generalisation"] = {
            "by_layout": {name.replace("\n", " "): value for name, value in groups[key].items()},
            "new_layouts_block_lifted": int(lifted.sum()),
            "new_layouts_successes_with_block_lifted": int((lifted & outcomes).sum()),
            "block_offsets_m": BLOCK_OFFSETS,
            "success_block_moved": block,
            "goal_offsets_m": GOAL_OFFSETS,
            "success_goal_moved_sideways": goal,
            "goal_heights_m": GOAL_HEIGHTS,
            "success_goal_raised": height,
        }
        print(key, results[key]["generalisation"], flush=True)
    results["new_layouts_goal_on_table"] = int(on_table.sum())
    generalisation_figure(groups, sweeps)

    # 5. One against 32 parallel environments.
    optimised = NB / "Optimised_Notebooks_SAC-HER_Fetch-PickAndPlace"
    prefix = "SAC-HER_Fetch-PickAndPlace-Multi-Task-environment-Tensorboard-logging_32-MPI-testingCleaned"
    parallel_environments(
        curves["varying"],
        [
            ("32 environments, seed 0", curve(notebook_records(optimised / f"{prefix}_Seed-0.ipynb"), "success_rate")),
            ("32 environments, seed 9160", curve(notebook_records(optimised / f"{prefix}_Seed-9160.ipynb"), "success_rate")),
            (
                "32 environments, seed not fixed",
                curve(notebook_records(NB / "SAC-HER_Fetch-PickAndPlace-Multi-Task-environment_Sparse_32_parallel.ipynb"), "success_rate"),
            ),
        ],
    )
    results["fetchpush_tensorboard_run_last_success"] = float(tensorboard_success_curve(ROOT / "R3L-LOGS" / "Fetch-Push_Multi-Task_32-MPI.zip")[1][-1])

    (OUT / "evaluation.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
