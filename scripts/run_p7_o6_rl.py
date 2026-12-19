"""Train a residual policy with antithetic parameter-space policy gradients."""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from p7_o6_force import DEFAULT_FORCE_N
from p7_o6_residual_env import MAX_SHIFT, GraspEnv


def policy(theta, observation):
    """Diagonal linear mean policy in world coordinates, bounded per axis."""
    return np.clip(np.asarray(theta) * observation, -MAX_SHIFT, MAX_SHIFT)


def init_worker():
    global env
    env = GraspEnv()


def rollout(task):
    seed, theta, force_target_n = task
    obs = env.reset(seed)
    action = policy(theta, obs)
    result, _ = env.step(action, force_target_n=force_target_n)
    return dict(
        seed=seed,
        dx_m=float(obs[0]),
        dy_m=float(obs[1]),
        ax_m=float(action[0]),
        ay_m=float(action[1]),
        **result,
    )


def save_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train(pool, out, iterations, seed):
    """PGPE, Gaussian exploration around two learned gains, fixed std schedule.

    Each +/- pair uses the same context. The difference cancels the baseline
    in the Gaussian score-function gradient of expected episodic reward.
    """
    rng = np.random.default_rng(seed)
    theta = np.zeros(2)
    history, episodes = [], []
    for i in range(iterations):
        progress = i / max(iterations - 1, 1)
        sigma = 0.40 * (1 - progress) + 0.035
        lr = 0.22 * (1 - progress) + 0.015
        noise = rng.normal(size=(4, 2))
        tasks = [
            (int(s), theta + sign * sigma * eps)
            for s, eps in zip(rng.integers(100_000, 2**31, size=4), noise)
            for sign in (1, -1)
        ]
        batch = list(pool.map(rollout, [(s, g, None) for s, g in tasks]))
        rewards = np.array([r["reward"] for r in batch]).reshape(-1, 2)
        gradient = ((rewards[:, 0] - rewards[:, 1]) @ noise) / (2 * sigma * len(noise))
        for (_, gains), row in zip(tasks, batch):
            episodes.append(dict(iteration=i + 1, gx=gains[0], gy=gains[1], **row))
        history.append(
            {
                "iteration": i + 1,
                "episodes": len(episodes),
                "mean_reward": rewards.mean(),
                "std_reward": rewards.std(),
                "success_rate": np.mean([r["success"] for r in batch]),
                "gx": theta[0],
                "gy": theta[1],
                "sigma": sigma,
                "lr": lr,
            }
        )
        # Clip noisy score gradients before updating the distribution mean.
        theta += lr * gradient / max(np.linalg.norm(gradient), 0.2)
        print(
            f"{i + 1:02d}  reward {rewards.mean():.3f}  "
            f"success {history[-1]['success_rate']:.1%}  next gains {theta}",
            flush=True,
        )
        save_rows(out / "training.csv", history)
        save_rows(out / "rollouts.csv", episodes)
    checkpoint = {
        "gains": theta.tolist(),
        "iterations": iterations,
        "seed": seed,
        "algorithm": "PGPE",
        "max_shift_m": MAX_SHIFT,
    }
    (out / "policy.json").write_text(json.dumps(checkpoint, indent=2) + "\n")
    return theta


def compare(pool, out, baseline, theta, force_target_n=None):
    # Freeze the learned XY gains. The third run changes only finger feedback.
    modes = {"prior": (np.zeros(2), None), "rl": (theta, None)}
    if force_target_n is not None:
        modes["force"] = (theta, force_target_n)
    rows = {"prior": baseline}
    for name, (gains, target) in modes.items():
        if name != "prior":
            rows[name] = list(
                pool.map(rollout, [(r["seed"], gains, target) for r in baseline])
            )
    pairs = []
    for i, before in enumerate(baseline):
        context = {k: before[k] for k in ("seed", "dx_m", "dy_m")}
        pair = context.copy()
        for name, runs in rows.items():
            row = runs[i]
            if any(row[k] != v for k, v in context.items()):
                raise RuntimeError("Unmatched evaluation contexts")
            pair.update({f"{name}_{k}": v for k, v in row.items() if k not in context})
        pairs.append(pair)
    save_rows(out / "comparison.csv", pairs)
    summary = {
        "total": len(pairs),
        **{name: sum(r["success"] for r in runs) for name, runs in rows.items()},
        "recovered": sum(not p["prior_success"] and p["rl_success"] for p in pairs),
        "regressed": sum(p["prior_success"] and not p["rl_success"] for p in pairs),
    }
    if force_target_n is not None:
        summary["target_per_hand_n"] = force_target_n
        summary["means"] = {
            name: {
                metric: float(np.mean([r[metric] for r in rows[name]]))
                for metric in (
                    "peak_force_n",
                    "mean_imbalance_n",
                    "mean_lift_force_n",
                    "min_hold_m",
                )
            }
            for name in ("rl", "force")
        }
    recovered = [
        p
        for p in pairs
        if not p["prior_success"] and p["rl_success"] and p.get("force_success", True)
    ]
    if recovered:
        # Show the largest corrected displacement without filtering the score table.
        seed = max(recovered, key=lambda r: np.hypot(r["dx_m"], r["dy_m"]))["seed"]
        summary["demo_seed"] = seed
        sim = GraspEnv()
        for name, (gains, target) in modes.items():
            obs = sim.reset(seed)
            action = policy(gains, obs)
            result, log = sim.step(action, record=True, force_target_n=target)
            if result["success"] != (name != "prior"):
                raise RuntimeError("Replay export disagrees with evaluation")
            sim.save(out / name, dict(action_m=action.tolist(), **result), log)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/task3"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=24)
    parser.add_argument("--train-seed", type=int, default=42)
    parser.add_argument("--eval-count", type=int, default=40)
    parser.add_argument(
        "--policy", type=Path, help="Evaluate saved policy without training"
    )
    parser.add_argument(
        "--force-control",
        type=float,
        nargs="?",
        const=DEFAULT_FORCE_N,
        metavar="NEWTONS",
        help="Also evaluate the same policy with grip feedback (default 5 N per hand)",
    )
    parser.add_argument(
        "--eval-start", type=int, default=0, help="First paired evaluation seed"
    )
    args = parser.parse_args()
    if args.force_control is not None and (
        not np.isfinite(args.force_control) or args.force_control <= 0
    ):
        parser.error("Expected a finite positive grip force")
    if args.eval_start < 0 or args.eval_start + args.eval_count > 100000:
        parser.error("Evaluation seeds must be in [0, 100000) to avoid training seeds")
    if not 1 <= args.eval_count <= 90000 or args.iterations < 1 or args.workers < 1:
        parser.error(
            "Positive iterations/workers and 1..90000 evaluation seeds required"
        )
    out = args.out
    if out.exists() and any(out.iterdir()):
        parser.error(f"Choose an empty --out directory to avoid mixing results: {out}")
    out.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(args.workers, initializer=init_worker) as pool:
        baseline = list(
            pool.map(
                rollout,
                [
                    (args.eval_start + i, np.zeros(2), None)
                    for i in range(args.eval_count)
                ],
            )
        )
        save_rows(out / "baseline.csv", baseline)
        print(
            f"Open loop: {sum(r['success'] for r in baseline)}/{len(baseline)}",
            flush=True,
        )
        if args.policy:
            theta = np.array(json.loads(args.policy.read_text())["gains"])
        else:
            theta = train(pool, out, args.iterations, args.train_seed)
        compare(pool, out, baseline, theta, args.force_control)


if __name__ == "__main__":
    main()
