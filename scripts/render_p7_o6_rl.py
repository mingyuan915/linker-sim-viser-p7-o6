"""Produce a reward chart and frame-synchronous MuJoCo recording from run artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np


def plot(out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with (out / "training.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    x = np.array([int(r["episodes"]) for r in rows])
    reward = np.array([float(r["mean_reward"]) for r in rows])
    smooth = [reward[max(0, i - 4) : i + 1].mean() for i in range(len(x))]
    summary = json.loads((out / "summary.json").read_text())
    fig, (ax, bar) = plt.subplots(1, 2, figsize=(13, 5.6), width_ratios=[2.2, 1])
    fig.subplots_adjust(top=0.76, bottom=0.20, left=0.075, right=0.97, wspace=0.29)
    navy, teal, salmon = "#152e42", "#007f76", "#cd6142"
    fig.text(
        0.055,
        0.89,
        "P7 + O6    /    Residual grasp learning",
        fontsize=22,
        weight="bold",
        color=navy,
    )
    fig.text(
        0.055,
        0.82,
        "PGPE    •    8 rollouts per update    •    Uniform offsets    X ±4.0 cm    Y ±2.5 cm",
        fontsize=12,
        color="#50677a",
    )
    for a in (ax, bar):
        a.spines[:].set_visible(False)
        a.set_axisbelow(True)
        a.yaxis.grid(color="#deeaef")
        a.tick_params(colors=navy, length=0, pad=8, labelsize=10)
    ax.plot(x, reward, "o-", color="#87afca", lw=1.6, ms=4, label="Batch mean")
    ax.plot(x, smooth, color=teal, lw=2.8, label="Trailing 5 updates")
    ax.set_xlabel("Training episodes", labelpad=10, color=navy)
    ax.set_ylabel("Episode reward", labelpad=12, color=navy)
    ax.set_ylim(min(5, reward.min() - 0.35), 9.15)
    ax.legend(loc="lower right", frameon=False)
    n = summary["total"]
    for i, (key, color) in enumerate([("prior", salmon), ("rl", teal)]):
        count = summary[key]
        value = 100 * count / n
        bar.bar(i, value, color=color, width=0.56)
        bar.text(
            i,
            value + 3,
            f"{value:g}%   ({count}/{n})",
            ha="center",
            color=navy,
            weight="bold",
        )
    bar.set_ylim(0, 115)
    bar.set_xlim(-0.65, 1.65)
    bar.set_xticks([0, 1], ["Prior", "Residual RL"])
    bar.set_xlabel("Paired evaluation seeds", labelpad=10, color=navy)
    bar.set_ylabel("Success (%)", color=navy)
    fig.text(
        0.055,
        0.041,
        "Success requires a lift of at least 10 cm and bilateral contact throughout the final 0.5 s.",
        color="#50677a",
    )
    fig.savefig(out / "reward.png", dpi=150)
    plt.close(fig)


@lru_cache
def font(size, bold=False):
    from PIL import ImageFont

    name = "Bold" if bold else "Regular"
    path = os.getenv(
        "TASK3_FONT", f"/usr/share/fonts/opentype/noto/NotoSansCJK-{name}.ttc"
    )
    return ImageFont.truetype(path, size, index=2 if path.endswith(".ttc") else 0)


def plot_force(out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    summary = json.loads((out / "summary.json").read_text())
    target = summary["target_per_hand_n"]
    fig, axes = plt.subplots(
        3, 1, figsize=(11, 7.6), sharex=True, gridspec_kw={"height_ratios": [1, 1, 0.8]}
    )
    fig.subplots_adjust(top=0.83, left=0.1, right=0.95, bottom=0.10, hspace=0.25)
    colors = ["#007f76", "#cd6142"]
    for i, name in enumerate(("rl", "force")):
        with np.load(out / name / "telemetry.npz") as ep:
            t = ep["sim_time"]
            forces = ep["hand_normal_force"]
            ax = axes[i]
            ax.plot(t, forces[:, 0], color=colors[0], label="Left", lw=1.6)
            ax.plot(t, forces[:, 1], color=colors[1], label="Right", lw=1.6)
            ax.axhline(
                target,
                color="#415872",
                ls="--",
                lw=1.1,
                label=f"{target:g} N reference",
            )
            ax.set_ylabel("Normal force (N)")
            ax.set_title(
                ["Position policy only", "Same policy + force feedback"][i],
                loc="left",
                fontsize=11,
            )
            if name == "force":
                for side, color in enumerate(colors):
                    axes[2].plot(t, ep["grip_delta_rad"][:, side], color=color, lw=1.7)
    top = max(ax.get_ylim()[1] for ax in axes[:2])
    for ax in axes[:2]:
        ax.set_ylim(-0.4, top)
    axes[2].set_ylabel("Correction (rad)")
    axes[2].set_title("Finger flexion correction", loc="left", fontsize=11)
    axes[2].set_xlabel("Episode time (s)")
    axes[2].set_xlim(8, 14)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(color="#e5edf3")
        ax.spines[:].set_visible(False)
        ax.axvspan(11, 14, color="#edf6f7", zorder=-2)
    fig.text(
        0.075,
        0.935,
        f"P7 + O6    /    Grip force    •    Seed {summary['demo_seed']}",
        fontsize=19,
        weight="bold",
        color="#152e42",
    )
    fig.text(
        0.075,
        0.885,
        "30 Hz telemetry    /    shaded interval: lift and hold",
        color="#50677a",
    )
    axes[0].legend(loc="lower right", bbox_to_anchor=(1, 1.22), ncol=3, frameon=False)
    fig.savefig(out / "force.png", dpi=150)
    plt.close(fig)


def video(out, force=False):
    import imageio_ffmpeg
    from p7_o6_residual_env import FPS, GraspEnv, mj
    from PIL import Image, ImageDraw

    results = json.loads((out / "summary.json").read_text())
    seed = results["demo_seed"]
    runs = []
    keys = ("rl", "force") if force else ("prior", "rl")
    titles = (
        ("残差强化学习", "残差强化学习 + 力闭环")
        if force
        else ("开环先验", "残差强化学习")
    )
    for key in keys:
        meta = json.loads((out / key / "metadata.json").read_text())
        assert meta["seed"] == seed
        with np.load(out / key / "telemetry.npz") as ep:
            z = ep["object_pose"][:, 2]
            runs.append(
                (
                    ep["mj_qpos"],
                    100 * (z - z[FPS]),
                    ep["hand_object_contacts"],
                    ep["hand_normal_force"],
                )
            )
    np.testing.assert_allclose(runs[0][0][0], runs[1][0][0])
    dx, dy = np.array(meta["offset_m"]) * 100
    env = GraspEnv()
    m, d = env.model, env.data
    w, h = 760, 580
    m.vis.global_.offwidth, m.vis.global_.offheight = w, h
    cam = mj.MjvCamera()
    cam.lookat[:] = [0.412, 0.0, 0.86]
    cam.distance, cam.elevation, cam.azimuth = 0.96, -21, 149
    m.vis.headlight.ambient[:] = 0.52
    m.vis.headlight.diffuse[:] = 0.72
    nframes = len(runs[0][0])
    writer = imageio_ffmpeg.write_frames(
        str(out / "comparison.mp4"),
        (1600, 960),
        fps=FPS,
        codec="libx264",
        pix_fmt_out="yuv420p",
        quality=8,
        output_params=["-movflags", "+faststart", "-threads", "3"],
    )
    writer.send(None)
    try:
        with mj.Renderer(m, height=h, width=w) as renderer:
            for i in range(nframes):
                frame = Image.new("RGB", (1600, 960), "#0b1929")
                draw = ImageDraw.Draw(frame)
                white, dim = "#f0f6fb", "#bad0df"

                def label(
                    x, y, text, size=25, color=white, bold=False, anchor="lm", draw=draw
                ):
                    draw.text(
                        (x, y), text, fill=color, font=font(size, bold), anchor=anchor
                    )

                t = i / FPS
                stage = next(
                    name
                    for end, name in [
                        (3, "预抓取"),
                        (7, "靠近"),
                        (9, "闭合"),
                        (11, "夹持"),
                        (13, "抬升"),
                        (15, "稳住"),
                    ]
                    if t < end
                )
                label(34, 51, "P7 + O6   /   双臂抗位置扰动抓取", 37, bold=True)
                label(
                    1566,
                    51,
                    f"种子 {seed}     X {dx:+.2f} cm     Y {dy:+.2f} cm",
                    26,
                    dim,
                    anchor="rm",
                )
                for side, (poses, dz, contacts, forces) in enumerate(runs):
                    x = 32 + side * 776
                    accent = ["#ffab8d", "#53e4c6"][side]
                    key = keys[side]
                    draw.rounded_rectangle(
                        (x, 98, x + w, 169), radius=10, fill="#192e43"
                    )
                    label(
                        x + 21,
                        132,
                        titles[side],
                        31,
                        accent,
                        True,
                    )
                    label(
                        x + w - 20,
                        132,
                        f"成功 {results[key]} / {results['total']}",
                        26,
                        white,
                        True,
                        "rm",
                    )
                    d.qpos[:] = poses[i]
                    mj.mj_forward(m, d)
                    renderer.update_scene(d, camera=cam)
                    frame.paste(Image.fromarray(renderer.render()), (x, 177))
                    label(x + 8, 803, f"抬升  {dz[i]:+.1f} cm", 32, accent, True)
                    contact = ["无接触", "单侧接触", "双侧接触"][
                        np.count_nonzero(contacts[i])
                    ]
                    if force:
                        contact = (
                            f"左手 {forces[i, 0]:.2f} N     右手 {forces[i, 1]:.2f} N"
                        )
                    label(x + w - 8, 803, contact, 25, dim, anchor="rm")
                draw.rectangle((32, 855, 1568, 862), fill="#30485f")
                draw.rectangle(
                    (32, 855, 32 + int(1536 * i / (nframes - 1)), 862), fill="#53e4c6"
                )
                label(34, 906, f"{t:04.1f} s    /    {stage}", 26, bold=True)
                label(
                    1566,
                    906,
                    (
                        f"右图目标力    每手 {results['target_per_hand_n']:g} N      反馈频率 90 Hz"
                        if force
                        else "通过条件    最后 0.5 秒持续抬升 ≥ 10 cm 且双侧接触"
                    ),
                    24,
                    dim,
                    anchor="rm",
                )
                writer.send(frame.tobytes())
                if i in (0, nframes - 1):
                    frame.save(out / ("start.png" if not i else "finish.png"))
    finally:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, nargs="?", default=Path("task3/results"))
    parser.add_argument(
        "--force",
        action="store_true",
        help="Compare RL with and without force feedback",
    )
    args = parser.parse_args()
    if args.force:
        plot_force(args.out)
    else:
        plot(args.out)
    video(args.out, args.force)
