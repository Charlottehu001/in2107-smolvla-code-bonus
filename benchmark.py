"""Measure action generation with two flow-matching integration budgets."""

import argparse
import csv
import json
import platform
import statistics
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np
import torch
from huggingface_hub import snapshot_download
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


MODEL = "lerobot/smolvla_libero"
MODEL_REVISION = "1611e7bf8e0769ca05e39c7604fdee32a96dd82d"
BACKBONE = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
BACKBONE_REVISION = "4cde9d208e19519c36917aa170fffc7e381aa0ad"
DATASET = "lerobot/libero"
DATASET_REVISION = "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4"
REFERENCE_STEPS = 10
FEWER_STEPS = 5
SEED = 2107
CAMERA_KEYS = ("observation.images.image", "observation.images.image2")


def load_policy(device):
    checkpoint = snapshot_download(
        MODEL,
        revision=MODEL_REVISION,
        allow_patterns=["config.json", "model.safetensors", "policy_*.json", "policy_*.safetensors"],
    )
    backbone_config = snapshot_download(
        BACKBONE,
        revision=BACKBONE_REVISION,
        allow_patterns=["config.json", "*token*json", "merges.txt", "vocab.json", "*processor*json", "chat_template.json"],
    )
    config = PreTrainedConfig.from_pretrained(checkpoint)
    config.device = str(device)
    # This checkpoint includes the backbone. Strict loading checks its coverage.
    config.load_vlm_weights = False
    config.vlm_model_name = backbone_config
    policy = SmolVLAPolicy.from_pretrained(checkpoint, config=config, strict=True).eval()
    preprocess, postprocess = make_pre_post_processors(
        policy.config,
        checkpoint,
        preprocessor_overrides={
            "device_processor": {"device": str(device)},
            "tokenizer_processor": {"tokenizer_name": backbone_config},
        },
    )
    return policy, preprocess, postprocess


@torch.inference_mode()
def sample_action(policy, batch, noise, steps, device):
    policy.config.num_steps = steps
    policy.reset()
    inputs = dict(batch)
    initial_noise = noise.clone()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    prediction = policy.predict_action_chunk(inputs, noise=initial_noise)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (perf_counter() - start) * 1_000
    return prediction, elapsed_ms


def save_plot(path, rows, example, horizon):
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, (timing, action) = plt.subplots(1, 2, figsize=(9.0, 3.4), layout="constrained")
    x = np.arange(1, len(rows) + 1)
    rollout_steps = np.arange(1, horizon + 1)
    for steps, color in [(REFERENCE_STEPS, "#21558a"), (FEWER_STEPS, "#b44b23")]:
        timing.plot(x, [row[f"latency_{steps}_ms"] for row in rows], "o-", color=color, label=f"{steps} steps")
        action.plot(rollout_steps, example[steps][:horizon, 0], "o-", color=color, label=f"{steps} steps")
    action.plot(rollout_steps, example["recorded"][:, 0], "k--", label="Demonstration")
    timing.set(xlabel="Sampled observation", ylabel="Chunk generation time (ms)", xticks=x)
    action.set(xlabel="Action index in first chunk", ylabel="First action component")
    for axis in (timing, action):
        axis.grid(alpha=0.25)
        axis.legend(frameon=False)
    figure.savefig(path, dpi=170)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--frames", type=int, default=5, choices=range(1, 11), metavar="1–10")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this environment. Try --device cpu.")
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)

    print(f"Loading SmolVLA on {device}.", flush=True)
    policy, preprocess, postprocess = load_policy(device)
    print("Loading episode 0 and its two camera streams.", flush=True)
    dataset = LeRobotDataset(DATASET, revision=DATASET_REVISION, episodes=[0], video_backend="pyav")
    horizon = policy.config.n_action_steps
    last_start = len(dataset) - horizon
    if last_start + 1 < args.frames:
        raise ValueError(f"Episode 0 is too short for {args.frames} sampled windows of length {horizon}.")
    indices = np.linspace(0, last_start, args.frames, dtype=int)
    recorded_actions = torch.stack(dataset.hf_dataset[:]["action"]).cpu().numpy()

    rows = []
    for sample_index, frame_index in enumerate(indices):
        frame = dataset[int(frame_index)]
        print(f"Observation {sample_index + 1}/{args.frames} (frame {frame_index}).", flush=True)
        inputs = {key: frame[key] for key in (*CAMERA_KEYS, "observation.state", "task")}
        batch = preprocess(inputs)
        generator = torch.Generator(device="cpu").manual_seed(SEED + int(frame_index))
        noise_shape = (1, policy.config.chunk_size, policy.config.max_action_dim)
        noise = torch.randn(noise_shape, generator=generator, dtype=torch.float32).to(device)
        if sample_index == 0:
            for steps in (REFERENCE_STEPS, FEWER_STEPS):
                sample_action(policy, batch, noise, steps, device)

        order = (REFERENCE_STEPS, FEWER_STEPS)
        if sample_index % 2:
            order = tuple(reversed(order))
        actions, timings = {}, {}
        for steps in order:
            raw, timings[steps] = sample_action(policy, batch, noise, steps, device)
            actions[steps] = postprocess(raw)[0].detach().cpu().numpy()
            if not np.isfinite(actions[steps]).all():
                raise ValueError(f"Non-finite action values at frame {frame_index} with {steps} steps.")

        demonstrated = recorded_actions[frame_index : frame_index + horizon]
        reference = actions[REFERENCE_STEPS][:horizon, :3]
        reduced = actions[FEWER_STEPS][:horizon, :3]
        target = demonstrated[:, :3]
        rows.append({
            "frame_index": int(frame_index),
            "latency_10_ms": timings[REFERENCE_STEPS],
            "latency_5_ms": timings[FEWER_STEPS],
            "mean_abs_difference_5_vs_10_xyz": float(np.abs(reduced - reference).mean()),
            "mean_abs_error_10_vs_demo_xyz": float(np.abs(reference - target).mean()),
            "mean_abs_error_5_vs_demo_xyz": float(np.abs(reduced - target).mean()),
        })
        if sample_index == 0:
            first_example = {**actions, "recorded": demonstrated}
            task = frame["task"]

    latency_10 = statistics.median(row["latency_10_ms"] for row in rows)
    latency_5 = statistics.median(row["latency_5_ms"] for row in rows)
    summary = {
        "model": MODEL, "model_revision": MODEL_REVISION,
        "backbone_revision": BACKBONE_REVISION,
        "dataset": DATASET, "dataset_revision": DATASET_REVISION,
        "episode": 0, "task": task, "observations": len(rows),
        "seed_offset": SEED, "action_chunk_shape": list(first_example[REFERENCE_STEPS].shape),
        "compared_prefix": horizon, "device": str(device),
        "cpu_threads": args.threads, "platform": platform.platform(),
        "python": platform.python_version(), "lerobot": version("lerobot"), "torch": torch.__version__,
        "median_latency_10_ms": latency_10, "median_latency_5_ms": latency_5,
        "median_latency_speedup_ratio": latency_10 / latency_5,
        "mean_abs_difference_5_vs_10_xyz": statistics.mean(row["mean_abs_difference_5_vs_10_xyz"] for row in rows),
        "mean_abs_error_10_vs_demo_xyz": statistics.mean(row["mean_abs_error_10_vs_demo_xyz"] for row in rows),
        "mean_abs_error_5_vs_demo_xyz": statistics.mean(row["mean_abs_error_5_vs_demo_xyz"] for row in rows),
    }
    if device.type == "cuda":
        summary["gpu"] = torch.cuda.get_device_name(device)

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "measurements.csv").open("w", newline="", encoding="utf-8") as table:
        writer = csv.DictWriter(table, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(
        args.output / "first_chunk.npz",
        ten_steps=first_example[REFERENCE_STEPS], five_steps=first_example[FEWER_STEPS],
        demonstrated_prefix=first_example["recorded"],
    )
    save_plot(args.output / "benchmark.png", rows, first_example, horizon)
    print(f"10 steps: {latency_10:.1f} ms. 5 steps: {latency_5:.1f} ms. Results: {args.output}")


if __name__ == "__main__":
    main()
