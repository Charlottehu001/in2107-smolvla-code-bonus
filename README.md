# SmolVLA action generation on a CPU

IN2107 · Jiajia Hu

## Video demo

The video replays the LIBERO demonstration, compares action predictions at frame 0, and shows the five paired timing measurements.


https://github.com/user-attachments/assets/2c0c00da-c590-46d9-9a1c-81073b08d744


Camera footage comes from [LeRobot LIBERO, episode 0](https://huggingface.co/datasets/lerobot/libero/tree/a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4) (Apache-2.0). The footage was annotated and replayed at 2× speed. Action predictions were evaluated offline.

## Question

How much time can we save by reducing SmolVLA's flow-matching integration from ten steps to five, and how much do its predicted actions change? Both π₀.₅ and GR00T N1 use this type of action generation. SmolVLA gives us a practical way to study it on CPU hardware.

The experiment uses the public `lerobot/smolvla_libero` checkpoint and episode 0 of `lerobot/libero`. The instruction asks the robot to move two mugs to different plates. Each observation supplies two camera images, the robot state and the original task instruction. The script runs both settings from the same observation and Gaussian noise. It warms up each setting once and alternates their run order between observations. It measures the time to generate an action chunk, excluding file downloads, model loading, dataset decoding, external preprocessing and action denormalization.

The checkpoint generates 50 actions with seven components per action. The script compares the position-command components of the first ten actions, which correspond to the checkpoint's configured execution prefix. It reports the mean absolute difference between the two predictions and the mean absolute error against the recorded demonstration for each setting. These are control-space values from the LIBERO dataset. All observations come from one recorded episode. The experiment measures offline action agreement and timing. A rollout would be needed to measure task completion.

## First run

The included results are from five paired observations on a Linux AMD EPYC 7763 host using four PyTorch CPU threads. Both settings generated a 50-by-7 action array for every observation.

| Flow steps | Median time per chunk | Mean absolute error against the demonstration (XYZ) |
| --- | ---: | ---: |
| 10 | 8.53 s | 0.0459 |
| 5 | 6.58 s | 0.0454 |

Five steps lowered the median latency by 22.8%. The mean absolute change between the two settings was 0.0058 in the first ten translation commands. Both settings had similar error against the demonstration. Encoding the images, state and instruction still takes time in either setting. The timings are specific to this CPU run. With one recorded episode from the dataset used by the checkpoint, the result gives an initial view of numerical sensitivity and does not establish a success rate or generalization.

## Run

Use Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/) on Linux. If `evdev` needs to be built on Ubuntu, the required packages are `build-essential` and `linux-libc-dev`. Use a separate environment for the benchmark.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install --index https://download.pytorch.org/whl/cpu 'torch==2.8.0+cpu' 'torchvision==0.23.0+cpu'
uv pip install -r requirements.txt
HF_HUB_DISABLE_XET=1 python benchmark.py --frames 5 --output reproduced
```

The first run downloads the public checkpoint (approximately 0.9 GB), backbone configuration and tokenizer, and the data shards for one episode. Downloads are cached. For a shorter run use `--frames 1`. A separate CUDA-enabled PyTorch environment can use `--device cuda` locally.

The repository includes the [reference summary](results/summary.json) and [per-observation measurements](results/measurements.csv) from the CPU run above. Running the benchmark writes a new summary and measurements to `reproduced`, along with `first_chunk.npz` (the first pair of predicted chunks and the recorded prefix) and `benchmark.png` (timing and an example action component).

## Sources and tools

- [SmolVLA paper](https://arxiv.org/abs/2506.01844) and [LeRobot implementation](https://github.com/huggingface/lerobot/tree/v0.4.4)
- [LIBERO checkpoint](https://huggingface.co/lerobot/smolvla_libero) and [LIBERO dataset](https://huggingface.co/datasets/lerobot/libero)
- ChatGPT helped draft the benchmark script, debug the environment and structure the README. The script uses the published model and dataset through LeRobot and adds the paired sampling, timing and action comparisons.
