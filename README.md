# Accord

Code and tasks for *Formal Temporal Monitoring and Shielding for Tool-Using LLM Agents*.

Accord checks a tool-using agent's actions against first-order temporal rules. A correct final answer can conceal a procedural violation, such as releasing a document before sign-off. The monitor scores both executed actions and refused attempts. The shield can explain a refusal (**Inform**) or search for a safe alternative (**Repair**). We use the same rules to train agents and evaluate them with and without a shield.

## Code organisation

```text
configs/            Model revisions, chat template, training order and checkpoint steps
data/               Fixed tasks, labelled histories and split membership in tasks.csv
scripts/            Training, serving, evaluation, analysis and CPU replay
src/accord/
  logic/            Finite-trace semantics and incremental monitors
  synthesis/        Bounded search for a compliant continuation
  runtime/          Call admission, execution and refusal explanations
  benchmark/        Task loading, simulated tools and outcome checking
  agent/            Model interaction, recovery and repair
  training/         GRPO, supervised fine-tuning and reference rewards
  evaluation/       Compliance, replay and paired comparisons
  baselines/        AgentLTL gate and its upstream licence
tests/              Behavioural tests and the opt-in corpus replay
```

The main benchmark has 320 training, 158 development and 96 held-out tasks. The 130 core tasks are a subset of development. The [AgentLTL comparison](src/accord/baselines/agent_ltl/PORT.json) uses all 158 development tasks and 71 additional instances.

## Getting started

Run commands from the repository root with [uv](https://docs.astral.sh/uv/). The monitor and shield work on CPU without model weights.

```sh
uv sync --locked --python 3.13
uv run pytest
uv run python scripts/replay.py monitor --task training-v3-content-release-two_mixed-5000
```

**Large CPU test** — `uv run pytest -m slow` checks all 13,308 labelled histories. The shield replay alone took about 142 CPU-hours in the paper. For individual studies use `scripts/replay.py` with `monitor`, `shield`, `renaming`, `locality`, `coverage`, `controlled` or `blocked`. Use `--shard 0/16` through `--shard 15/16` to distribute tasks. Results under `runs/replay/` are reused on subsequent runs.

## Evaluating a policy

Model weights are separate. [models.toml](configs/models.toml) gives the model revisions and filenames. For `qwen`, convert the pinned Qwen3.5-4B checkpoint with llama.cpp's `convert_hf_to_gguf.py --outtype q8_0`. For `qwen27`, `gemma` and `gpt`, use the specified GGUF repositories. Put the files in `models/` or pass `--weights`. The paper used llama.cpp at `949f7ef`.

Start the server with `llama-server` on your path, then evaluate from another terminal.

```sh
uv run python scripts/serve.py qwen
uv run python scripts/evaluate.py qwen --split development --mode inform
```

Omit the filters to run the policy's full evaluation. Development and held-out runs are greedy. The unshielded `core` and `heldout_five` runs use acting seeds 101–105. Each trial gets a fresh environment and conversation on the running server. The evaluator applies the paper's state-limit exclusions, writes one record per trial under `runs/<model>/<arm>/<seed>/` and resumes completed trials. Use `--retry-timeouts` to repeat timed-out trials.

For `glm`, `minimax` and `deepseek`, use `uv run --extra train` for the evaluation client and pass `--python /path/to/sglang/bin/python` to the server. These models use a separate SGLang 0.5.21 environment and four GPUs. For MiniMax, run `uv run --extra train python scripts/prepare_minimax.py SOURCE TARGET` and serve with `--weights TARGET`. For DeepSeek, pass SGLang's `encoding_dsv41.py` to the evaluator via `--encoder`.

## Training

Use `uv sync --locked --extra train` on a CUDA host. The following commands train one Qwen adapter, serve it and evaluate it. Set `LLAMA` to a built llama.cpp checkout and `CONVERTER_PYTHON` to a Python interpreter with its converter dependencies installed. Keep the server running during evaluation.

```sh
uv run --extra train python scripts/train.py qwen accord 601
uv run --extra train python scripts/serve.py qwen --llama "$LLAMA" --python "$CONVERTER_PYTHON" --arm accord --seed 601
uv run python scripts/evaluate.py qwen --arm accord --seed 601
```

Use learner seeds 601–603 for each arm. The Qwen follow-up extends `accord` to 608 and `gold` to 605. [settings.py](src/accord/settings.py) defines the combinations and [checkpoints.toml](configs/checkpoints.toml) records early stops.

| Models | Training arms |
| --- | --- |
| Qwen, GPT-OSS, Gemma | `accord`, `gold`, `accord_inform`, `accord_repair` |
| Qwen, GPT-OSS | `gold_inform`, `gold_repair`, `no_penalty`, `sft_gold`, `sft_guided`, `sft_unguided` |
| Qwen | `halfway`, `fade` |

Run `scripts/collect.py MODEL SFT_ARM` once before training each SFT arm. Guided and unguided collection need the base server. Guided collection also scores episodes on GPU. Train `accord_inform` before `halfway`, which branches at step 240.

For Gemma and GPT-OSS GRPO, first run `scripts/serve.py MODEL --sampler --seed 601 --python /path/to/sglang/bin/python` on a separate GPU with access to the same checkout. Match the learner seed. This implementation uses Transformers generation for Qwen and separate sampler and trainer GPUs for Gemma. These changes and the consolidated fixes can alter sampled trajectories.

## Analysis

Compare three matched learners on unshielded core Pass@1 with a workflow-stratified paired bootstrap.

```sh
uv run python scripts/analyse.py runs/qwen/accord/60[1-3]/core-no_shield.jsonl \
  --against runs/qwen/gold/60[1-3]/core-no_shield.jsonl --metric pass1
```

Omit `--against` for a single condition. Use `--matched inform` or `--matched repair` to restrict the unshielded summary to the same tasks. Other metrics include `S_att`, `S_exec`, `pass_at_5` and `pass_all_5`. For the extended Qwen seed comparison, use `uv run --extra analysis`, include all follow-up files and add `--welch`. Once the expanded Qwen evaluations are complete, `scripts/analyse.py --agentltl` compares the 16 fixed policies. Use `--first` for the original timeout scores and `--first --complete` for the complete-case analysis.

## Citation

```bibtex
@misc{adalat2026accord,
  title  = {Formal Temporal Monitoring and Shielding for Tool-Using {LLM} Agents},
  author = {Adalat, Omar and {Hamel-De le Court}, Edwin and Belardinelli, Francesco},
  year   = {2026},
  note   = {Preprint}
}
```
