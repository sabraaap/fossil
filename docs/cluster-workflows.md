# Running FOSSIL on a compute cluster

FOSSIL's entry points are scheduler-independent Python programs. The original
research repository contained many near-duplicate SLURM scripts for particular
machines and experiment variants. This document keeps the useful workflow and
resource information without encoding site-specific partitions, paths, module
names, or virtual-environment activation.

## Before submitting jobs

Install the locked environment from the repository root:

```bash
uv sync
```

Copy `.env.example` to `.env` and set the paths and credentials needed by
your run. Never commit `.env`. At minimum, local runs need `GLOBAL_SEED`.
Hugging Face and W&B operations additionally need their corresponding tokens,
usernames, and project names.

All commands below must run from the repository root. Hydra values can be
overridden on the command line; an experiment configuration is selected with
`experiment=<config-name>`.

## Dataset pipeline

The three dataset stages are ordered and should only advance after the previous
stage succeeds:

1. Generate episode files.
2. Assemble and optionally upload the raw Hugging Face dataset.
3. Preprocess the dataset.

```bash
uv run python scripts/entrypoints/1_gen_episodes.py \
  model.rq=RQ_1_1 data.num_train_seeds=4096

uv run python scripts/entrypoints/2_gen_hf_datasets.py \
  model.rq=RQ_1_1 data.num_train_seeds=4096

uv run python scripts/entrypoints/3_preprocess_hf_datasets.py \
  model.rq=RQ_1_1 data.num_train_seeds=4096
```

On SLURM, submit these with `afterok` dependencies. Other schedulers have an
equivalent successful-completion dependency.

## Training and evaluation

```bash
uv run python scripts/entrypoints/4_train_transformer_model.py \
  experiment=04-05_train-eval_transformer_model_baselines_dt-bs-64-lr-0.00005-base-vit \
  model.rq=RQ_1_1 data.num_train_seeds=4096

uv run python scripts/entrypoints/5_eval_transformer_model.py \
  experiment=04-05_train-eval_transformer_model_baselines_dt-bs-64-lr-0.00005-base-vit \
  model.rq=RQ_1_1 data.num_train_seeds=4096
```

Common robustness evaluations are ordinary Hydra overrides:

| Evaluation | Override |
| --- | --- |
| No language inputs | `evaluation.test_with_rule_feedback=False evaluation.test_with_task_feedback=False evaluation.test_with_instructions=False` |
| Random actions | `evaluation.random_action_prob=0.2` |
| Sticky actions | `evaluation.sticky_action_prob=0.2` |
| Random English feedback | `evaluation.random_feedback=english` |
| Random lorem feedback | `evaluation.random_feedback=lorem` |
| Replace feedback with probability 0.5 | `evaluation.random_feedback=english evaluation.replace_only=False evaluation.random_prob=0.5` |
| Strict verification | `evaluation.strict_success_verification=True` |

Evaluate the random/bot baselines with:

```bash
uv run python scripts/entrypoints/5_eval_random_bot.py model.rq=RQ_1_1
```

Independent seeds should be submitted as a scheduler job array. Set a different
`GLOBAL_SEED` for each array task rather than maintaining one script per seed.

## W&B sweeps

After creating a sweep from a file in `config/sweeps/`, agents can be launched
as ordinary cluster jobs:

```bash
uv run python -m wandb agent SWEEP_ID --count COUNT
```

Use the scheduler's dependency or concurrency controls when chaining multiple
sweeps. The sweep configuration remains the source of truth for parameter
ranges.

## Analysis and result export

The public code retains data inspection, statistical analysis, and compilation
to machine-readable tables. Paper-specific graph generation is intentionally
not included.

```bash
uv run python scripts/entrypoints/6_analyse_training_data.py \
  model.rq=RQ_1_1 data.num_train_seeds=4096

uv run python scripts/entrypoints/6_compile_results.py \
  model.rq=RQ_1_1 logging.experiment_name=compile_results

uv run python scripts/entrypoints/6_compile_results_rl.py
uv run python scripts/entrypoints/6_analyse_results_significance.py
```

## Translating a command to SLURM

Resource names and limits vary by cluster, so keep the job wrapper local to the
cluster. A minimal wrapper looks like:

```bash
#!/usr/bin/env bash
#SBATCH --job-name=fossil-train
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00

set -euo pipefail
cd /path/to/fossil
uv run python scripts/entrypoints/4_train_transformer_model.py \
  experiment=EXPERIMENT_CONFIG model.rq=RQ_1_1
```

Treat those resources as a starting point, not a requirement. The historical
runs used one node; dataset generation and result compilation were CPU jobs,
while preprocessing, Transformer training, and evaluation generally used one
GPU. Memory requirements depended heavily on dataset size and ranged from tens
to hundreds of gigabytes. Measure a small run on your cluster before scaling.
