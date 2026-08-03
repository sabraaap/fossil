# FOSSIL

FOSSIL contains the experiments for studying how language feedback can help
imitation-learning agents learn from suboptimal demonstrations in embodied
vision-and-language tasks.

The configurable environment is maintained independently in
[`sabraaap/babyai-xgen`](https://github.com/sabraaap/babyai-xgen). FOSSIL keeps
only the experiment presets and research pipeline that depend on it.

## Setup

FOSSIL requires Python 3.11 and uses [uv](https://docs.astral.sh/uv/) for locked
dependency management.

```bash
uv sync
cp .env.example .env
./patches/patch.sh
```

Fill in the required values in `.env` before running an experiment. Execute an
entry point from the repository root, for example:

```bash
uv run python scripts/entrypoints/1_gen_episodes.py model.rq=RQ_1_1
```

See [`docs/cluster-workflows.md`](docs/cluster-workflows.md) for the dataset,
training, evaluation, sweep, and analysis workflow on a compute cluster.

## Tests

```bash
uv run pytest -m "not slow" src/tests
uv run pytest -m slow src/tests
```

The quick suite checks every current experiment preset, published environment
fingerprints, and run-management behavior. The slower suite generates thousands
of seeded bot and random episodes and is also run by CI on a schedule.

Existing Hugging Face datasets and model checkpoints retain their historical
experiment names and numeric task IDs. Add new presets to the end of the
registry rather than reordering existing entries.
