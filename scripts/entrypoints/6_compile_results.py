from datetime import datetime
from pathlib import Path
import re
import time
from typing import cast

import hydra
from lightning import seed_everything
import loguru
import pandas as pd
import wandb
from dotenv import load_dotenv

from src.config_datamodels.eval_model import TransformerEvalModelConfig
from src.io import delete_directory
from src.settings import settings
from src.type_aliases import RQ
from src.utils import maybe_convert_str_None

load_dotenv()

def construct_wandb_experiment_id_new_convention(algo: str, rq: str, seed: int) -> str:
    """Construct the experiment ID using new WandB naming convention (RQ in middle)"""
    # Split algo at the first hyphen to get the prefix (baseline/variant)
    parts = algo.split("-", 1)
    if len(parts) == 2:
        prefix, rest = parts
        return f"{prefix}-{rq}-{rest}-{seed}"
    else:
        # Fallback if no hyphen found
        return f"{algo}-{rq}-{seed}"

@hydra.main(
    version_base=None,
    config_path="../../config/hydra",
    config_name="transformer_config",
)
def compile_results(cfg) -> None:
    seed_everything(settings.global_seed, workers=True)

    cfg = maybe_convert_str_None(cfg)
    config = TransformerEvalModelConfig(
        **cfg.logging,
        **cfg.data,
        **cfg.preprocessing,
        **cfg.model,
        **cfg.training,
        **cfg.evaluation,
    )

    experiment_ids = [
        non_neural_baseline + "-" + config.rq + "-" + str(42)
        for non_neural_baseline in ("baselines-non-neural-bot", "baselines-non-neural-random")
    ]

    algos = [
        # ===============
        # DT experiments
        # ==============
        # Baselines
        # Dense
        "baseline-dt-bs-64-lr-0.00005-base-vit-dense", # not for RQ3
        "baseline-dt-bs-32-lr-0.000025-base-vit-dense", # RQ3 only
        "baseline-dt-bs-64-lr-0.00005-small-vit-dense", # RQ1_1 only
        "baseline-dt-bs-64-lr-0.00005-tiny-vit-dense", # RQ1_1 only
        "baseline-dt-bs-64-lr-0.00005-dense", # RQ1_1 only
        # With possible losses
        "baseline-dt-bs-64-lr-0.00005-base-vit-dense-rew-loss-mse", # not for RQ3
        "baseline-dt-bs-32-lr-0.000025-base-vit-dense-rew-loss-mse", # RQ3 only
        "baseline-dt-bs-32-lr-0.000025-base-vit-dense-rew-loss-mse-tanh", # RQ3 only
        "baseline-dt-bs-64-lr-0.00005-base-vit-dense-rew-loss-two-hot", # not for RQ3
        # With bot episodes only
        "baseline-dt-bs-64-lr-0.00005-base-vit-dense-only-bot", # not for RQ3
        "baseline-dt-bs-32-lr-0.000025-base-vit-dense-only-bot", # RQ3 only
        # GPT2 backbone
        "baseline-dt-bs-64-lr-0.00005-dense-gpt2-backbone", # RQ1_1 only
        # # Sparse
        "baseline-dt-bs-64-lr-0.00005-base-vit-sparse", # not for RQ3
        # Suboptimal data only
        "baseline-dt-bs-64-lr-0.00005-base-vit-dense-no-bot",
        # ----------
        # Variants
        # Dense
        "variant-dt-bs-64-lr-0.00005-base-vit-dense", # not for RQ3
        "variant-dt-bs-32-lr-0.000025-base-vit-dense", # RQ3 only
        "variant-dt-bs-64-lr-0.00005-small-vit-dense", # RQ1_1 only
        "variant-dt-bs-64-lr-0.00005-tiny-vit-dense", # RQ1_1 only
        "variant-dt-bs-64-lr-0.00005-dense", # RQ1_1 only
        # With possible losses
        "variant-dt-bs-64-lr-0.00005-base-vit-dense-feedb-loss-mse", # not for RQ3
        "variant-dt-bs-32-lr-0.000025-base-vit-dense-feedb-loss-mse", # RQ3 only
        "variant-dt-bs-64-lr-0.00005-base-vit-dense-feedb-loss-cosine", # not for RQ2B and RQ3
        # With instructions instead of feedback
        "variant-dt-bs-64-lr-0.00005-base-vit-dense-instrs", # not for RQ2B and RQ3
        # With bot episodes only
        "variant-dt-bs-64-lr-0.00005-base-vit-dense-only-bot", # not for RQ3
        "variant-dt-bs-32-lr-0.000025-base-vit-dense-only-bot", # RQ3 only
        # GPT2 backbone
        "variant-dt-bs-64-lr-0.00005-dense-gpt2-backbone", # RQ1_1 only
        # Sparse
        "variant-dt-bs-64-lr-0.00005-base-vit-sparse", # not for RQ3
        # Suboptimal data only
        "variant-dt-bs-64-lr-0.00005-base-vit-dense-no-bot",
        # ===============
        # IL experiments
        # ==============
        # Baselines
        "baseline-bc-bs-32-lr-0.00001-base-vit",
        "baseline-bc-bs-32-lr-0.00001-small-vit", # RQ1_1 only
        "baseline-bc-bs-32-lr-0.00001-tiny-vit", # RQ1_1 only
        "baseline-bc-bs-32-lr-0.00001", # RQ1_1 only
        # Bot episodes only
        "baseline-bc-bs-32-lr-0.00001-base-vit-only-bot",
        # With possible losses
        "baseline-bc-bs-32-lr-0.00001-base-vit-img-loss-cosine",
        "baseline-bc-bs-32-lr-0.00001-base-vit-img-loss-mse", # not for RQ3
        "baseline-bc-bs-32-lr-0.00001-base-vit-only-bot-img-loss-cosine", # RQ1_1 only
        # Mission repeated at every step
        "baseline-bc-bs-32-lr-0.00001-base-vit-rep-mission", # RQ1_1 only
        # GPT2 backbone
        "baseline-bc-bs-32-lr-0.00001-gpt2-backbone", # RQ1_1 only
        "baseline-bc-bs-32-lr-0.00001-gpt2-backbone-only-bot", # RQ1_1 only
        # Suboptimal data only
        "baseline-bc-bs-32-lr-0.00001-base-vit-no-bot",
        # ---------
        # Variants
        # Model sizes
        "variant-bc-bs-32-lr-0.000025-base-vit",
        "variant-bc-bs-32-lr-0.000025-small-vit", # RQ1_1 only
        "variant-bc-bs-32-lr-0.000025-tiny-vit", # RQ1_1 only
        "variant-bc-bs-32-lr-0.000025", # RQ1_1 only
        # With possible losses
        "variant-bc-bs-32-lr-0.000025-base-vit-feedb-loss-mse",
        "variant-bc-bs-32-lr-0.000025-base-vit-feedb-loss-cosine", # not for RQ2B and RQ3
        # Instructions instead of feedback
        "variant-bc-bs-32-lr-0.000025-base-vit-instrs", # not for RQ2B and RQ3
        # Bot episodes only
        "variant-bc-bs-32-lr-0.000025-base-vit-only-bot",
        # GPT2 backbone
        "variant-bc-bs-32-lr-0.000025-gpt2-backbone", # RQ1_1 only
        # Suboptimal data only
        "variant-bc-bs-32-lr-0.000025-base-vit-no-bot",
    ]

    seeds = [settings.global_seed + i for i in range(5)]

    for algo in algos:
        for seed in seeds:
            experiment_id = f"{algo}-{seed}" if config.rq in algo else f"{algo}-{config.rq}-{seed}"
            experiment_ids.append(experiment_id)

    results_table_version = "latest"
    custom_suffix = None

    results_types = ["results"]

    additional_results_types = [
        "results-strict", # not for RQ3
        "results-sticky-action-perturbed", # not for RQ3
        "results-no-feedback", # not for RQ3
        "results-random-feedback-english-0.5-prob", # not for RQ3
    ]
    if "rq_3" not in config.rq.lower():
        results_types.extend(additional_results_types)

    additional_results_types_2 = [
        "results-random-feedback-english", # only for RQ_1_1
        "results-random-feedback-lorem", # only for RQ_1_1
    ]
    if "rq_1_1" in config.rq.lower():
        results_types.extend(additional_results_types_2)

    for results_type in results_types:
        load_analyse_save_results_data(
            results_type, config.rq, experiment_ids, results_table_version, custom_suffix
        )


def try_get_artifact_with_fallback(wandb_run, experiment_id: str, results_type: str, results_table_version: str):
    """Try to get artifact with both naming conventions"""
    results_type_no_special_chars = (
        results_type.replace("-", "").replace(".", "").replace("\\", "")
    )

    # Handle non-neural baselines differently
    if "non-neural-bot" in experiment_id:
        artifact_name = f"run-{experiment_id}-results:latest"
        try:
            artifact = wandb_run.use_artifact(artifact_name, type="run_table")
            loguru.logger.info(f"Found artifact using standard convention: {artifact_name}")
            return artifact, "results"
        except Exception as e:
            loguru.logger.error(f"Failed to get artifact {artifact_name}: {e}")
            return None, None

    # Parse experiment_id for neural models
    if "-RQ_" not in experiment_id:
        # This shouldn't happen with properly formatted experiment_ids
        artifact_name = f"run-{experiment_id}-{results_type_no_special_chars}:{results_table_version}"
        try:
            artifact = wandb_run.use_artifact(artifact_name, type="run_table")
            loguru.logger.info(f"Found artifact using standard convention: {artifact_name}")
            return artifact, results_type
        except Exception as e:
            loguru.logger.error(f"Failed to get artifact {artifact_name}: {e}")
            return None, None

    # Parse the experiment_id to extract components
    model_name, suffix = experiment_id.split("-RQ_")
    rq_n, seed = suffix.split("-")
    algo = model_name

    # Try new naming convention first (RQ in middle)
    wandb_experiment_id_new = construct_wandb_experiment_id_new_convention(algo, f"RQ_{rq_n}", int(seed))
    artifact_name_new = f"run-{wandb_experiment_id_new}-{results_type_no_special_chars}:{results_table_version}"
    try:
        artifact = wandb_run.use_artifact(artifact_name_new, type="run_table")
        loguru.logger.info(f"Found artifact using new convention: {artifact_name_new}")
        return artifact, results_type
    except Exception:
        pass  # Try old convention

    # Fallback to old naming convention (RQ at end)
    wandb_experiment_id_old = experiment_id
    artifact_name_old = f"run-{wandb_experiment_id_old}-{results_type_no_special_chars}:{results_table_version}"
    try:
        artifact = wandb_run.use_artifact(artifact_name_old, type="run_table")
        loguru.logger.info(f"Found artifact using old convention: {artifact_name_old}")
        return artifact, results_type
    except Exception as e:
        loguru.logger.error(f"Failed to get artifact with either convention. Tried:")
        loguru.logger.error(f"  New: {artifact_name_new}")
        loguru.logger.error(f"  Old: {artifact_name_old}")
        loguru.logger.error(f"  Final error: {e}")
        return None, None


def load_analyse_save_results_data(
    results_type: str,
    rq: RQ,
    experiment_ids: list[str],
    results_table_version: str,
    custom_suffix: str,
) -> None:
    wandb_run_name = results_type
    if rq is not None:
        wandb_run_name += f"-{rq}"

    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M")

    wandb_run = wandb.init(
        name=wandb_run_name,
        id=wandb_run_name + f"-{timestamp}",
        project=settings.wandb_project,
    )
    wandb_run = cast(wandb.sdk.wandb_run.Run, wandb_run)
    results_dfs = []

    for experiment_id in experiment_ids:
        if "feedback" in results_type and not (
            "variant" in experiment_id or "non-neural-bot" in experiment_id
        ):
            continue
        if results_type != "results" and "non-neural-random" in experiment_id:
            continue
        if results_type != "results" and "base" not in experiment_id:
            continue

        try:
            loguru.logger.info(f"Trying to get table '{results_type}' for wandb_run ID: {experiment_id}")

            artifact, table_name = try_get_artifact_with_fallback(
                wandb_run, experiment_id, results_type, results_table_version
            )

            if artifact is None or table_name is None:
                continue

            table = artifact.get(table_name)
            assert table is not None
            loguru.logger.info(f"Got table '{table_name}' for wandb_run ID: {experiment_id}")

        except Exception as e:
            loguru.logger.error(f"Failed to get table {results_type} for wandb_run ID: {experiment_id}: {e}")
            continue

        results_data = {col: table.get_column(col) for col in table.columns if col not in ["language_feedback", "instructions"]}
        results_df = pd.DataFrame(results_data)

        results_df["results_type"] = table_name

        print(f"EXPERIMENT ID: {experiment_id}")
        model_type = experiment_id.split("-")[0].rstrip("s")
        print(f"Model type: {model_type}")
        results_df["model_type"] = model_type
        k_info = re.findall(r"(\d+)k", experiment_id)
        if "non-neural" not in experiment_id and not rq in experiment_id and not k_info:
            algo = experiment_id.split("-")[1]
        elif rq in experiment_id:
            algo = experiment_id.split("-")[2]
        else:
            algo = experiment_id.split("-")[3]
        results_df["algo"] = algo
        print(f"Algo: {algo}")
        return_type = "dense" if "dense" in experiment_id else ("sparse" if "dt" in algo else None)
        results_df["return_type"] = return_type
        print(f"Return type: {return_type}")
        model_seed = experiment_id.split("-")[-1]
        results_df["model_seed"] = model_seed
        print(f"Model seed: {model_seed}")
        if "tiny-vit" in experiment_id:
            model_size = "1-tiny-vit"
        elif "small-vit" in experiment_id:
            model_size = "2-small-vit"
        elif "base-vit" in experiment_id:
            model_size = "3-base-vit"
        elif "non-neural" not in experiment_id:
            model_size = "0-default-size"
        else:
            model_size = None
        results_df["model_size"] = model_size
        print(f"Model size: {model_size}")

        if k_info:
            try:
                dataset_size = int(k_info[0]) * 1000
            except IndexError as e:
                print(f"error: {e} for {k_info}")
                continue
        else:
            dataset_size = 4000
        results_df["dataset_size"] = dataset_size
        print(f"Dataset size: {dataset_size}")
        model_name_components = [model_type, algo, model_size]
        if "gpt2" in experiment_id:
            model_name_components.append("gpt2-backbone")
        if return_type is not None:
            model_name_components.append(return_type)
        if "feedb-loss" in experiment_id:
            model_name_components.append("with-feedback-loss")
            if "cosine" in experiment_id:
                model_name_components.append("cosine")
            else:
                model_name_components.append("mse")
        if "img-loss" in experiment_id:
            model_name_components.append("with-image-loss")
            if "cosine" in experiment_id:
                model_name_components.append("cosine")
            else:
                model_name_components.append("mse")
        if "rew-loss" in experiment_id:
            model_name_components.append("with-reward-loss")
            if "two-hot" in experiment_id:
                model_name_components.append("two-hot")
            else:
                loss_type = "mse"
                if "tanh" in experiment_id:
                    loss_type += "-tanh"
                model_name_components.append(loss_type)
        if "instrs" in experiment_id:
            model_name_components.append("with-instrs")
        if "mission" in experiment_id:
            model_name_components.append("rep-mission")
        if "only-bot" in experiment_id:
            model_name_components.append("only-bot")
        if "no-bot" in experiment_id:
            model_name_components.append("no-bot")
        if custom_suffix and "non-neural-bot" not in experiment_id:
            model_name_components.append(custom_suffix)
        model_name = "-".join([component for component in model_name_components if component])
        results_df["model_name"] = model_name
        print(f"Model name: {model_name}")

        results_df["original_model_name"] = experiment_id

        # * We need to distinguish from episodes that were terminated due to the agent violating the 'strict' success criteria as the verifier returns the terminated flag for this too when using the strict evaluation setting
        results_df["successful"] = results_df.apply(
            lambda x: int(x["terminated"] and x["reward"] > 0), axis=1
        )

        results_df["step_count_ex_wandb_truncated"] = results_df.apply(
            lambda x: ""
            if (x["step_count"] == 33 and "PutNext" not in x["env_spec"])
            or (x["step_count"] == 65 and "PutNext" in x["env_spec"])
            else x["step_count"],
            axis=1,
        )

        results_df["part_successful"] = results_df.apply(
            lambda x: int(x["successful"] == 0 and x["subgoal_success_rel"] > 0), axis=1
        )

        results_df["timestamp"] = timestamp
        if "non-neural-bot" in experiment_id:
            bot_df = results_df.copy()
        results_df["percentage_of_oracle_path"] = results_df.apply(
            lambda x: x["step_count"]
            / bot_df.loc[
                (bot_df["env_spec"] == x["env_spec"]) & (bot_df["seed"] == x["seed"]), "step_count"
            ].sum()
            if x["successful"]
            else 0,
            axis=1,
        )

        if "non-neural-bot" not in experiment_id:
            results_dfs.append(results_df)
            loguru.logger.info(f"Added data for {results_type} for wandb_run {experiment_id}")

            # Determine the correct artifact path for cleanup
            if "-RQ_" in experiment_id:
                model_name, suffix = experiment_id.split("-RQ_")
                rq_n, seed = suffix.split("-")
                algo = model_name
                wandb_experiment_id_new = construct_wandb_experiment_id_new_convention(algo, f"RQ_{rq_n}", int(seed))

                # Try to delete using new convention first, then old
                results_type_no_special_chars = results_type.replace("-", "").replace(".", "").replace("\\", "")
                cleanup_paths = [
                    Path(settings.wandb_artifact_dir, f"run-{wandb_experiment_id_new}-{results_type_no_special_chars}:{results_table_version}/media"),
                    Path(settings.wandb_artifact_dir, f"run-{experiment_id}-{results_type_no_special_chars}:{results_table_version}/media")
                ]

                for cleanup_path in cleanup_paths:
                    if cleanup_path.exists():
                        delete_directory(cleanup_path)
                        loguru.logger.info(f"Deleted locally saved media files at {cleanup_path}")
                        break
            else:
                results_type_no_special_chars = results_type.replace("-", "").replace(".", "").replace("\\", "")
                cleanup_path = Path(settings.wandb_artifact_dir, f"run-{experiment_id}-{results_type_no_special_chars}:{results_table_version}/media")
                if cleanup_path.exists():
                    delete_directory(cleanup_path)
                    loguru.logger.info(f"Deleted locally saved media files at {cleanup_path}")

    all_data_df = pd.concat(results_dfs)
    all_data_df.to_csv(f"{rq}_{results_type}_{timestamp}.csv", index=False)
    loguru.logger.info(
        f"Data for {len(experiment_ids)} experiments saved to {results_type}_{timestamp}.csv"
    )


if __name__ == "__main__":
    st = time.time()
    compile_results()
    et = time.time()
    loguru.logger.info(
        f"Loading, analysing and saving results data took {time.strftime('%H:%M:%S', time.gmtime(et-st))}."
    )
