import os
from pathlib import Path
import shutil
from huggingface_hub import HfApi, errors
import hydra
from lightning import seed_everything
import loguru
from requests import HTTPError
import wandb
from dotenv import load_dotenv
from src.config_datamodels.eval_model import TransformerEvalModelConfig
from src.io import delete_directory
from src.settings import settings
from src.type_aliases import RQ
from src.utils import api_call_with_retry, maybe_convert_str_None

load_dotenv()

HF_ERRORS =  (
    errors.BadRequestError,
    errors.EntryNotFoundError,
    errors.GatedRepoError,
    errors.HfHubHTTPError,
    errors.RepositoryNotFoundError,
)

RQ_LOOKUP = {
    "1_1": "compositionality_in_instructions/systematicity_color_shape",
    "1_2": "compositionality_in_instructions/productivity_color",
    "2a": "compositionality_in_instructions/productivity_location",
    "2b": "compositionality_in_instructions/productivity_systematicity_sequence",
    "3": "compositionality_in_environment"
}

def maybe_create_hf_repo():
    try:
        hf_api.repo_info(repo_id=hf_repo_id)
    except HTTPError:
        hf_api.create_repo(
            repo_id=hf_repo_id,
            token=settings.hf_token,
        )
        loguru.logger.info(f"Repository {hf_repo_id} already exists")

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
def make_results_public(cfg) -> None:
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
        "baseline-bc-bs-32-lr-0.00001-base-vit-only-bot-img-loss-cosine" # RQ1_1 only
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

    results_types = ["results"]
    additional_results_types = [
        "results-strict", # not for RQ3
        "results-sticky-action-perturbed", # not for RQ3
        "results-no-feedback", # not for RQ3
        "results-random-feedback-english-0.5-prob", # not for RQ3
    ]

    if config.rq.lower() != "rq_3":
        results_types.extend(additional_results_types)

    additional_results_types_2 = [
        "results-random-feedback-english", # only for RQ_1_1
        "results-random-feedback-lorem", # only for RQ_1_1
    ]
    if config.rq.lower() == "rq_1_1":
        results_types.extend(additional_results_types_2)

    seeds = [settings.global_seed + i for i in range(5)]

    experiment_ids = [f"{algo}-{config.rq}-{seed}" for algo in algos for seed in seeds]

    for results_type in results_types:
        for id in experiment_ids:
            if not results_exists_on_hf(id, results_type) and wandb_results_exists(id, results_type):
                if not wandb_results_already_downloaded(id, results_type):
                    loguru.logger.info(f">>> Downloading {results_type} for {id} from WandB...")
                    download_wandb_results(id, results_type)
                    loguru.logger.info(f">>> Zipping {results_type} media for {id} from WandB...")
                    zip_media(id, results_type)
                else:
                    loguru.logger.info(f"{results_type} for {id} already downloaded from WandB")
                loguru.logger.info(f">>> Uploading {results_type} for {id} to HF...")
                upload_results_to_hf(id, results_type)
            elif results_exists_on_hf(id, results_type):
                loguru.logger.info(f"{results_type} for {id} already uploaded to HF")

def results_exists_on_hf(experiment_id: str, results_type: str) -> bool:
    files = api_call_with_retry(
            lambda: hf_api.list_repo_files(repo_id=hf_repo_id)
        )
    results_path = results_path_from_experiment_id(experiment_id, results_type)
    results_table_path = Path(results_path, "results.table.json")
    if str(results_table_path) in files:
        return True
    return False

def wandb_results_exists(experiment_id: str, results_type: str) -> bool:
    # Parse the experiment_id to extract components
    model_name, suffix = experiment_id.split("-RQ_")
    rq_n, seed = suffix.split("-")
    algo = model_name

    # Try new naming convention first (RQ in middle)
    wandb_experiment_id_new = construct_wandb_experiment_id_new_convention(algo, f"RQ_{rq_n}", int(seed))
    results_name_new = f"run-{wandb_experiment_id_new}-{results_type}:latest"
    try:
        wandb_api.artifact(f"{settings.wandb_username}/{settings.wandb_project}/{results_name_new}")
        loguru.logger.info(f"Found {results_type} using new convention: {wandb_experiment_id_new}")
        return True
    except Exception:
        pass  # Try old convention

    # Fallback to old naming convention (RQ at end)
    wandb_experiment_id_old = experiment_id
    results_name_old = f"run-{wandb_experiment_id_old}-{results_type}:latest"
    try:
        wandb_api.artifact(f"{settings.wandb_username}/{settings.wandb_project}/{results_name_old}")
        loguru.logger.info(f"Found {results_type} using old convention: {wandb_experiment_id_old}")
        return True
    except Exception as e:
        loguru.logger.warning(f"Got error {e}")
        loguru.logger.warning(f"{results_type} not found with either convention. Tried:")
        loguru.logger.warning(f"  New: {settings.wandb_username}/{settings.wandb_project}/{results_name_new}")
        loguru.logger.warning(f"  Old: {settings.wandb_username}/{settings.wandb_project}/{results_name_old}")
        return False

def wandb_results_already_downloaded(experiment_id: str, results_type: str) -> bool:
    results_path = results_path_from_experiment_id(experiment_id, results_type, include_root=True)
    return Path(results_path, "results.table.json").exists() and Path(results_path, "media.zip").exists()

def download_wandb_results(experiment_id: str, results_type: str) -> None:
    # Parse the experiment_id to extract components
    model_name, suffix = experiment_id.split("-RQ_")
    rq_n, seed = suffix.split("-")
    algo = model_name

    # Try new naming convention first (RQ in middle)
    wandb_experiment_id_new = construct_wandb_experiment_id_new_convention(algo, f"RQ_{rq_n}", int(seed))
    results_name_new = f"run-{wandb_experiment_id_new}-{results_type}:latest"
    try:
        results_artifact = wandb_api.artifact(f"{settings.wandb_username}/{settings.wandb_project}/{results_name_new}")
        results_artifact.download(root=results_path_from_experiment_id(experiment_id, results_type, include_root=True), skip_cache=True)
        loguru.logger.info(f"Downloaded {results_type} using new convention: {wandb_experiment_id_new}")
        return
    except Exception:
        pass  # Try old convention

    # Fallback to old naming convention (RQ at end)
    wandb_experiment_id_old = experiment_id
    results_name_old = f"run-{wandb_experiment_id_old}-{results_type}:latest"
    try:
        results_artifact = wandb_api.artifact(f"{settings.wandb_username}/{settings.wandb_project}/{results_name_old}")
        results_artifact.download(root=results_path_from_experiment_id(experiment_id, results_type, include_root=True), skip_cache=True)
        loguru.logger.info(f"Downloaded {results_type} using old convention: {wandb_experiment_id_old}")
        return
    except Exception as e:
        loguru.logger.error(f"Failed to download {results_type} with either convention: {e}")
        raise

def zip_media(experiment_id: str, results_type: str) -> None:
    local_path = results_path_from_experiment_id(experiment_id, results_type, include_root=True)
    media_path = Path(local_path, "media")
    zip_path = Path("media.zip")
    if zip_path.exists():
        zip_path.unlink(missing_ok=True)
        loguru.logger.info(f"Deleted media.zip for {experiment_id}")
    _ = shutil.make_archive(media_path, "zip", local_path, "media")
    delete_directory(media_path)

def upload_results_to_hf(experiment_id: str, results_type: str) -> None:
    try:
        local_path = results_path_from_experiment_id(experiment_id, results_type, include_root=True)
        hf_path = results_path_from_experiment_id(experiment_id, results_type)
        api_call_with_retry(
            lambda: hf_api.upload_folder(
                folder_path=str(local_path),
                path_in_repo=str(hf_path),
                repo_id=hf_repo_id,
                token=settings.hf_token,
                create_pr=False
            )
        )

        delete_directory(local_path)

    except HF_ERRORS as e:
        loguru.logger.error(f"OOOPS! GOT HF ERROR {e} FOR {experiment_id}")

def results_path_from_experiment_id(experiment_id: str, results_type: str, include_root: bool = False) -> Path:
    model_name, suffix = experiment_id.split("-RQ_")
    rq_n, seed = suffix.split("-")
    rq_name = RQ_LOOKUP[rq_n.lower()]
    path_elements = [rq_name, model_name, seed, results_type]
    if include_root:
        path_elements.insert(0, str(settings.wandb_artifact_dir))
    return Path(*path_elements)

if __name__ == "__main__":
    hf_api = HfApi()
    hf_repo_id = f"{settings.hf_username}/fossil"
    maybe_create_hf_repo()

    wandb.login(key=settings.wandb_api_key)
    wandb_api = wandb.Api()
    wandb_results_root = Path(settings.wandb_artifact_dir)
    wandb_results_root.mkdir(parents=True, exist_ok=True)

    make_results_public()
