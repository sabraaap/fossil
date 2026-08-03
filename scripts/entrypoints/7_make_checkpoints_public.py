from pathlib import Path
from huggingface_hub import HfApi, errors
import hydra
from lightning import seed_everything
import loguru
from requests import HTTPError
from safetensors.torch import save_model
from sympy import Id
import torch
import wandb
from dotenv import load_dotenv
from src.config_datamodels.eval_model import TransformerEvalModelConfig
from src.io import delete_directory
from src.settings import settings
from src.type_aliases import RQ
from src.utils import maybe_convert_str_None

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
def make_checkpoints_public(cfg) -> None:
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

    seeds = [settings.global_seed + i for i in range(5)]

    experiment_ids = [f"{algo}-{config.rq}-{seed}" for algo in algos for seed in seeds]

    for id in experiment_ids:
       if not (checkpoint_exists_on_hf(id, safetensors=True) and checkpoint_exists_on_hf(id)) and wandb_checkpoint_exists(id):
            if not wandb_checkpoint_already_downloaded(id):
                loguru.logger.info(f">>> Downloading checkpoint for {id} from WandB...")
                download_wandb_checkpoint(id)
            else:
                loguru.logger.info(f"Checkpoint for {id} already downloaded from WandB")
            if not wandb_checkpoint_already_converted_to_safetensor(id):
                loguru.logger.info(f">>> Converting checkpoint for {id} to safetensors...")
                convert_to_safetensor(id)
            else:
                loguru.logger.info(f"Checkpoint for {id} already converted to safetensors")
            if not checkpoint_exists_on_hf(id, safetensors=True):
                loguru.logger.info(f">>> Uploading checkpoint (safetensors) for {id} to HF...")
                upload_checkpoint_to_hf(id, safetensors=True)
            else:
                loguru.logger.info(f"Checkpoint (safetensors) for {id} already uploaded to HF")
            if not checkpoint_exists_on_hf(id):
                loguru.logger.info(f">>> Uploading checkpoint for {id} to HF...")
                upload_checkpoint_to_hf(id)
            else:
                loguru.logger.info(f"Checkpoint for {id} already uploaded to HF")

def checkpoint_exists_on_hf(experiment_id: str, safetensors: bool = False) -> bool:
    files = hf_api.list_repo_files(repo_id=hf_repo_id)
    checkpoint_path = checkpoint_path_from_experiment_id(experiment_id, include_file=True)
    if safetensors:
        checkpoint_path = checkpoint_path.with_suffix(".safetensors")
    if str(checkpoint_path) in files:
        return True
    return False

def wandb_checkpoint_exists(experiment_id: str) -> bool:
    # Parse the experiment_id to extract components
    model_name, suffix = experiment_id.split("-RQ_")
    rq_n, seed = suffix.split("-")
    algo = model_name

    # Try new naming convention first (RQ in middle)
    wandb_experiment_id_new = construct_wandb_experiment_id_new_convention(algo, f"RQ_{rq_n}", int(seed))
    try:
        wandb_api.artifact(f"{settings.wandb_username}/{settings.wandb_project}/model-{wandb_experiment_id_new}:best")
        loguru.logger.info(f"Found checkpoint using new convention: {wandb_experiment_id_new}")
        return True
    except Exception:
        pass  # Try old convention

    # Fallback to old naming convention (RQ at end)
    wandb_experiment_id_old = experiment_id
    try:
        wandb_api.artifact(f"{settings.wandb_username}/{settings.wandb_project}/model-{wandb_experiment_id_old}:best")
        loguru.logger.info(f"Found checkpoint using old convention: {wandb_experiment_id_old}")
        return True
    except Exception as e:
        loguru.logger.warning(f"Got error {e}")
        loguru.logger.warning(f"Checkpoint not found with either convention. Tried:")
        loguru.logger.warning(f"  New: {settings.wandb_username}/{settings.wandb_project}/model-{wandb_experiment_id_new}:best")
        loguru.logger.warning(f"  Old: {settings.wandb_username}/{settings.wandb_project}/model-{wandb_experiment_id_old}:best")
        return False

def download_wandb_checkpoint(experiment_id: str) -> None:
    # Parse the experiment_id to extract components
    model_name, suffix = experiment_id.split("-RQ_")
    rq_n, seed = suffix.split("-")
    algo = model_name

    # Try new naming convention first (RQ in middle)
    wandb_experiment_id_new = construct_wandb_experiment_id_new_convention(algo, f"RQ_{rq_n}", int(seed))
    try:
        best_model_artifact = wandb_api.artifact(f"{settings.wandb_username}/{settings.wandb_project}/model-{wandb_experiment_id_new}:best")
        best_model_artifact.download(root=checkpoint_path_from_experiment_id(experiment_id, include_root=True), skip_cache=True)
        loguru.logger.info(f"Downloaded checkpoint using new convention: {wandb_experiment_id_new}")
        return
    except Exception:
        pass  # Try old convention

    # Fallback to old naming convention (RQ at end)
    wandb_experiment_id_old = experiment_id
    try:
        best_model_artifact = wandb_api.artifact(f"{settings.wandb_username}/{settings.wandb_project}/model-{wandb_experiment_id_old}:best")
        best_model_artifact.download(root=checkpoint_path_from_experiment_id(experiment_id, include_root=True), skip_cache=True)
        loguru.logger.info(f"Downloaded checkpoint using old convention: {wandb_experiment_id_old}")
        return
    except Exception as e:
        loguru.logger.error(f"Failed to download checkpoint with either convention: {e}")
        raise

def wandb_checkpoint_already_downloaded(experiment_id: str) -> bool:
    return checkpoint_path_from_experiment_id(experiment_id, include_root=True, include_file=True).exists()

def wandb_checkpoint_already_converted_to_safetensor(experiment_id: str) -> bool:
    return checkpoint_path_from_experiment_id(experiment_id, include_root=True, include_file=True).with_suffix(".safetensors").exists()

def convert_to_safetensor(experiment_id: str) -> None:
    checkpoint_path = checkpoint_path_from_experiment_id(experiment_id, include_root=True, include_file=True)
    state_dict = torch.load(checkpoint_path, map_location="cpu")

    if "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]

    # Create dummy model and load state dict and save using save_model which handles shared weights
    class DummyModel(torch.nn.Module):
        def __init__(self, state_dict):
            super().__init__()
            # Register all tensors as parameters
            for key, tensor in state_dict.items():
                if key.startswith("model."):
                    clean_key = key[6:]
                else:
                    clean_key = key
                self.register_parameter(clean_key.replace(".", "_"), torch.nn.Parameter(tensor))

    model = DummyModel(state_dict)

    safetensors_path = checkpoint_path.with_suffix(".safetensors")

    save_model(model, safetensors_path)

def upload_checkpoint_to_hf(experiment_id: str, safetensors: bool = False) -> None:
    try:
        local_path = checkpoint_path_from_experiment_id(experiment_id, include_root=True, include_file=True)
        hf_path = checkpoint_path_from_experiment_id(experiment_id, include_file=True)

        if safetensors:
            local_path = local_path.with_suffix(".safetensors")
            hf_path = hf_path.with_suffix(".safetensors")

        hf_api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=str(hf_path),
            repo_id=hf_repo_id,
            token=settings.hf_token,
            create_pr=False
        )

        loguru.logger.info(f">>> Deleting checkpoint for {experiment_id}{' (safetensors)' if safetensors else ''}...")
        delete_directory(local_path)

    except HF_ERRORS as e:
        loguru.logger.error(f"OOOPS! GOT HF ERROR {e} FOR {experiment_id}")

def checkpoint_path_from_experiment_id(experiment_id: str, include_root: bool = False, include_file: bool = False) -> Path:
    model_name, suffix = experiment_id.split("-RQ_")
    rq_n, seed = suffix.split("-")
    rq_name = RQ_LOOKUP[rq_n.lower()]
    path_elements = [rq_name, model_name, seed, "best"]
    if include_root:
        path_elements.insert(0, str(settings.wandb_checkpoint_dir))
    if include_file:
        path_elements.append("model.ckpt")
    return Path(*path_elements)

if __name__ == "__main__":
    hf_api = HfApi()
    hf_repo_id = f"{settings.hf_username}/fossil"
    maybe_create_hf_repo()

    wandb.login(key=settings.wandb_api_key)
    wandb_api = wandb.Api()
    wandb_checkpoint_root = Path(settings.wandb_checkpoint_dir)
    wandb_checkpoint_root.mkdir(parents=True, exist_ok=True)

    make_checkpoints_public()
