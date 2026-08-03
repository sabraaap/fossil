import time

import hydra
import loguru
import wandb
from dotenv import load_dotenv
from lightning import seed_everything
from omegaconf import DictConfig

from src.config_datamodels.eval_model import NonNeuralEvalModelConfig
from src.evaluation import (
    run_interactive_evaluation_non_neural_baselines,
)
from src.settings import settings
from src.utils import (
    maybe_convert_str_None,
)

load_dotenv()


@hydra.main(
    version_base=None,
    config_path="../../config/hydra",
    config_name="transformer_config",
)
def eval_model(cfg: DictConfig) -> None:
    cfg = maybe_convert_str_None(cfg)
    config = NonNeuralEvalModelConfig(
        **cfg.data,
        **cfg.model,
        **cfg.evaluation,
    )

    for policy_type in ["random", "bot"]:
        wandb_run_name = f"baselines-non-neural-{policy_type}"
        if config.rq is not None:
            wandb_run_name += f"-{config.rq}"

        for i in range(5):
            if i > 0 and policy_type == "bot":
                break

            seed_everything(settings.global_seed + i, workers=True)

            wandb_run_id = wandb_run_name + f"-{settings.global_seed + i}"

            run = wandb.init(
                id=wandb_run_id,
                name=wandb_run_name,
                project=settings.wandb_project,
                resume="allow",
            )
            assert run, "Run not found."

            results_table = run_interactive_evaluation_non_neural_baselines(
                policy_type,
                config.rq,
                config.env_spec,
                config.num_train_seeds,
                config.num_test_seeds,
                config,
            )

            run.log({"results": results_table})

            wandb.finish()


if __name__ == "__main__":
    st = time.time()
    eval_model()
    et = time.time()
    loguru.logger.info(
        f"It took {time.strftime('%H:%M:%S', time.gmtime(et-st))} for the non-neural baselines to be evaluated and results to be uploaded to W&B."
    )
