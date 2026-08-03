from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from loguru import logger
from scipy.stats import chi2_contingency, kruskal, mannwhitneyu, ttest_rel

from src.settings import settings

load_dotenv()

timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M")
logger.add(f"stats_logs_{timestamp}.txt", rotation="10 MB", retention="10 days", level="DEBUG")


def log_p_values(p_values) -> None:
    if any(p_value < 0.05 for p_value in p_values):
        logger.info(
            "STATISTICALLY SIGNIFICANT difference between results for the different seeds."
        )
    else:
        logger.info(
            "NO STATISTICALLY SIGNIFICANT difference between results for the different seeds."
        )


def ttest(results: list[list]) -> None:
    _, p_value = ttest_rel(*results)
    log_p_values([p_value])


# * Use this for comparing between 3 or more groups
def kruskal_continuous(results: list[list]) -> bool:
    _, p_value = kruskal(*results)
    log_p_values([p_value])
    return p_value < 0.05


# * Use this for comparing between 2 groups
def mannwhitneyu_continuous(results: list[list]) -> bool:
    _, p_value = mannwhitneyu(*results, alternative="two-sided")
    log_p_values([p_value])
    return p_value < 0.05


def chi2_categorical(results: list[list]) -> bool:
    all_categories = {item for sublist in results for item in sublist}
    counts = [Counter(sublist) for sublist in results]
    contingency_table = pd.DataFrame(
        [{cat: count.get(cat, 0) for cat in all_categories} for count in counts]
    )
    contingency_table.index = [f"List {i+1}" for i in range(len(results))]
    _, p_value, _, _ = chi2_contingency(contingency_table)
    log_p_values([p_value])
    return p_value < 0.05


def analyse_results_data() -> None:
    results_df = pd.read_csv(f"{settings.project_dir}/all_results.csv")
    overview_dict = {
        "seeds_not_statistically_significantly_different": {
            "rewards": [],
            "success": [],
            "subgoal_success": [],
        },
        "seeds_statistically_significantly_different": {
            "rewards": [],
            "success": [],
            "subgoal_success": [],
        },
        "models_not_statistically_significantly_different": {
            "rewards": [],
            "success": [],
            "subgoal_success": [],
        },
        "models_statistically_significantly_different": {
            "rewards": [],
            "success": [],
            "subgoal_success": [],
        },
    }
    results_dict = {}
    seed_level_significance_dict = {}
    for eval_type in results_df["eval_type"].unique():
        results_dict[eval_type] = {}
        eval_type_df = results_df[results_df["eval_type"] == eval_type]
        for env_spec in eval_type_df["env_spec"].unique():
            results_dict[eval_type][env_spec] = {}
            env_spec_df = eval_type_df[eval_type_df["env_spec"] == env_spec]
            for model_name in env_spec_df["model_name"].unique():
                if model_name not in seed_level_significance_dict:
                    seed_level_significance_dict[model_name] = {}
                seed_level_significance_dict[model_name][f"{eval_type} >> {env_spec}"] = {}
                rewards_per_seed = []
                success_per_seed = []
                subgoal_successes_per_seed = []
                model_name_df = env_spec_df[env_spec_df["model_name"] == model_name]
                for model_seed in model_name_df["model_seed"].unique():
                    current_setting_results = results_df[
                        (results_df["model_name"] == model_name)
                        & (results_df["model_seed"] == model_seed)
                    ]
                    rewards_per_seed.append(current_setting_results["reward"].values)
                    success_per_seed.append(
                        current_setting_results["terminated"].values.astype(int)
                    )
                    subgoal_successes_per_seed.append(
                        current_setting_results["subgoal_success_rel"].values
                    )
                results_dict[eval_type][env_spec][model_name] = {
                    "rewards": np.concatenate(rewards_per_seed),
                    "success": np.concatenate(success_per_seed),
                    "subgoal_success": np.concatenate(subgoal_successes_per_seed),
                }

                logger.info(
                    f"**** Comparing model seeds for model {model_name} for {eval_type} >> {env_spec} ****"
                )

                logger.info("Analysing statistical difference between rewards")
                rewards_significant = kruskal_continuous(rewards_per_seed)
                seed_level_significance_dict[model_name][f"{eval_type} >> {env_spec}"][
                    "rewards"
                ] = rewards_significant

                if rewards_significant:
                    overview_dict["seeds_statistically_significantly_different"]["rewards"].append(
                        (
                            model_name,
                            eval_type,
                            env_spec,
                        )
                    )
                else:
                    overview_dict["seeds_not_statistically_significantly_different"][
                        "rewards"
                    ].append(
                        (
                            model_name,
                            eval_type,
                            env_spec,
                        )
                    )

                # * Note we treat success as a categorical variable (0 or 1)
                logger.info("Analysing statistical difference between task successes")
                successes_significant = chi2_categorical(success_per_seed)
                seed_level_significance_dict[model_name][f"{eval_type} >> {env_spec}"][
                    "success"
                ] = successes_significant
                if successes_significant:
                    overview_dict["seeds_statistically_significantly_different"]["success"].append(
                        (
                            model_name,
                            eval_type,
                            env_spec,
                        )
                    )
                else:
                    overview_dict["seeds_not_statistically_significantly_different"][
                        "success"
                    ].append(
                        (
                            model_name,
                            eval_type,
                            env_spec,
                        )
                    )

                # * Note we treat subgoal success as a categorical variable (0, 0.25, 0.5, 0.75, 1)
                logger.info("Analysing statistical difference between subgoal successes")
                subgoal_successes_significant = chi2_categorical(subgoal_successes_per_seed)
                seed_level_significance_dict[model_name][f"{eval_type} >> {env_spec}"][
                    "subgoal_success"
                ] = subgoal_successes_significant
                if subgoal_successes_significant:
                    overview_dict["seeds_statistically_significantly_different"][
                        "subgoal_success"
                    ].append(
                        (
                            model_name,
                            eval_type,
                            env_spec,
                        )
                    )
                else:
                    overview_dict["seeds_not_statistically_significantly_different"][
                        "subgoal_success"
                    ].append(
                        (
                            model_name,
                            eval_type,
                            env_spec,
                        )
                    )
                logger.info("\n")

    logger.info("\n")
    logger.info("\n")

    seed_level_significance_df = pd.DataFrame.from_dict(
        {
            (i, j): seed_level_significance_dict[i][j]
            for i in seed_level_significance_dict
            for j in seed_level_significance_dict[i]
        },
        orient="index",
    )
    seed_level_significance_df.to_csv(
        f"{settings.project_dir}/seed_level_significance_{timestamp}.csv",
    )

    # * Now we compare the different models
    model_name_combinations = [
        (
            "variant-dt-small-vit-dense-64",
            "baseline-dt-small-vit-dense-64",
        ),
        (
            "variant-dt-base-vit-dense-64",
            "baseline-dt-base-vit-dense-64",
        ),
        (
            "variant-bc-small-vit-32",
            "baseline-bc-small-vit-32",
        ),
        (
            "baseline-dt-small-vit-dense-64",
            "variant-bc-small-vit-32",
        ),
        (
            "baseline-dt-small-vit-dense-64",
            "baseline-bc-small-vit-32",
        ),
        (
            "variant-bc-small-vit-32",
            "variant-bc-small-vit-with-feedback-loss-32",
        ),
        (
            "variant-dt-small-vit-dense-64",
            "variant-dt-small-vit-dense-with-feedback-loss-64",
        ),
        (
            "variant-bc-base-vit-32",
            "variant-bc-base-vit-with-feedback-loss-32",
        ),
        (
            "variant-dt-base-vit-dense-64",
            "variant-dt-base-vit-dense-with-feedback-loss-64",
        ),
    ]
    model_level_significance_dict = {}
    for combination in model_name_combinations:
        model_level_significance_dict[f"{combination[0]} <> {combination[1]}"] = {}
        for eval_type in results_df["eval_type"].unique():
            eval_type_df = results_df[results_df["eval_type"] == eval_type]
            for env_spec in eval_type_df["env_spec"].unique():
                if (
                    f"{eval_type} > {env_spec}"
                    not in model_level_significance_dict[f"{combination[0]} <> {combination[1]}"]
                ):
                    model_level_significance_dict[f"{combination[0]} <> {combination[1]}"][
                        f"{eval_type} >> {env_spec}"
                    ] = {}
                rewards1 = results_dict[eval_type][env_spec][combination[0]]["rewards"]
                rewards2 = results_dict[eval_type][env_spec][combination[1]]["rewards"]
                logger.info(
                    f"==== Comparing between models for {combination[0]} and {combination[1]} for {eval_type} >> {env_spec} ===="
                )
                logger.info("Analysing statistical difference between rewards")
                rewards_significant = mannwhitneyu_continuous([rewards1, rewards2])
                model_level_significance_dict[f"{combination[0]} <> {combination[1]}"][
                    f"{eval_type} >> {env_spec}"
                ]["rewards"] = rewards_significant
                if rewards_significant:
                    overview_dict["models_statistically_significantly_different"][
                        "rewards"
                    ].append(
                        (
                            f"{combination[0]} <> {combination[1]}",
                            eval_type,
                            env_spec,
                        )
                    )
                else:
                    overview_dict["models_not_statistically_significantly_different"][
                        "rewards"
                    ].append(
                        (
                            f"{combination[0]} <> {combination[1]}",
                            eval_type,
                            env_spec,
                        )
                    )

                success1 = results_dict[eval_type][env_spec][combination[0]]["success"]
                success2 = results_dict[eval_type][env_spec][combination[1]]["success"]
                logger.info("Analysing statistical difference between task successes")
                successes_significant = chi2_categorical([success1, success2])
                model_level_significance_dict[f"{combination[0]} <> {combination[1]}"][
                    f"{eval_type} >> {env_spec}"
                ]["success"] = successes_significant
                if successes_significant:
                    overview_dict["models_statistically_significantly_different"][
                        "success"
                    ].append(
                        (
                            f"{combination[0]} <> {combination[1]}",
                            eval_type,
                            env_spec,
                        )
                    )
                else:
                    overview_dict["models_not_statistically_significantly_different"][
                        "success"
                    ].append(
                        (
                            f"{combination[0]} <> {combination[1]}",
                            eval_type,
                            env_spec,
                        )
                    )

                subgoal_success1 = results_dict[eval_type][env_spec][combination[0]][
                    "subgoal_success"
                ]
                subgoal_success2 = results_dict[eval_type][env_spec][combination[1]][
                    "subgoal_success"
                ]
                logger.info("Analysing statistical difference between subgoal successes")
                subgoal_successes_significant = chi2_categorical(
                    [subgoal_success1, subgoal_success2]
                )
                model_level_significance_dict[f"{combination[0]} <> {combination[1]}"][
                    f"{eval_type} >> {env_spec}"
                ]["subgoal_success"] = subgoal_successes_significant
                if subgoal_successes_significant:
                    overview_dict["models_statistically_significantly_different"][
                        "subgoal_success"
                    ].append(
                        (
                            f"{combination[0]} <> {combination[1]}",
                            eval_type,
                            env_spec,
                        )
                    )
                else:
                    overview_dict["models_not_statistically_significantly_different"][
                        "subgoal_success"
                    ].append(
                        (
                            f"{combination[0]} <> {combination[1]}",
                            eval_type,
                            env_spec,
                        )
                    )

                logger.info("\n")

    model_level_significance_df = pd.DataFrame.from_dict(
        {
            (i, j): model_level_significance_dict[i][j]
            for i in model_level_significance_dict
            for j in model_level_significance_dict[i]
        },
        orient="index",
    )
    model_level_significance_df.to_csv(
        f"{settings.project_dir}/model_level_significance_{timestamp}.csv",
    )

    logger.info("\n")
    logger.info("Summary of results")

    for key, value in overview_dict.items():
        logger.info(f"**** {key.replace('_', ' ').upper()} ****")
        for metric, results in value.items():
            logger.info(f"**** {metric} ****")
            for result in results:
                logger.info(result)
            logger.info("\n")
        logger.info("\n")


if __name__ == "__main__":
    analyse_results_data()
