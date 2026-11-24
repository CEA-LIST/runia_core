# (c) 2023, CEA LIST
#
# All rights reserved.
# SPDX-License-Identifier: EPL-2.0
#
# Contributors
#    Fabio Arnez
#    Daniel Montoya

import warnings
from typing import Union, Tuple, Dict, List, Optional
import numpy as np
import torch
import mlflow
import matplotlib.pyplot as plt
import pandas as pd
from omegaconf import DictConfig
from sklearn.metrics import auc, roc_auc_score, roc_curve, precision_recall_curve
import seaborn as sns
from collections import defaultdict

from runia_core.evaluation.open_set import (
    get_boxes_gtu_and_uu_ood_dataset,
    get_boxes_id_scores,
    get_gtu_coverage,
)
from runia_core.inference.postprocessors import postprocessors_dict

__all__ = [
    "get_auroc_results",
    "plot_roc_ood_detector",
    "save_roc_ood_detector",
    "save_scores_plots",
    "get_pred_scores_plots",
    "log_evaluate_postprocessors",
    "select_and_log_best_larex",
    "subset_boxes",
    "get_gtu_coverage_metrics",
    "plot_gtu_coverage_metrics",
]


def get_auroc_results(
    detect_exp_name: str,
    ind_samples_scores: np.ndarray,
    ood_samples_scores: np.ndarray,
    return_results_for_mlflow: bool = False,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, dict]]:
    """
    Calculates the metrics relevant for OoD detection: AUROC, FPR, AUPR, TPR, precision, recall,
    and classification thresholds. Can optionally format results for mlflow logging (no @ allowed).
    InD is the positive class, so higher scores must mean more in-distribution. Labels are never
    inverted: an AUROC below 0.5 is reported as is. Metrics are computed with scikit-learn directly
    on the raw scores, so scores of any range (e.g. unbounded distances) are ranked as given.

    Args:
        detect_exp_name: Name of the current experiment. This will be of the name of the row
         of the returned pandas df
        ind_samples_scores: Array of InD scores
        ood_samples_scores: Array of OoD scores
        return_results_for_mlflow: Optionally return AUROC, FPR and AUPR formatted for mlflow
         logging

    Returns:
        (pd.Dataframe): Results in a pandas dataframe format and optionally a dictionary with
            results for mlflow
    """
    ind_samples_scores = np.asarray(ind_samples_scores, dtype=np.float64).reshape(-1)
    ood_samples_scores = np.asarray(ood_samples_scores, dtype=np.float64).reshape(-1)
    scores = np.concatenate((ind_samples_scores, ood_samples_scores))
    # InD is the positive class, OoD the negative class
    labels = np.concatenate(
        (np.ones(ind_samples_scores.shape[0]), np.zeros(ood_samples_scores.shape[0]))
    ).astype("int32")

    if ind_samples_scores.size == 0 or ood_samples_scores.size == 0:
        # e.g. no ground-truth-unknown box survives a high operating threshold t*
        warnings.warn(
            f"get_auroc_results({detect_exp_name!r}): the "
            f"{'InD' if ind_samples_scores.size == 0 else 'OoD'} set is empty, so AUROC, FPR@95 "
            "and AUPR are undefined and returned as NaN"
        )
        roc_auc, fpr_95, aupr, fpr, tpr = np.nan, np.nan, np.nan, np.array([]), np.array([])
    else:
        # torchmetrics' binary metrics apply a sigmoid to any score outside [0, 1], which
        # saturates large-magnitude scores (e.g. Mahalanobis distances) into ties. scikit-learn
        # ranks the raw scores instead.
        roc_auc = roc_auc_score(labels, scores)
        fpr, tpr, roc_thresholds = roc_curve(labels, scores, drop_intermediate=False)
        fpr_95 = fpr[np.where(tpr >= 0.95)[0][0]]

        precision, recall, pr_thresholds = precision_recall_curve(labels, scores)
        aupr = auc(recall, precision)

    results_table = pd.DataFrame.from_dict(
        {detect_exp_name: [float(roc_auc), float(fpr_95), aupr, fpr.tolist(), tpr.tolist()]},
        orient="index",
        columns=[
            "auroc",
            "fpr@95",
            "aupr",
            "fpr",
            "tpr",
        ],
    )

    if not return_results_for_mlflow:
        return results_table
    results_for_mlflow = results_table.loc[detect_exp_name, ["auroc", "fpr@95", "aupr"]].to_dict()
    # MLFlow doesn't accept the character '@'
    results_for_mlflow["fpr_95"] = results_for_mlflow.pop("fpr@95")
    return results_table, results_for_mlflow


def plot_roc_ood_detector(results_table, plot_title: str = "Plot Title"):  # pragma: no cover
    """
    Plot ROC curve from the results table from the function get_hz_detector_results.

    Args:
        results_table: Pandas table obtained with the get_hz_detector_results function
        plot_title: Title of the plot

    """
    plt.figure(figsize=(8, 6))
    for i in results_table.index:
        # print(i)
        plt.plot(
            results_table.loc[i]["fpr"],
            results_table.loc[i]["tpr"],
            label=i + ", AUROC={:.4f}".format(results_table.loc[i]["auroc"]),
        )

    plt.plot([0, 1], [0, 1], color="orange", linestyle="--")
    plt.xticks(np.arange(0.0, 1.1, step=0.1))
    plt.xlabel("False Positive Rate", fontsize=15)
    plt.yticks(np.arange(0.0, 1.1, step=0.1))
    plt.ylabel("True Positive Rate", fontsize=15)
    plt.title(plot_title, fontweight="bold", fontsize=15)
    plt.legend(prop={"size": 12}, loc="lower right")
    plt.show()


def save_roc_ood_detector(
    results_table: pd.DataFrame, postprocessors: List[str], plot_title: str = "Plot Title"
) -> plt.Figure:
    """
    Returns a ROC plot figure that can be saved or logged with mlflow. Does not display any
    figure to screen

    Args:
        results_table (pd.Dataframe): Dataframe with results as rows and experiment names as
            indexes
        postprocessors: List of strings of postprocessors names
        plot_title (str): Title of the plot

    Returns:
        (plt.Figure): A figure to be saved or logged with mlflow
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    for i in results_table.index:
        if any([postp in i for postp in postprocessors]):
            ax.plot(
                results_table.loc[i]["fpr"],
                results_table.loc[i]["tpr"],
                label=i + ", AUROC={:.4f}".format(results_table.loc[i]["auroc"]),
                linestyle="solid",
                linewidth=3.0,
            )
        else:
            ax.plot(
                results_table.loc[i]["fpr"],
                results_table.loc[i]["tpr"],
                label=i + ", AUROC={:.4f}".format(results_table.loc[i]["auroc"]),
                linestyle="dashed",
                linewidth=1.7,
            )

    ax.plot([0, 1], [0, 1], color="orange", linestyle="--")
    ax.set_xticks(np.arange(0.0, 1.1, step=0.1))
    ax.set_xlabel("False Positive Rate", fontsize=15)
    ax.set_yticks(np.arange(0.0, 1.1, step=0.1))
    ax.set_ylabel("True Positive Rate", fontsize=15)
    ax.set_title(plot_title, fontweight="bold", fontsize=15)
    ax.legend(prop={"size": 12}, loc="lower right")
    return fig


def save_scores_plots(
    scores_ind: np.ndarray,
    ood_scores_dict: Dict,
    ood_datasets_list: List[str],
    ind_dataset_name: str,
    post_processor_name: str = "LaREM",
) -> Dict:
    """
    InD and OoD agnostic function that takes as input the InD numpy ndarray with the LaRED scores,
    a dictionary of OoD LaRED scores, a list of the names of the OoD dataset, and the name of the
    InD dataset, and returns a histogram of pairwise comparisons, that can be saved to a
    file, logged with mlflow, or shown in screen

    Args:
        scores_ind: InD LaRED scores as numpy ndarray
        ood_scores_dict: Dictionary keys as ood datasets names and values as ndarrays of
            LaRED scores per each
        ood_datasets_list: List of OoD datasets names
        ind_dataset_name: String with the name of the InD dataset
        post_processor_name: String with the name of the post-processing function. One of "LaRED", "LaREM", or "LaREK"

    Returns:
        Dictionary of plots where the keys are the plot names and the values are the figures
    """
    assert post_processor_name in postprocessors_dict.keys()
    df_scores_ind = pd.DataFrame(scores_ind, columns=[f"{post_processor_name} score"])
    df_scores_ind.insert(0, "Dataset", "")
    df_scores_ind.loc[:, "Dataset"] = ind_dataset_name
    ood_df_dict = {}
    for ood_dataset_name in ood_datasets_list:
        ood_df_dict[ood_dataset_name] = pd.DataFrame(
            ood_scores_dict[ood_dataset_name], columns=[f"{post_processor_name} score"]
        )
        ood_df_dict[ood_dataset_name].insert(0, "Dataset", "")
        ood_df_dict[ood_dataset_name].loc[:, "Dataset"] = ood_dataset_name

    plots_dict = {}
    for ood_dataset_name in ood_datasets_list:
        df_h_z_scores = pd.concat([df_scores_ind, ood_df_dict[ood_dataset_name]]).reset_index(
            drop=True
        )
        plots_dict[f"{ood_dataset_name}_{post_processor_name}_scores"] = sns.displot(
            df_h_z_scores, x=f"{post_processor_name} score", hue="Dataset", kind="hist", fill=True
        )

    return plots_dict


def get_pred_scores_plots(
    experiment: Dict, ood_datasets_list: list, title: str, ind_dataset_name: str
):
    """
    Function that takes as input an experiment dictionary (one classification technique), a list
    of ood datasets, a plot title, and the InD dataset name and returns a plot of the predictive
    score density

    Args:
        experiment: Dictionary with keys 'InD':ndarray, 'x_axis':str, and 'plot_name':str and other
            keys as ood dataset names with values as ndarray
        ood_datasets_list: List with OoD datasets names
        title: Title of the plot
        ind_dataset_name: String with the name of the InD dataset

    Returns:
        Figure with the density scores of the InD and the OoD datasets
    """
    df_pred_h_scores_ind = pd.DataFrame(experiment["InD"], columns=[experiment["x_axis"]])
    df_pred_h_scores_ind.insert(0, "Dataset", "")
    df_pred_h_scores_ind.loc[:, "Dataset"] = ind_dataset_name
    ood_df_dict = {}
    for ood_dataset_name in ood_datasets_list:
        ood_df_dict[ood_dataset_name] = pd.DataFrame(
            experiment[ood_dataset_name], columns=[experiment["x_axis"]]
        )
        ood_df_dict[ood_dataset_name].insert(0, "Dataset", "")
        ood_df_dict[ood_dataset_name].loc[:, "Dataset"] = ood_dataset_name

    all_dfs = [df_pred_h_scores_ind]
    all_dfs.extend(list(ood_df_dict.values()))
    df_pred_h_scores = pd.concat(all_dfs).reset_index(drop=True)

    ax = sns.displot(
        df_pred_h_scores, x=experiment["x_axis"], hue="Dataset", kind="hist", fill=True
    ).set(title=title)
    plt.tight_layout()
    plt.legend(loc="best")
    return ax


def log_evaluate_postprocessors(
    ind_dict: Dict[str, np.ndarray],
    ood_dict: Dict[str, np.ndarray],
    ood_datasets_names: List[str],
    experiment_name_extension: str = "",
    return_density_scores: Optional[str] = None,
    log_step: Optional[int] = None,
    mlflow_logging: bool = False,
    postprocessors=None,
    cfg: DictConfig = None,
) -> Dict[str, Union[pd.DataFrame, np.ndarray, Dict[str, np.ndarray]]]:
    """
    Function that takes as input InD numpy arrays of entropies and one dictionary for all OoD
    datasets and returns LaRED and LaREM results in the form of a pandas dataframe.
    Optionally logs to a running mlflow experiment.

    Args:
        ind_dict: InD data in the format {"train latent_space_means": np.ndarray, "valid latent_space_means": np.ndarray, "train labels": np.ndarray,
         "valid labels": np.ndarray}
        ood_dict: OoD dictionary where keys are the OoD datasets and the values are the
            numpy arrays of latent representations
        ood_datasets_names: List of strings with the names of the OOD datasets
        experiment_name_extension: Extra string to add to the default experiment name, useful for
            PCA experiments
        return_density_scores: return one of the postprocessor density scores for further analysis. Either 'LaRED',
            'LaREM' or 'LaREK'
        log_step: optional step useful for PCA experiments. None if not performing PCA with
            several components
        mlflow_logging: Optionally log to an existing mlflow run
        postprocessors: List of postprocessors to apply to precalculated ls samples.
            Default: ["LaRED", "LaREM", "LaREK"]
        cfg: Configuration class, useful for postprocessor parameters

    Returns:
        Pandas dataframe with results, optionally LaRED density score
    """
    if return_density_scores is not None:
        assert return_density_scores in postprocessors_dict.keys()
    if postprocessors is None:
        postprocessors = postprocessors_dict.keys()

    # Initialize df to store all the results
    overall_metrics_df = pd.DataFrame(
        columns=[
            "auroc",
            "fpr@95",
            "aupr",
            "fpr",
            "tpr",
        ]
    )
    ##############################
    # Calculate scores
    ##############################
    # Initialize dictionaries
    ind_scores_dict = {}
    ood_scores_dict = {}
    for postprocessor in postprocessors:
        # Instantiate postprocessor
        postp_instance = postprocessors_dict[postprocessor](cfg=cfg)
        postp_instance._setup_flag = False
        # Train postprocessor
        postp_instance.setup(
            ind_dict["train latent_space_means"], ind_train_labels=ind_dict["train labels"]
        )
        # InD Inference
        ind_scores_dict[postprocessor] = postp_instance.postprocess(
            ind_dict["valid latent_space_means"], pred_labels=ind_dict["valid labels"]
        )
        # OoD Inference
        ood_scores_dict[postprocessor] = {}
        for ood_dataset_name in ood_datasets_names:
            ood_scores_dict[postprocessor][ood_dataset_name] = postp_instance.postprocess(
                ood_dict[f"{ood_dataset_name} latent_space_means"],
                pred_labels=ood_dict[f"{ood_dataset_name} labels"],
            )

    #########################
    # Prepare logging of results
    postprocessors_experiments = {}
    for ood_dataset_name in ood_datasets_names:
        for postprocessor in postprocessors:
            postprocessors_experiments[f"{ood_dataset_name} {postprocessor}"] = {
                "InD": ind_scores_dict[postprocessor],
                "OoD": ood_scores_dict[postprocessor][ood_dataset_name],
            }

    # Log Results
    for experiment_name, experiment in postprocessors_experiments.items():
        experiment_name = experiment_name + experiment_name_extension
        results_df, results_mlflow = get_auroc_results(
            detect_exp_name=experiment_name,
            ind_samples_scores=experiment["InD"],
            ood_samples_scores=experiment["OoD"],
            return_results_for_mlflow=True,
        )
        # Add OoD dataset to metrics name
        if "PCA" in experiment_name:
            results_mlflow = {
                f"{' '.join(experiment_name.split()[:-1])}_{k}": v
                for k, v in results_mlflow.items()
            }

        else:
            results_mlflow = {f"{experiment_name}_{k}": v for k, v in results_mlflow.items()}
        if mlflow_logging:
            mlflow.log_metrics(results_mlflow, step=log_step)  # pragma: no cover
        # Update overall metrics dataframe
        for result in results_df.index.values:
            overall_metrics_df.loc[result] = results_df.loc[result]

    results = {"results_df": overall_metrics_df}
    if return_density_scores is not None:
        results["InD"] = ind_scores_dict[return_density_scores]
        results["OoD"] = ood_scores_dict[return_density_scores]
    return results


def select_and_log_best_larex(
    overall_metrics_df: pd.DataFrame,
    n_pca_components_list: Union[list, Tuple],
    postprocessor_name: str,
    multiple_ood_datasets_flag: bool,
    log_mlflow: bool = False,
) -> Tuple[float, float, float, int]:
    """
    Takes as input a Dataframe with the columns 'auroc', 'aupr' and 'fpr@95', a list of PCA number
    of components and the name of the technique: either 'LaRED' or 'LaREM', and logs to and
    existing mlflow run the best metrics

    Args:
        overall_metrics_df: Pandas DataFrame with the LaRED or LaREM experiments results
        n_pca_components_list: List with the numbers of PCA components
        postprocessor_name: One of the postprocessor modules in postprocessors_dict.keys()
        multiple_ood_datasets_flag: Flag that indicates whether there are multiple ood datasets or not
        log_mlflow: Log to mlflow boolean flag

    Returns:
        Tuple with the best auroc, aupr, fpr and the N components.
    """
    assert postprocessor_name in postprocessors_dict.keys(), f"Got {postprocessor_name}"
    means_df = pd.DataFrame(columns=["auroc", "fpr@95", "aupr"])
    temp_df = pd.DataFrame(columns=["auroc", "fpr@95", "aupr"])
    # Calculate mean of no PCA run
    for row_name in overall_metrics_df.index:
        if postprocessor_name in row_name and "anomalies" not in row_name and "PCA" not in row_name:
            temp_df.loc[row_name] = overall_metrics_df.loc[row_name, ["auroc", "fpr@95", "aupr"]]

    means_temp_df = temp_df.mean()
    means_df.loc[postprocessor_name] = means_temp_df

    if multiple_ood_datasets_flag:
        stds_df = pd.DataFrame(columns=["auroc", "fpr@95", "aupr"])
        stds_temp_df = temp_df.std()
        stds_df.loc[postprocessor_name] = stds_temp_df

    # Calculate means of PCA runs
    for n_components in n_pca_components_list:
        temp_df = pd.DataFrame(columns=["auroc", "fpr@95", "aupr"])
        for row_name in overall_metrics_df.index:
            if (
                postprocessor_name in row_name
                and f"PCA {n_components}" in row_name
                and row_name.split(f"PCA {n_components}")[-1] == ""
            ):
                temp_df.loc[row_name] = overall_metrics_df.loc[
                    row_name, ["auroc", "fpr@95", "aupr"]
                ]

        means_temp_df = temp_df.mean()
        means_df.loc[f"{postprocessor_name} PCA {n_components}"] = means_temp_df

        if multiple_ood_datasets_flag:
            stds_temp_df = temp_df.std()
            stds_df.loc[f"{postprocessor_name} PCA {n_components}"] = stds_temp_df

    best_index = means_df[means_df.auroc == means_df.auroc.max()].index[0]
    # Here we assume the convention that 0 PCA components would mean the no PCA case
    if "PCA" in best_index:
        best_n_comps = int(best_index.split()[-1])
    else:
        best_n_comps = 0

    if log_mlflow:  # pragma: no cover
        mlflow.log_metric(f"{postprocessor_name}_auroc_mean", means_df.loc[best_index, "auroc"])
        mlflow.log_metric(f"{postprocessor_name}_aupr_mean", means_df.loc[best_index, "aupr"])
        mlflow.log_metric(f"{postprocessor_name}_fpr95_mean", means_df.loc[best_index, "fpr@95"])
        mlflow.log_metric(f"Best {postprocessor_name}", best_n_comps)
        if multiple_ood_datasets_flag:
            mlflow.log_metric(f"{postprocessor_name}_auroc_std", stds_df.loc[best_index, "auroc"])
            mlflow.log_metric(f"{postprocessor_name}_aupr_std", stds_df.loc[best_index, "aupr"])
            mlflow.log_metric(f"{postprocessor_name}_fpr95_std", stds_df.loc[best_index, "fpr@95"])
    return (
        means_df.loc[best_index, "auroc"],
        means_df.loc[best_index, "aupr"],
        means_df.loc[best_index, "fpr@95"],
        best_n_comps,
    )


def subset_boxes(
    ind_dict: Dict[str, np.ndarray],
    ood_dict: Dict[str, np.ndarray],
    ind_train_limit: int,
    ood_limit: int,
    random_seed: int,
    ood_names: List[str],
    non_empty_predictions_id: Optional[Dict[str, List]] = None,
    non_empty_predictions_ood: Optional[Dict[str, List]] = None,
) -> Union[
    Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, List], Dict[str, List]],
    Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]],
]:
    """
    Function that subsets a given number of box predictions into a smaller number of them, to speed up calculations
    during evaluation.

    Args:
        ind_dict: InD data dictionary, with the entries 'train latent_space_means' and 'valid latent_space_means'
        ood_dict: OoD data dictionary where each ood dataset is its own key-value pair
        ind_train_limit: Max number of allowed InD train boxes
        ood_limit: Max number of allowed OoD boxes
        random_seed: Random generator seed
        ood_names: List with the names of the OOD datasets
        non_empty_predictions_id: List with the ids of the images that have non-empty predictions in the InD valid dataset
        non_empty_predictions_ood: List with the ids of the images that have non-empty predictions in the OoD datasets

    Returns:
        Tuple of InD and OoD subset dictionaries
    """
    np.random.seed(random_seed)
    # Subset train
    if (
        "train latent_space_means" in ind_dict.keys()
        and ind_dict["train latent_space_means"].shape[0] > ind_train_limit
    ):
        train_image_ids = (
            non_empty_predictions_id.get("train") if non_empty_predictions_id is not None else None
        )
        if train_image_ids is None:
            # No image ids: subset individual boxes
            chosen_idx_train = np.random.choice(
                ind_dict["train latent_space_means"].shape[0], size=ind_train_limit, replace=False
            )
        else:
            # Subset whole images, keeping all the boxes of each chosen image
            non_empty_train = defaultdict(int)
            for im_id in train_image_ids:
                non_empty_train[im_id] += 1
            avg_obj_per_id_img = int(
                ind_dict["train latent_space_means"].shape[0] / len(non_empty_train)
            )
            choice_train = np.random.choice(
                list(non_empty_train.keys()),
                size=int(ind_train_limit / avg_obj_per_id_img),
                replace=False,
            )
            chosen_idx_train = []
            choice_train = np.delete(choice_train, np.where(choice_train == "default_factory"))
            for i, idx in enumerate(train_image_ids):
                if idx in choice_train:
                    chosen_idx_train.append(i)
        print(
            f"Subsetting train set to {len(chosen_idx_train)} from {ind_dict['train latent_space_means'].shape[0]} extracted boxes"
        )
    
        ind_dict["train latent_space_means"] = ind_dict["train latent_space_means"][
            chosen_idx_train
        ]
        if "train logits" in ind_dict.keys():
            ind_dict["train logits"] = ind_dict["train logits"][chosen_idx_train, :]
        if "train features" in ind_dict.keys():
            ind_dict["train features"] = ind_dict["train features"][chosen_idx_train, :]
        if train_image_ids is not None:
            non_empty_predictions_id["train"] = [train_image_ids[i] for i in chosen_idx_train]

    # Subset InD valid to be the same size as the ood length
    if (
        "valid latent_space_means" in ind_dict.keys()
        and ind_dict["valid latent_space_means"].shape[0] > ood_limit
    ):
        non_empty_test = defaultdict(int)
        for im_id in non_empty_predictions_id["valid"]:
            non_empty_test[im_id] += 1
        avg_obj_per_id_img = int(ind_dict["valid latent_space_means"].shape[0] / len(non_empty_test))
        choice_test = np.random.choice(
            list(non_empty_test.keys()), size=int(ood_limit / avg_obj_per_id_img), replace=False
        )
        chosen_idx_valid = []
        choice_test = np.delete(choice_test, np.where(choice_test == "default_factory"))
        for i, idx in enumerate(non_empty_predictions_id["valid"]):
            # chosen_idx_valid.extend([idx] * non_emp_test[int(idx)])
            if idx in choice_test:
                chosen_idx_valid.append(i)
        print(
            f"Subsetting valid set to {len(chosen_idx_valid)} from {ind_dict['valid latent_space_means'].shape[0]} extracted boxes"
        )
        # chosen_idx_valid = np.random.choice(
        #     ind_dict["valid latent_space_means"].shape[0], size=ood_limit, replace=False
        # )
        ind_dict["valid latent_space_means"] = ind_dict["valid latent_space_means"][
            chosen_idx_valid
        ]
        if "valid logits" in ind_dict.keys():
            ind_dict["valid logits"] = ind_dict["valid logits"][chosen_idx_valid, :]
        if "valid features" in ind_dict.keys():
            ind_dict["valid features"] = ind_dict["valid features"][chosen_idx_valid, :]
        if non_empty_predictions_id is not None:
            non_empty_predictions_id["valid"] = [
                non_empty_predictions_id["valid"][i] for i in chosen_idx_valid
            ]

    # Subset OoD
    for ood_dataset_name in ood_names:
        data = ood_dict[f"{ood_dataset_name} latent_space_means"]
        if data.shape[0] > ood_limit:
            print(
                f"Subsetting {ood_dataset_name} to {ood_limit} from {data.shape[0]} extracted boxes"
            )
            chosen_idx_ood = np.random.choice(data.shape[0], size=ood_limit, replace=False)
            ood_dict[f"{ood_dataset_name} latent_space_means"] = data[chosen_idx_ood]
            if f"{ood_dataset_name} logits" in ood_dict.keys():
                ood_dict[f"{ood_dataset_name} logits"] = ood_dict[f"{ood_dataset_name} logits"][
                    chosen_idx_ood, :
                ]
            if f"{ood_dataset_name} features" in ood_dict.keys():
                ood_dict[f"{ood_dataset_name} features"] = ood_dict[f"{ood_dataset_name} features"][
                    chosen_idx_ood, :
                ]
            if non_empty_predictions_ood is not None:
                non_empty_predictions_ood[ood_dataset_name] = [
                    non_empty_predictions_ood[ood_dataset_name][i] for i in chosen_idx_ood
                ]

    if non_empty_predictions_id is not None and non_empty_predictions_ood is not None:
        return ind_dict, ood_dict, non_empty_predictions_id, non_empty_predictions_ood
    return ind_dict, ood_dict


def get_gtu_uu_metrics(
    ind_dataset_name: str,
    ind_gt_annotations_path: str,
    ind_data_dict: Dict,
    ood_data_dict: Dict,
    ood_datasets_names: List[str],
    ood_annotations_paths: Dict[str, str],
    methods_names: List[str],
    metric_2007: bool,
    min_conf_score: Optional[float] = None,
    use_sigmoid: Union[bool, Dict[str, bool]] = False,
    id_positive_set: str = "all",
    ovthresh: float = 0.5,
) -> Dict[str, Dict[str, Dict[str, np.ndarray]]]:
    """
    Get labels, boxes, softmax scores and method scores for GTU (Ground Truth Unknown) and UU (Unknown Unknown)
    detections for one class.

    Args:
        ind_dataset_name: String with the name of the InD dataset
        ind_gt_annotations_path: String with the path to the InD GT annotations
        ind_data_dict: Dictionary with the InD predictions, in the format
            {"valid": {image_id: {"method_name": list of predictions}}}
        ood_data_dict: Dictionary with the OoD predictions, in the format
            {ood_dataset_name: {image_id: {"method_name": list of predictions}}}
        ood_datasets_names: List of strings with the names of the OoD datasets
        ood_annotations_paths: Dictionary with keys as OoD dataset names and values as strings with the paths
            to their GT annotations
        methods_names: List of strings with the names of the methods to evaluate
        metric_2007: Boolean flag to indicate whether to use metric 2007 or not for evaluation
        min_conf_score: Optional float with a minimum confidence score threshold for a box to be
            considered in evaluation. If None, no threshold is applied
        use_sigmoid: Whether to compute detection confidence with sigmoid instead of softmax when
            extracting labels and scores from the OoD logits. Open-vocabulary detectors (e.g.
            Grounding DINO, OWL-ViT) score each class independently and should use sigmoid;
            closed-vocabulary detectors should keep the default softmax. Pass a single bool to
            apply the same behavior to every OOD dataset, or a dict keyed by OOD dataset name to
            set it per dataset. With a dict, the InD boxes use the entry for
            `ind_dataset_name`. Defaults to False.
        id_positive_set: Which InD boxes form the positive class, see `get_boxes_id_scores`:
            "all" (every InD box, the legacy behaviour), "localized" (IoU >= `ovthresh` with an InD
            ground-truth box) or "true_positive" (correct InD detections, class-aware and
            one-to-one). Defaults to "all".
        ovthresh: Minimum IoU for an InD box to match an InD ground-truth box. Defaults to 0.5.

    Returns:
        Dict: Dictionary with keys as OoD dataset names and values as dictionaries with keys as method names and
            values as dictionaries with keys 'gtu' and 'uu' and values as the corresponding scores
    """
    id_use_sigmoid = (
        use_sigmoid.get(ind_dataset_name, False) if isinstance(use_sigmoid, dict) else use_sigmoid
    )
    # Get ID scores per method, with the same confidence filter as the OoD boxes
    id_valid_scores = {}
    for method in methods_names:
        id_valid_scores[method] = get_boxes_id_scores(
            predictions_dict=ind_data_dict["valid"],
            method_name=method,
            id_gt_annotations_path=ind_gt_annotations_path,
            positive_set=id_positive_set,
            min_conf_score=min_conf_score,
            use_sigmoid=id_use_sigmoid,
            ovthresh=ovthresh,
        )

    ood_scores = {}
    results = {}
    for ood_dataset_name in ood_datasets_names:
        ood_scores[ood_dataset_name] = {}
        results[ood_dataset_name] = {}
        dataset_use_sigmoid = (
            use_sigmoid.get(ood_dataset_name, False)
            if isinstance(use_sigmoid, dict)
            else use_sigmoid
        )
        for method in methods_names:
            ood_scores[ood_dataset_name][method] = {}
            results[ood_dataset_name][method] = {}
            (
                ood_scores[ood_dataset_name][method]["gtu"],
                ood_scores[ood_dataset_name][method]["uu"],
            ) = get_boxes_gtu_and_uu_ood_dataset(
                id_dataset_name=ind_dataset_name,
                id_gt_annotations_path=ind_gt_annotations_path,
                predictions_dict=ood_data_dict[ood_dataset_name],
                method_name=method,
                test_gt_annotations_path=ood_annotations_paths[ood_dataset_name],
                metric_2007=metric_2007,
                evaluating_ood=True,
                use_sigmoid=dataset_use_sigmoid,
                min_conf_score=min_conf_score,
            )
            _, results_gtu = get_auroc_results(
                detect_exp_name="",
                ind_samples_scores=id_valid_scores[method],
                ood_samples_scores=ood_scores[ood_dataset_name][method]["gtu"],
                return_results_for_mlflow=True,
            )
            _, results_uu = get_auroc_results(
                detect_exp_name="",
                ind_samples_scores=id_valid_scores[method],
                ood_samples_scores=ood_scores[ood_dataset_name][method]["uu"],
                return_results_for_mlflow=True,
            )
            results[ood_dataset_name][method]["gtu"] = results_gtu
            results[ood_dataset_name][method]["uu"] = results_uu

    return results


def get_gtu_coverage_metrics(
    ood_data_dict: Dict,
    ood_datasets_names: List[str],
    ood_annotations_paths: Dict[str, str],
    confidence_thresholds: Union[float, List[float], np.ndarray],
    using_subset: Optional[List[Union[str, int]]] = False,
    ovthresh: float = 0.5,
    use_sigmoid: Union[bool, Dict[str, bool]] = False,
) -> Dict[str, Dict[float, float]]:
    """
    Computes the C_GTU(t*) ground-truth-unknown coverage curve for each OOD dataset.

    Unlike the other open-set metrics in this module, C_GTU only depends on the base
    detector's own boxes and their detection confidence, not on any post-hoc OOD scorer: it
    measures the upper bound on unknown-recall that any such scorer could possibly reach once
    boxes are cut at each threshold t*.

    Args:
        ood_data_dict: Dictionary with the OoD predictions, in the format
            {ood_dataset_name: {image_id: {"boxes": ..., "logits": ...}}}.
        ood_datasets_names: List of strings with the names of the OoD datasets.
        ood_annotations_paths: Dictionary with keys as OoD dataset names and values as strings
            with the paths to their GT annotations.
        confidence_thresholds: One or several detection-confidence thresholds t* to evaluate.
        using_subset: Optional subset of image ids to restrict the evaluation to. Defaults to
            False (use all images).
        ovthresh: Minimum IoU for a base detector box to be considered as covering a
            ground-truth unknown. Defaults to 0.5.
        use_sigmoid: Whether to compute detection confidence with sigmoid instead of softmax.
            Open-vocabulary detectors (e.g. Grounding DINO, OWL-ViT) score each class
            independently and should use sigmoid; closed-vocabulary detectors should keep the
            default softmax. Pass a single bool to apply the same behavior to every OOD dataset,
            or a dict keyed by OOD dataset name to set it per dataset. Defaults to False.

    Returns:
        Dict[str, Dict[float, float]]: Dictionary with keys as OoD dataset names and values as
            dictionaries mapping each threshold t* to its C_GTU(t*) value.
    """
    results = {}
    for ood_dataset_name in ood_datasets_names:
        dataset_use_sigmoid = (
            use_sigmoid.get(ood_dataset_name, False)
            if isinstance(use_sigmoid, dict)
            else use_sigmoid
        )
        results[ood_dataset_name] = get_gtu_coverage(
            predictions_dict=ood_data_dict[ood_dataset_name],
            test_gt_annotations_path=ood_annotations_paths[ood_dataset_name],
            confidence_thresholds=confidence_thresholds,
            using_subset=using_subset,
            ovthresh=ovthresh,
            use_sigmoid=dataset_use_sigmoid,
        )
    return results


def plot_gtu_coverage_metrics(
    gtu_coverage: Dict[str, Dict[float, float]],
    ind_dataset_name: str = None,
    save_path: Optional[str] = None,
) -> None:
    """
    Plots the C_GTU(t*) ground-truth-unknown coverage curves returned by
    `get_gtu_coverage_metrics` in a single figure for the given InD dataset:
    detection-confidence threshold t* on the x axis, coverage C(t*) on the y axis,
    with one line per OOD dataset.
    """
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 12,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.labelsize": 12,
        "axes.edgecolor": "#c3c2b7",
        "axes.linewidth": 1.0,
        "xtick.color": "#52514e",
        "ytick.color": "#52514e",
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "axes.grid": True,
        "grid.color": "#e1e0d9",
        "grid.linewidth": 0.8,
        "grid.linestyle": "--",
        "figure.dpi": 120,
        "savefig.dpi": 300,
    })
    # Fixed categorical order (never cycled/reassigned by filtering) + a matching marker shape
    # per slot, used as a secondary (non-color) encoding of series identity.
    _CATEGORICAL_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
    _CATEGORICAL_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]

    fig, ax = plt.subplots(figsize=(6.8, 4.8))

    all_thresholds = []
    max_coverage_pct = 0.0
    for idx, (ood_dataset_name, threshold_to_coverage) in enumerate(gtu_coverage.items()):
        thresholds = np.array(sorted(threshold_to_coverage.keys()))
        coverage_pct = np.array([threshold_to_coverage[t] for t in thresholds]) * 100.0
        all_thresholds.append(thresholds)
        max_coverage_pct = max(max_coverage_pct, coverage_pct.max())

        color = _CATEGORICAL_COLORS[idx % len(_CATEGORICAL_COLORS)]
        marker = _CATEGORICAL_MARKERS[idx % len(_CATEGORICAL_MARKERS)]
        ax.plot(
            thresholds, coverage_pct,
            color=color, linewidth=2.5, solid_capstyle="round",
            marker=marker, markersize=6, markerfacecolor="white",
            markeredgecolor=color, markeredgewidth=1.6,
            label=ood_dataset_name.upper(), zorder=3, alpha=0.7
        )

    ax.set_xlabel(r"Detection-confidence threshold $t^{*}$")
    ax.set_ylabel(r"GTU Coverage $C_{GTU}(t^{*})$ [%]")
    title = "GT-Unknown Coverage"
    if ind_dataset_name:
        title += f" — InD: {ind_dataset_name.upper()}"
    ax.set_title(title, pad=12)

    all_thresholds = np.concatenate(all_thresholds)
    ax.set_xlim(all_thresholds.min() - 0.02, all_thresholds.max() + 0.02)
    ax.set_ylim(0, max(100.0, max_coverage_pct * 1.05))

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#c3c2b7")
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.tick_params(axis="both", which="both", length=3)
    ax.grid(color="#e1e0d9", linewidth=0.8, linestyle="--", zorder=0)
    ax.set_axisbelow(True)
    ax.legend(title="OOD dataset", frameon=False, loc="best", fontsize=10.5, title_fontsize=10.5)

    fig.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
