# Do Agent Failure Monitors Transfer?

This study asks whether behavioral summaries of an agent's actions, observations and tool use can predict failure on unfamiliar tasks. The primary analysis holds out one of six ALFWorld task families at a time for `openevo-qwen38-27b`. A second analysis transfers between ALFWorld and WebShop in both directions for `gpt-6-luna`.

## Data and scope

The six compressed JSON Lines files in `data/alfworld/` and `data/webshop/` come from [OpenEvo Agent Trajectories](https://huggingface.co/datasets/MagicDecoy/openevo-trajectories). Each environment has episode, step and event records. Keep these files unchanged and consult the dataset card for licensing and redistribution limits.

Failure is one minus the recorded success indicator. Full histories support retrospective classification. Early estimates condition on an observed, nonterminal response at action 3, 5 or 10 and on a valid recorded history. The same agent identifier does not control for differences in tasks, recording runs or reward criteria.

## Reproduction

Use the project’s existing `.venv` with Python 3.9.6. Package versions are pinned in `requirements.txt`. From the project root, check the environment with `.venv/bin/python -m pip check` and start `.venv/bin/python -m jupyterlab`. Select a kernel whose `sys.prefix` resolves to this project’s `.venv`. Run each notebook from the top in a fresh kernel, in the order below. Use a separate working copy for reproduction because the notebooks regenerate processed data, tables, figures, configuration and predictions.

| Notebook | Purpose | Main artifacts |
| --- | --- | --- |
| 01_data_audit | Validate labels and sequences, group tasks and exact duplicates | Processed logs, tables 01–14 |
| 02_feature_engineering | Construct retrospective and prefix features | Four feature matrices, feature_groups.json, tables 15–23 |
| 03_exploratory_analysis | Verify group partitions, characterize shortcuts and distribution shift | Split assignments and metadata, tables 24–57 |
| 04_models | Evaluate in-domain monitors by grouped nested cross-validation on development data | Tables 82–95, nb04_v2_oof_predictions.parquet, experimental_config.json |
| 05_generalization | Compare in-domain and transferred monitors on identical held-out episodes | results/nb05/ |

The split in `data/processed/split_assignments.parquet` is part of the design. Keep it with its metadata. Every prefix inherits its episode's assignment. Earlier descriptive work used pooled summaries and test support counts. Do not select models, features or decision rules using the held-out results.

The shared estimators are in `src/failure_monitors.py`. Notebook 04 checks the input digests before fitting and uses four workers. Its configuration is in `config/`, out-of-fold predictions in `results/predictions/`, tables in `results/tables/` and figures in `results/figures/`. Tables 58–81 belong to the historical comparison. Keep the archived baseline in `archive/notebook04_v1_20261221/` for the reproduction checks. Use only the current notebooks in `notebooks/`.

Notebook 05 uses four workers and took about one minute per run on the original machine. It writes scores and thresholds to `results/nb05/predictions.parquet` on first execution. On a rerun, it checks episode metadata for exact agreement and stops if scores or thresholds differ beyond numerical tolerance. Keep the original file. The primary paired contrast is in `contrasts.csv`. The domain-level estimates, class prevalence, average precision and confusion counts are in `performance.csv`. The remaining tables document sensitivity analyses, distance, feature importance and score saturation. The intervals condition on the fitted monitors.
