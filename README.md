# How does expert routing change the effect of mislabeled images?

**Dillon Rodriguez** · Independent research · December 2026

When a training image looks like a 4 but carries a 9 label, which models still recognize real 4s? This project extends the [dEngine LabelFlip example](https://github.com/DecentralizedLearning/dEngine/tree/e123dcc472fd015ccf60e14de30c02092e559af7/examples/LabelFlip) with two residual classifiers. One uses the same block for every image. The other routes each image to one of four experts.

**A network average can hide large differences between participants.** With misleading images concentrated near the hub, the routed model recognized 97.1% of real 4s across the network and fewer than 0.1% at the hub itself. The dense model showed a similar pattern. This experiment cannot isolate a benefit from routing alone.

## Recalculate the results offline

1. Open an authorized checkout of this repository. Use Python 3.13 in the repository root. No GPU, dataset, package install or network access is needed for the analysis.
2. Run `python analyze.py`. It verifies five result files, compares round and device summaries, and prints the network table, expert shares and the separate matched study.
3. For a machine-readable result, run `python analyze.py --json`. Expect exit code 0, schema version 1, six network rows and a summary of 480 fits. A missing or damaged result file returns exit code 2 and an `invalid_input` error on standard error. Restore the file from the same revision and retry. Keep the original hashes intact.

## What happened in the network

Each row summarizes 50 simulated participants over rounds 900 through 999 after local training. Recall measures the percentage of real examples recognized. F1 also accounts for false alarms. The leaf column covers the ten participants whose only connection was the hub. All entries are percentages.

| Where the 9s started | Model | Recall 4 | F1 for 4 | Recall 9 | F1 for 9 | Leaf recall 4 | Hub recall 4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mostly at the hub | CNN | 93.0 | 88.6 | 77.7 | 84.4 | 75.9 | 0.0 |
| Mostly at the hub | Dense | 97.1 | 92.6 | 77.8 | 86.2 | 98.3 | <0.1 |
| Mostly at the hub | Routed | 97.1 | 93.1 | 78.6 | 86.5 | 97.7 | <0.1 |
| Evenly distributed | CNN | 53.5 | 62.7 | 78.0 | 70.8 | 50.7 | 60.7 |
| Evenly distributed | Dense | 51.8 | 64.1 | 49.9 | 49.2 | 48.4 | 46.7 |
| Evenly distributed | Routed | 52.3 | 63.9 | 54.0 | 52.5 | 49.3 | 49.3 |

In the evenly distributed setup, the three models had similar recall for 4s. Their ability to recognize clean 9s varied much more. All six runs used seed 123. The network had no matching unmodified control runs, so these scores cannot establish how much each participant lost because of the modifications.

## The earlier matched study

A separate experiment compared each model with its own clean training run. The standard dense model lost **3.515 F1 points** on 4s, the four-expert model **3.259**, and the wider dense model **3.143**. Dense loss minus expert loss averaged **+0.256 points**. The 95% interval across 20 cohort means ran from **−0.481 to +0.992**, inside the prespecified ±2-point margin for the average. Individual runs varied more. Cohorts could share training images and used a common holdout. The interval depends on the cohort assumptions.

See [methods and reproducibility](METHODS.md) for the two designs, the meaning of the measurements, the optional CPU tests and the limits of the evidence.

## Repository map

| Path | Use |
| --- | --- |
| [analyze.py](analyze.py) | Recalculate the reported comparisons from saved measurements. Runs only when invoked. |
| [Routed example](examples/LabelFlipRouted/) | Read the [driver](examples/LabelFlipRouted/main.py), [models](examples/LabelFlipRouted/models.py), [training engine](examples/LabelFlipRouted/engine.py), [routing callback](examples/LabelFlipRouted/routing.py) and [tests](examples/LabelFlipRouted/tests/). |
| [LabelFlip helpers](examples/LabelFlip/) | Original upstream code and [MIT notice](examples/LabelFlip/LICENSE). Keep the pinned helpers intact. Use the routed driver for checks. |
| [Round histories](results/rounds.csv) and [expert shares](results/routing.csv) | Per-round means and routing fractions across the saved runs. |
| [Device windows](results/devices.csv) and [graph](results/graph.json) | Participant measurements and graph structure used to identify the hub and its neighbors. |
| [Matched fits](results/matched_fits.csv) and [protocol](matched-protocol.json) | Counts for digit 4 and the frozen design of the earlier study. |
| [Provenance](provenance.json) | Source revisions, original archive digests and checksums for the included inputs. |

## Scope and credit

Dillon Rodriguez posed the research question, selected the decision criteria and directed the experiments. AI tools assisted with implementation, execution, analysis, writing and verification. This independent study builds on Samuele Sabella and collaborators’ dEngine work. It is exploratory and has not undergone journal peer review.

This private research copy contains code and derived measurements. It excludes training images, checkpoints, private correspondence and machine logs. Keep new analyses on a separate branch and preserve version 1 inputs. Obtain owner approval before publication or paid runs.
