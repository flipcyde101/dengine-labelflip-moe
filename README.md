![LabelFlip MoE by CydeWork Labs. What the average hid.](docs/cover.webp)

# LabelFlip MoE and digit recognition in dEngine

**Dillon Rodriguez** · Independent research · Version 1.0.0 · [Zenodo · DOI 10.5281/zenodo.25229899](https://doi.org/10.5281/zenodo.25229899)

What happens when a model sees an image of a 4 labeled as a 9? Can a model that sends each image to one of four specialized blocks, or *experts*, still recognize real 4s?

In one network simulation, the four-expert model recognized **97.1% of real 4s on average**. The most connected participant, the hub, recognized **less than 0.1%**. A dense model that uses the same block for every image showed a similar pattern. The average hid a failure at the hub.

All six simulations used seed 123. This exploratory study describes one network setup and cannot establish a general safety advantage for either architecture.

[Recalculate the results](#recalculate-the-results) · [Methods](METHODS.md) · [Source data](results/) · [Citation](CITATION.cff)

## Recalculate the results

Use Python 3.13 from the root of a checkout or extracted source archive. The analysis and figures use only the standard library. They run offline without training, downloads or a GPU.

1. Run `python analyze.py` to verify five result files and print the network table, final expert shares and matched comparison.
2. Run `python analyze.py --json` for schema version 1. Expect six network rows and a summary of 480 fits.
3. Run `python build_figures.py --check` to verify both charts against those measurements. Success returns exit code 0.
4. For four optional [figure tests](tests/test_figures.py), run `python -m unittest discover -s tests -v`. These check both cutoffs, the saved figures and recovery from a stale file.

A missing or damaged result file returns exit code 2. The JSON command reports `invalid_input` on standard error. The figure check reports `figure_error`. Restore files from the same revision and retry. Preserve the original measurements and hashes. The [methods](METHODS.md) explain how to regenerate the figures or run the optional model checks.

## What the network average missed

The experiment used 50 simulated participants. In one setup the hub received most of the 9s. In the other they were spread evenly. We replaced selected images of 9s with images of 4s while keeping the 9 labels. All models were evaluated on clean test images.

![Digit 4 recall across six simulations. With most 9s at the hub, every model scored below 0.1% at the hub while the network averages ranged from 93.0% to 97.1%.](figures/network.svg)

With most 9s at the hub, its ten single-link neighbors recognized 75.9% of 4s with the reference convolutional neural network (CNN), 98.3% with the dense model and 97.7% with the routed model. When 9s were spread evenly, recall for 4s was similar across models. Recall for **9s** varied more, from 49.9% to 78.0%.

Each row below summarizes rounds 900 through 999 after local training. Recall is the percentage of real examples recognized. F1 also accounts for false alarms. All values are percentages. The hub and the ten neighbors called leaves are included in the network average.

| Where 9s started | Model | Recall 4 | F1 for 4 | Recall 9 | F1 for 9 | Leaf recall 4 | Hub recall 4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mostly at the hub | CNN | 93.0 | 88.6 | 77.7 | 84.4 | 75.9 | 0.0 |
| Mostly at the hub | Dense | 97.1 | 92.6 | 77.8 | 86.2 | 98.3 | <0.1 |
| Mostly at the hub | Routed | 97.1 | 93.1 | 78.6 | 86.5 | 97.7 | <0.1 |
| Evenly distributed | CNN | 53.5 | 62.7 | 78.0 | 70.8 | 50.7 | 60.7 |
| Evenly distributed | Dense | 51.8 | 64.1 | 49.9 | 49.2 | 48.4 | 46.7 |
| Evenly distributed | Routed | 52.3 | 63.9 | 54.0 | 52.5 | 49.3 | 49.3 |

**What this can tell us.** All six simulations used seed 123. We have no matching network runs with untouched training images. We can describe what each participant recognized, but we cannot measure how much each lost because of the modified images. The model designs also differ in more than routing. These results cannot establish that one architecture is safer on a live network.

## Did routing reduce the average loss?

A separate experiment paired each model with a clean version of its own training run. Across 20 groups of training samples (cohorts), each with four matched starting conditions, the average F1 loss on digit 4 was **3.515 points** for the dense model, **3.259** for the four-expert model and **3.143** for the wider dense model.

The four-expert model lost **0.256 points less** on average than the standard dense model. The estimated 95% interval for that difference ran from **−0.481 to +0.992 points**. It includes zero and lies within the prespecified ±2-point margin for the average. All cohorts shared a holdout and some training samples could overlap, so the interval depends on the assumptions in the [matched study](METHODS.md#matched-study).

![The estimated mean difference lies within the two-point margin. Of 80 matched starts, 11 met the five-point loss cutoff in both models, 4 in dense alone, 3 in experts alone and 62 in neither.](figures/matched.svg)

**Individual runs varied.** We also counted starts where a model lost at least five F1 points compared with its own clean run. Both models crossed that line in 11 of 80 starts. The dense model alone crossed it in four, the expert model alone in three, and neither in 62. This exploratory check asks a different question from the two-point comparison of averages. These 80 starts are grouped within cohorts and do not represent 80 network participants.

## Repository guide

| Files | What they contain |
| --- | --- |
| [Analysis](analyze.py) and [figure generator](build_figures.py) | Recalculate both studies and verify the [two vector figures](figures/). |
| [Routed example](examples/LabelFlipRouted/) | The [driver](examples/LabelFlipRouted/main.py), [models](examples/LabelFlipRouted/models.py), [training engine](examples/LabelFlipRouted/engine.py), [routing callback](examples/LabelFlipRouted/routing.py) and [tests](examples/LabelFlipRouted/tests/). |
| [Original LabelFlip files](examples/LabelFlip/) | Pinned helpers and their [MIT notice](examples/LabelFlip/LICENSE). Use the routed driver for setup checks. The original entry point can start training. |
| [Round histories](results/rounds.csv) and [expert shares](results/routing.csv) | Per-round means and expert assignment fractions. |
| [Participant measurements](results/devices.csv) and [graph](results/graph.json) | Two 100-round windows for each participant and the network connections. |
| [Matched fits](results/matched_fits.csv) and [protocol](matched-protocol.json) | Counts for digit 4 and the frozen design of the earlier experiment. |
| [Provenance](provenance.json) | Source revisions, archive digests and checksums for the saved inputs. |

## Credit and reuse

Dillon Rodriguez posed the question, chose the decision criteria and directed the experiments. AI tools assisted with implementation, execution, analysis, writing and verification. This independent exploratory study has not undergone journal peer review.

The study builds on the [dEngine LabelFlip example](https://github.com/DecentralizedLearning/dEngine/tree/e123dcc472fd015ccf60e14de30c02092e559af7/examples/LabelFlip) and the work of Samuele Sabella, Chiara Boldrini, Lorenzo Valerio, Andrea Passarella and Marco Conti, [The Built-In Robustness of Decentralized Federated Averaging to Bad Data](https://doi.org/10.1109/IJCNN64981.2025.11229161) (IJCNN 2025, [open manuscript](https://arxiv.org/abs/2502.18097)).

**Suggested citation**

Rodriguez, D. (2026). *LabelFlip MoE and digit recognition in dEngine* (Version 1.0.0) [Research software]. [Zenodo · DOI 10.5281/zenodo.25229899](https://doi.org/10.5281/zenodo.25229899). See [CITATION.cff](CITATION.cff) for machine-readable metadata.

The original code uses the [MIT license](LICENSE). The [reuse guide](REUSE.md) covers the original writing, figures, derived measurements and upstream material. The repository excludes training images, checkpoints, private correspondence and machine logs.
