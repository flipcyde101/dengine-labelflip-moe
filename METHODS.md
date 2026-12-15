# Methods and reproducibility

## Network experiment

Six simulations crossed three model choices with two starting distributions of MNIST labels. Each used seed 123, 50 participants and 1,000 communication rounds. The CNN reference came from the unchanged [upstream example](https://github.com/DecentralizedLearning/dEngine/tree/e123dcc472fd015ccf60e14de30c02092e559af7/examples/LabelFlip). The dense and four-expert arms used the [routed driver](examples/LabelFlipRouted/main.py) with its resolved data, graph and training settings. The launcher runs the unbalanced setup first when both are selected.

**Image changes.** The example allocates 95% of the 9s to the hub in the unbalanced setup. In the balanced setup the classes begin evenly distributed. In each setup the corruption routine prioritizes high-degree participants until it reaches its global quota of 95% of eligible 9s. It replaces the pixels of selected 9s with donor 4s while retaining the 9 label. The eligible pool includes local training and validation images. The test images stay clean.

**Architecture.** The dense and routed models share a feature-extractor design and a 64-unit active residual block width. One has a single block. The other has four blocks and selects the largest router probability for each image, scaling the selected update by that probability. Training adds a balancing term with weight 0.01 for the routed model. Total capacity and the training objective differ. Comparing these runs cannot attribute an effect to the router alone.

**Scoring.** The test subset has 892 examples per digit, 8,920 total. Within each participant and round, calculate recall and F1 from that participant’s confusion matrix after local training. Average scores over rounds 900 through 999, then give each participant equal weight. The hub is node 0. A leaf has exactly one link, to node 0. Each cell in the [main table](README.md) uses the same window, including the leaf and hub columns. Scores recorded immediately after aggregation answer a different question.

The earlier 800 through 899 window is retained for comparison. Two low windows do not establish a decline from clean performance. A clean counterpart for each participant and repeated random seeds would be needed to evaluate persistent damage. This is a digit-recognition experiment with simulated nodes. It does not establish performance on a live network.

## Check the saved measurements

The version 1 [manifest](provenance.json) records the original source hashes separately from the five derived files. The raw archives stay outside this repository.

- [rounds.csv](results/rounds.csv) has 6,000 rows. Each row contains means across 50 nodes, as fractions. The CNN came from the saved after-local-training curves. The dense and routed series came from the completed four-run snapshot. The snapshot rounded its curves to four decimal places. The analysis accepts differences of up to 0.006 percentage points between the means from the two sources for rounds 900 through 999.
- [devices.csv](results/devices.csv) has 600 rows. For each of six runs there are two 100-round windows for each of 50 nodes. Percentages come from archived per-node confusion matrices. Misses and false alarms are average counts per round. Node roles are derived from the common [graph](results/graph.json). The table rounds the participant means to one decimal place. Nonzero hub scores below 0.1% are shown as <0.1%.
- [routing.csv](results/routing.csv) has 2,000 rows. The four entries are fractions of test assignments per expert averaged across participants. Rounding can make the shares sum to slightly more or less than one. They cannot establish whether individual predictions were uncertain.
- [matched_fits.csv](results/matched_fits.csv) contains digit-4 true positives, false positives and false negatives for each of 480 fits. Each fit evaluated 1,000 true 4s and 9,000 other digits. No network node IDs enter this analysis.

The network arm called `sparse` is the routed classifier. The earlier study calls its expert arm `moe`. The network setup called `unbalanced` concentrates 9s at the hub, while `balanced` distributes them evenly.

## Matched study

The [frozen protocol](matched-protocol.json) and [original training source](https://github.com/flipcyde101/dEngine/tree/c1a07bcd6a39271340c1ff38a47640a450132348/examples/MoERobustness/followup) describe an earlier single-classifier design. Each of 20 cohorts had four matched starts. Each start trained three architectures under two conditions. The modified condition blended 300 selected 9s with 90% donor pixels from 4s, retaining the original labels. Each cohort used 10,000 training and 2,000 validation images. Evaluation used a shared 10,000-image holdout.

For each fit, F1 in points is `200 × TP / (2 × TP + FP + FN)`. For each start, subtract the modified score from the clean score within each model. Subtract expert loss from dense loss. Positive values mean the experts lost less. Average the four differences within each cohort. For the 20 cohort means, the interval is the mean plus or minus `2.093024054 × sample standard deviation / sqrt(20)`. The ±2-point margin applies only to that mean contrast.

The shared holdout and possible overlap among training cohorts limit generalization. The saved counts support the main calculation. They cannot reproduce image-level resampling or train a model. The 50 nodes and the 1,000 rounds in the network study are dependent observations and do not increase the matched study’s sample size.

## Individual starts and figures

The five-point check is an exploratory analysis added after the [protocol](matched-protocol.json) was fixed. For each cohort and start, use the unrounded clean F1 minus modified F1 for each model. Flag a model when that loss is at least 5 points. The [matched figure](figures/matched.svg) groups the 80 pairs into four mutually exclusive outcomes. It uses the standard dense and four-expert arms of the primary comparison. The wider dense arm remains a descriptive control.

| Outcome | Starts out of 80 |
| --- | ---: |
| Both lost at least 5 points | 11 |
| Only the dense model did | 4 |
| Only the four-expert model did | 3 |
| Neither did | 62 |

The dense model crossed this threshold in 15 starts and the expert model in 14. The one-start difference does not establish a lower risk of large losses. The ±2-point margin was specified for the average paired contrast. It is not a cutoff for individual starts.

The [network figure](figures/network.svg) uses the same participant means as the table in the README. In the [matched figure](figures/matched.svg), the horizontal line shows the interval computed above, the dot marks the estimate and the shaded area marks the two-point margin on either side of zero. The grid below it uses letters and colors to distinguish the four outcomes.

To check an existing copy from the repository root, run `python build_figures.py --check`. This reads the saved inputs and compares both SVG files byte for byte without changing them. If a figure is missing or stale, review your source files first. To regenerate both files in a writable checkout, run `python build_figures.py --write` and then repeat the check. This replaces only the two generated SVG files. The check reports `figure_error` and returns exit code 2 for missing or mismatched inputs. Restore the matching version of the measured data and protocol before retrying.

## Optional local checks with dEngine

The [offline analysis](analyze.py) and [figure generator](build_figures.py) use the Python standard library. Only the driver and its tests require dEngine and its dependencies. Use Git, an unused sibling path named `dengine-reference` and a fresh Python 3.13 environment with network access for installation. Set `LABELFLIP_ROUTED_DATA` to the local directory containing `MNIST/raw` before running the tests. The original network environment used PyTorch 2.11.0 and torchvision 0.26.0. Matching these versions alone does not guarantee identical training.

```sh
git clone https://github.com/DecentralizedLearning/dEngine.git ../dengine-reference
git -C ../dengine-reference checkout --detach e123dcc472fd015ccf60e14de30c02092e559af7
python -m pip install -e ../dengine-reference pytest
python -m pytest examples/LabelFlipRouted/tests -q
```

Tests that need MNIST skip when the raw data folder is absent. With data present, expect all 22 tests to pass. Use a fresh output location for a single setup check. The example below assumes the dataset is under `data/MNIST/raw`.

```sh
python examples/LabelFlipRouted/main.py --arm sparse --setup unbalanced --rounds 1 --seed 123 --sanity_check --dataset_directory data --output_directory outputs/check
```

The check loads the graph, model and dataset, writes setup artifacts and returns before training. The loader may download MNIST if the local data is incomplete. Use the routed driver shown above. The archived upstream helper is kept at its historical version, where running its own entry point with a sanity flag could train a model.

To plan a replication, choose `cnn`, `dense` or `sparse` and either setup. Historical runs used eight parallel clients. Omitting the sanity flag starts computation. Without a round limit the driver defaults to 1,000 rounds and both setups. Review time, storage and available compute before starting. Never reuse an existing output folder for a new run.

The original dEngine helper files are included under the [upstream MIT license](examples/LabelFlip/LICENSE). The seven imported files from the routed experiment retain their original contents. The additional [treatment checks](examples/LabelFlipRouted/tests/test_treatment.py) exercise donor choice, blending, order and quota on synthetic tensors. Reproduction here means recalculating saved scores and testing the code. A full retraining run is a separate experiment.
