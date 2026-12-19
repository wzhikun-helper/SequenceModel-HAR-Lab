# SequenceModel-HAR-Lab

[简体中文](README.md) · English · [Experiment registry](docs/experiment_registry.md#第五次学习多视图实验) · [Project status](PROGRESS.md)

## Study 5: Do time and time–frequency views of the same motion complement each other?

[Desktop report · 14 pages](reports/fifth_delivery/report.pdf) · [Mobile report · 28 pages](reports/fifth_delivery/mobile.pdf) · [Lecture checklist](reports/fifth_delivery/CHECKLIST.md) · [Original report · 16 pages](reports/fifth_v1/report.pdf) · Reports in Chinese

On six-class UCI HAR, **feature concatenation (C) outscored each single branch on the test set for all three seeds**. Averaging the two branches’ class probabilities (D) scored 0.832 percentage points higher than C on average on the test set, but 1.220 points lower on validation. The rankings reverse, so the test ranking should not guide model selection.

![One window feeds a temporal CNN and a spectrogram CNN. Four models fuse features; D averages the class probabilities of R and I.](docs/fifth-views.svg)

Raw denotes standardized time series. The second view is the log magnitude of the short-time Fourier transform (STFT) of the same window, not an independent sensor. The diagram shows encoder designs, not shared trained weights. Only D reuses the best R and I checkpoints from the same seed. In X, 32 temporal positions query 16 spectrogram positions. [Implementation](src/har_lab/fusion.py) · [Frozen configuration](configs/fifth_v1.json)

### Seven comparisons across three seeds

Scores are six-class Macro-F1 (%). Columns 42–44 identify seeds; SD is the sample standard deviation in percentage points. Six models trained separately for each seed yield 18 runs. Three additional D evaluations bring the total to 21 results.

| Group | Method | Test 42 | Test 43 | Test 44 | Test mean ± SD | Val. mean |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| R | Time series | 93.955 | 94.335 | 94.282 | 94.191 ± 0.206 | 96.637 |
| I | Spectrogram | 94.183 | 94.983 | 95.054 | 94.740 ± 0.484 | 90.979 |
| C | Pooled concatenation | 97.382 | 97.894 | 96.692 | 97.322 ± 0.603 | 97.282 |
| D | Probability average | 98.313 | 98.344 | 97.806 | 98.154 ± 0.302 | 96.061 |
| Gpost | Gate after pooling | 97.293 | 97.558 | 96.797 | 97.216 ± 0.386 | 97.147 |
| Gpre | Gate at four positions, then pool | 97.166 | 96.663 | 98.110 | 97.313 ± 0.735 | 97.400 |
| X | Raw queries STFT | 96.979 | 96.528 | 96.684 | 96.730 ± 0.229 | 97.381 |

X has 66,304 more parameters than C but scored lower on all three seeds, by 0.592 points on average. Gpre beat C on seed 44 but not on the other two. Sections 07–08 show how fusion can both correct and introduce sitting/standing errors.

[Per-run results](reports/fifth_v1/tables/runs.csv) · [Summary statistics](reports/fifth_v1/tables/summary.csv) · [Paired differences](reports/fifth_v1/tables/paired.csv) · [Confusion matrices](reports/fifth_v1/tables/confusions.csv)

### Evaluation scope and differences from the lecture

- [UCI HAR protocol](docs/data_protocol.md): 10,299 windows from 30 people, with 128 samples at 50 Hz on nine channels. Training, validation and official test sets contain 17, 4 and 9 disjoint participants (6,037, 1,315 and 2,947 windows). Only training data determined the standardization parameters.
- Checkpoints were selected by validation Macro-F1, then lower validation loss, then earlier epoch. All 18 selections were locked before scheduled testing. **Earlier studies used this official test set.** The seeds share a single participant split: their spread measures training variability, not generalization across splits.
- **Strict replication of the lecture architecture: PARTIAL.** The STFT shape was `9×17×17`, not `9×9×29`. Both encoders, Gpre and X also differ. The two editions share [LaTeX source](reports/fifth_delivery/report.tex). Sections 01–02 document the differences; sections 09–12 cover the eight questions.

## Three-minute public check

Use Git and Python 3 (e.g. 3.11) in a new parent directory. Allow extra time for downloading. If already on this branch, start with the first Python command at the repository root.

```sh
git clone --branch experiment/fifth-har-v1 --single-branch https://github.com/wzhikun-helper/SequenceModel-HAR-Lab.git
cd SequenceModel-HAR-Lab
python -I -S -B -X utf8 scripts/verify_fifth.py
python -I -S -B -X utf8 reports/fifth_delivery/verify.py
python -B -X utf8 scripts/check_public_docs.py
python -I -S -B -m unittest discover -s tests -v
```

Look for `PUBLIC_PASS` (60 archived files and statistics), `DELIVERY_PASS` (30 delivery files and report values), documentation `PASS` and unit test `OK`. These standard-library checks neither download data nor run models or render PDFs. They do not validate private checkpoints or per-window predictions. [Scope and dependencies](docs/verification.md) · [Study 5 CI](.github/workflows/fifth-public.yml)

## Earlier studies and learning records

[Signals and data](docs/day01/README.md) · [CNN implementation](docs/day02_cnn.md) · [Study 4 and 48 questions](reports/fourth_plan_final_archive_20261123/README.md) · [Study 5 notes](learning_notes/fifth_v1.md) · [Report index](reports/README.md)

<details>
<summary>Earlier baselines and ablations (model letters are local to each study)</summary>

### Four Seed42 baselines

CNN uses local convolution, GRU uses gated state, Transformer uses self-attention and positional encoding, and Mamba uses a selective state-space block.

| Model | Accuracy | Macro-F1 | Loss | Parameters | Device |
| --- | --- | --- | --- | --- | --- |
| CNN A | 89.7523% | 89.8202% | 0.290570 | 27,270 | CPU |
| GRU B | 91.8222% | 91.9444% | 0.255319 | 14,790 | CPU |
| Transformer C | 88.0896% | 88.0326% | 0.425905 | 34,502 | CPU |
| Mamba D | 88.7004% | 88.8610% | 0.379041 | 33,670 | RTX 3090 |

All four runs use the same official test set. GRU has the highest Macro-F1 among these runs. One seed does not establish a general architecture ranking, and training times across CPU and GPU lack a common hardware basis. [Per-run configurations and evidence](docs/experiment_registry.md)

### Three-seed CNN ablation

Macro-F1 is reported as a percentage. The residual MLP and SE add the same number of parameters.

| Group | Seed42 | Seed43 | Seed44 | Mean |
| --- | --- | --- | --- | --- |
| A · CNN | 89.8202 | 88.5241 | 90.0424 | 89.4623 |
| B · CNN + SE | 89.7161 | 91.1212 | 89.5221 | 90.1198 |
| C · CNN + residual MLP | 89.6185 | 92.1449 | 88.6817 | 90.1484 |

SE averages **+0.6575 pp** over the original CNN and improves only on Seed43. It averages **−0.0286 pp** relative to the parameter-matched residual MLP. These runs provide insufficient evidence of a stable independent gain. [Paired results and sample standard deviations](docs/experiment_registry.md#cnn-三种子消融)

### GRU Task03 GPU three-seed results

| Seed | Accuracy | Macro-F1 | Loss |
| --- | --- | --- | --- |
| 42 | 91.2793% | 91.3919% | 0.362237 |
| 43 | 89.7523% | 89.8447% | 0.313432 |
| 44 | 90.7024% | 90.7504% | 0.352929 |
| Mean | 90.5780% | 90.6623% | 0.342866 |

These are separate RTX 3090 runs. The historical CPU GRU Seed42 remains a separate record; both hardware and software differ. All three seeds share the same participant split and reflect training variability on that split. Sitting has the lowest F1 across all three seeds. [Task03 per-class results](reports/gru_multiseed_task03_20261123/comparison.md)

</details>

[Documentation](docs/README.md) · [Script index](scripts/README.md) · [Study 5 archive](reports/fifth_v1/README.md) · [Project skill](.agents/skills/uci-har-experiment-workflow/SKILL.md) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)

Dataset: [Human Activity Recognition Using Smartphones · UCI · CC BY 4.0](https://doi.org/10.24432/C54S4K).
