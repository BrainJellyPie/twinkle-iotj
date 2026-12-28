# TWINKLE

Code for the paper "Detecting Motion on Unseen Wi-Fi Receivers by Learning Their Noise While People Walk" by Minhyeok Lee, School of Electrical and Electronics Engineering, Chung-Ang University.

TWINKLE detects a moving person from the amplitude of Wi-Fi channel state information. Each receiver measures its own noise in the upper part of the Doppler band, a network trained only on synthetic rooms scores the spectrum in units of this noise, and windows with shuffled packets provide the threshold. No recording of the empty room is needed.

This repository contains the computation code. Recordings, trained weights and results are not included. They are downloaded or created by the steps below.

## Folders

| Folder | Content |
|---|---|
| `twinkle/` | Preparation of the recordings, noise measurement and spectrum (`spec.py`), simulator (`sim.py`), detector (`net.py`), compared methods (`baselines.py`, `classical.py`), and all paths (`paths.py`) |
| `analysis/` | Further experiments, tables, and tests |
| `figures/` | The seven figures and their fonts |
| `scripts/` | Download of the recordings |
| `data/`, `results/` | Created by the steps below and ignored by Git |

## Environment

The results were computed with Python 3.13 on Linux with a CPU. A GPU is not used.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

All paths are relative to the repository. To keep the data or the results in another place, set `TWINKLE_DATA` or `TWINKLE_RESULTS` to a folder before running a step. About 22 GB of free space is required: 10 GB for the recordings, 6.5 GB for the common format, and 5 GB for features, synthetic windows, and scores.

## Input data

```bash
bash scripts/download_data.sh
```

The script stores the public recordings in `data/raw/` with the file names that `twinkle/prep.py` expects. It needs `curl` and Python.

| Key | Receiver in the paper | Source | Files in `data/raw/` |
|---|---|---|---|
| `wall` | Wallhack | doi:10.5281/zenodo.15147388 | `wallhack.zip` |
| `do3` | 3DO | doi:10.5281/zenodo.10925351 | `3do.zip` |
| `rip` | RippleSign | doi:10.57967/hf/12770 | `rip/` |
| `bed` | Bedroom | doi:10.5281/zenodo.23413274 | `bed_R1.zip` to `bed_R3.zip` |
| `rpi` | RPi 4 | doi:10.5281/zenodo.5616432 | `rpi.zip` |
| `intel` | Intel AX | doi:10.5281/zenodo.20122379 | `ax_*.csv` |
| `i5300`, `c_i5300` | Intel 5300, two further offices | doi:10.5281/zenodo.3677366 | `i5300_*.json.gz`, `i5300_annotations.csv` |
| `asus`, `c_asus` | Asus AX, Asus AX at 20 MHz | doi:10.5281/zenodo.17225694 | `ax40/` (unpacked `ax40.zip`), `ax20.zip` |
| `c_tp` | ESP32-S3 boards | doi:10.57967/hf/12806 | `tp/` |

Keys that begin with `c_` are the held-out collections. The recordings are subject to the terms of their providers.

Each recording becomes one file `data/common/<key>__<recording>.npz` with the amplitudes `A` (packets by subcarriers), the arrival times `t` in seconds, the subcarrier positions `sc` in MHz, the view `look` of every subcarrier, one label `y` per packet (0 empty, 1 at rest, 2 moving, 3 other activity, -1 unknown), and the names of the chip and the link. The first lines of `twinkle/prep.py` describe this format. No pretrained model is needed, since all weights are trained by the steps below.

## Protocol

The scripts follow the protocol of the paper without further options.

- **Windows.** Adjacent windows of 4 s with a single label, or 2.9 s for RPi 4. The two held-out Intel 5300 offices use every second window. `run_all.sh` passes these values.
- **Training of TWINKLE.** 72,000 synthetic windows (`gen.py` with the seeds 71 and 72) and three networks with the seeds 0 to 2, whose scores are averaged. No recording is used for training.
- **Training of the compared networks.** The tested receiver is left out. Each of the seven other receivers contributes at most 900 empty and 900 moving windows, and 10% of them are set aside for the threshold, which is the 99% quantile of their empty windows. LeNet, ResNet, CNN+GRU, AdaBN, TENT, T3A, and the network of TWINKLE trained on real recordings (`spec`) use the seeds 0 to 2. The others use the seed 0.
- **Threshold of TWINKLE.** The larger value of zero and the 99% quantile of the scores of the shuffled windows of the tested link.
- **Averages.** False alarm and detection rates are computed for links with at least eight windows of the class, averaged first over the links of a receiver and then over seven receivers. Intel AX is reported separately. Windows with the labels 1 and 3 enter the noise reference but neither rate.
- **Calibrated detectors.** The first half of the empty windows of a link is used for calibration, or its first 30 empty windows (at most the first half) for the quiet period, and the other windows for the test.
- **Held-out collections.** They are tested with the trained networks and settings of the main comparison.

## Steps

All steps in order:

```bash
bash run_all.sh
```

A single stage, for example only the tables:

```bash
bash run_all.sh tables
```

| Stage | Commands | Output |
|---|---|---|
| `prepare` | `twinkle/prep.py` | `data/common/`: amplitude, arrival times, and labels of every recording |
| `features` | `twinkle/features.py` | `data/feat/`: windows with their spectra, shuffled spectra, inputs of the compared networks, and motion statistics |
| `train` | `twinkle/gen.py`, `twinkle/train.py`, `analysis/synth_grid.py` | `data/sim/`: synthetic windows. `data/models/`: detectors |
| `compare` | `twinkle/classical.py`, `twinkle/baselines.py`, `twinkle/collect.py` | `data/scores/`: scores of all methods. `results/results.json` |
| `analyse` | `analysis/absolute.py`, `synth_nets.py`, `heldout.py`, `all_windows.py`, `reference.py`, `reference_split.py`, `settings.py`, `rate.py`, `inject_real.py`, and `twinkle/inject.py` | `results/`: one file per experiment |
| `tables` | the scripts in the next table | `results/tables/*.tex`: rows of the tables |
| `figures` | `figures/figdata_spectra.py`, `figdata_timeline.py`, `make_figures.py` | `results/figures/*.pdf` |

`run_all.sh` lists the arguments of every command. The training of the compared networks takes most of the time. `twinkle/baselines.py` skips finished files, so an interrupted `compare` stage continues where it stopped.

## Where the results of the paper come from

| Result | Script | File in `results/` |
|---|---|---|
| Table II | `analysis/data_table.py` | printed |
| Table III | `analysis/main_tables.py` | `tables/main_rows.tex` |
| Table IV | `analysis/alarm_rules.py` | `tables/alarms.tex` |
| Tables S1, S3, S4, S14 | `analysis/thresholds.py` | `tables/sup_settings.tex`, `sup_rate.tex`, `sup_quantile.tex`, `sup_thresholds.tex` |
| Tables S5, S7, S9, S13 | `analysis/main_tables.py` | `tables/sup_components.tex` and `sup_synth.tex`, `sup_reference.tex`, `sup_receivers.tex`, `sup_tests.tex` |
| Tables S6, S8, S10, S11, S12 | `analysis/extra_tables.py` | `tables/sup_variants.tex`, `sup_split.tex`, `sup_links.tex`, `sup_groups.tex`, `sup_init.tex` |
| Table S15 | `analysis/alarm_rules.py` | `tables/sup_alarms.tex` |
| Tables S16 to S19, S22 | `analysis/extra_tables.py` | `tables/sup_all.tex`, `sup_inject.tex`, `sup_real.tex`, `sup_depth90.tex`, `sup_packets.tex` |
| Values behind Table S16, Tables S17 to S19, and Fig. 7(a) to (c) | `analysis/all_eval.py`, `limits.py` | `all_windows.json`, `limits.json` |
| Tables S20, S21 | `analysis/heldout_table.py` | `tables/sup_heldout.tex`, `sup_confirm.tex` |
| Intervals with simultaneous links as one unit | `analysis/clusters.py` | printed |
| Single numbers quoted in the text of the paper and the supplement | `analysis/text_numbers.py` | printed |
| Walks by duration, slow fluctuation, packet pairs of Asus AX, training without Intel AX, numbers of weights and multiplications | `analysis/walk_duration.py`, `slow_fluctuation.py`, `packet_pairs.py`, `without_intel.py`, `twinkle/cost.py` | printed |
| Figs. 1 to 7 | `figures/fig_method.py`, `fig_null.py`, `fig_gallery.py`, `fig_main.py`, `fig_timeline.py`, `fig_parts.py`, `fig_limits.py` | `figures/fig1_method.pdf` to `fig7_limits.pdf` |

Tables I and S2 contain no computed values. In the score and table code, `far` is the false alarm rate, `det` the detection rate, and a link is one receiving device in one placement.

## Reproducibility

All random numbers have fixed seeds, and `run_all.sh` limits the numerical libraries to one thread, because the number of threads changes the rounding of sums. `requirements.txt` lists the package versions of the paper.

ResNet and TCN, including the variants of ResNet, can still differ between computers. Their convolutions are computed in bfloat16, and the rounding depends on whether the processor supports this format. When such a network is trained again on another processor, its rates can change by a few percentage points.

## Sources

The compared methods are implementations for this repository after the published descriptions, which the paper cites: WiDetect, the threshold of Otsu, AR-Alarm, the calibration of OpenCSI, the network types of the SenseFi benchmark, DANN, CORAL, MixStyle, AdaBN, TENT, and T3A.

The font files in `figures/fonts/` are a version of Inter 4.0 with quadratic outlines, renamed to InterTT, under the SIL Open Font License 1.1 (`figures/fonts/OFL.txt`). The recordings are not part of this repository. Please cite their authors as given at the sources above.
