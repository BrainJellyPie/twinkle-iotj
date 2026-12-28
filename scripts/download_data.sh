#!/usr/bin/env bash
# Downloads the public recordings to data/raw (or $TWINKLE_DATA/raw), about 9 GB. Finished files are skipped, so the script can be started again after an interruption.
# The recordings stay under the terms of their providers, see README.md.
set -euo pipefail
cd "$(dirname "$0")/.."
RAW="${TWINKLE_DATA:-data}/raw"; mkdir -p "$RAW/rip" "$RAW/tp"; cd "$RAW"
Z=https://zenodo.org/api/records
H=https://huggingface.co/datasets/TaeyounKim
get() { if [ ! -s "$1" ]; then echo "$1"; curl -fL --retry 6 --retry-delay 8 -C - -o "$1.part" "$2" && mv "$1.part" "$1"; fi; }

get wallhack.zip "$Z/15147388/files/wallhack1.8k.zip/content"                      # Wallhack
get 3do.zip "$Z/10925351/files/3DO.zip/content"                                    # 3DO
for d in e3_walk/r01_20261021-181014 e3_walk/r02_20261021-181514 e3_walk/r03_20261021-182014 e2_empty/r01_20261021-020010 e2_empty/r02_20261021-021210 e2_empty/r03_20261021-022410 e2_empty/r04_20261021-023610 e2_empty/r05_20261021-024810 e4_refap/r01_20261021-030153 e4_refap/r02_20261021-031353; do
  n=${d/\//_}; n=${n%%_2026*}                                                      # RippleSign: e3_walk_r01.B1.csv and so on
  for f in B1.csv B2.csv B3.csv B4.csv events.csv; do get "rip/$n.$f" "$H/ESP32-CSI-RippleSign/resolve/main/data/$d/$f"; done
done
for r in R1 R2 R3; do get "bed_$r.zip" "$Z/23413274/files/sessions_$r.zip/content"; done    # Bedroom
get rpi.zip "$Z/5616432/files/data.zip/content"                                    # RPi 4
for k in 20MHz_Empty 20MHz_OneSitting_IFcomputer 20MHz_OneSittingOneWalking 160MHz_Empty 160MHz_OneSitting_IFcomputer 160MHz_OneSittingOneWalking 20MHz_Empty_for_WiSENSE26Paper 20MHz_OneSitting_IFcomputer_for_WiSENSE26Paper 20MHz_OneSitting_for_WiSENSE26Paper 20MHz_OneSitting_OneWalking_for_WiSENSE26Paper; do
  get "ax_$k.csv" "$Z/20122379/files/CSI_complex1_aligned_fixedPiOffset_$k.csv/content"       # Intel AX
done
get i5300_annotations.csv "$Z/3677366/files/annotations.csv/content"               # Intel 5300: offices A and B, held-out offices C and D
for k in 128a-54 260-4 260-6 260-8 G19-13 G21-22; do get "i5300_$k.json.gz" "$Z/3677366/files/$k.csi.json.gz/content"; done
get ax40.zip "$Z/17225694/files/40MHz.zip/content"                                 # Asus AX
get ax20.zip "$Z/17225694/files/20MHz.zip/content"                                 # Asus AX, 20 MHz (held-out)
[ -d ax40/40MHz ] || python3 -m zipfile -e ax40.zip ax40
for m in 1353 1354 1355 1356 1357 1358 1359 1400; do get "tp/A_$m.csv" "$H/ESP32-CSI-TimingPitfalls/resolve/main/data/A_rpi_20260916/csi_20260916_${m}_normal_empty.csv"; done    # ESP32-S3 boards (held-out)
