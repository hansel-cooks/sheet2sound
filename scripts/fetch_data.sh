#!/usr/bin/env bash
# Download and extract the three public datasets used by Sheet2Sound into data/.
# The official CVC-MUSCIMA page (cvc.uab.es) was offline (HTTP 404) in Nov 2026, so the
# mirrors maintained with the omrdatasettools package are used (see DEVLOG.md).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw data/ext
M=https://github.com/apacha/OMR-Datasets/releases/download/datasets
curl -L -o data/raw/MUSCIMA-pp_v2.0.zip https://github.com/OMR-Research/muscima-pp/releases/download/v2.0/MUSCIMA-pp_v2.0.zip
curl -L -o data/raw/CVC_MUSCIMA_PP_Annotated-Images.zip $M/CVC_MUSCIMA_PP_Annotated-Images.zip
curl -L -o data/raw/HOMUS.zip $M/HOMUS.zip
curl -L -o data/raw/CVCMUSCIMA_SR.zip $M/CVCMUSCIMA_SR.zip   # ~2 GB, only for staff evaluation
for z in MUSCIMA-pp_v2.0 HOMUS CVC_MUSCIMA_PP_Annotated-Images; do
  mkdir -p data/ext/$z && unzip -q -o data/raw/$z.zip -d data/ext/$z
done
mkdir -p data/ext/CVCMUSCIMA_SR && unzip -q -o data/raw/CVCMUSCIMA_SR.zip -x "*.DS_Store" -d data/ext/CVCMUSCIMA_SR
