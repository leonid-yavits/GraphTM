#!/bin/bash
# Downloads the public datasets into the paths the scripts expect. Run from the repository root.
set -e
mkdir -p data_dl datasets
# TU benchmarks with the 10-fold splits of the GIN code (commit 9a2ce8a was used)
git clone https://github.com/weihua916/powerful-gnns.git data_dl/pg
(cd data_dl/pg && git checkout 9a2ce8a)
unzip -q data_dl/pg/dataset.zip -d datasets
# Promoter sets of Umarov and Solovyev (2017) (commit b4d2949 was used)
git clone https://github.com/solovictor/CNNPromoterData.git data_dl/promoters
(cd data_dl/promoters && git checkout b4d2949)
