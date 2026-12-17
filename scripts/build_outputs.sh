#!/bin/bash
# Rebuild summaries, decisions, Figure 2, Table S2 and the numbers quoted in the text from the per-image results in OUT.
# Usage: build_outputs.sh OUT   (e.g. bash scripts/build_outputs.sh results)
set -e
C=$(dirname "$(readlink -f "$0")"); O=$1
python3 -I $C/summarize.py $O unet > $O/summary_unet.txt
python3 -I $C/summarize.py $O vit > $O/summary_vit.txt
python3 -I $C/make_decisions.py $O unet $O/decisions_unet > $O/decisions_unet.txt
python3 -I $C/make_decisions.py $O vit $O/decisions_vit > $O/decisions_vit.txt
python3 -I $C/table_s2.py $O > /dev/null
python3 -I $C/report_numbers.py $O unet > $O/numbers_unet.txt 2>&1
python3 -I $C/report_numbers.py $O vit > $O/numbers_vit.txt 2>&1
if ls $O/unet_s*_calib.csv > /dev/null 2>&1; then
  python3 -I $C/calibration.py $O > $O/calibration90_unet.txt 2>&1
  python3 -I $C/make_figure.py $O $O/fig2_floodmap
fi
echo built
