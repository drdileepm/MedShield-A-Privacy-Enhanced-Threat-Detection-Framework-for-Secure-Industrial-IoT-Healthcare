#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# download_dataset.sh
# MedShield — BoT-IoT Dataset Download Instructions
# ─────────────────────────────────────────────────────────────────────────────
# The BoT-IoT dataset is hosted by the University of New South Wales (UNSW).
# It must be downloaded manually due to access registration requirements.
#
# Official page:
#   https://research.unsw.edu.au/projects/bot-iot-dataset
#
# Steps:
#   1. Visit the URL above and register for access.
#   2. Download the CSV files (UNSW_2018_IoT_Botnet_Full5pc_*.csv).
#   3. Place all CSV files in:  data/raw/
# ─────────────────────────────────────────────────────────────────────────────

set -e

RAW_DIR="data/raw"
PROC_DIR="data/processed"

mkdir -p "$RAW_DIR" "$PROC_DIR"

echo ""
echo "============================================================"
echo "  MedShield — BoT-IoT Dataset Setup"
echo "============================================================"
echo ""
echo "  The BoT-IoT dataset cannot be downloaded automatically."
echo "  Please follow these steps:"
echo ""
echo "  1. Visit: https://research.unsw.edu.au/projects/bot-iot-dataset"
echo "  2. Register and download the 5% CSV files:"
echo "       UNSW_2018_IoT_Botnet_Full5pc_1.csv"
echo "       UNSW_2018_IoT_Botnet_Full5pc_2.csv"
echo "       ... (all partitions)"
echo ""
echo "  3. Place the CSV files in:  $RAW_DIR/"
echo ""
echo "  4. Run preprocessing:"
echo "       python -m src.preprocessing.data_loader \\"
echo "         --input $RAW_DIR/ --output $PROC_DIR/"
echo ""
echo "============================================================"
echo ""

# Check if files are already present
if ls "$RAW_DIR"/*.csv 1>/dev/null 2>&1; then
    echo "  CSV files detected in $RAW_DIR/ — ready to preprocess."
    echo ""
    read -p "  Run preprocessing now? [y/N] " ans
    if [[ "$ans" =~ ^[Yy]$ ]]; then
        python -m src.preprocessing.data_loader \
            --input "$RAW_DIR/" --output "$PROC_DIR/"
        echo "  Preprocessing complete. Files saved to $PROC_DIR/"
    fi
else
    echo "  No CSV files found in $RAW_DIR/."
    echo "  Please download the dataset and re-run this script."
fi
