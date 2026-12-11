#!/bin/bash
#SBATCH --job-name=era5_main
#SBATCH --output=era5_main_%j.log
#SBATCH --error=era5_main_%j.err
#SBATCH --partition=defq
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --time=12:00:00

# ============================================================
# BANG MAIN tren ERA5 (z500/z1000/t850 + hydrostatic, TimesFM-3.0)
# Submit:  sbatch run_era5_main.sh
#
# Chay run_main.py (duong duy nhat sinh ra cac cot ma ban thao can:
# nmse, mae, rmse, moran_I, phys_residual_abs_mean, latency, per-variable).
# KHONG dung kernel Kaggle cu cho bang main.
#
# Ghi de bang bien moi truong khi can:
#   WORKDIR=~/binhnkt CONDA_SH=/opt/conda/etc/profile.d/conda.sh \
#   CONDA_ENV=stllm BACKBONE=timesfm3 OUT_DIR=out sbatch run_era5_main.sh
# ============================================================

CONDA_SH="${CONDA_SH:-/home/user18/miniconda3/etc/profile.d/conda.sh}"
if [ -f "$CONDA_SH" ]; then
  # shellcheck disable=SC1090
  source "$CONDA_SH"
  conda activate "${CONDA_ENV:-stllm}"
else
  echo "!!! KHONG thay $CONDA_SH"
  echo "    Dang dung python trong PATH: $(command -v python || echo 'KHONG CO PYTHON')"
  echo "    Sua lai bang: CONDA_SH=/duong/dan/that/etc/profile.d/conda.sh sbatch $0"
fi

cd "${WORKDIR:-/home/user18/binhnkt}"
export PYTHONUNBUFFERED=1

# --- DATA: .nc bi gitignore, KHONG co qua git ---
# scp era5_test_2017_2018_hydro.nc era5_val_2015_2016_hydro.nc user18@172.16.3.8:~/binhnkt/
for f in era5_test_2017_2018_hydro.nc era5_val_2015_2016_hydro.nc; do
  if [ ! -f "$f" ]; then
    echo "!!! THIEU $f trong $(pwd)"
    echo "    scp file nay len server roi sbatch lai."
    exit 1
  fi
done

python -u run_main.py --backbone "${BACKBONE:-timesfm3}" --dataset era5 --data-root . \
  --history 512 --prediction 64 --n-samples 20 --k-physics 10 \
  --seeds 0 1 2 --out-dir "${OUT_DIR:-out}" --tag "era5_${BACKBONE:-timesfm3}_main"
