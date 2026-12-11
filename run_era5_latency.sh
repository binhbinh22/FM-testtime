#!/bin/bash
#SBATCH --job-name=era5_latency
#SBATCH --output=era5_latency_%j.log
#SBATCH --error=era5_latency_%j.err
#SBATCH --partition=defq
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --time=12:00:00

# ============================================================
# DO THOI GIAN CHAY tren ERA5 (bang budget B = 1,4,8,12,16,20,32)
# Submit:  sbatch run_era5_latency.sh
#
# Chay qua run_experiments.sh stage `budget`. LUU Y: run_experiments.sh
# mac dinh PYTHON=.venv/bin/python (venv cua may local, KHONG co tren server)
# nen bat buoc phai truyen PYTHON=python.
#
# CANH BAO ve chat luong so: run_main.py hien (a) gop thoi gian anchor vao
# backbone_s, (b) de t_ver trum ca khoi search baseline, (c) thieu
# torch.cuda.synchronize() quanh cac moc do. Sua 3 cho nay truoc khi lay so
# latency dua vao ban thao.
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

for f in era5_test_2017_2018_hydro.nc era5_val_2015_2016_hydro.nc; do
  if [ ! -f "$f" ]; then
    echo "!!! THIEU $f trong $(pwd) — scp len roi sbatch lai."
    exit 1
  fi
done

PYTHON=python STAGES="${STAGES:-budget}" DATASETS=era5 \
  BACKBONES="${BACKBONE:-timesfm3}" \
  BUDGETS="${BUDGETS:-1 4 8 12 16 20 32}" SEEDS="${SEEDS:-0 1 2}" \
  OUT_DIR="${OUT_DIR:-out_latency}" \
  bash run_experiments.sh
