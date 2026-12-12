#!/bin/bash
#SBATCH --job-name=era5_main
#SBATCH --output=era5_main_%j.log
#SBATCH --error=era5_main_%j.err
#SBATCH --partition=defq
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --time=12:00:00

# ============================================================
# BANG MAIN (tab:main_nmse) tren ERA5 va/hoac WEATHER-5K
# Submit:  sbatch run_era5_main.sh
#
# Chay run_main.py (duong duy nhat sinh ra cac cot ma ban thao can:
# nmse, mae, rmse, moran_I, phys_residual_abs_mean, latency, per-variable).
# KHONG dung kernel Kaggle cu cho bang main.
#
# BANG MAIN CAN 6 COT. Script nay sinh 4 cot dau:
#   greedy (Zero-shot), bon_physics (Best-of-N + phys.), full (Ours),
#   va cac hang leave-one-out / oracle / random_selection.
# 3 cot con lai (random_search, turbo1, cem) phai bat bang SEARCH_BASELINES,
# neu khong thi CSV se thieu chung:
#   SEARCH_BASELINES="random_search,turbo1,cem" sbatch run_era5_main.sh
#
# Ghi de bang bien moi truong khi can:
#   DATASET=weather5k BACKBONE=timesfm25 SEEDS="0 1 2" \
#   SEARCH_BASELINES="random_search,turbo1,cem" OUT_DIR=out_main \
#   sbatch run_era5_main.sh
#
# Chay du 4 backbone cho bang main (moi backbone 1 job):
#   for bb in timesfm25 moirai2 timesfm3 chronos2; do
#     SEARCH_BASELINES="random_search,turbo1,cem" BACKBONE=$bb sbatch run_era5_main.sh
#   done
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

DATASET="${DATASET:-era5}"
BACKBONE="${BACKBONE:-timesfm3}"
SEEDS="${SEEDS:-0 1 2}"

# --- DATA: .nc / .npz bi gitignore, KHONG co qua git ---
# scp era5_test_2017_2018_hydro.nc era5_val_2015_2016_hydro.nc user18@172.16.3.8:~/binhnkt/
# scp test_2023.npz val_2022.npz user18@172.16.3.8:~/binhnkt/
case "$DATASET" in
  era5)
    NEED="era5_test_2017_2018_hydro.nc era5_val_2015_2016_hydro.nc"
    H=512; P=64
    ;;
  weather5k)
    NEED="test_2023.npz val_2022.npz"
    H=48; P=24
    ;;
  *)
    echo "!!! DATASET khong biet: $DATASET (chi nhan era5 hoac weather5k)"; exit 1
    ;;
esac
for f in $NEED; do
  if [ ! -f "$f" ]; then
    echo "!!! THIEU $f trong $(pwd)"
    echo "    scp file nay len server roi sbatch lai."
    exit 1
  fi
done

# 3 cot search cua bang main chi co khi bat co nay.
SEARCH_ARGS=""
if [ -n "${SEARCH_BASELINES:-}" ]; then
  SEARCH_ARGS="--search-baselines ${SEARCH_BASELINES}"
fi

python -u run_main.py --backbone "$BACKBONE" --dataset "$DATASET" --data-root . \
  --history "$H" --prediction "$P" --n-samples 20 --k-physics 10 \
  --seeds $SEEDS $SEARCH_ARGS \
  --out-dir "${OUT_DIR:-out}" --tag "${TAG:-${DATASET}_${BACKBONE}_main}"
