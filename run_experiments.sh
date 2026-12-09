#!/bin/bash
# ============================================================================
# Chay bang main (4 backbone x 2 dataset) + cac ablation.
#
# CHI la script dieu phoi: no goi run_main.py nhieu lan voi tham so khac nhau.
# Khong chua logic thi nghiem (logic nam trong run_main.py / ttc_core.py).
#
# Quyet dinh da chot (docs/DESIGN_backbone_parameterized_kernel.md):
#
# CACH DUNG
#   # Tat ca (main + ablation + ksweep + lambda + search), ghi vao out/
#   bash run_experiments.sh
#
#   # Chi bang main
#   STAGES=main bash run_experiments.sh
#
#   # Chay nhanh de thu (it o, 1 cua so, 1 seed)
#   MAX_UNITS=128 N_WINDOWS=1 SEEDS=0 bash run_experiments.sh
#
#
# BIEN MOI TRUONG
#   DATA_ROOT   goc chua du lieu            (mac dinh: .)
#   OUT_DIR     noi ghi ket qua             (mac dinh: out)
#   BACKBONES   danh sach backbone          (mac dinh: timesfm25 moirai2 timesfm3 chronos2)
#   DATASETS    danh sach dataset           (mac dinh: era5 weather5k)
#   SEEDS       seed cho sampling copula    (mac dinh: 0 1 2)
#   N_WINDOWS   so cua so thoi gian         (mac dinh: theo dataset)
#   MAX_UNITS   gioi han so don vi lay mau  (mac dinh: rong = dung het)
#   HISTORY     so buoc lich su L_H         (mac dinh: rong = theo DATASET_CFG)
#   PREDICTION  so buoc du bao L_F          (mac dinh: rong = theo DATASET_CFG)
#   STAGES      main arch budget cluster ksweep lambda search   (mac dinh: tat ca)
#   BUDGETS     cac muc N cho budget        (mac dinh: 1 4 8 12 16 20 32)
#   KSWEEP      cac muc K cho bang physic   (mac dinh: 1 5 10 15 20)
#   LAMBDA3     cac muc w_spatial           (mac dinh: 0 0.5 1.0 2.0)
#   SEARCH      baseline search             (mac dinh: bon_quantile,random_search,turbo1,cem)
#   SCORE_NORM  none|z                      (mac dinh: none = Eq. composite)
#   PYTHON      interpreter                 (mac dinh: .venv/bin/python)
#
# LUU Y VE SCORE_NORM:  dinh nghia E = l1*V_trend + l2*V_freq +
# l3*V_spat tren gia tri THO (ham co dinh cua candidate). 
# ============================================================================
set -u

DATA_ROOT="${DATA_ROOT:-.}"
OUT_DIR="${OUT_DIR:-out}"
BACKBONES="${BACKBONES:-timesfm25 moirai2 timesfm3 chronos2}"
DATASETS="${DATASETS:-era5 weather5k}"
SEEDS="${SEEDS:-0 1 2}"
N_WINDOWS="${N_WINDOWS:-}"
MAX_UNITS="${MAX_UNITS:-}"
HISTORY="${HISTORY:-}"
PREDICTION="${PREDICTION:-}"
STAGES="${STAGES:-main arch budget cluster ksweep lambda search}"
BUDGETS="${BUDGETS:-1 4 8 12 16 20 32}"
KSWEEP="${KSWEEP:-1 5 10 15 20}"
LAMBDA3="${LAMBDA3:-0 0.5 1.0 2.0}"
SEARCH="${SEARCH:-bon_quantile,random_search,turbo1,cem}"
SCORE_NORM="${SCORE_NORM:-none}"
PYTHON="${PYTHON:-.venv/bin/python}"

mkdir -p "$OUT_DIR"
LOG="$OUT_DIR/run_experiments.log"
echo "=== run_experiments.sh bat dau $(date -u +%Y-%m-%dT%H:%M:%SZ) ===" | tee -a "$LOG"
echo "backbones=$BACKBONES" | tee -a "$LOG"
echo "datasets=$DATASETS seeds=$SEEDS stages=$STAGES score_norm=$SCORE_NORM" | tee -a "$LOG"

# Tham so chung, ghep lai thanh chuoi de truyen cho moi lan goi.
COMMON="--data-root $DATA_ROOT --out-dir $OUT_DIR --score-norm $SCORE_NORM"
[ -n "$MAX_UNITS" ] && COMMON="$COMMON --max-units $MAX_UNITS"
[ -n "$HISTORY" ] && COMMON="$COMMON --history $HISTORY"
[ -n "$PREDICTION" ] && COMMON="$COMMON --prediction $PREDICTION"
if [ -n "$N_WINDOWS" ]; then
  NW="--n-windows $N_WINDOWS"
else
  NW=""
fi

run() {
  # run <mo ta> <backbone> <dataset> <cac tham so them>
  local desc="$1"; shift
  local bb="$1"; shift
  local ds="$1"; shift
  echo "" | tee -a "$LOG"
  echo "--- $desc | $bb x $ds ---" | tee -a "$LOG"
  "$PYTHON" run_main.py --backbone "$bb" --dataset "$ds" $COMMON $NW "$@" \
    2>&1 | tee -a "$LOG"
  local rc="${PIPESTATUS[0]}"
  if [ "$rc" -ne 0 ]; then
    echo "!!! THAT BAI (exit $rc): $desc | $bb x $ds" | tee -a "$LOG"
  fi
  return 0   # khong dung ca script khi 1 o loi; xem log de biet
}

for stage in $STAGES; do
  for ds in $DATASETS; do
    for bb in $BACKBONES; do
      case "$stage" in
        main)
          # Bang main: 5 hang + oracle, pre-filter K=10/20 (QD6).
          run "main" "$bb" "$ds" --seeds $SEEDS --k-physics 10 --tag "${ds}_${bb}_main"
          ;;
        arch)
          # Ablation kien truc: 5 hang cong don (greedy -> +physics -> +trend
          # -> +frequency -> +spatial) + oracle.
          run "arch" "$bb" "$ds" --seeds $SEEDS --k-physics 10 \
              --ablation cumulative --tag "${ds}_${bb}_arch"
          ;;
        budget)
          # Budget scaling: quet N. verifier_s_per_sample la search overhead
          # (tuyen tinh theo N); backbone_s_per_sample la forward (hang so voi
          # quantile head vi moi candidate lay tu cung 1 lan forward).
          for B in $BUDGETS; do
            K=$(( B < 10 ? B : 10 ))
            run "budget N=$B" "$bb" "$ds" --seeds $SEEDS --n-samples "$B" \
                --k-physics "$K" --tag "${ds}_${bb}_budget${B}"
          done
          ;;
        cluster)
          # So sanh cach gom cum. LUU Y: physiographic chua co du lieu do cao
          # nen se raise - co y nhu vay, xem DESIGN muc 3.7.
          for CM in spectral kmeans knn; do
            run "cluster=$CM" "$bb" "$ds" --seeds $SEEDS --k-physics 10 \
                --cluster-method "$CM" --tag "${ds}_${bb}_cluster_${CM}"
          done
          ;;
        ksweep)
          # Bang "Top-K filter physic khi B=20": K=1 la Best-of-N + physics,
          # K=N la bo han pre-filter (run_main.py se canh bao, dung y do).
          for K in $KSWEEP; do
            run "ksweep K=$K" "$bb" "$ds" --seeds $SEEDS --n-samples 20 \
                --k-physics "$K" --tag "${ds}_${bb}_K${K}"
          done
          ;;
        lambda)
          # Do nhay trong so verifier: quet w_spatial o ti le trend:freq = 1:1.
          for L3 in $LAMBDA3; do
            run "lambda3=$L3" "$bb" "$ds" --seeds $SEEDS --n-samples 20 \
                --k-physics 10 --w-trend 1.0 --w-freq 1.0 --w-spatial "$L3" \
                --tag "${ds}_${bb}_w3_${L3}"
          done
          ;;
        search)
          # Baseline search test-time, CUNG pool + CUNG budget N=20 nhu hang main.
          run "search=$SEARCH" "$bb" "$ds" --seeds $SEEDS --n-samples 20 \
              --k-physics 10 --search-baselines "$SEARCH" \
              --tag "${ds}_${bb}_search"
          ;;
        *)
          echo "stage la khong biet: $stage" | tee -a "$LOG"
          ;;
      esac
    done
  done
done

echo "" | tee -a "$LOG"
echo "=== xong $(date -u +%Y-%m-%dT%H:%M:%SZ) ===" | tee -a "$LOG"
echo "Ket qua trong: $OUT_DIR" | tee -a "$LOG"
ls -1 "$OUT_DIR"/main_*.json 2>/dev/null | wc -l | xargs -I{} echo "  so file JSON: {}" | tee -a "$LOG"
