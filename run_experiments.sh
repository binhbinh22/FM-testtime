#!/bin/bash
# ============================================================================
# Chay bang main (4 backbone x 2 dataset) + cac ablation.
#
# CHI la script dieu phoi: no goi run_main.py nhieu lan voi tham so khac nhau.
# Khong chua logic thi nghiem (logic nam trong run_main.py / ttc_core.py).
#
# Quyet dinh da chot (docs/DESIGN_backbone_parameterized_kernel.md):
#   - QD5: TimesFM-2.5 thay TimesFM-2.0 -> ca 4 backbone cung mot moi truong.
#   - QD6: GIU physics pre-filter, K=10/20 cho moi hang.
#
# CACH DUNG
#   # Tat ca (main + ablation), ghi vao out/
#   bash run_experiments.sh
#
#   # Chi bang main
#   STAGES=main bash run_experiments.sh
#
#   # Chay nhanh de thu (it o, 1 cua so, 1 seed)
#   MAX_UNITS=128 N_WINDOWS=1 SEEDS=0 bash run_experiments.sh
#
#   # Tren Kaggle (du lieu nam trong /kaggle/input/...)
#   DATA_ROOT=/kaggle/input/weather5k OUT_DIR=/kaggle/working/out \
#     bash run_experiments.sh
#
# BIEN MOI TRUONG
#   DATA_ROOT   goc chua du lieu            (mac dinh: .)
#   OUT_DIR     noi ghi ket qua             (mac dinh: out)
#   BACKBONES   danh sach backbone          (mac dinh: timesfm25 moirai2 timesfm3 chronos2)
#   DATASETS    danh sach dataset           (mac dinh: era5 weather5k)
#   SEEDS       seed cho sampling copula    (mac dinh: 0 1 2)
#   N_WINDOWS   so cua so thoi gian         (mac dinh: theo dataset)
#   MAX_UNITS   gioi han so don vi lay mau  (mac dinh: rong = dung het)
#   STAGES      main arch budget cluster    (mac dinh: tat ca)
#   BUDGETS     cac muc N cho budget        (mac dinh: 1 4 8 12 16 20 32)
#   PYTHON      interpreter                 (mac dinh: .venv/bin/python)
# ============================================================================
set -u

DATA_ROOT="${DATA_ROOT:-.}"
OUT_DIR="${OUT_DIR:-out}"
BACKBONES="${BACKBONES:-timesfm25 moirai2 timesfm3 chronos2}"
DATASETS="${DATASETS:-era5 weather5k}"
SEEDS="${SEEDS:-0 1 2}"
N_WINDOWS="${N_WINDOWS:-}"
MAX_UNITS="${MAX_UNITS:-}"
STAGES="${STAGES:-main arch budget cluster}"
BUDGETS="${BUDGETS:-1 4 8 12 16 20 32}"
PYTHON="${PYTHON:-.venv/bin/python}"

mkdir -p "$OUT_DIR"
LOG="$OUT_DIR/run_experiments.log"
echo "=== run_experiments.sh bat dau $(date -u +%Y-%m-%dT%H:%M:%SZ) ===" | tee -a "$LOG"
echo "backbones=$BACKBONES" | tee -a "$LOG"
echo "datasets=$DATASETS seeds=$SEEDS stages=$STAGES" | tee -a "$LOG"

# Tham so chung, ghep lai thanh chuoi de truyen cho moi lan goi.
COMMON="--data-root $DATA_ROOT --out-dir $OUT_DIR"
[ -n "$MAX_UNITS" ] && COMMON="$COMMON --max-units $MAX_UNITS"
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
