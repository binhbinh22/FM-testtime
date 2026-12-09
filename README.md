# SC-BoN — Spatial-Cluster Best-of-N

Test-time selection **training-free** cho dự báo thời tiết bằng time-series foundation model
đóng băng (frozen). Không fine-tune, không gradient descent: backbone chỉ được gọi để sinh
candidate, còn việc chọn candidate do các hàm điểm cố định (physics residual + composite
verifier) thực hiện.

Bản thảo: [`paper/elsarticle-template-num.tex`](paper/elsarticle-template-num.tex).

---

## 1. Phương pháp trong 6 bước

1. **Spatial clustering** (offline, chỉ dùng toạ độ): dựng đồ thị kNN great-circle với trọng số
   Gaussian, spectral clustering trên Laplacian chuẩn hoá → `C` cụm.
2. **Regional anchor**: gộp lịch sử theo cụm (trung bình các node trong cụm) → đưa `C` chuỗi
   tâm cụm qua **cùng** backbone → 1 forecast/cụm → tách `trend` / `seasonal` bằng moving average.
3. **Candidates**: đưa lịch sử full-resolution qua cùng backbone (quantile head) → `N` candidate
   cho **cả trường** (mọi node dùng chung một chỉ số candidate). Phần tử cuối của pool là
   median = zero-shot forecast.
4. **Physics pre-filter**: chấm mỗi candidate bằng residual vật lý, giữ `K ≤ N` candidate "sạch"
   nhất. Residual theo dataset: hydrostatic balance (ERA5), pressure–wind (WEATHER-5K).
5. **Composite verifier**: `E = λ1·V_trend + λ2·V_freq + λ3·V_spat`
   - `V_trend`: DTW giữa trend cấp cụm của candidate và trend của anchor (trung bình `1/C`).
   - `V_freq`: khoảng cách phổ giữa phần seasonal của candidate và của anchor (trung bình `1/C`).
   - `V_spat`: độ thô Dirichlet chuẩn hoá của phần dư trong cụm, so với độ thô của lịch sử.
6. **Chọn** `argmin E` trong tập đã qua pre-filter. Budget báo cáo theo Eq. `B = N + C/|V|`.

---

## 2. Cấu trúc repo

| File | Vai trò |
|---|---|
| `run_main.py` | Entry point duy nhất: đọc dữ liệu, clustering, vòng lặp cửa sổ, ghi JSON/CSV |
| `ttc_core.py` | Toàn bộ logic không phụ thuộc model: pool candidate, verifier, luật chọn, metric, search baseline |
| `fm_backbones.py` | Adapter quantile cho 4 backbone (`timesfm25`, `moirai2`, `timesfm3`, `chronos2`) |
| `run_experiments.sh` | Script điều phối: gọi `run_main.py` nhiều lần để sinh bảng main + ablation |
| `ttc_core_test.py`, `run_main_test.py`, `fm_backbones_test.py` | Test (không cần GPU, không cần model thật) |
| `datasets/weather5k/station_clustering.py` | Spectral clustering + kNN grouping cho mạng trạm |
| `datasets/weather5k/loader.py`, `datasets/weather5k/build_val_test_cache.py` | Đọc WEATHER-5K raw → `val_2022.npz` / `test_2023.npz` |
| `era5_download_z500_z1000_t850.py` | Tải ERA5 (WeatherBench2, 64×32) → `era5_{test,val}_*.nc` |
| `requirements.txt` | Phụ thuộc Python |

---

## 3. Cài đặt

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Backbone (cài thêm theo model bạn dùng):

```bash
pip install "timesfm[torch]==3.0.2"     # TimesFM-3.0 (adapter import `timesfm3`) và TimesFM-2.5
pip install chronos-forecasting         # Chronos-2
pip install uni2ts gluonts              # Moirai-2.0
```

Trên server A100 (SLURM): `conda activate stllm` rồi chạy `python -u run_main.py ...`
(xem `#SBATCH` mẫu ở mục 5.4). GPU được dùng tự động (`device="cuda"`), không cần cờ.

Kiểm tra nhanh môi trường không cần GPU:

```bash
python ttc_core_test.py      # 42 pass
python run_main_test.py      # 16 pass
```

---

## 4. Dữ liệu

### 4.1 ERA5 (grid 64×32, 3 biến `z500`, `z1000`, `t850`)

```bash
python era5_download_z500_z1000_t850.py
```

Sinh ra 2 file (~68 MB mỗi file) ở thư mục hiện tại:

| File | Khoảng thời gian | Kích thước |
|---|---|---|
| `era5_test_2017_2018_hydro.nc` | 2017-01-01 → 2018-12-31 | 2920 bước × 32 × 64 |
| `era5_val_2015_2016_hydro.nc` | 2015-01-01 → 2016-12-31 | 2924 bước × 32 × 64 |

Cần `gcsfs` (đã có trong `requirements.txt`). File `.nc` bị `.gitignore` chặn nên **không** nằm
trong repo — phải tự tải hoặc copy lên server.

### 4.2 WEATHER-5K (mạng 5.672 trạm, 4 biến dùng: `TMP`, `DEW`, `WND_RATE`, `SLP`)

```bash
python datasets/weather5k/build_val_test_cache.py --root-path /duong/dan/WEATHER-5K
```

`--root-path` là thư mục gốc đã giải nén (chứa `global_weather_stations/`). Script sinh
`datasets/weather5k/processed/val_2022.npz` và `test_2023.npz`, mỗi file gồm
`data (n_stations, 8760, 5)`, `station_ids`, `latitude`, `longitude`, `variables`.

`run_main.py` tự tìm 2 file này trong `--data-root`, `--data-root/processed`,
`--data-root/datasets/weather5k/processed`, hoặc thư mục hiện tại.

---

## 5. Chạy

### 5.1 Smoke test (vài phút, 1 cửa sổ, ít ô)

```bash
python -u run_main.py --backbone timesfm3 --dataset era5 --data-root . \
  --history 48 --prediction 24 --max-units 256 --n-windows 1 --seeds 0 \
  --n-samples 4 --k-physics 2 --out-dir out --tag smoke
```

### 5.2 ERA5, history 48 / horizon 24, 3 seed

```bash
python -u run_main.py --backbone timesfm3 --dataset era5 --data-root . \
  --history 48 --prediction 24 --n-samples 20 --k-physics 5 \
  --seeds 0 1 2 --out-dir out --tag era5_h48_f24_timesfm3
```

### 5.3 WEATHER-5K

```bash
python -u run_main.py --backbone timesfm3 --dataset weather5k --data-root . \
  --n-samples 20 --k-physics 10 --seeds 0 1 2 \
  --out-dir out --tag weather5k_timesfm3
```

### 5.4 Chạy trên A100 (SLURM)

Tạo `run_era5_main.sh`:

```bash
#!/bin/bash
#SBATCH --job-name=era5_main
#SBATCH --output=era5_main_%j.log
#SBATCH --error=era5_main_%j.err
#SBATCH --partition=defq
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --time=12:00:00

source /home/user18/miniconda3/etc/profile.d/conda.sh
conda activate stllm
cd /home/user18/binhnkt
export PYTHONUNBUFFERED=1

python -u run_main.py --backbone timesfm3 --dataset era5 --data-root . \
  --history 48 --prediction 24 --n-samples 20 --k-physics 5 \
  --seeds 0 1 2 --out-dir out --tag era5_h48_f24_timesfm3
```

```bash
sbatch run_era5_main.sh
```

### 5.5 Nhiều backbone

```bash
for b in timesfm25 moirai2 timesfm3 chronos2; do
  python -u run_main.py --backbone "$b" --dataset era5 --data-root . \
    --history 48 --prediction 24 --n-samples 20 --k-physics 5 \
    --seeds 0 1 2 --out-dir out --tag "era5_h48_f24_${b}"
done
```

### 5.6 Sinh toàn bộ bảng bằng script điều phối

```bash
STAGES=main bash run_experiments.sh
STAGES=arch bash run_experiments.sh
STAGES="main arch budget cluster ksweep lambda search" bash run_experiments.sh
```

Biến môi trường của `run_experiments.sh`:

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `STAGES` | `main arch budget cluster ksweep lambda search` | Stage cần chạy |
| `DATASETS` | `era5 weather5k` | Dataset |
| `BACKBONES` | `timesfm25 moirai2 timesfm3 chronos2` | Backbone |
| `SEEDS` | `0 1 2` | Seed cho sampling copula |
| `BUDGETS` | `1 4 8 12 16 20 32` | `N` cho stage `budget` |
| `KSWEEP` | `1 5 10 15 20` | `K` cho stage `ksweep` |
| `LAMBDA3` | `0 0.5 1.0 2.0` | `λ3` cho stage `lambda` |
| `SEARCH` | `bon_quantile,random_search,turbo1,cem` | Baseline search cho stage `search` |
| `SCORE_NORM` | `none` | Cách gộp 3 số hạng verifier |
| `MAX_UNITS`, `N_WINDOWS`, `HISTORY`, `PREDICTION` | rỗng | Ghi đè để chạy nhanh |
| `DATA_ROOT`, `OUT_DIR`, `PYTHON` | `.`, `out`, `.venv/bin/python` | Đường dẫn |

---

## 6. Tham số dòng lệnh

| Cờ | Mặc định | Ghi chú |
|---|---|---|
| `--backbone` | bắt buộc | `timesfm25`, `moirai2`, `timesfm3`, `chronos2` |
| `--dataset` | bắt buộc | `era5`, `weather5k` |
| `--data-root` | `.` | Nơi chứa `.nc` / `.npz` |
| `--history`, `--prediction` | theo `DATASET_CFG` | ERA5 `512/64`, WEATHER-5K `48/24` |
| `--n-samples` | `20` | `N` candidate |
| `--k-physics` | `10` | `K` giữ lại sau pre-filter |
| `--kernel-fine` | `7` | `κ` cửa sổ moving average tách trend/seasonal |
| `--n-clusters`, `--k-neighbors`, `--n-windows` | theo `DATASET_CFG` | ERA5 `32/8/3`, WEATHER-5K `64/12/6` |
| `--seeds` | `0` | Nên truyền `0 1 2` cho bảng |
| `--w-trend`, `--w-freq`, `--w-spatial` | `1.0` | `λ1, λ2, λ3` |
| `--ablation` | `leave_one_out` | `leave_one_out` hoặc `cumulative` |
| `--cluster-method` | `spectral` | `spectral`, `kmeans`, `knn` (`physiographic` chưa có dữ liệu độ cao → raise) |
| `--score-norm` | `none` | `none` = giá trị thô; `z` = z-chuẩn hoá trong pool (hành vi cũ) |
| `--freq-mode` | `mag4` | `mag4` = MSE magnitude 4 hệ số rFFT đầu; `fredf` = giữ pha, trung bình toàn phổ |
| `--search-baselines` | rỗng | `bon_quantile,bon_sample,random_search,cem,turbo1,surrogate_cem` |
| `--search-basis`, `--search-bound-scale`, `--search-phys-weight` | `3`, `0.3`, `1.0` | Không gian search = hệ số DCT-I |
| `--max-units` | rỗng | Giới hạn số ô/trạm (lấy đều), để chạy thử |
| `--out-dir`, `--tag` | `.`, `<dataset>_<backbone>` | Tên file output |
| `--n-coarse`, `--downsample` | — | **Không còn dùng**, giữ để không phá lệnh cũ |

---

## 7. Output

Mỗi lần chạy ghi 2 file vào `--out-dir`: `main_<tag>.json` và `main_<tag>.csv`.

Các hàng (method) trong output:

| Hàng | Nghĩa |
|---|---|
| `greedy` | Zero-shot (median của quantile head), `B = 1` |
| `bon_physics` | Best-of-N theo physics residual, không pre-filter, `B = N` |
| `trend`, `frequency`, `spatial` | Cộng dồn dần 3 số hạng verifier (chế độ `cumulative`) |
| `full`, `wo_trend`, `wo_freq`, `wo_spatial`, `wo_physics_filter` | Leave-one-out (chế độ `leave_one_out`) |
| `oracle` | Chọn theo ground truth (chỉ để tham chiếu, không dùng trong bài) |
| `random_selection` | Chọn ngẫu nhiên trong tập đã pre-filter (đối chứng) |
| `bon_quantile`, `bon_sample`, `random_search`, `cem`, `turbo1`, `surrogate_cem` | Baseline search, chỉ có khi truyền `--search-baselines` |

Trường chính trong JSON: `nmse`, `nmse_per_var`, `mae_per_var`, `rmse_per_var`, `mae`, `rmse`,
`mse_per_var` (MSE thô, đơn vị gốc), `budget_B`, `moran_I`, `phys_residual_abs_mean`,
`latency`, `config`, `search_info_per_seed`.

Định nghĩa metric:

- **nMSE**: `(1/(|V|·J)) · Σ_v Σ_j MSE_{v,j} / s²_{v,j}`, với `s²_{v,j}` là phương sai lịch sử
  của node/biến đó tính **một lần trên tập validation** rồi giữ cố định. Chuẩn hoá trước khi gộp.
- **MAE / RMSE**: có trọng số vĩ độ `cos(lat)` chuẩn hoá trung bình 1 (WeatherBench/GraphCast).
- **budget_B**: `1` cho `greedy`, `N` cho `bon_physics`, `N + C/|V|` cho các hàng có dùng anchor.

---

## 8. Bảng trong bài ↔ lệnh sinh số

| Bảng | Hàng cần | Lệnh |
|---|---|---|
| Main results (nMSE) | `greedy`, `bon_physics`, `random_search`, `turbo1`, `cem`, `full` | `STAGES=main` cho 4 hàng đầu, **cộng thêm** `STAGES=search` cho 3 hàng search |
| Ablation kiến trúc | `greedy`, `bon_physics`, `trend`, `frequency`, `spatial` | `STAGES=arch` |
| … hàng "Ours without physics" | `wo_physics_filter` | chỉ có ở chế độ `leave_one_out`, tức `STAGES=main` (hoặc `search`) |
| Search strategies | `random_search`, `bon_sample`, `bon_quantile`, `cem`, `turbo1`, `surrogate_cem`, `full` | `SEARCH=bon_quantile,bon_sample,random_search,cem,turbo1,surrogate_cem STAGES=search bash run_experiments.sh` |
| Budget scaling | `greedy`, `bon_physics`, `spatial` ở `N = 1…32` | `STAGES=budget` |
| Clustering | 3 cách gom cụm | `STAGES=cluster` |
| Sweep `λ3` | `spatial` với `--w-spatial` khác nhau | `STAGES=lambda` |

---

## 9. Ghi chú triển khai (giá trị thực tế của code)

- **Candidate** được lấy từ quantile head rồi nội suy nghịch đảo CDF theo một ma trận uniform
  tương quan kiểu Gaussian copula AR(1), dùng **chung** giữa các biến để candidate thứ `j` là một
  kịch bản nhất quán; phần tử cuối của pool là median và được báo cáo là `greedy`.
- **Anchor** là **một** forecast mỗi cụm (median của quantile head), cùng độ phân giải thời gian
  với candidate; không hạ mẫu thời gian, không sampling nhiều anchor.
- **Physics pre-filter** chấm residual ở **thang ô/trạm**, không gộp cụm.
- **V_spat** trong code chia thêm cho `Q_hist` để các biến đóng góp cùng thang đo khi cộng dồn.
- **Clustering**: ERA5 dùng affinity Gaussian; mạng trạm WEATHER-5K dùng affinity kNN **nhị phân**
  cho bước spectral (Gaussian dùng chung một σ bị suy biến vì mật độ trạm rất không đều), nhưng
  `W` Gaussian vẫn được dùng cho số hạng spatial và Moran's I ở cả hai dataset.
- **Search baseline** decode offset trên nền zero-shot, broadcast cho mọi node; objective =
  `E + phys_weight · V_phys / phys_scale` (mặc định `phys_weight=1.0`).
- Giá trị mặc định hiện tại của code: `K=10`, `κ=7`, `k=8` (ERA5) / `12` (WEATHER-5K),
  `C=32` (ERA5) / `64` (WEATHER-5K), `λ=1:1:1`, DTW không ràng buộc.

---

## 10. Trích dẫn & giấy phép

- Phương pháp: xem `paper/elsarticle-template-num.tex` trong repo này.
- WEATHER-5K: Han et al., *WEATHER-5K* (arXiv:2406.14399).
- TimesFM-3.0 phát hành dưới **giấy phép phi thương mại**; Moirai-2.0 dưới CC-BY-NC-4.0.
  Kiểm tra lại điều khoản trước khi dùng cho mục đích thương mại.
