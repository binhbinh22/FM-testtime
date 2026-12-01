# DESIGN — Kernel tham số hoá `--backbone` cho bảng main (4 model × 2 dataset)

**Ngày:** 2026-11-30 · **Trạng thái:** `draft` · **Người đổi trạng thái:** chờ chủ dự án duyệt

> Tài liệu viết **trước** khi sửa code. Không sửa code cho tới khi mục 11 được chốt.
> Mọi phát biểu về API model ở mục 3 đều **đã verify trực tiếp từ nguồn gốc** (wheel PyPI tải về,
> source GitHub, HuggingFace API), ghi rõ ngày và phiên bản. Không có phát biểu nào từ trí nhớ.

---

## 1. Mục đích

Tạo **một** kernel duy nhất nhận tham số `--backbone`, chạy được **bảng main** và **các ablation**
cho **4 model × 2 dataset**, thay vì nhân bản kernel cho từng model.

**Ý của chủ dự án (nguyên văn, 2026-11-30):** *"Tham số hoá 1 kernel thành --backbone (Recommended)"*,
và *"Bảng main = 4 model × 2 dataset, không có 'mặc định'"*.

Bốn model (checkpoint do chủ dự án chỉ định, đã verify tồn tại — xem 3.1):

| Nhãn trong bảng | Checkpoint | Tham số | License |
|---|---|---|---|
| TimesFM-2.5 | `google/timesfm-2.5-200m-pytorch` | 200.000.000 | apache-2.0 |
| Moirai-2.0 (R, small) | `Salesforce/moirai-2.0-R-small` | 11.387.208 | cc-by-nc-4.0 |
| TimesFM-3.0 | `google/timesfm-3.0-pytorch` | (không đọc từ API) | timesfm-non-commercial-license-v1.0 |
| Chronos-2 | `amazon/chronos-2` | 119.477.664 | apache-2.0 |

Hai dataset: **WEATHER-5K** (trạm) và **ERA5** (lưới 32×64).

**Đề xuất của người soạn (không phải yêu cầu của chủ dự án):** tách phần "sinh candidate + verifier +
chọn" thành một module dùng chung trong repo, còn kernel Kaggle chỉ là entry point mỏng. Lý do: hiện
mỗi thí nghiệm là một file tự chứa (v13, v14, v15, era5_main, era5_arch), logic verifier bị chép lại
5 lần và **đã lệch nhau** (xem 3.4). Nhân bản thêm 6 lần nữa sẽ làm lệch thêm.

---

## 2. Mục tiêu, phi mục tiêu, phản mục tiêu

**Mục tiêu**
1. Một entry point chạy được cả 4 backbone trên cả 2 dataset, cho bảng main (6 phương pháp).
2. Cùng một pool candidate cho mọi phương pháp trong một lần chạy (so sánh công bằng).
3. Ghi ra đủ cột để điền bảng: `nmse`, `moran`, `phys_resid`, `latency`, `sigma_source`, số seed.
4. Không phá code cũ: file mới, không sửa pipeline ERA5/`run.py` hiện có.

**Phi mục tiêu**
- Không train/fine-tune backbone nào.
- Không đổi định nghĩa physics của từng dataset (W5K dùng `L_pw`, ERA5 dùng hydrostatic).
- Không chạy trên máy local (không có GPU; `timesfm`/`uni2ts`/`gluonts` không có trong `.venv`).

**Phản mục tiêu (chạy được nhưng vẫn là thất bại)**
- Bảng main có 4 model nhưng **pool candidate khác nhau** giữa các phương pháp → so sánh vô nghĩa.
- Một model chạy được nhưng **im lặng bỏ qua** tham số không hỗ trợ (ví dụ bỏ `cross_learning`) rồi
  vẫn ghi nhãn như đã bật → sai lệch công bố.
- Số của model này lọt vào hàng của model khác (mislabel). Kernel `viz_fmts_algo3.py:20-21` đã tự
  cảnh báo đúng lỗi này.
- Chạy một backbone bằng API khác hẳn 3 model còn lại mà không ghi rõ trong báo cáo. (Rủi ro này
  đã được loại bỏ ở quyết định 5: cả 4 model nay dùng chung quantile head.)

---

## 3. Ràng buộc đã verify

### 3.1 Checkpoint tồn tại (verify 2026-11-30, HuggingFace API)

`https://huggingface.co/api/models/<id>` trả 200 cho cả 4: `amazon/chronos-2`,
`Salesforce/moirai-2.0-R-small`, `google/timesfm-2.5-200m-pytorch`, và `google/timesfm-3.0-pytorch`
(3.0 không đọc lại API trong phiên này, nhưng xuất hiện trong tài liệu PyPI `timesfm` — xem 3.3).

License đáng lưu ý **(A)**: Moirai-2.0-R-small là **cc-by-nc-4.0** (phi thương mại) và TimesFM-3.0
weights là **timesfm-non-commercial-license-v1.0**. Bản thảo đã ghi nhận điều này cho TimesFM-3.0
(`paper/elsarticle-template-num.tex:280`), **chưa** ghi cho Moirai-2.0.

### 3.2 `timesfm3` KHÔNG phải package riêng trên PyPI (verify 2026-11-30)

`https://pypi.org/pypi/timesfm3/json` → **HTTP 404**. `timesfm3` là **submodule** của package
`timesfm` phiên bản 3.0.x. Bằng chứng: tải `timesfm==3.0.2` wheel, giải nén thấy thư mục
`timesfm3/` và `timesfm/` cùng cấp; `timesfm/__init__.py` có `from timesfm3 import TimesFM3Forecaster`.

**Hệ quả (A):** dòng `subprocess.run([..., "pip", "install", "-q", "timesfm3"], check=False)` trong
`datasets/era5/reports/kaggle_kernel_era5_main_hydro.py:17` và
`datasets/era5/reports/kaggle_kernel_era5_arch_hydro.py:12` **cài một package không tồn tại**.
`check=False` nên lỗi bị bỏ qua im lặng, rồi `from timesfm3 import TimesFM3Forecaster` chỉ chạy được
nếu `timesfm` 3.0.x đã có sẵn từ nguồn khác. Đây là phụ thuộc ngầm, không phải cài đặt tường minh.

### 3.3 API TimesFM-3.0 (verify 2026-11-30, source trong wheel `timesfm==3.0.2`)

File `timesfm3/torch/timesfm3_forecaster.py`:

- `TimesFM3Forecaster.from_pretrained(pretrained_model_name_or_path="google/timesfm-3.0-pytorch", device=None, **kwargs)` (dòng 348-361).
- `predict(context: np.ndarray, horizon: int, ..., return_quantiles: bool = False, ...) -> ForecastOutput` (dòng 433).
  **`context` là MỘT chuỗi 1-D**, không phải list.
- `predict_batch(contexts: list[np.ndarray], horizon: int, ..., return_quantiles=False, ...) -> Iterator[ForecastOutput]` (dòng 465).
- `ForecastOutput` (dòng 107-117): `forecast: np.ndarray | None`, `quantiles: np.ndarray | None`, `ts_id`.
- Hình dạng: univariate `forecast (horizon,)`, `quantiles (horizon, 9)`; multivariate `forecast (num_variates, horizon)`, `quantiles (num_variates, horizon, 9)`.
- Mức quantile (dòng 55): `[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]`; `median_quantile_index: int = 4` (dòng 59).

**Hệ quả (A) — bug trong code hiện có:** `datasets/era5/reports/kaggle_kernel_era5_main_hydro.py:283-286`
gọi `forecaster.predict(context=series_list, horizon=horizon, return_quantiles=True)` với
`series_list` là **list nhiều chuỗi**. Hàm `predict` chỉ nhận 1 chuỗi. Đoạn `try/except` sẽ rơi vào
nhánh fallback và gọi `predict` cho từng chuỗi — nhánh đó **đúng**. Nhưng nhánh chính sai, và cái
đúng chỉ chạy được nhờ một exception. Cách đúng là `predict_batch(contexts=[...])`.

### 3.4 API Chronos-2 (verify 2026-11-30, `chronos-forecasting==2.3.2` cài trong `.venv`)

`BaseChronosPipeline.predict_quantiles(inputs, prediction_length=None, quantile_levels=[0.1..0.9], **kwargs) -> Tuple[torch.Tensor, torch.Tensor]`.
Docstring của `Chronos2Pipeline.predict_quantiles` ghi rõ trả về:

- `quantiles`: **một list** các tensor, mỗi phần tử `(n_variates, prediction_length, len(quantile_levels))`, số phần tử = số chuỗi đầu vào.
- `mean`: **một list** các tensor, mỗi phần tử `(n_variates, prediction_length)`.

Đầu vào: tensor 3-D `(batch, n_variates, history_length)`, hoặc list phần tử 1-D `(history_length,)` / 2-D `(n_variates, history_length)`. `cross_learning: bool = False` mặc định; docstring khuyến nghị batch ~100 khi bật.

**Hệ quả (A) — bug trong code hiện có:** `chronos1_multivar/proposers_quantile.py:89-92` viết

```python
quantiles, _m = self.pipeline.predict_quantiles(ctx, prediction_length=..., quantile_levels=levels)
q_chunks.append(np.asarray(quantiles, dtype=np.float32))
```

`quantiles` ở đây là **list tensor**, nên `np.asarray(list_of_tensors)` tạo **object array**, không
phải mảng số. Sau đó `np.concatenate(q_chunks, axis=0)` sẽ lỗi hoặc cho kết quả sai. Code này mang
nhãn `[VERIFY]` (dòng 88) và **chưa từng chạy**.

**Hình dạng đo được trên model thật (C, đo 2026-11-30, `amazon/chronos-2` + `chronos-forecasting==2.3.2`):**
với input là list 2 chuỗi 1-D dài 64, `predict_quantiles(..., prediction_length=12, quantile_levels=[0.1..0.9])`
trả về `list` độ dài 2, **mỗi phần tử shape `(1, 12, 9)`** (không phải `(12, 9)`). Vì mỗi phần tử ứng
với đúng một chuỗi, phải đưa về 2 chiều `(12, 9)` **trước khi** `np.stack`; nếu stack nguyên trạng sẽ
ra `(2, 1, 12, 9)` thay vì `(2, 12, 9)`. Adapter `fm_backbones.py` đã xử lý đúng và test thật xác nhận.

### 3.5 API Moirai-2.0 (verify 2026-11-30, source `uni2ts` GitHub `main`)

`uni2ts/model/moirai2/forecast.py`:

- `Moirai2Forecast.__init__(prediction_length, target_dim, feat_dynamic_real_dim, past_feat_dynamic_real_dim, context_length, module_kwargs=None, module=None)`.
- `create_predictor(batch_size, device="auto") -> PyTorchPredictor`.
- `create_predictor` dùng `QuantileForecastGenerator(self.module.quantile_levels)`.

`uni2ts/model/moirai2/module.py`:

- `Moirai2Module(..., patch_size, ..., quantile_levels=(0.1, ..., 0.9))`, `num_quantiles = len(quantile_levels)`.
- `Moirai2Module` kế thừa `PyTorchModelHubMixin` → có `from_pretrained`.

**Hệ quả (A) — bug trong code hiện có:** `chronos1_multivar/proposers_quantile.py:138-142` truyền
`patch_size=` và `num_samples=` vào constructor `Moirai2Forecast`. **Cả hai tham số này không tồn tại**
trong signature. Ngoài ra code còn lấy quantile bằng `f.quantile(l)` trên từng forecast — nhưng
`create_predictor` đã trả `QuantileForecast` sẵn. Code mang nhãn `[VERIFY]` (dòng 36, 149) và **chưa
từng chạy**.

### 3.6 TimesFM-2.0 cần API legacy, và API đó KHÔNG cài được trên Python 3.13 (verify 2026-11-30)

> **Lịch sử — đã được thay bởi quyết định 5.** Mục này giữ lại vì nó là bằng chứng cho quyết định
> đổi sang TimesFM-2.5, không còn mô tả trạng thái hiện tại. Code hiện dùng `TimesFM25Adapter`.

- Model card `google/timesfm-2.0-500m-pytorch` chỉ API legacy: `timesfm.TimesFm(hparams=timesfm.TimesFmHparams(...), checkpoint=timesfm.TimesFmCheckpoint(huggingface_repo_id="google/timesfm-2.0-500m-pytorch"))`, rồi `point, quantile = tfm.forecast(forecast_input, freq=[...])`. Card ghi rõ 2.0 *"focuses on point forecasts. We experimentally offer 10 quantile heads but they have not been calibrated after pretraining."*
- `timesfm` 3.0.2 và 2.0.2 **chỉ** export `TimesFM_2p5_200M_torch`, `TimesFM_2p5_200M_flax`, `TimesFM3Forecaster`, `TimesFM3Torch`. **Không có** class loader cho 2.0.
- README PyPI ghi 1.0/2.0 *"archived in the subdirectory `v1`"* và *"`pip install timesfm==1.3.0`"*. Nhưng `pip index versions timesfm` trong `.venv` (Python 3.13.12) chỉ thấy `3.0.2, 3.0.1, 3.0.0, 2.0.2, 2.0.1, 2.0.0, 1.0.0`; `pip install timesfm==1.3.0` → **No matching distribution found**. Wheel 1.3.0 khai `requires_python <3.12`.
- `src/timesfm/__init__.py` trên GitHub `master` **không** có loader 2.0.

**API legacy đã pin (verify 2026-11-30, source `google-research/timesfm` nhánh `master`, thư mục `v1/src/timesfm/`):**

- `v1/src/timesfm/__init__.py` export `freq_map, TimesFmCheckpoint, TimesFmHparams, TimesFmBase`, và
  `TimesFm` = `TimesFmJax` nếu import được JAX, ngược lại `TimesFmTorch`. Trên Kaggle nên **ép torch**.
- `TimesFmHparams` (`v1/src/timesfm/timesfm_base.py:145-181`, `kw_only=True`): `context_len=512`,
  `horizon_len=128`, `input_patch_len=32`, `output_patch_len=128`, `num_layers=20`, `num_heads=16`,
  `model_dims=1280`, `per_core_batch_size=32`, `backend="cpu"`,
  `quantiles=DEFAULT_QUANTILES`, `use_positional_embedding=True`, `point_forecast_mode="median"`.
- `DEFAULT_QUANTILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)` (`timesfm_base.py:36`).
- `TimesFmCheckpoint` (`:184-202`): `version="jax"`, `path`, `huggingface_repo_id`, `type`, `step`, `local_dir`.
- `forecast(inputs, freq=None, window_size=None, forecast_context_len=None, return_forecast_on_context=False, normalize=False) -> tuple[np.ndarray, np.ndarray]` (`:347-355`).
- **Thứ tự cột quantile (A):** `full_forecast` có `1 + #quantiles` cột, **cột 0 là mean**, các cột sau là
  quantile theo đúng thứ tự `self.quantiles`; code dùng `1 + self._median_index` cho median
  (`timesfm_base.py:413-422`) và `full_forecast[:, :, 0]` cho mean (`:727`). Với 9 mức mặc định →
  `(B, H, 10)`, quantile nằm ở cột **1..9**.
- Hparams cho checkpoint 2.0 theo model card: `input_patch_len=32, output_patch_len=128, num_layers=50,
  model_dims=1280, use_positional_embedding=False`. Khớp đúng các field có trong `TimesFmHparams`.

**Kết luận (A):** TimesFM-2.0 là model **đắt nhất** trong 4 model, vì phải chạy bằng một API khác hẳn
(`TimesFm` legacy, không phải `predict_batch` quantile-head) **và** cần interpreter Python ≤3.11.
Ba model còn lại dùng chung được một interface quantile. **Đây chính là lý do dẫn tới quyết định 5**
(đổi sang TimesFM-2.5, xem mục 3.12).

### 3.12 API TimesFM-2.5 (verify 2026-11-30, source trong wheel `timesfm==3.0.2`)

Thay cho TimesFM-2.0 theo quyết định 5. File `timesfm/timesfm_2p5/`:

- Checkpoint `google/timesfm-2.5-200m-pytorch` (verify 2026-11-30, Apache-2.0, 200M tham số).
- `TimesFM_2p5_200M_torch.from_pretrained(model_id)` (kế thừa `PyTorchModelHubMixin`).
- `.compile(ForecastConfig(max_context, max_horizon, normalize_inputs, use_continuous_quantile_head, force_flip_invariance, infer_is_positive, fix_quantile_crossing, per_core_batch_size))` — **phải gọi `compile()` trước**, nếu không `forecast()` raise `RuntimeError("Model is not compiled")`.
- `.forecast(horizon: int, inputs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]`; trả `(point, quantile)` với quantile shape `(B, H, 1 + q)`.
- `TimesFM_2p5_200M_Definition` (`timesfm_2p5_base.py:85`) có `quantiles = [0.1, ..., 0.9]` (q=9), `context_limit = 16384`, `input_patch_len = 32`.
- **Cột quantile (A):** `full_forecast` gồm `1 + q` cột; `_compiled_decode` ghép `pf_outputs` (point) trước rồi mới tới quantile, nên **cột 0 = point, cột 1..9 = quantile 0.1..0.9**.
- Hai cái bẫy đã gặp thật khi code adapter:
  1. `TimesFM_2p5_200M_Definition` **không** được re-export ở `timesfm` top level (chỉ có `TimesFM_2p5_200M_torch`), phải import từ `timesfm.timesfm_2p5.timesfm_2p5_base`.
  2. `quantiles` là dataclass field dùng `default_factory`, nên phải lấy từ **instance** `TimesFM_2p5_200M_Definition().quantiles`, không phải từ class.

**Đã chạy thật (C, 2026-12-01):** `TimesFM25Adapter` trên checkpoint thật trả `Q` shape `(3, 24, 9)`, levels `[0.1..0.9]`, quantile đơn điệu tăng (min diff 0.233).

### 3.7 Bản thảo đang lệch code

- Bản thảo nói backbone mặc định của **main** là Chronos-2: *"All main experiments are built on top of Chronos-2"* (`paper/elsarticle-template-num.tex:279`), bảng main ghi `Chronos-2 (single-pass)` (`:374-388`).
- Code main lại chạy TimesFM-3.0 cho ERA5 (`datasets/era5/reports/kaggle_kernel_era5_main_hydro.py:69`) và Chronos-1 cho WEATHER-5K (`datasets/weather5k/reports/kaggle_kernel_v12_unified_greedy.py:53`).
- Bảng `tab:ablation_backbones` (`:493-513`) liệt kê 5 hàng (Chronos-1, Chronos-2, TimesFM, Moirai, +Average) trong khi văn bản nói 3 backbone phụ. Ba reviewer đã nêu đúng điểm này (`docs/paper_peer_review/review-1-rigor.md:50`, `review-3-clarity.md:43`, `review-2-novelty.md:49`).

**Quyết định 1 của chủ dự án (2026-11-30)** gỡ mâu thuẫn này: bảng main là **4 model × 2 dataset**,
**không có** backbone "mặc định".

### 3.8 Physics đang khác nhau giữa main và ablation ERA5 (A)

- Main ERA5: physics là **số hạng cộng mềm** — `joint[j] = e_ts + W_PHYS * phys[j] + W_SPATIAL * e_sp` (`era5_main_hydro:458`).
- Ablation ERA5: physics là **pre-filter cứng** giữ top-K — `keep = np.argsort(e_phys)[:min(K_PHYSICS, N_SAMPLES)]` với `K_PHYSICS = 10` (`era5_arch_hydro:70, 430`).

Caption bảng main mô tả pre-filter (`elsarticle-template-num.tex:365`: *"the top-$K$ most physically
consistent candidates are kept before the composite verifier"*). Vậy **ablation khớp bản thảo, main
thì không**. Hai kernel hiện không so sánh trực tiếp được.

### 3.9 Dữ liệu đã có trong repo (A, đọc file 2026-11-30)

| Dataset | File | Kiểm chứng |
|---|---|---|
| WEATHER-5K | `datasets/weather5k/processed/val_2022.npz`, `test_2023.npz` | `data (5672, 8760, 5)`, `variables = [TMP, DEW, WND_ANGLE, WND_RATE, SLP]` |
| ERA5 | `era5_test_2017_2018_hydro.nc`, `era5_val_2015_2016_hydro.nc` | `z500, z1000, t850`, `time×latitude(32)×longitude(64)` |

### 3.10 Không có output nào của các kernel mới trong repo (A)

`find` toàn repo chỉ thấy output của pipeline Chronos-1 cũ
(`weather5k_v10_turbo_cem_summary.csv`, `weather5k_v11_multiwindow_summary.csv`,
`weather5k_4var_baselines_summary.csv`). Không có `era5_main_hydro_results.json`,
`era5_arch_hydro_results.json`, `weather5k_v13/v14/v15_*`. Trùng khớp ghi nhận ở
`docs/ABLATION_REPORT_v2.md:32`.

### 3.11 Môi trường

- `.venv` Python 3.13.12 có `chronos-forecasting==2.3.2`, `torch==2.14.0`, `scikit-learn==1.9.1`. **Không** có `timesfm`, `uni2ts`, `gluonts`.
- `CLAUDE.md` mục 4 bắt buộc dùng `.venv/bin/python` cho mọi script local.
- `CLAUDE.md` mục 3: workload cần GPU → chạy **Kaggle T4**, không chạy local.

---

## 4. Nghiên cứu

| Nguồn | Dạng | Cách hoạt động | Ta lấy gì |
|---|---|---|---|
| `timesfm==3.0.2` wheel | Code | `TimesFM3Forecaster.predict_batch(contexts, horizon, return_quantiles=True)` → `ForecastOutput(forecast, quantiles (H,9))` | Adapter quantile cho TimesFM-3.0 |
| `chronos-forecasting==2.3.2` | Code cài sẵn | `BaseChronosPipeline.predict_quantiles(list_1d) -> (list[Tensor], list[Tensor])` | Adapter quantile cho Chronos-2 |
| `uni2ts` GitHub | Code | `Moirai2Forecast(..., module=Moirai2Module.from_pretrained(id)).create_predictor(...)` → `QuantileForecast` | Adapter quantile cho Moirai-2.0 |
| Model card `timesfm-2.0-500m-pytorch` | Tài liệu | `timesfm.TimesFm(hparams, checkpoint).forecast(inputs, freq)` → `(point, quantile)` | (đã bỏ) adapter legacy cho TimesFM-2.0 |
| `timesfm==3.0.2`, `timesfm/timesfm_2p5/` | Code | `TimesFM_2p5_200M_torch.from_pretrained(id).compile(ForecastConfig).forecast(horizon, inputs)` → `(point, quantile (B,H,10))` | Adapter quantile cho TimesFM-2.5 |

**Ta mượn:** interface quantile có sẵn của từng model. **Ta phải tự làm:** lớp adapter chuẩn hoá 4 API
khác nhau về **một** chữ ký duy nhất. Sau quyết định 5, cả 4 model dùng chung một môi trường nên
không còn phần cài đặt riêng cho TimesFM-2.0.

---

## 5. Các phương án

**Phương án A — một module dùng chung + entry point mỏng (đề xuất, chủ dự án đã chọn hướng này).**
Đặt `fm_backbones.py` (adapter) và `ttc_core.py` (pool + verifier + chọn) trong repo; kernel Kaggle
import hoặc nhúng hai file này; `--backbone` chọn adapter.
*Ưu:* logic verifier chỉ có **một** bản, hết lệch giữa các kernel; thêm model = thêm 1 adapter; test
được trên CPU với dữ liệu giả (như `chronos1_multivar/test_proposers.py` đã làm).
*Nhược:* phải viết mới, không tái dùng trực tiếp code kernel cũ.

**Phương án B — giữ nguyên kiểu tự chứa, sinh 6 kernel mới bằng cách copy.**
*Ưu:* khớp phong cách repo hiện tại, nhanh.
*Nhược:* verifier chép 6 lần nữa; mỗi lần sửa công thức phải sửa 6 chỗ; đúng cái đã gây ra lệch 3.8.
**Bị loại** vì phản mục tiêu ở mục 2.

**Phương án C — chỉ viết adapter, không đụng verifier; mỗi dataset một kernel riêng.**
*Ưu:* nhỏ hơn A, rủi ro thấp hơn.
*Nhược:* vẫn còn 2 bản verifier (W5K per-station, ERA5 per-cell) — chấp nhận được vì physics khác
nhau thật, nhưng phần chọn (trend/freq/spatial) vẫn nên chung.
**Chọn một phần:** giữ 2 nhánh dataset, chung phần chọn.

**Chốt:** Phương án **A**, với phần physics tách theo dataset (như C).

---

## 6. Thiết kế

### 6.1 Khái niệm

- **Adapter**: lớp bọc một backbone, chỉ có một method `quantiles(history_1d_list, horizon, levels) -> (Q, levels)` với `Q` shape `(n_series, horizon, n_levels)` **đã denormalize**.
- **Pool**: `N` candidate cho mỗi (cửa sổ, trạm/ô). Sinh **một lần**, dùng cho **mọi** phương pháp.
- **Verifier**: `E = w1·E_trend + w2·E_FFT + w3·E_spatial`, các thành phần z-chuẩn hoá per-đơn-vị trước khi cộng.
- **Physics**: W5K `L_pw`; ERA5 hydrostatic `r = (z500 − z1000) − R_d·t850·ln2`, `R_d = 287`.
- **Chọn**: joint-1-index (một index cho cả 3 biến), như quyết định đã chốt trong `README_ablation_timesfm3.md:8-12`.

### 6.2 Adapter — một chữ ký cho 4 API

| Backbone | Class nguồn | Gọi | Ghi chú |
|---|---|---|---|
| `timesfm3` | `timesfm3.TimesFM3Forecaster` | `predict_batch(contexts=..., horizon=..., return_quantiles=True)` | `contexts` là list 1-D; mỗi `ForecastOutput.quantiles` là `(H, 9)` |
| `timesfm2` | `timesfm.TimesFm` (legacy) | `forecast(list_1d, freq=[0]*n)` → `(point, quantile)` | **10 cột** quantile, chưa calibrate (model card); phải map cột → mức, **không** giả định 9 |
| `moirai2` | `uni2ts.model.moirai2.Moirai2Forecast` | `Moirai2Forecast(prediction_length, target_dim=1, feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0, context_length, module=Moirai2Module.from_pretrained(id)).create_predictor(batch_size, device)` | **KHÔNG** truyền `patch_size`/`num_samples` |
| `chronos2` | `chronos.BaseChronosPipeline` | `predict_quantiles(ctx_list, prediction_length=..., quantile_levels=...)` → `(list, list)` | phải `np.stack(quantiles_list)`, không `np.asarray(tuple)` |

Quy tắc bắt buộc: adapter phải **raise** nếu số cột quantile trả về không khớp `levels` đã yêu cầu,
thay vì tự `linspace` như `proposers_quantile.py:124-125` đang làm (đoán mức quantile là nguồn sai im lặng).

### 6.3 Luồng chạy

1. Đọc dataset (`--dataset weather5k|era5`), lấy `n_windows` cửa sổ theo seed.
2. Load adapter theo `--backbone`.
3. Mỗi cửa sổ: adapter sinh quantile cho mọi series **một lần** → dựng pool `N` candidate bằng Gaussian copula, `u` dùng chung qua các biến.
4. Tính trước mọi điểm verifier trên pool (trend, FFT, spatial, physics).
5. Với mỗi phương pháp trong 6 phương pháp, **chỉ đổi luật chọn** trên cùng pool.
6. Ghi JSON + CSV, kèm `config` gồm: `backbone`, `checkpoint`, `n_levels`, `sigma_source`, `seeds`, `git_commit`.

### 6.4 Chống mislabel

`config` ghi cả `backbone` **và** `checkpoint` **và** `adapter_class`. Nếu một model phải dùng API
nào dùng API khác (như TimesFM-2.0 legacy trước đây), ghi thêm `api: legacy_v1` để báo cáo nêu được.
Hiện cả 4 model đều là `api: quantile_head` nên không cần nhánh này.

### 6.5 Môi trường

| Backbone | Python | Ghi chú |
|---|---|---|
| TimesFM-3.0 | ≥3.10 | `pip install "timesfm[torch]"` (KHÔNG `pip install timesfm3`) |
| Chronos-2 | ≥3.10 | `pip install chronos-forecasting` |
| Moirai-2.0 | ≥3.10 | `pip install uni2ts` (hoặc git), kèm `gluonts`, `lightning` |
| TimesFM-2.5 | ≥3.10 | `pip install "timesfm[torch]"`, **cùng package với TimesFM-3.0** |

---

## 7. Phạm vi và kế hoạch

| Hạng mục | Bản đầu | Sau |
|---|---|---|
| Adapter 4 backbone | ✅ | |
| Bảng main 6 phương pháp | ✅ | |
| Ablation kiến trúc (cumulative) | ✅ | |
| Ablation budget + latency | ✅ | |
| Ablation clustering + Moran's I | ✅ | |
| TimesFM-2.5 (thay 2.0) | ✅ | |
| Bảng per-variable ở phụ lục | | ✅ |

**Pha 1 — adapter + test CPU.** Viết `fm_backbones.py`; test bằng dữ liệu giả trên CPU cho phần
chuẩn hoá/hình dạng (không cần GPU, giống `chronos1_multivar/test_proposers.py`). *Xong khi:* test
chạy được và khẳng định shape `(n_series, H, n_levels)` cùng việc raise khi lệch số cột.

**Pha 2 — core + bảng main trên 1 dataset.** *Xong khi:* chạy được 4 backbone × ERA5, ghi JSON có
`backbone`/`checkpoint`/`n_levels`, và pool dùng chung kiểm chứng được (cùng seed → cùng pool).

**Pha 3 — đủ 2 dataset.** Thêm W5K (h48/p24, physics `L_pw`). *Xong khi:* có 8 ô (4×2).

**Pha 4 — ablation.** Kiến trúc + budget + clustering cho cả 2 dataset. *Xong khi:* khớp danh sách
bảng trong `elsarticle-template-num.tex:399-614`.

**Pha 5 — đối chiếu và điền bảng.** *Xong khi:* mọi số trong `.tex` truy được về một file output
trong repo (khắc phục 3.10).

**Cách chạy (code đã xong):** `bash run_experiments.sh` chạy bảng main + 3 ablation cho
4 backbone × 2 dataset (64 lệnh gọi). Biến môi trường: `DATA_ROOT`, `OUT_DIR`, `BACKBONES`,
`DATASETS`, `SEEDS`, `N_WINDOWS`, `MAX_UNITS`, `STAGES`, `BUDGETS`, `PYTHON`. Chạy nhanh để thử:
`MAX_UNITS=128 N_WINDOWS=1 SEEDS=0 STAGES=main bash run_experiments.sh`.

**Phụ thuộc:** quyết định 3 (physics pre-filter hay không) vẫn treo ở dạng Q4, nhưng **không chặn**
Pha 1-4 vì code đã có `--k-physics` chạy được cả hai mức. Quyết định 5 đã đóng phần TimesFM-2.0.

---

## 8. Rủi ro

| Rủi ro | Giảm thiểu |
|---|---|
| ~~TimesFM-2.0 không cài được trên Kaggle~~ | **Đã hết** nhờ quyết định 5 (dùng TimesFM-2.5, cùng package `timesfm` với 3.0) |
| 4 model có interface khác nhau → số không so sánh được | Adapter chuẩn hoá + test shape; ghi `n_levels` và `api` vào output |
| Chronos-2/Moirai-2.0 quantile chỉ 9 mức → pool nghèo hơn Chronos-1 sampler thật | Ghi rõ trong báo cáo; đây đúng là câu hỏi reviewer đã nêu (`docs/paper_peer_review/meta-review.md:123`) |
| Verifier lệch giữa main và ablation (3.8) | Quyết định 3: dùng **một** định nghĩa cho cả hai |
| Output lại thất lạc (3.10) | Bắt buộc commit output JSON/CSV vào repo, và ghi `git_commit` vào chính output |
| TimesFM-3.0 non-commercial, Moirai-2.0 cc-by-nc | Ghi cả hai license vào phần Experimental Settings |

---

## 9. Đo lường

- Số ô (backbone × dataset × phương pháp) điền được so với tổng cần: mục tiêu 4×2×6 = 48.
- Số bảng trong `.tex` truy được về file output: mục tiêu 100%.
- Không còn lời gọi API sai: test adapter bắt được lệch shape.
- Số dòng code verifier trùng lặp: từ 5 bản xuống 1.

---

## 10. Việc để người viết code tự chọn

Tên file, tên hàm, cách chia batch, kích thước pool mặc định, cách đặt `STATION_STRIDE`/`GRID_STRIDE`,
định dạng CSV chi tiết (miễn có đủ cột ở 6.3).

---

## 11. Quyết định của chủ dự án

1. **(2026-11-30) Tham số hoá một kernel thành `--backbone`.** Chủ dự án chọn, nguyên văn: *"Tham số hoá 1 kernel thành --backbone"*.
2. **(2026-11-30) Bảng main = 4 model × 2 dataset, không có backbone "mặc định".** Chủ dự án chọn, nguyên văn: *"Bảng main = 4 model × 2 dataset, không có 'mặc định'"*. Việc này thay thế cách trình bày "Chronos-2 là mặc định" ở `elsarticle-template-num.tex:279` và `:374-388`.
3. **(2026-11-30) Physics ở bảng main dùng pre-filter top-K, giống ablation.** Chủ dự án chọn, nguyên văn: *"Pre-filter cho cả hai"*. Việc này **thay thế** hành vi số hạng cộng mềm ở `era5_main_hydro:458`, và làm main khớp với caption `elsarticle-template-num.tex:365`. Từ nay chỉ có **một** định nghĩa physics cho cả main và ablation.
4. **(2026-11-30) TimesFM-2.0 chạy trên Kaggle image Python 3.10 với `timesfm` bản v1 (API legacy).** Chủ dự án chọn, nguyên văn: *"Kaggle Python 3.10 + timesfm v1 legacy"*. Hệ quả: TimesFM-2.0 **không** dùng chung môi trường với 3 model còn lại; kernel phải ghi `api: legacy_v1` vào output. **Được thay bởi quyết định 5.**
5. **(2026-12-01) Thay TimesFM-2.0 bằng TimesFM-2.5.** Chủ dự án chọn, nguyên văn: *"Đổi sang TimesFM-2.5 cho gọn"*. Lý do kỹ thuật: 2.0 chỉ có API legacy và cần Python ≤3.11, nên không chạy chung môi trường được với 3 model kia; 2.5 nằm trong cùng package `timesfm` như 3.0. Checkpoint: `google/timesfm-2.5-200m-pytorch` (verify tồn tại 2026-11-30, Apache-2.0, 200M tham số). Việc này **thay thế** quyết định 4 và đóng Q2. Hệ quả: **cả 4 backbone chạy trong MỘT môi trường**, không cần image Kaggle riêng.

6. **(2026-12-01) GIỮ physics pre-filter (phương án A).** Chủ dự án chọn, nguyên văn: *"Phương án A — Giữ pre-filter. Code khớp bản thảo, không phải sửa .tex."* Hệ quả:
   - `K_PHYSICS = 10` là mặc định, và **mọi hàng** (kể cả `bon_physics`) đều đi qua pre-filter.
   - **Không** sửa `elsarticle-template-num.tex`; câu *"the top-$K$ most physically consistent candidates are kept before the composite verifier"* giữ nguyên.
   - Phát hiện ở mục 12 (pre-filter làm kết quả tệ hơn 20-34% trên mẫu nhỏ) **vẫn được ghi lại** trong tài liệu này như một quan sát trung thực, nhưng **không đổi thiết kế**. Nếu sau này chạy đủ lớn mà hiệu ứng vẫn còn, đây là bằng chứng sẵn có để mở lại quyết định.
   - Việc này **đóng Q4**. Ba phương án B/C ở mục 12.5 coi như đã cân nhắc và bị loại ở thời điểm này.

**Câu hỏi mở (cần chốt trước Pha 5)**

- **Q3. `sigma_metric` cho từng dataset lấy từ đâu?** SPEC metric normalization đã treo câu này
  (`docs/ABLATION_REPORT_v2.md` mục 7). Không có nó thì **số gộp** không điền được vào bảng; số
  per-variable thì vẫn điền được. Vì vậy câu này chặn Pha 5, không chặn Pha 1-4.
- **Q2. ĐÃ ĐÓNG** bằng quyết định 5 (TimesFM-2.5 thay TimesFM-2.0).
- **Q4. ĐÃ ĐÓNG** bằng quyết định 6 (giữ pre-filter).

---

## 12. Phát hiện khi chạy thật (2026-11-30) — physics pre-filter làm hại

**(C) Đây là số TÔI đo, không phải số của paper.** Chạy `run_main.py --backbone chronos2
--dataset era5 --max-units 64 --n-windows 1 --n-clusters 8`, 66 ô lưới, 1 cửa sổ, 20 candidate,
`K_PHYSICS = 10`. Đây là **chạy thử nhỏ**, không phải kết quả cuối, nhưng tín hiệu đủ rõ để báo.

### 12.1 Verifier gần như không tương quan với độ chính xác thật

| Đo | Giá trị |
|---|---|
| Spearman(composite energy, MSE thật), trung bình qua 66 ô | **+0.247** |
| Spearman(composite energy, MSE thật), trung vị | +0.287 |
| Spearman(`e_phys`, MSE thật), trung bình | **−0.097** |
| Spearman(`e_phys`, MSE thật), trung vị | **−0.414** |
| Verifier chọn đúng candidate tốt nhất thật | 31.8% |
| Pre-filter giữ được candidate tốt nhất thật trong top-K | 30.3% |

Composite energy tương quan **dương nhưng yếu** với MSE thật (+0.25) — nghĩa là nó có mang chút
thông tin, nhưng yếu. Riêng `e_phys` tương quan **âm**: candidate càng "thỏa vật lý" thì MSE thật
càng **tệ**.

### 12.2 Cơ chế: pre-filter chọn candidate phẳng

| Đo trên `t850` | Giá trị |
|---|---|
| Độ phẳng (`std candidate / std lịch sử`) của candidate được physics chọn | **0.594** |
| Độ phẳng của median (zero-shot) | 0.211 |
| Vị trí trung bình của median trong bảng xếp hạng `e_phys` | 8.5 / 20 |
| Median nằm trong top-10 vật lý | 57.6% |

Candidate "thỏa vật lý" nhất có biên độ **gần gấp 3 lần** median. Với bài toán dự báo, candidate
phẳng có MSE lớn vì nó không bám theo dao động thật. Đây đúng cái bẫy mà ghi chú của chính dự án
đã cảnh báo: *"candidate phẳng được điểm tốt giả tạo"* (`docs/ANALYSIS_PLAN.md`, mục physics mới).

### 12.3 Hệ quả lên bảng main (chạy thử, chưa phải kết quả cuối)

| Phương pháp | z500 | z1000 | t850 |
|---|---|---|---|
| greedy (zero-shot) | **1 230 515** | **468 674** | 22.44 |
| bon_physics | 3 244 378 | 1 032 765 | 51.18 |
| trend | 2 028 876 | 702 177 | 30.63 |
| frequency | 2 057 852 | 720 588 | 29.98 |
| spatial (Ours) | 1 753 834 | 661 054 | **27.94** |
| oracle (trần) | 796 704 | 362 894 | 23.81 |

Đọc bảng: **zero-shot thắng mọi phương pháp ở z500 và z1000**. Phương pháp của ta chỉ thắng ở t850.
Oracle tốt hơn zero-shot ở cả ba biến, nên **pool CÓ chứa candidate tốt hơn zero-shot** — vấn đề
nằm ở khâu chọn, không phải ở pool.

**(C) Đây là kết quả thất bại, và phải báo cáo là thất bại**, không được chỉnh cho đẹp. Nhưng đây
mới là 1 cửa sổ / 66 ô / 1 seed, chưa đủ để kết luận cho paper.

### 12.4 Tách hai vấn đề: pre-filter CÓ hại, nhưng bỏ nó CHƯA đủ

**(C) Số TÔI đo**, cùng setup 66 ô / 1 cửa sổ / 1 seed, chỉ đổi `--k-physics`:

| Phương pháp | K=10 (có pre-filter) | K=20 (không lọc) | Đổi |
|---|---|---|---|
| greedy | 1 230 515 | 1 230 515 | (không đổi) |
| bon_physics | 3 244 378 | 3 244 378 | (không đổi) |
| trend | 2 028 876 | **1 329 592** | tốt hơn 34% |
| frequency | 2 057 852 | **1 367 634** | tốt hơn 34% |
| spatial (Ours) | 1 753 834 | **1 404 286** | tốt hơn 20% |
| oracle | 796 704 | 796 704 | (không đổi) |

Hai kết luận tách biệt:

1. **Pre-filter có hại thật.** Bỏ lọc làm mọi hàng verifier tốt lên 20-34%. `bon_physics` và `oracle`
   không đổi đúng như mong đợi (không phụ thuộc `keep`), nên đây là phép so sánh sạch.
2. **Nhưng bỏ lọc CHƯA đủ.** Ngay cả khi chấm toàn bộ 20 candidate, `spatial` (1 404 286) vẫn **thua**
   zero-shot (1 230 515) ở z500. Vậy ngoài pre-filter còn một vấn đề thứ hai ở chính composite
   verifier: Spearman chỉ +0.247 với MSE thật là quá yếu để chọn đúng.

Nghĩa là "sửa pre-filter" là điều kiện **cần** nhưng **chưa đủ**. Cần cả hai: bỏ/đổi pre-filter, và
làm composite verifier mạnh hơn (hoặc chấp nhận rằng ở mẫu nhỏ này nó không thắng được zero-shot).

**Cảnh báo về quy mô (C):** tất cả số ở mục 12 là **1 cửa sổ, 66 ô lưới, 1 seed**. Không đủ để kết
luận cho paper. Phải chạy lại với đủ cửa sổ (3 cho ERA5), đủ ô (2048), nhiều seed (0,1,2) trước khi
đưa bất kỳ kết luận nào vào bản thảo.

### 12.5 Ba hướng xử lý (chờ chủ dự án chốt)

1. **Bỏ pre-filter, để verifier chấm toàn bộ pool.** Có bằng chứng ủng hộ mạnh (mục 12.4). Nhưng làm
   bản thảo sai ở `elsarticle-template-num.tex:365` (đang hứa với người đọc là có pre-filter), nên
   phải sửa cả bản thảo.
2. **Giữ pre-filter nhưng thêm số hạng chống-phẳng** (ví dụ phạt `std` thấp, như
   `activity_penalty` mà `physics_verifier.py:90` đã có sẵn). Trung thành với thiết kế paper hơn,
   nhưng thêm một siêu tham số nữa phải tune.
3. **Chạy đủ lớn trước khi kết luận** (nhiều cửa sổ, nhiều seed, toàn bộ ô lưới). Đây là hướng đúng
   về phương pháp luận, và theo mục 12.4 thì **vẫn cần làm dù chọn 1 hay 2**, vì vấn đề thứ hai
   (composite yếu) chưa được giải thích.

> **CHỐT 2026-12-01 (quyết định 6): giữ pre-filter — tức phương án 1 ở trên bị loại.**
> Mục 12 giữ nguyên như bằng chứng đo được, không sửa lại cho khớp quyết định. Nếu chạy đủ lớn mà
> hiệu ứng "pre-filter làm hại" vẫn còn rõ, đây là căn cứ để mở lại quyết định 6.
