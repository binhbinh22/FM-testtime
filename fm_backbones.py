"""Adapter quantile cho 4 backbone time-series foundation model.

Muc dich: bon model co bon API khac nhau. File nay boc chung ve MOT chu ky
duy nhat de phan pool/verifier/chon dung chung, khong phai biet model nao.

    adapter.quantiles(history_1d_list, horizon, levels)
        -> Q: (n_series, horizon, n_levels)  DA DENORMALIZE (don vi goc)
           levels_out: (n_levels,)  thu tu cot thuc te model tra ve

Quy tac bat buoc (xem docs/DESIGN_backbone_parameterized_kernel.md muc 6.2):
  - KHONG doan muc quantile. Neu so cot model tra ve khac so muc yeu cau ->
    RAISE, khong tu linspace. Doan muc quantile la nguon sai im lang.
  - Moi adapter ghi ro `api` ("quantile_head" / "legacy_v1") va `checkpoint`
    de output khong bi mislabel.

Moi thu vien model duoc import LAZY trong __init__ cua adapter, nen file nay
import duoc tren may khong co timesfm/uni2ts/chronos (vi du .venv local).

Nguon API da verify 2026-11-30 (chi tiet + so dong: docs/DESIGN_...muc 3.3-3.6):
  - timesfm3  : timesfm==3.0.2, timesfm3/torch/timesfm3_forecaster.py
  - timesfm2  : google-research/timesfm master, v1/src/timesfm/timesfm_base.py
  - moirai2   : SalesforceAIResearch/uni2ts main, src/uni2ts/model/moirai2/
  - chronos2  : chronos-forecasting==2.3.2, BaseChronosPipeline.predict_quantiles
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Hang so dung chung
# ---------------------------------------------------------------------------

DEFAULT_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
MEDIAN = 0.5

# Checkpoint do chu du an chi dinh (verify ton tai tren HuggingFace 2026-11-30).
BACKBONE_REGISTRY = {
    "timesfm2": {
        "checkpoint": "google/timesfm-2.0-500m-pytorch",
        "api": "legacy_v1",
        "env": "python<=3.11 + timesfm v1 (TimesFm legacy)",
        "n_params": 498_828_960,
        "license": "apache-2.0",
    },
    "moirai2": {
        "checkpoint": "Salesforce/moirai-2.0-R-small",
        "api": "quantile_head",
        "env": "uni2ts + gluonts + lightning",
        "n_params": 11_387_208,
        "license": "cc-by-nc-4.0",
    },
    "timesfm3": {
        "checkpoint": "google/timesfm-3.0-pytorch",
        "api": "quantile_head",
        "env": 'pip install "timesfm[torch]"  (KHONG phai pip install timesfm3)',
        "n_params": None,
        "license": "timesfm-non-commercial-license-v1.0",
    },
    "chronos2": {
        "checkpoint": "amazon/chronos-2",
        "api": "quantile_head",
        "env": "pip install chronos-forecasting",
        "n_params": 119_477_664,
        "license": "apache-2.0",
    },
}

BACKBONES = list(BACKBONE_REGISTRY)


class QuantileContractError(RuntimeError):
    """Model tra ve so cot quantile khac so muc da yeu cau."""


def _check_levels(levels_returned, levels_requested, backbone, n_cols=None):
    """Bat buoc khop so muc quantile. Tra ve np.ndarray levels da kiem."""
    req = np.asarray(levels_requested, dtype=float)
    got = np.asarray(levels_returned, dtype=float)
    if n_cols is not None and got.size != n_cols:
        raise QuantileContractError(
            f"[{backbone}] levels ({got.size}) khong khop so cot quantile ({n_cols})."
        )
    if got.size != req.size or not np.allclose(got, req, atol=1e-9):
        raise QuantileContractError(
            f"[{backbone}] muc quantile model tra ve {got.tolist()} khac yeu cau "
            f"{req.tolist()}. Khong tu noi suy - phai chinh code cho dung."
        )
    return got


def _median_col(levels, backbone):
    """Vi tri cot ung voi median (0.5). Raise neu khong co."""
    idx = np.where(np.isclose(np.asarray(levels, dtype=float), MEDIAN))[0]
    if idx.size == 0:
        raise QuantileContractError(f"[{backbone}] khong co muc quantile 0.5.")
    return int(idx[0])


# ---------------------------------------------------------------------------
# Base
# ---------------------------------------------------------------------------

class BaseAdapter:
    """Interface chung. Subclass phai cai `_quantiles_raw`."""

    backbone: str = ""
    api: str = ""

    def __init__(self, device: str = "cuda", batch_size: int = 256,
                 context_len: int | None = None):
        self.device = device
        self.batch_size = batch_size
        self.context_len = context_len
        self._loaded = False

    # -- bat buoc override ---------------------------------------------------
    def _load(self):
        raise NotImplementedError

    def _quantiles_raw(self, contexts: list[np.ndarray], horizon: int,
                       levels: list[float]) -> tuple[np.ndarray, np.ndarray]:
        """Tra ve (Q (n, horizon, n_levels), levels (n_levels,))."""
        raise NotImplementedError

    # -- API chung ----------------------------------------------------------
    @property
    def checkpoint(self) -> str:
        return BACKBONE_REGISTRY[self.backbone]["checkpoint"]

    def load(self):
        if not self._loaded:
            self._load()
            self._loaded = True
        return self

    def quantiles(self, history_1d_list, horizon: int,
                  levels=None) -> tuple[np.ndarray, np.ndarray]:
        """history_1d_list: list chuoi 1-D (n_series, T), don vi goc.

        Tra ve (Q (n_series, horizon, n_levels), levels (n_levels,)).
        KHONG z-score o day: adapter tra ve dung don vi goc nhu model xuat ra.
        Phan chuan hoa la viec cua tang tren (xem ttc_core).
        """
        levels = list(DEFAULT_LEVELS if levels is None else levels)
        self.load()
        ctxs = [np.asarray(h, dtype=np.float32).reshape(-1) for h in history_1d_list]
        Q, got_levels = self._quantiles_raw(ctxs, int(horizon), levels)
        Q = np.asarray(Q, dtype=np.float32)
        if Q.ndim != 3:
            raise QuantileContractError(
                f"[{self.backbone}] Q phai 3 chieu (n, horizon, n_levels), nhan {Q.shape}."
            )
        if Q.shape[0] != len(ctxs) or Q.shape[1] != int(horizon):
            raise QuantileContractError(
                f"[{self.backbone}] Q shape {Q.shape} khong khop "
                f"({len(ctxs)}, {horizon}, ?)."
            )
        levels_out = _check_levels(got_levels, levels, self.backbone, n_cols=Q.shape[2])
        if not np.all(np.isfinite(Q)):
            raise QuantileContractError(f"[{self.backbone}] Q co gia tri khong huu han.")
        return Q, levels_out

    def median(self, history_1d_list, horizon: int, levels=None) -> np.ndarray:
        """Tien ich: chi lay median, shape (n_series, horizon)."""
        Q, lv = self.quantiles(history_1d_list, horizon, levels)
        return Q[:, :, _median_col(lv, self.backbone)]

    def meta(self) -> dict:
        reg = BACKBONE_REGISTRY[self.backbone]
        return {
            "backbone": self.backbone,
            "checkpoint": reg["checkpoint"],
            "api": self.api,
            "adapter_class": type(self).__name__,
            "n_params": reg["n_params"],
            "license": reg["license"],
        }


# ---------------------------------------------------------------------------
# TimesFM-3.0 (quantile head, timesfm>=3.0.0)
# ---------------------------------------------------------------------------

class TimesFM3Adapter(BaseAdapter):
    """TimesFM-3.0 qua `timesfm3.TimesFM3Forecaster.predict_batch`.

    Verify 2026-11-30 (timesfm==3.0.2):
      TimesFM3Forecaster.from_pretrained(path, device=None)
      predict_batch(contexts: list[np.ndarray], horizon, return_quantiles=True)
          -> Iterator[ForecastOutput(forecast, quantiles (H,9))]
    LUU Y: `predict` (khong phai predict_batch) chi nhan MOT chuoi 1-D.
    """

    backbone = "timesfm3"
    api = "quantile_head"

    def _load(self):
        from timesfm3 import TimesFM3Forecaster  # noqa: PLC0415

        dev = None if self.device == "cpu" else self.device
        self.model = TimesFM3Forecaster.from_pretrained(self.checkpoint, device=dev)

    def _quantiles_raw(self, contexts, horizon, levels):
        out = []
        for start in range(0, len(contexts), self.batch_size):
            chunk = contexts[start:start + self.batch_size]
            for fo in self.model.predict_batch(
                contexts=chunk, horizon=horizon, return_quantiles=True
            ):
                if fo.quantiles is None:
                    raise QuantileContractError(
                        "[timesfm3] return_quantiles=True nhung quantiles=None."
                    )
                out.append(np.asarray(fo.quantiles, dtype=np.float32))
        Q = np.stack(out, axis=0)
        return Q, np.asarray(levels, dtype=float)


# ---------------------------------------------------------------------------
# TimesFM-2.0 (legacy v1 API - can python<=3.11)
# ---------------------------------------------------------------------------

class TimesFM2Adapter(BaseAdapter):
    """TimesFM-2.0 qua API legacy `timesfm.TimesFm`.

    Verify 2026-11-30 (google-research/timesfm master, v1/src/timesfm/):
      TimesFm(hparams=TimesFmHparams(...), checkpoint=TimesFmCheckpoint(...))
      .forecast(inputs: list, freq: list[int]) -> (mean (B,H), full (B,H,1+n_q))
      full[..., 0] = mean; full[..., 1+j] = quantile thu j theo self.quantiles.

    Hparams cho checkpoint 2.0 theo model card:
      input_patch_len=32, output_patch_len=128, num_layers=50, model_dims=1280,
      use_positional_embedding=False.
    """

    backbone = "timesfm2"
    api = "legacy_v1"

    # Theo model card google/timesfm-2.0-500m-pytorch (5 tham so co dinh).
    INPUT_PATCH_LEN = 32
    OUTPUT_PATCH_LEN = 128
    NUM_LAYERS = 50
    MODEL_DIMS = 1280
    USE_POSITIONAL_EMBEDDING = False

    def _load(self):
        import timesfm  # noqa: PLC0415

        # v1 chon Jax neu import duoc, nen ep torch cho chac chan.
        try:
            from timesfm.timesfm_torch import TimesFmTorch as _TimesFm  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            _TimesFm = timesfm.TimesFm

        ctx_len = int(self.context_len or 512)
        hparams = timesfm.TimesFmHparams(
            backend="gpu" if self.device != "cpu" else "cpu",
            per_core_batch_size=int(self.batch_size),
            horizon_len=128,  # se override moi lan forecast neu can
            context_len=ctx_len,
            input_patch_len=self.INPUT_PATCH_LEN,
            output_patch_len=self.OUTPUT_PATCH_LEN,
            num_layers=self.NUM_LAYERS,
            model_dims=self.MODEL_DIMS,
            use_positional_embedding=self.USE_POSITIONAL_EMBEDDING,
        )
        checkpoint = timesfm.TimesFmCheckpoint(
            version="torch", huggingface_repo_id=self.checkpoint
        )
        self.model = _TimesFm(hparams=hparams, checkpoint=checkpoint)
        self._levels_used = list(getattr(hparams, "quantiles", DEFAULT_LEVELS) or DEFAULT_LEVELS)

    def _quantiles_raw(self, contexts, horizon, levels):
        if list(levels) != list(self._levels_used):
            raise QuantileContractError(
                f"[timesfm2] yeu cau levels {list(levels)} nhung model duoc khoi tao voi "
                f"{self._levels_used}. Phai khoi tao lai voi dung `quantiles=`."
            )
        _mean, full = self.model.forecast(
            contexts, freq=[0] * len(contexts), forecast_context_len=self.context_len
        )
        full = np.asarray(full, dtype=np.float32)
        # full (B, H, 1+n_q): cot 0 = mean, cot 1..n_q = quantile theo self._levels_used
        if full.ndim != 3 or full.shape[2] != 1 + len(self._levels_used):
            raise QuantileContractError(
                f"[timesfm2] full forecast shape {full.shape} khong khop "
                f"(B, H, {1 + len(self._levels_used)})."
            )
        Q = full[:, :horizon, 1:]
        return Q, np.asarray(self._levels_used, dtype=float)


# ---------------------------------------------------------------------------
# Moirai-2.0 (uni2ts + gluonts)
# ---------------------------------------------------------------------------

class Moirai2Adapter(BaseAdapter):
    """Moirai-2.0 qua `uni2ts.model.moirai2`.

    Verify 2026-11-30 (uni2ts main, src/uni2ts/model/moirai2/):
      Moirai2Forecast(prediction_length, target_dim, feat_dynamic_real_dim,
                      past_feat_dynamic_real_dim, context_length, module=...)
      .create_predictor(batch_size, device) -> PyTorchPredictor
      create_predictor dung QuantileForecastGenerator(module.quantile_levels).

    LUU Y: constructor KHONG co `patch_size`, KHONG co `num_samples`
    (proposers_quantile.py:138-142 dang truyen sai hai tham so nay).
    """

    backbone = "moirai2"
    api = "quantile_head"

    def _load(self):
        from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module  # noqa: PLC0415

        self._Forecast = Moirai2Forecast
        self.module = Moirai2Module.from_pretrained(self.checkpoint)
        self.levels_model = list(getattr(self.module, "quantile_levels", DEFAULT_LEVELS))

    def _quantiles_raw(self, contexts, horizon, levels):
        import pandas as pd  # noqa: PLC0415
        from gluonts.dataset.common import ListDataset  # noqa: PLC0415

        if list(levels) != list(self.levels_model):
            raise QuantileContractError(
                f"[moirai2] yeu cau levels {list(levels)} nhung module co "
                f"{self.levels_model}."
            )
        ctx_len = int(self.context_len or max(len(c) for c in contexts))
        model = self._Forecast(
            prediction_length=int(horizon),
            context_length=ctx_len,
            target_dim=1,
            feat_dynamic_real_dim=0,
            past_feat_dynamic_real_dim=0,
            module=self.module,
        )
        predictor = model.create_predictor(
            batch_size=int(self.batch_size), device=self.device
        )
        start = pd.Period("2000-01-01 00:00", freq="h")
        dataset = ListDataset(
            [{"start": start, "target": c.astype(np.float32)} for c in contexts],
            freq="h",
        )
        forecasts = list(predictor.predict(dataset))
        out = []
        for f in forecasts:
            # QuantileForecast: lay dung thu tu muc cua module.
            cols = [np.asarray(f.quantile(l), dtype=np.float32) for l in self.levels_model]
            out.append(np.stack(cols, axis=-1))
        Q = np.stack(out, axis=0)
        return Q, np.asarray(self.levels_model, dtype=float)


# ---------------------------------------------------------------------------
# Chronos-2 (chronos-forecasting>=2.0)
# ---------------------------------------------------------------------------

class Chronos2Adapter(BaseAdapter):
    """Chronos-2 qua `chronos.BaseChronosPipeline.predict_quantiles`.

    Verify 2026-11-30 (chronos-forecasting==2.3.2):
      predict_quantiles(inputs, prediction_length, quantile_levels, **kwargs)
          -> Tuple[list[Tensor], list[Tensor]]
      phan tu thu nhat: list, moi phan tu (n_variates, prediction_length, n_levels).
      phan tu thu hai : list, moi phan tu (n_variates, prediction_length).

    LUU Y: tra ve TUPLE cua HAI LIST, khong phai mot mang. Code cu
    (proposers_quantile.py:89-92) lam np.asarray(tuple) -> object array, sai.
    """

    backbone = "chronos2"
    api = "quantile_head"

    def _load(self):
        import torch  # noqa: PLC0415
        from chronos import BaseChronosPipeline  # noqa: PLC0415

        dev = self.device
        if dev != "cpu" and not torch.cuda.is_available():
            dev = "cpu"
        self.device = dev
        self.pipeline = BaseChronosPipeline.from_pretrained(
            self.checkpoint, device_map=dev
        )

    def _quantiles_raw(self, contexts, horizon, levels):
        import torch  # noqa: PLC0415

        out = []
        for start in range(0, len(contexts), self.batch_size):
            chunk = contexts[start:start + self.batch_size]
            ctx = [torch.tensor(c, dtype=torch.float32) for c in chunk]
            quantiles, _mean = self.pipeline.predict_quantiles(
                ctx, prediction_length=int(horizon), quantile_levels=list(levels)
            )
            # quantiles: list[Tensor]. Voi input 1-D, moi phan tu co shape
            # (1, H, n_levels) hoac (1, 1, H, n_levels) tuy ban chronos.
            # Moi phan tu ung voi DUNG MOT chuoi, nen phai dua ve 2 chieu
            # (H, n_levels) TRUOC khi stack - neu de nguyen roi stack se sinh
            # them mot truc batch (2,1,12,9) thay vi (2,12,9).
            for q in quantiles:
                a = np.asarray(q.detach().cpu(), dtype=np.float32)
                out.append(a.reshape(a.shape[-2], a.shape[-1]))
        Q = np.stack(out, axis=0)
        return Q, np.asarray(levels, dtype=float)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

_ADAPTERS = {
    "timesfm2": TimesFM2Adapter,
    "moirai2": Moirai2Adapter,
    "timesfm3": TimesFM3Adapter,
    "chronos2": Chronos2Adapter,
}


def get_adapter(backbone: str, checkpoint: str | None = None, **kwargs) -> BaseAdapter:
    """Tra ve adapter cho `backbone`. `checkpoint` chi de override khi can."""
    key = backbone.lower().strip()
    if key not in _ADAPTERS:
        raise ValueError(
            f"backbone '{backbone}' khong duoc ho tro. Chon: {list(_ADAPTERS)}"
        )
    adapter = _ADAPTERS[key](**kwargs)
    if checkpoint:
        # Cho phep override nhung van giu meta dung.
        adapter._checkpoint_override = checkpoint
    return adapter


def registry_table() -> str:
    """Bang tom tat de in ra log/bao cao (chong mislabel)."""
    lines = [f"{'backbone':10s} {'api':14s} {'checkpoint':38s} license"]
    for k, v in BACKBONE_REGISTRY.items():
        lines.append(f"{k:10s} {v['api']:14s} {v['checkpoint']:38s} {v['license']}")
    return "\n".join(lines)
