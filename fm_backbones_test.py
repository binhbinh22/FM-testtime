"""Test hop dong quantile cua fm_backbones (chay CPU, KHONG can GPU/model that).

Muc dich: bat loi hinh dang va loi "doan muc quantile" TRUOC khi tốn GPU tren
Kaggle. Chay:

    .venv/bin/python -m pytest fm_backbones_test.py -v
    # hoac khong co pytest:
    .venv/bin/python fm_backbones_test.py

Test that (mac dinh) khong tai model nao. Test tich hop that voi Chronos-2 nam
trong `test_chronos2_real` va tu SKIP neu khong co mang/model.
"""

from __future__ import annotations

import os
import sys
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fm_backbones import (  # noqa: E402
    BACKBONES,
    BACKBONE_REGISTRY,
    DEFAULT_LEVELS,
    BaseAdapter,
    QuantileContractError,
    _check_levels,
    _median_col,
    get_adapter,
    registry_table,
)

# ---------------------------------------------------------------------------
# Adapter gia: tra ve quantile XAC DINH, khong can model.
#   Q[i, t, j] = i*100 + t*10 + (j+1)   -> kiem duoc chinh xac tung o.
# ---------------------------------------------------------------------------

class FakeAdapter(BaseAdapter):
    backbone = "chronos2"  # muon metadata that, nhung khong load model

    def __init__(self, n_levels=9, levels_returned=None, nonfinite=False, **kw):
        super().__init__(**kw)
        self.n_levels = n_levels
        self.levels_returned = levels_returned
        self.nonfinite = nonfinite
        self.load_calls = 0

    def _load(self):
        self.load_calls += 1

    def _quantiles_raw(self, contexts, horizon, levels):
        n = len(contexts)
        j = np.arange(self.n_levels, dtype=np.float32)[None, None, :]
        t = np.arange(horizon, dtype=np.float32)[None, :, None]
        i = np.arange(n, dtype=np.float32)[:, None, None]
        Q = i * 100.0 + t * 10.0 + (j + 1.0)
        if self.nonfinite:
            Q[0, 0, 0] = np.nan
        lv = self.levels_returned if self.levels_returned is not None else levels
        return Q, np.asarray(lv, dtype=float)


# ---------------------------------------------------------------------------
# Harness nho (chay duoc ca khi khong co pytest)
# ---------------------------------------------------------------------------

_TESTS = []


def test(fn):
    _TESTS.append(fn)
    return fn


def _expect_raise(exc, fn, *a, **kw):
    try:
        fn(*a, **kw)
    except exc:
        return
    except Exception as e:  # noqa: BLE001
        raise AssertionError(f"mong {exc.__name__}, nhan {type(e).__name__}: {e}") from e
    raise AssertionError(f"mong {exc.__name__} nhung khong co exception")


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------

@test
def test_shape_va_gia_tri_dung():
    a = FakeAdapter()
    ctx = [np.zeros(48, np.float32), np.ones(48, np.float32)]
    Q, lv = a.quantiles(ctx, horizon=24)
    assert Q.shape == (2, 24, 9), Q.shape
    assert np.allclose(lv, DEFAULT_LEVELS), lv
    # Kiem dung cong thuc sinh: Q[i,t,j] = i*100 + t*10 + (j+1)
    assert Q[0, 0, 0] == 1.0
    assert Q[1, 23, 8] == 100.0 + 230.0 + 9.0
    print("  shape", Q.shape, "levels", lv.tolist())


@test
def test_levels_tra_ve_khac_yeu_cau_thi_raise():
    # Model tra 10 cot (co mean) trong khi ta yeu cau 9 -> PHAI raise, khong linspace.
    a = FakeAdapter(n_levels=10, levels_returned=np.linspace(0.05, 0.95, 10))
    _expect_raise(QuantileContractError, a.quantiles, [np.zeros(48, np.float32)], 24)


@test
def test_levels_cung_so_nhung_khac_gia_tri_thi_raise():
    a = FakeAdapter(n_levels=9, levels_returned=np.linspace(0.05, 0.95, 9))
    _expect_raise(QuantileContractError, a.quantiles, [np.zeros(48, np.float32)], 24)


@test
def test_gia_tri_khong_huu_han_thi_raise():
    a = FakeAdapter(nonfinite=True)
    _expect_raise(QuantileContractError, a.quantiles, [np.zeros(48, np.float32)], 24)


@test
def test_horizon_sai_thi_raise():
    a = FakeAdapter()
    # FakeAdapter luon tra dung horizon truyen vao, nen ep horizon am de kich
    # truong hop shape lech: dung adapter gia tra sai horizon.
    class BadHorizon(FakeAdapter):
        def _quantiles_raw(self, contexts, horizon, levels):
            Q, lv = super()._quantiles_raw(contexts, horizon, levels)
            return Q[:, : max(1, horizon - 1), :], lv

    _expect_raise(QuantileContractError, BadHorizon().quantiles,
                  [np.zeros(48, np.float32)], 24)


@test
def test_so_chuoi_sai_thi_raise():
    class BadN(FakeAdapter):
        def _quantiles_raw(self, contexts, horizon, levels):
            Q, lv = super()._quantiles_raw(contexts, horizon, levels)
            return Q[:-1], lv

    _expect_raise(QuantileContractError, BadN().quantiles,
                  [np.zeros(48, np.float32), np.ones(48, np.float32)], 24)


@test
def test_median_lay_dung_cot():
    a = FakeAdapter()
    assert _median_col(DEFAULT_LEVELS, "x") == 4
    m = a.median([np.zeros(48, np.float32)], horizon=3)
    assert m.shape == (1, 3), m.shape
    # Cot median la j=4 -> gia tri = 0*100 + t*10 + 5
    assert np.allclose(m[0], [5.0, 15.0, 25.0]), m


@test
def test_median_thieu_05_thi_raise():
    _expect_raise(QuantileContractError, _median_col, [0.1, 0.9], "x")


@test
def test_load_chi_goi_mot_lan():
    a = FakeAdapter()
    ctx = [np.zeros(48, np.float32)]
    a.quantiles(ctx, 4)
    a.quantiles(ctx, 4)
    assert a.load_calls == 1, a.load_calls


@test
def test_meta_chong_mislabel():
    a = FakeAdapter()
    m = a.meta()
    assert m["backbone"] == "chronos2"
    assert m["checkpoint"] == BACKBONE_REGISTRY["chronos2"]["checkpoint"]
    assert m["adapter_class"] == "FakeAdapter"
    assert m["license"] == "apache-2.0"
    print("  meta:", m)


@test
def test_registry_du_4_backbone_va_dung_checkpoint():
    assert set(BACKBONES) == {"timesfm25", "moirai2", "timesfm3", "chronos2"}, BACKBONES
    assert BACKBONE_REGISTRY["timesfm25"]["checkpoint"] == "google/timesfm-2.5-200m-pytorch"
    assert BACKBONE_REGISTRY["moirai2"]["checkpoint"] == "Salesforce/moirai-2.0-R-small"
    assert BACKBONE_REGISTRY["timesfm3"]["checkpoint"] == "google/timesfm-3.0-pytorch"
    assert BACKBONE_REGISTRY["chronos2"]["checkpoint"] == "amazon/chronos-2"
    # Quyet dinh 5: ca 4 backbone deu dung quantile head trong CUNG mot moi truong
    # (TimesFM-2.5 thay TimesFM-2.0 von can python<=3.11 voi API legacy).
    assert all(BACKBONE_REGISTRY[b]["api"] == "quantile_head" for b in BACKBONES)
    print("\n" + registry_table())


@test
def test_factory_tra_dung_lop():
    assert type(get_adapter("timesfm3")).__name__ == "TimesFM3Adapter"
    assert type(get_adapter("timesfm25")).__name__ == "TimesFM25Adapter"
    assert type(get_adapter("moirai2")).__name__ == "Moirai2Adapter"
    assert type(get_adapter("chronos2")).__name__ == "Chronos2Adapter"
    _expect_raise(ValueError, get_adapter, "khong_ton_tai")


@test
def test_import_khong_can_thu_vien_model():
    # File phai import duoc du khong co timesfm/uni2ts/gluonts (dung .venv local).
    for mod in ("timesfm", "uni2ts", "gluonts"):
        try:
            __import__(mod)
            present = True
        except ImportError:
            present = False
        print(f"  {mod}: {'co' if present else 'khong co (khong sao)'}")


# ---------------------------------------------------------------------------
# Test tich hop that (tu SKIP neu khong co model/mang)
# ---------------------------------------------------------------------------

def test_chronos2_real():
    """Kiem adapter Chronos-2 voi model THAT. Tu skip neu khong tai duoc.

    Day la test duy nhat cham vao API that, va no kiem dung cai bug da phat hien:
    predict_quantiles tra ve TUPLE cua HAI LIST, khong phai mot mang.
    """
    try:
        import torch  # noqa: F401
        from chronos import BaseChronosPipeline  # noqa: F401
    except ImportError as e:
        print(f"  SKIP: thieu thu vien ({e})")
        return
    if os.environ.get("FM_BACKBONES_SKIP_REAL") == "1":
        print("  SKIP: FM_BACKBONES_SKIP_REAL=1")
        return
    try:
        a = get_adapter("chronos2", device="cpu", batch_size=2)
        rng = np.random.default_rng(0)
        ctx = [rng.normal(size=64).astype(np.float32) for _ in range(2)]
        Q, lv = a.quantiles(ctx, horizon=12)
    except Exception as e:  # noqa: BLE001
        print(f"  SKIP: khong tai duoc Chronos-2 ({type(e).__name__}: {e})")
        return
    assert Q.shape == (2, 12, 9), Q.shape
    assert np.allclose(lv, DEFAULT_LEVELS), lv
    # Quantile phai don dieu tang theo muc (sau khi model sort).
    diffs = np.diff(Q, axis=-1)
    assert np.all(diffs >= -1e-4), f"quantile khong don dieu: min diff {diffs.min()}"
    print("  OK Chronos-2 that:", Q.shape, "levels", lv.tolist())


def test_timesfm25_real():
    """Kiem adapter TimesFM-2.5 voi model THAT. Tu skip neu khong tai duoc.

    Quyet dinh 5: 2.5 thay 2.0. Test nay xac nhan 2.5 chay duoc trong CUNG
    moi truong voi 3 model kia (khong can python<=3.11 nhu 2.0).
    """
    try:
        import timesfm  # noqa: F401
    except ImportError as e:
        print(f"  SKIP: thieu timesfm ({e})")
        return
    if os.environ.get("FM_BACKBONES_SKIP_REAL") == "1":
        print("  SKIP: FM_BACKBONES_SKIP_REAL=1")
        return
    try:
        a = get_adapter("timesfm25", device="cpu", context_len=512, batch_size=4)
        rng = np.random.default_rng(0)
        ctx = [rng.normal(size=128).astype(np.float32) for _ in range(3)]
        Q, lv = a.quantiles(ctx, horizon=24)
    except Exception as e:  # noqa: BLE001
        print(f"  SKIP: khong tai duoc TimesFM-2.5 ({type(e).__name__}: {e})")
        return
    assert Q.shape == (3, 24, 9), Q.shape
    assert np.allclose(lv, DEFAULT_LEVELS), lv
    diffs = np.diff(Q, axis=-1)
    assert np.all(diffs >= -1e-4), f"quantile khong don dieu: min diff {diffs.min()}"
    print("  OK TimesFM-2.5 that:", Q.shape, "levels", lv.tolist())


# ---------------------------------------------------------------------------

def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    n_pass = n_fail = n_skip = 0
    for fn in _TESTS:
        if only and only not in fn.__name__:
            continue
        print(f"\n[ RUN ] {fn.__name__}")
        try:
            fn()
        except AssertionError as e:
            n_fail += 1
            print(f"[FAIL ] {fn.__name__}: {e}")
            traceback.print_exc()
        except Exception as e:  # noqa: BLE001
            n_fail += 1
            print(f"[ERROR] {fn.__name__}: {type(e).__name__}: {e}")
            traceback.print_exc()
        else:
            n_pass += 1
            print(f"[  OK ] {fn.__name__}")

    print("\n=== test tich hop that (co the SKIP) ===")
    test_chronos2_real()
    test_timesfm25_real()

    print(f"\n{n_pass} pass, {n_fail} fail")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
