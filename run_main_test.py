"""Test tich hop run_main: danh sach hang ablation + cac cach gom cum.

Chay tren du lieu GIA voi adapter gia, KHONG can model that va KHONG can GPU:

    .venv/bin/python run_main_test.py

Muc dich: khoa lai hai thu de bi lech im lang khi refactor:
  1. Bang ablation phai ra DUNG danh sach hang (leave-one-out co 6 hang theo
     ban thao, cumulative co 5 hang kien truc, va LUON co random_selection).
  2. Cac cach gom cum phai chay duoc, va `physiographic` phai raise ro rang
     thay vi lang le tra ve ket qua sai.
"""

from __future__ import annotations

import os
import sys
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_main as rm  # noqa: E402
import ttc_core as tc  # noqa: E402

_TESTS = []


def test(fn):
    _TESTS.append(fn)
    return fn


class FakeAdapter:
    """Adapter gia: quantile xac dinh theo lich su, khong can model."""

    def quantiles(self, hist_list, horizon, levels=None):
        lv = np.array(levels if levels is not None
                      else [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
        n = len(hist_list)
        rng = np.random.default_rng(7)
        base = np.stack([np.asarray(h, float)[-1] for h in hist_list])[:, None, None]
        Q = base + rng.normal(size=(n, horizon, 1)) + lv[None, None, :] * 2.0
        return Q.astype(np.float32), lv

    def meta(self):
        return {"backbone": "fake"}


def _toy_window(n_units=24, H=64, F=16, seed=0):
    cfg = dict(rm.DATASET_CFG["era5"])
    cfg["history_steps"], cfg["prediction_steps"] = H, F
    rng = np.random.default_rng(seed)
    hist = {v: (rng.normal(size=(n_units, H)) + 50000).astype(np.float32)
            for v in cfg["vars"]}
    gt = {v: (rng.normal(size=(n_units, F)) + 50000).astype(np.float32)
          for v in cfg["vars"]}
    lat = np.repeat(np.linspace(-60, 60, 6), 4)
    lon = np.tile(np.linspace(0, 360, 4, endpoint=False), 6)
    labels, members, W = rm.cluster_units(lat, lon, 3, 3, "spectral", "era5")
    return cfg, hist, gt, lat, lon, labels, members


def _run(ablation, n_units=24):
    cfg, hist, gt, lat, lon, labels, members = _toy_window(n_units=n_units)
    return rm.run_one_window(
        FakeAdapter(), hist, gt, None, cfg, members, labels,
        np.zeros(len(lat)), hist, 20, 5, 10, 7, 4, tc.VerifierWeights(),
        np.random.default_rng(0), 0, lat, lon, do_oracle=True, ablation=ablation)


# ---------------------------------------------------------------------------

@test
def test_leave_one_out_du_6_hang_theo_ban_thao():
    """Ban thao hua leave-one-out voi 5 hang + random control (muc 3.7)."""
    res, _greedy, _pool, _sf = _run("leave_one_out")
    assert "full" in res, sorted(res)
    assert "__timing__" in res, sorted(res)
    assert "wo_trend" in res and "wo_freq" in res and "wo_spatial" in res, sorted(res)
    assert "wo_physics_filter" in res, sorted(res)
    # Hang random-selection la hang chong phan bien "chi can sample nhieu" -> BAT BUOC.
    assert "random_selection" in res, sorted(res)
    print("  leave_one_out rows:", sorted(res))


@test
def test_cumulative_du_5_hang_kien_truc():
    res, _greedy, _pool, _sf = _run("cumulative")
    for row in ("bon_physics", "trend", "frequency", "spatial"):
        assert row in res, (row, sorted(res))
    assert "random_selection" in res, sorted(res)
    print("  cumulative rows:", sorted(res))


@test
def test_bang_main_luon_co_5_hang():
    """Du chon kieu ablation nao, 5 hang cua bang main phai luon co."""
    for ab in ("leave_one_out", "cumulative"):
        res, _g, _p, _sf = _run(ab)
        for row in ("bon_physics", "trend", "frequency", "spatial", "oracle"):
            assert row in res, (ab, row, sorted(res))


@test
def test_moi_hang_dung_shape():
    res, greedy, pool, sel_field = _run("leave_one_out")
    cfg = rm.DATASET_CFG["era5"]
    n_units, F = greedy[cfg["vars"][0]].shape
    for m, per_var in res.items():
        if m == "__timing__":
            continue
        for v in cfg["vars"]:
            assert per_var[v].shape == (n_units, F), (m, v, per_var[v].shape)
    # __timing__ phai co mat va co du truong latency
    assert "__timing__" in res, "thieu __timing__"
    for k in ("backbone_s", "verifier_s", "verifier_s_per_sample"):
        assert k in res["__timing__"], k
    # sel_field phai co du moi hang + greedy, de tinh Moran's I / physics residual
    for m in list(res.keys()):
        if m == "__timing__":
            continue
        assert m in sel_field, m
        for v in cfg["vars"]:
            assert sel_field[m][v].shape == (n_units, F), (m, v)
    assert "greedy" in sel_field, "thieu greedy trong sel_field"


@test
def test_cumulative_va_leave_one_out_dung_chung_pool():
    """Hai kieu ablation phai cho KET QUA GIONG NHAU o cac hang trung ten.

    Day la dieu kien de bang kien truc va bang leave-one-out so sanh duoc: cung
    pool, cung pre-filter, chi khac luat chon.
    """
    a, _g1, pool_a, _sf1 = _run("leave_one_out")
    b, _g2, pool_b, _sf2 = _run("cumulative")
    assert np.allclose(pool_a["z500"], pool_b["z500"]), "pool khac nhau!"
    for row in ("bon_physics", "trend", "frequency", "spatial", "oracle"):
        assert np.allclose(a[row]["z500"], b[row]["z500"]), row


@test
def test_cluster_methods_chay_duoc():
    lat = np.repeat(np.linspace(-90, 90, 8), 16)
    lon = np.tile(np.linspace(0, 360, 16, endpoint=False), 8)
    for m in ("spectral", "kmeans", "knn"):
        labels, members, W = rm.cluster_units(lat, lon, 4, 4, m, "era5")
        assert labels.shape == (128,), (m, labels.shape)
        assert len(set(labels.tolist())) == 4, m
        assert W.shape == (128, 128), m
        assert sum(len(x) for x in members) == 128, m
    print("  spectral / kmeans / knn: ok")


@test
def test_physiographic_raise_ro_rang():
    """Hang thu 4 cua bang clustering can do cao - chua co du lieu.

    Phai RAISE, khong duoc lang le tra ve ket qua sai (ban thao liet ke 4 cach).
    """
    lat = np.repeat(np.linspace(-90, 90, 8), 16)
    lon = np.tile(np.linspace(0, 360, 16, endpoint=False), 8)
    try:
        rm.cluster_units(lat, lon, 4, 4, "physiographic", "era5")
    except NotImplementedError as e:
        assert "do cao" in str(e), str(e)
        return
    raise AssertionError("physiographic phai raise NotImplementedError")


@test
def test_cluster_method_la_thi_raise():
    lat = np.repeat(np.linspace(-90, 90, 4), 4)
    lon = np.tile(np.linspace(0, 360, 4, endpoint=False), 4)
    try:
        rm.cluster_units(lat, lon, 2, 2, "khong_ton_tai", "era5")
    except ValueError:
        return
    raise AssertionError("method la phai raise ValueError")


# ---------------------------------------------------------------------------

def main():
    n_pass = n_fail = 0
    for fn in _TESTS:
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
    print(f"\n{n_pass} pass, {n_fail} fail")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
