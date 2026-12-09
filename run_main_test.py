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

    def __init__(self):
        # [MOI 2026-10-21] ghi lai input tung lan goi, de kiem tra coarse branch
        # dung chuoi TAM CUM  chu khong phai chuoi tung o.
        self.calls = []

    def quantiles(self, hist_list, horizon, levels=None):
        self.calls.append({"horizon": int(horizon),
                           "hist": [np.asarray(h, float).copy() for h in hist_list]})
        lv = np.array(levels if levels is not None
                      else [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
        n = len(hist_list)
        rng = np.random.default_rng(7)
        base = np.stack([np.asarray(h, float)[-1] for h in hist_list])[:, None, None]
        Q = base + rng.normal(size=(n, horizon, 1)) + lv[None, None, :] * 2.0
        return Q.astype(np.float32), lv

    def meta(self):
        return {"backbone": "fake"}

    def load(self):
        return self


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
    return cfg, hist, gt, lat, lon, labels, members, W


def _run(ablation, n_units=24):
    cfg, hist, gt, lat, lon, labels, members, W = _toy_window(n_units=n_units)
    # return rm.run_one_window(
    #     FakeAdapter(), hist, gt, None, cfg, members, labels,
    #     np.zeros(len(lat)), hist, 20, 5, 10, 7, 4, tc.VerifierWeights(),
    #     np.random.default_rng(0), 0, lat, lon, do_oracle=True, ablation=ablation)
    return rm.run_one_window_paper(
        FakeAdapter(), hist, gt, cfg, members, labels,
        np.zeros(len(lat)), 20, 10, 7, tc.VerifierWeights(),
        np.random.default_rng(0), W, do_oracle=True, ablation=ablation)


# ---------------------------------------------------------------------------

@test
def test_leave_one_out_du_6_hang_theo_ban_thao():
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

@test
def test_coarse_branch_mot_anchor_moi_cum_khong_ha_mau():
    """Ban thao moi nhat: anchor vung = backbone forecast tren C chuoi tam cum,
    NGUYEN do phan giai thoi gian, MOT anchor moi cum."""
    cfg, hist, gt, lat, lon, labels, members, W = _toy_window()
    ad = FakeAdapter()
    rm.run_one_window_paper(ad, hist, gt, cfg, members, labels, np.zeros(len(lat)),
                            6, 4, 7, tc.VerifierWeights(),
                            np.random.default_rng(0), W, do_oracle=True)
    M = len(members)
    F = cfg["prediction_steps"]
    assert len(ad.calls) == 6, len(ad.calls)      # 3 bien fine + 3 bien coarse
    for c in ad.calls[:3]:                        # fine branch: |V| chuoi
        assert len(c["hist"]) == len(lat), len(c["hist"])
        assert c["horizon"] == F, c["horizon"]
    for i, c in enumerate(ad.calls[3:]):          # coarse branch: C tam cum
        v = cfg["vars"][i]
        assert len(c["hist"]) == M, len(c["hist"])
        assert c["horizon"] == F, c["horizon"]    # KHONG ha mau thoi gian
        want = tc.aggregate_to_clusters(hist[v], labels, M)
        assert np.allclose(np.stack(c["hist"]), want), v


@test
def test_physics_cham_o_thang_o():
    """V_hydro la trung binh tren TUNG O, khong gom cum."""
    cfg = dict(rm.DATASET_CFG["era5"])
    rng = np.random.default_rng(0)
    V, N, F = 20, 3, 8
    pool = {v: rng.normal(size=(V, N, F)) for v in cfg["vars"]}
    got = rm.node_physics_score(pool, np.zeros(V), cfg, 1)
    want = float(tc.hydrostatic_score(pool["z500"][:, 1, :],
                                      pool["z1000"][:, 1, :],
                                      pool["t850"][:, 1, :]))
    assert abs(got - want) < 1e-12


@test
def test_chon_mot_candidate_cho_ca_truong():
    """Eq.2: mot candidate cho CA TRUONG, khong chon rieng tung o."""
    res, greedy, pool, _sf = _run("leave_one_out")
    cfg = rm.DATASET_CFG["era5"]
    for m, per_var in res.items():
        if m == "__timing__":
            continue
        for v in cfg["vars"]:
            fld = per_var[v]
            assert any(np.allclose(fld, pool[v][:, j, :])
                       for j in range(pool[v].shape[1])), (m, v)
    for v in cfg["vars"]:
        assert np.allclose(greedy[v], pool[v][:, -1, :])


@test
def test_temporal_basis_va_candidate_energy():
    B = rm.temporal_basis(8, 3)
    assert B.shape == (8, 3)
    assert np.allclose(B[:, 0], 1.0)
    cfg, _hist, _gt, lat, _lon, labels, _members, W = _toy_window()
    vars_ = cfg["vars"]
    F = cfg["prediction_steps"]
    anchors = {v: np.zeros((3, F)) for v in vars_}
    cand = {v: np.zeros((len(lat), F)) for v in vars_}
    e = rm.candidate_energy(cand, anchors, labels, 3,
                            {v: 1.0 for v in vars_}, vars_, 7, W,
                            tc.VerifierWeights())
    assert np.isfinite(e), e
    assert e > 0.0, e          # Y_local = 0 nhung Q_hist = 1 -> e_spatial > 0


@test
def test_candidate_energy_truyen_freq_mode():
    """--freq-mode phai di xuyen candidate_energy -> V_freq, khong bi nuot."""
    cfg, _hist, _gt, lat, _lon, labels, _members, W = _toy_window()
    vars_ = cfg["vars"]
    F = cfg["prediction_steps"]
    rng = np.random.default_rng(3)
    anchors = {v: rng.normal(size=(3, F)) for v in vars_}
    cand = {v: rng.normal(size=(len(lat), F)) for v in vars_}
    hr = {v: 1.0 for v in vars_}
    e_mag = rm.candidate_energy(cand, anchors, labels, 3, hr, vars_, 7, W,
                                tc.VerifierWeights(), "mag4")
    e_fre = rm.candidate_energy(cand, anchors, labels, 3, hr, vars_, 7, W,
                                tc.VerifierWeights(), "fredf")
    assert np.isfinite(e_mag) and np.isfinite(e_fre), (e_mag, e_fre)
    assert e_mag != e_fre, (e_mag, e_fre)


@test
def test_search_baselines_trong_cua_so():
    """--search-baselines phai them hang dung shape va ton trong budget N."""
    cfg, hist, gt, lat, _lon, labels, members, W = _toy_window()
    n_samples = 6
    res, _g, _p, _sf = rm.run_one_window_paper(
        FakeAdapter(), hist, gt, cfg, members, labels,
        np.zeros(len(lat)), n_samples, 3, 7, tc.VerifierWeights(),
        np.random.default_rng(0), W, do_oracle=True, ablation="cumulative",
        search_names=["bon_quantile", "random_search"])
    for row in ("bon_quantile", "random_search"):
        assert row in res, sorted(res)
        for v in cfg["vars"]:
            assert res[row][v].shape == (len(lat), cfg["prediction_steps"]), (row, v)
    info = res.get("__search_info__", {})
    assert info.get("random_search", {}).get("n_queries", 0) <= n_samples, info
    print("  search rows:", [k for k in res if k in ("bon_quantile", "random_search")])


@test
def test_khong_chay_search_thi_khong_co_search_info():
    res, _g, _p, _sf = _run("leave_one_out")
    assert "__search_info__" not in res, sorted(res)


@test
def test_history_prediction_override_va_output_metric():
    """--history/--prediction phai ghi de DATASET_CFG, va output phai co metric
    cua ban thao 4/12 (nmse / mae / rmse / budget_B)."""
    import json
    import tempfile

    seen = {}

    def fake_load_era5(root, cfg, max_units=None):
        seen["H"] = cfg["history_steps"]
        seen["F"] = cfg["prediction_steps"]
        V, H, F = 24, cfg["history_steps"], cfg["prediction_steps"]
        hist = {v: np.random.default_rng(0).normal(size=(1, V, H)).astype(np.float32)
                for v in cfg["vars"]}
        gt = {v: np.random.default_rng(1).normal(size=(1, V, F)).astype(np.float32)
              for v in cfg["vars"]}
        val = {v: np.random.default_rng(2).normal(size=(V, 40)).astype(np.float32)
               for v in cfg["vars"]}
        lat = np.repeat(np.linspace(-60, 60, 6), 4)
        lon = np.tile(np.linspace(0, 360, 4, endpoint=False), 6)
        return hist, gt, lat, lon, [0], val, (6, 4)

    orig_load, orig_get = rm.load_era5, rm.get_adapter
    rm.load_era5 = fake_load_era5
    rm.get_adapter = lambda *a, **kw: FakeAdapter()
    try:
        with tempfile.TemporaryDirectory() as td:
            rc = rm.main(["--backbone", "timesfm3", "--dataset", "era5",
                          "--history", "64", "--prediction", "8",
                          "--n-samples", "4", "--k-physics", "2",
                          "--seeds", "0", "--out-dir", td, "--tag", "t"])
            assert rc == 0
            with open(os.path.join(td, "main_t.json")) as f:
                out = json.load(f)
    finally:
        rm.load_era5, rm.get_adapter = orig_load, orig_get

    assert seen == {"H": 64, "F": 8}, seen
    assert out["config"]["history_steps"] == 64
    assert out["config"]["prediction_steps"] == 8
    assert out["config"]["score_norm"] == "none"
    n_clusters = out["config"]["n_clusters"]
    vs = out["config"]["vars"]
    # Eq. (budget) theo tung hang: greedy B=1, bon_physics B=N, con lai N + C/|V|.
    assert abs(out["budget_B"]["greedy"] - 1.0) < 1e-12, out["budget_B"]
    assert abs(out["budget_B"]["bon_physics"] - 4.0) < 1e-12, out["budget_B"]
    assert abs(out["budget_B"]["spatial"] - (4 + n_clusters / 24)) < 1e-12, out["budget_B"]
    for m in ("greedy", "spatial"):
        assert out["nmse"][m] is not None, (m, out["nmse"])
        assert out["mae"][m] is not None and out["rmse"][m] is not None
        # Per-variable: bang phu luc va bang search strategies can MAE/RMSE tung bien.
        for v in vs:
            assert out["mae_per_var"][m][v] is not None, (m, v)
            assert out["rmse_per_var"][m][v] is not None, (m, v)
            assert out["nmse_per_var"][m][v] is not None, (m, v)
        # Ban gop qua bien PHAI bang trung binh cua ban per-var (khong lech cong thuc).
        assert abs(out["mae"][m]
                   - float(np.mean([out["mae_per_var"][m][v] for v in vs]))) < 1e-12
        assert abs(out["rmse"][m]
                   - float(np.mean([out["rmse_per_var"][m][v] for v in vs]))) < 1e-12
    print("  nmse:", {m: round(v, 4) for m, v in out["nmse"].items()
                      if v is not None})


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
