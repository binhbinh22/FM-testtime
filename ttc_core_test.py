"""Test ttc_core: cong thuc verifier, pool, va luat chon (CPU, khong can model).

Chay:
    .venv/bin/python ttc_core_test.py
    .venv/bin/python -m pytest ttc_core_test.py -v

Trong tam: quyet dinh 3 (physics la PRE-FILTER cho MOI hang). Co test rieng
khang dinh `bon_physics` va `trend` KHONG duoc chon candidate ngoai tap da loc,
vi day la khac biet so voi code cu (v13 cong mem nen co the chon ngoai top-K).
"""

from __future__ import annotations

import os
import sys
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ttc_core as tc  # noqa: E402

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
    raise AssertionError(f"mong {exc.__name__} nhung khong raise")


# ---------------------------------------------------------------------------
# Tien ich so
# ---------------------------------------------------------------------------

@test
def test_zscore():
    a = np.array([1.0, 2.0, 3.0, 4.0])
    z = tc.zscore(a)
    assert abs(z.mean()) < 1e-12
    assert abs(z.std() - 1.0) < 1e-12
    # hang so -> zeros, KHONG chia 0
    assert np.allclose(tc.zscore(np.full(5, 7.0)), 0.0)


@test
def test_moving_avg_decompose_tach_dung():
    """Tren chuoi tuyen tinh, trend phai bang chinh no O MIEN TRONG.

    Luu y: moving average co `mode="edge"` padding nen hai dau bi lech (do duoc
    0.6 o dau/cuoi voi k=5). Day la hanh vi dung cua ham goc, khong phai bug.
    """
    t = np.arange(40, dtype=float)
    trend, seas = tc.moving_avg_decompose(t, 5)
    # mien trong chinh xac (sai so chi la lam tron so)
    assert np.abs(trend[5:35] - t[5:35]).max() < 1e-9
    # hai dau co lech bien, nhung khong duoc lon
    assert np.abs(trend - t).max() < 1.0
    assert np.abs(seas).max() < 1.0
    # k < 2 -> tra ve nguyen ban, khong tach gi
    tr2, se2 = tc.moving_avg_decompose(t, 1)
    assert np.allclose(tr2, t) and np.allclose(se2, 0.0)


@test
def test_dtw():
    a = np.array([1.0, 2.0, 3.0])
    assert tc.dtw_distance(a, a) == 0.0
    # DTW(a, a+1) voi chuoi 3 diem = 2.0 (da kiem doc lap bang brute force)
    assert abs(tc.dtw_distance(a, a + 1.0) - 2.0) < 1e-9
    # doi xung
    b = np.array([1.0, 3.0, 2.0])
    assert abs(tc.dtw_distance(a, b) - tc.dtw_distance(b, a)) < 1e-9
    # bat bien voi dich chuyen thoi gian: DTW khong phat viec lech pha
    c = np.array([0.0, 1.0, 2.0, 3.0])
    assert tc.dtw_distance(a, c) < tc.dtw_distance(a, a + 5.0)


@test
def test_fft_lowfreq_dist():
    a = np.sin(np.linspace(0, 6, 64))
    assert tc.fft_lowfreq_dist(a, a) < 1e-18
    b = np.sin(np.linspace(0, 6, 64)) * 3.0
    assert tc.fft_lowfreq_dist(a, b) > 0


# ---------------------------------------------------------------------------
# Physics
# ---------------------------------------------------------------------------

@test
def test_hydrostatic_thoa_vat_ly_thi_bang_0():
    # chon t850 sao cho r = 0: t850 = (z500 - z1000) / (R_dry * ln2)
    z5 = np.array([54000.0, 54100.0])
    z1 = np.array([700.0, 710.0])
    t8 = (z5 - z1) / (tc.R_DRY * tc.LN2)
    assert tc.hydrostatic_score(z5, z1, t8) < 1e-12
    # lech thi > 0
    assert tc.hydrostatic_score(z5, z1, t8 + 1.0) > 0


@test
def test_hydrostatic_residual_dau():
    z5 = np.array([54000.0]); z1 = np.array([700.0]); t8 = np.array([300.0])
    r = tc.hydrostatic_residual(z5, z1, t8)
    assert abs(r[0] - ((54000.0 - 700.0) - tc.R_DRY * 300.0 * tc.LN2)) < 1e-9


@test
def test_fit_alpha_khoi_phuc_dung_he_so():
    rng = np.random.default_rng(0)
    V = np.cumsum(rng.normal(size=500))
    alpha_true = 2.5
    P = np.cumsum(alpha_true * np.diff(V, prepend=V[0])) + 0.01 * rng.normal(size=500)
    a = tc.fit_alpha(P, V)
    assert abs(a - alpha_true) < 0.05, a


@test
def test_pw_score_alpha_dung_thi_nho():
    rng = np.random.default_rng(1)
    V = np.cumsum(rng.normal(size=200))
    alpha = 1.7
    P = np.cumsum(alpha * np.diff(V, prepend=V[0]))
    assert tc.pw_score(P, V, alpha) < 1e-12
    assert tc.pw_score(P, V, alpha + 1.0) > 0


# ---------------------------------------------------------------------------
# Pool
# ---------------------------------------------------------------------------

def _fake_quantiles(n_units, horizon, levels, rng):
    """Quantile gia: tang dan theo muc, don dieu, co nhieu."""
    base = rng.normal(size=(n_units, horizon, 1))
    spread = np.asarray(levels)[None, None, :]
    return (base + spread * 2.0).astype(np.float32)


@test
def test_build_pool_shape_va_median_cuoi():
    levels = tc.__dict__ and [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    rng = np.random.default_rng(0)
    q = {"a": _fake_quantiles(3, 8, levels, rng), "b": _fake_quantiles(3, 8, levels, rng)}
    pool = tc.build_pool_from_quantiles(q, levels, n_candidates=6, rng=rng)
    assert pool["a"].shape == (3, 6, 8), pool["a"].shape
    # candidate cuoi = median (muc 0.5)
    med = tc.inverse_cdf(np.full(8, 0.5), np.asarray(levels), q["a"][0])
    assert np.allclose(pool["a"][0, -1], med, atol=1e-5)


@test
def test_pool_dung_chung_u_giua_cac_bien():
    """u dung chung => candidate j la MOT kich ban nhat quan giua cac bien.

    Kiem truc tiep: hai bien co CUNG quantile va CUNG u thi pool phai giong nhau
    o moi j (ke ca cac candidate copula, khong chi median).
    """
    levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    rng = np.random.default_rng(3)
    q = _fake_quantiles(2, 10, levels, rng)
    u = tc.copula_u(4, 10, np.random.default_rng(9), rho=0.9)
    pool = tc.build_pool_from_quantiles({"a": q, "b": q.copy()}, levels,
                                        n_candidates=5, rng=rng, u_shared=u)
    assert np.allclose(pool["a"], pool["b"], atol=1e-5)


@test
def test_khong_truyen_u_thi_cac_bien_doc_lap():
    """Khong truyen u_shared -> moi bien ve u rieng, pool KHAC nhau.

    Day la khac biet co y nghia: muon 'joint-1-index' thi PHAI truyen u_shared.
    """
    levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    rng = np.random.default_rng(3)
    q = _fake_quantiles(2, 10, levels, rng)
    pool = tc.build_pool_from_quantiles({"a": q, "b": q.copy()}, levels,
                                        n_candidates=5, rng=rng)
    # median (candidate cuoi) van giong, nhung candidate copula thi khac
    assert np.allclose(pool["a"][:, -1], pool["b"][:, -1], atol=1e-5)
    assert not np.allclose(pool["a"][:, :-1], pool["b"][:, :-1])


@test
def test_pool_khac_u_thi_khac_nhau():
    levels = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    rng = np.random.default_rng(4)
    q = _fake_quantiles(1, 10, levels, rng)
    p1 = tc.build_pool_from_quantiles({"a": q}, levels, 5, rng)
    p2 = tc.build_pool_from_quantiles({"a": q}, levels, 5, rng)
    # cung seed khac trang thai rng -> khac nhau (khong bi hard-code)
    assert not np.allclose(p1["a"], p2["a"])


@test
def test_copula_u_bien_do_trong_0_1():
    rng = np.random.default_rng(5)
    u = tc.copula_u(50, 12, rng, rho=0.9)
    assert u.shape == (50, 12)
    assert u.min() >= 0.0 and u.max() <= 1.0


# ---------------------------------------------------------------------------
# Verifier + luat chon
# ---------------------------------------------------------------------------

def _toy_unit(n=6, horizon=12, n_coarse=3, seed=0):
    rng = np.random.default_rng(seed)
    vars_ = ["p", "q", "r"]
    pool = {v: rng.normal(size=(n, horizon)).astype(np.float64) for v in vars_}
    coarse = {v: rng.normal(size=(n_coarse, horizon // 4 + 1)).astype(np.float64)
              for v in vars_}
    bg = {v: rng.normal(size=horizon) for v in vars_}
    ref = {v: 1.0 for v in vars_}
    e_phys = rng.random(n) * 10.0
    return pool, coarse, bg, ref, e_phys, vars_


@test
def test_compute_energies_shape():
    pool, coarse, bg, ref, e_phys, vars_ = _toy_unit()
    en = tc.compute_energies(pool, coarse, e_phys, bg, ref, vars_,
                             kernel_fine=7, downsample=4)
    for arr in (en.e_trend, en.e_freq, en.e_spatial, en.e_phys):
        assert arr.shape == (6,), arr.shape
    assert np.all(en.e_trend >= 0) and np.all(en.e_freq >= 0)
    assert np.all(en.e_spatial >= 0)


@test
def test_physics_prefilter_chan_moi_hang():
    """QUYET DINH 3: moi hang chi duoc chon trong top-K vat ly.

    Dung e_phys co thu tu ro rang va z_trend nguoc lai, de neu khong loc thi
    `trend` se chon candidate NGOAI top-K.
    """
    pool, coarse, bg, ref, _e, vars_ = _toy_unit(n=6)
    # e_phys: candidate 0 tot nhat, 5 te nhat
    e_phys = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 100.0])
    en = tc.compute_energies(pool, coarse, e_phys, bg, ref, vars_,
                             kernel_fine=7, downsample=4)
    # ep z_trend de argmin toan cuc la candidate 5 (ngoai top-3)
    en.z_trend = np.array([9.0, 8.0, 7.0, 6.0, 5.0, 0.0])
    en.z_freq = np.zeros(6)
    en.z_spatial = np.zeros(6)

    sel = tc.select_indices(en, k_physics=3, n_candidates=6)
    keep = {0, 1, 2}
    assert sel["trend"] in keep, f"trend chon {sel['trend']} ngoai top-3 {keep}"
    assert sel["frequency"] in keep
    assert sel["spatial"] in keep
    assert sel["bon_physics"] == 0
    # neu KHONG loc thi trend se la 5 -> chung minh pre-filter co tac dung
    assert int(np.argmin(en.z_trend)) == 5


@test
def test_k_physics_bang_n_thi_khong_loc():
    pool, coarse, bg, ref, _e, vars_ = _toy_unit(n=6)
    e_phys = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    en = tc.compute_energies(pool, coarse, e_phys, bg, ref, vars_,
                             kernel_fine=7, downsample=4)
    en.z_trend = np.array([9.0, 8.0, 7.0, 6.0, 5.0, 0.0])
    en.z_freq = np.zeros(6); en.z_spatial = np.zeros(6)
    sel = tc.select_indices(en, k_physics=6, n_candidates=6)
    assert sel["trend"] == 5, sel


@test
def test_oracle_chon_dung_candidate_gan_gt():
    pool, coarse, bg, ref, e_phys, vars_ = _toy_unit(n=6, horizon=5)
    en = tc.compute_energies(pool, coarse, e_phys, bg, ref, vars_,
                             kernel_fine=7, downsample=4)
    gt = {v: pool[v][3] for v in vars_}   # GT chinh la candidate 3
    sel = tc.select_indices(en, k_physics=2, n_candidates=6,
                            pool_for_oracle=pool, gt=gt)
    assert sel["oracle"] == 3, sel
    # oracle duoc phep NGOAI top-K (no la tran ly tuong, khong phai method)
    assert "oracle" in sel and len(sel) == 5


@test
def test_select_tra_du_5_hang_khi_khong_co_oracle():
    pool, coarse, bg, ref, e_phys, vars_ = _toy_unit()
    en = tc.compute_energies(pool, coarse, e_phys, bg, ref, vars_,
                             kernel_fine=7, downsample=4)
    sel = tc.select_indices(en, k_physics=3, n_candidates=6)
    assert set(sel) == {"bon_physics", "trend", "frequency", "spatial"}, set(sel)


@test
def test_weights_anh_huong_ket_qua():
    """Trong so phai doi duoc lua chon, va hoa diem phai theo thu tu vat ly.

    Chu y: `select_indices` TU dong z-chuan hoa khi z_* chua duoc dat; neu da dat
    san thi dung nguyen (coi nhu da chuan hoa). Test nay dat san z_* voi gia tri
    am/duong ro rang de tranh hoa diem.
    """
    pool, coarse, bg, ref, e_phys, vars_ = _toy_unit(n=6)
    en = tc.compute_energies(pool, coarse, e_phys, bg, ref, vars_,
                             kernel_fine=7, downsample=4)
    # trend uu tien 5, spatial uu tien 0
    en.z_trend = np.array([0.0, 0.0, 0.0, 0.0, 0.0, -50.0])
    en.z_freq = np.zeros(6)
    en.z_spatial = np.array([-50.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    # chi trend+freq -> candidate 5
    a = tc.select_indices(en, 6, 6,
                          weights=tc.VerifierWeights(trend=1, freq=1, spatial=0))
    assert a["spatial"] == 5, a
    # bat spatial -> candidate 0
    b = tc.select_indices(en, 6, 6,
                          weights=tc.VerifierWeights(trend=0, freq=1, spatial=1))
    assert b["spatial"] == 0, b
    # tat spatial nhung giu trend -> quay lai 5
    c = tc.select_indices(en, 6, 6,
                          weights=tc.VerifierWeights(trend=1, freq=1, spatial=0))
    assert c["spatial"] == 5, c


@test
def test_hoa_diem_thi_chon_theo_thu_tu_vat_ly():
    """Khi nhieu candidate cung diem composite, phai chon cai thoa vat ly nhat.

    Day la he qua cua viec `keep` duoc sap theo e_phys tang dan va `argmin` tra ve
    vi tri dau tien: hoa diem duoc pha bang thu tu vat ly, khong phai ngau nhien.
    """
    pool, coarse, bg, ref, _e, vars_ = _toy_unit(n=6)
    e_phys = np.array([4.0, 3.0, 2.0, 1.0, 5.0, 6.0])   # vat ly tot nhat = 3
    en = tc.compute_energies(pool, coarse, e_phys, bg, ref, vars_,
                             kernel_fine=7, downsample=4)
    en.z_trend = np.zeros(6)   # moi candidate cung diem
    en.z_freq = np.zeros(6)
    en.z_spatial = np.zeros(6)
    sel = tc.select_indices(en, 6, 6)
    assert sel["spatial"] == 3, sel
    assert sel["trend"] == 3, sel


@test
def test_physics_prefilter_report():
    en = tc.UnitEnergies(e_phys=np.array([5.0, 1.0, 3.0, 2.0]),
                         e_trend=np.zeros(4), e_freq=np.zeros(4),
                         e_spatial=np.zeros(4))
    r = tc.physics_prefilter_report(en, k_physics=2)
    assert r["k_physics"] == 2 and r["n_candidates"] == 4
    assert abs(r["kept_frac"] - 0.5) < 1e-12
    assert r["e_phys_min"] == 1.0 and r["e_phys_max"] == 5.0


@test
def test_znormalize_goi_mot_lan():
    en = tc.UnitEnergies(e_phys=np.zeros(3), e_trend=np.array([1.0, 2.0, 3.0]),
                         e_freq=np.array([1.0, 2.0, 3.0]),
                         e_spatial=np.array([1.0, 2.0, 3.0]))
    assert en.z_trend is None
    en.znormalize()
    assert en.z_trend is not None
    assert abs(en.z_trend.std() - 1.0) < 1e-12


# ---------------------------------------------------------------------------
# Ablation: select_variants
# ---------------------------------------------------------------------------

@test
def test_select_variants_leave_one_out_du_hang():
    pool, coarse, bg, ref, e_phys, vars_ = _toy_unit(n=8)
    en = tc.compute_energies(pool, coarse, e_phys, bg, ref, vars_,
                             kernel_fine=7, downsample=4)
    sel = tc.select_variants(en, n_candidates=8, k_physics=4,
                             rng=np.random.default_rng(0))
    expected = {"bon_physics", "full", "wo_trend", "wo_freq", "wo_spatial",
                "wo_physics_filter", "random_selection"}
    assert set(sel) == expected, set(sel)


@test
def test_wo_physics_filter_duoc_chon_ngoai_topk():
    """Hang 'wo physics filter' PHAI duoc phep chon ngoai top-K.

    Day la y nghia cua no: verifier chấm toan bo N_A candidate thay vi chi K_A
    survivor. Neu no cung bi loc thi hang nay vo nghia.
    """
    pool, coarse, bg, ref, _e, vars_ = _toy_unit(n=8)
    e_phys = np.array([0., 1., 2., 3., 4., 5., 6., 100.])
    en = tc.compute_energies(pool, coarse, e_phys, bg, ref, vars_,
                             kernel_fine=7, downsample=4)
    # chi spatial quyet dinh, va candidate tot nhat (index 7) NGOAI top-3 vat ly
    en.z_trend = np.zeros(8); en.z_freq = np.zeros(8)
    en.z_spatial = np.array([9., 8., 7., 6., 5., 4., 3., 0.])
    sel = tc.select_variants(en, n_candidates=8, k_physics=3,
                             variants=tc.LEAVE_ONE_OUT_VARIANTS,
                             rng=np.random.default_rng(0))
    assert sel["wo_physics_filter"] == 7, sel
    assert sel["full"] in {0, 1, 2}, sel


@test
def test_cumulative_variants_cong_don():
    pool, coarse, bg, ref, _e, vars_ = _toy_unit(n=8)
    e_phys = np.zeros(8)
    en = tc.compute_energies(pool, coarse, e_phys, bg, ref, vars_,
                             kernel_fine=7, downsample=4)
    # Moi thanh phan co mot vi tri toi uu KHAC NHAU, va bien do du lon de
    # khong hoa diem khi cong don (neu hoa, argmin lay vi tri dau -> de nham).
    en.z_trend = np.array([0., 0., 0., 0., 0., 0., 0., -5.0])     # thich 7
    en.z_freq = np.array([0., -20.0, 0., 0., 0., 0., 0., 0.])     # thich 1
    en.z_spatial = np.array([0., 0., -100.0, 0., 0., 0., 0., 0.])  # thich 2
    sel = tc.select_variants(en, n_candidates=8, k_physics=8,
                             variants=tc.CUMULATIVE_VARIANTS,
                             rng=np.random.default_rng(0))
    assert sel["trend"] == 7, sel        # chi trend
    assert sel["frequency"] == 1, sel    # +freq
    assert sel["spatial"] == 2, sel      # +spatial


@test
def test_random_selection_nam_trong_keep():
    pool, coarse, bg, ref, _e, vars_ = _toy_unit(n=10)
    e_phys = np.arange(10, dtype=float)   # top-3 = {0,1,2}
    en = tc.compute_energies(pool, coarse, e_phys, bg, ref, vars_,
                             kernel_fine=7, downsample=4)
    rng = np.random.default_rng(0)
    for _ in range(20):
        sel = tc.select_variants(en, n_candidates=10, k_physics=3, rng=rng)
        assert sel["random_selection"] in {0, 1, 2}, sel
    # khong truyen rng -> khong co hang random
    sel2 = tc.select_variants(en, n_candidates=10, k_physics=3)
    assert "random_selection" not in sel2


@test
def test_random_selection_khac_verifier():
    """Hang random phai la control THAT: no khong duoc trung verifier moi lan."""
    pool, coarse, bg, ref, _e, vars_ = _toy_unit(n=10)
    e_phys = np.zeros(10)
    en = tc.compute_energies(pool, coarse, e_phys, bg, ref, vars_,
                             kernel_fine=7, downsample=4)
    en.z_trend = np.zeros(10); en.z_freq = np.zeros(10)
    en.z_spatial = np.linspace(0, 9, 10)   # verifier luon chon 0
    picks = set()
    rng = np.random.default_rng(1)
    for _ in range(30):
        sel = tc.select_variants(en, n_candidates=10, k_physics=10,
                                 variants=tc.CUMULATIVE_VARIANTS, rng=rng)
        assert sel["spatial"] == 0
        picks.add(sel["random_selection"])
    assert len(picks) > 1, f"random khong doi: {picks}"


# ---------------------------------------------------------------------------
# Moran's I
# ---------------------------------------------------------------------------

@test
def test_moran_i_tuong_quan_duong_manh():
    """Kiem gia tri Moran's I tren duong 4 diem (da do bang chay that, khong doan).

    Truong tang dan (1,2,3,4) va truong cung nhom (1,1,9,9) deu cho I = 1/3 tren
    do thi duong 4 dinh; truong dao nhau (1,9,1,9) cho I am manh.
    """
    n = 4
    W = np.zeros((n, n))
    for i in range(n - 1):
        W[i, i + 1] = W[i + 1, i] = 1.0
    S0 = W.sum()
    I = tc.moran_i(np.array([1.0, 2.0, 3.0, 4.0]), W, S0)
    assert abs(I - 1.0 / 3.0) < 1e-9, I
    # truong cung nhom (1,1,9,9) cung cho 1/3 tren duong 4 diem
    assert abs(tc.moran_i(np.array([1.0, 1.0, 9.0, 9.0]), W, S0) - 1.0 / 3.0) < 1e-9
    # truong dao nhau (1,9,1,9) -> tuong quan am manh
    assert tc.moran_i(np.array([1.0, 9.0, 1.0, 9.0]), W, S0) < -0.9


@test
def test_moran_i_hang_so_tra_nan():
    n = 3
    W = np.ones((n, n)) - np.eye(n)
    assert np.isnan(tc.moran_i(np.zeros(n), W, W.sum()))


@test
def test_field_moran_trung_binh_theo_thoi_gian():
    n = 3
    W = np.ones((n, n)) - np.eye(n)
    f2d = np.tile(np.array([[1.0], [2.0], [3.0]]), (1, 5))
    I = tc.field_moran(f2d, W, W.sum())
    assert np.isfinite(I)


# ---------------------------------------------------------------------------
# GOLDEN REFERENCE: doi chieu voi cong thuc GOC trong kernel cu
# ---------------------------------------------------------------------------
# Muc dich: ttc_core la ban refactor. No PHAI cho ra dung con so nhu code cu,
# neu khong thi moi so trong bang se khong con so sanh duoc voi ket qua da bao
# cao. Cac ham duoi day la ban chep NGUYEN VAN tu:
#   datasets/era5/reports/kaggle_kernel_era5_arch_hydro.py:154-192
#   datasets/weather5k/reports/kaggle_kernel_v13_arch_ablation_timesfm3.py:181-190

_R_DRY = 287.0
_LN2 = float(np.log(2.0))


def _orig_hydrostatic(z5, z1, t8):
    r = (z5 - z1) - _R_DRY * t8 * _LN2
    return float(np.mean(r ** 2))


def _orig_moving_avg(x, k):
    if k < 2:
        return x.copy(), np.zeros_like(x)
    pad = k // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    tr = np.convolve(xp, np.ones(k) / k, mode="valid")[:len(x)]
    return tr, x - tr


def _orig_dtw(a, b, band=None):
    n, m = len(a), len(b)
    band = max(n, m) if band is None else band
    INF = 1e18
    D = np.full((n + 1, m + 1), INF)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(max(1, i - band), min(m, i + band) + 1):
            D[i, j] = abs(a[i - 1] - b[j - 1]) + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return float(D[n, m])


def _orig_fft(a, b, n_low=4):
    fa = np.abs(np.fft.rfft(a))[:n_low]
    fb = np.abs(np.fft.rfft(b))[:n_low]
    L = min(len(fa), len(fb))
    return float(np.mean((fa[:L] - fb[:L]) ** 2))


def _orig_zscore(a):
    a = np.asarray(a, dtype=np.float64)
    s = a.std()
    return (a - a.mean()) / s if s > 1e-12 else np.zeros_like(a)


def _orig_pw(P, V, alpha):
    dP = P[1:] - P[:-1]
    dV = V[1:] - V[:-1]
    return float(np.mean((dP - alpha * dV) ** 2))


@test
def test_golden_reference_khop_code_cu():
    """200 trial ngau nhien: moi ham cua ttc_core phai khop ban goc tung bit."""
    rng = np.random.default_rng(42)
    bad = []
    for _ in range(200):
        n = int(rng.integers(3, 30))
        a = rng.normal(size=n)
        b = rng.normal(size=n)
        k = int(rng.integers(1, 10))
        if abs(tc.dtw_distance(a, b) - _orig_dtw(a, b)) > 1e-9:
            bad.append("dtw")
        if abs(tc.fft_lowfreq_dist(a, b) - _orig_fft(a, b)) > 1e-12:
            bad.append("fft")
        if not np.allclose(tc.zscore(a), _orig_zscore(a)):
            bad.append("zscore")
        t1, s1 = tc.moving_avg_decompose(a, k)
        t2, s2 = _orig_moving_avg(a, k)
        if not (np.allclose(t1, t2) and np.allclose(s1, s2)):
            bad.append(f"decompose(k={k})")
        z5 = rng.normal(size=n) * 1000
        z1 = rng.normal(size=n) * 10
        t8 = rng.normal(size=n) * 10
        if abs(tc.hydrostatic_score(z5, z1, t8) - _orig_hydrostatic(z5, z1, t8)) > 1e-12:
            bad.append("hydrostatic")
    assert not bad, f"khong khop ban goc: {sorted(set(bad))}"


@test
def test_golden_reference_fit_alpha_va_pw():
    rng = np.random.default_rng(7)
    V = np.cumsum(rng.normal(size=300))
    P = np.cumsum(2.5 * np.diff(V, prepend=V[0]))
    alpha = tc.fit_alpha(P, V)
    dP, dV = P[1:] - P[:-1], V[1:] - V[:-1]
    alpha_orig = float(np.sum(dP * dV) / (np.sum(dV * dV) + 1e-8))
    assert abs(alpha - alpha_orig) < 1e-12, (alpha, alpha_orig)
    assert abs(alpha - 2.5) < 0.05, alpha
    assert abs(tc.pw_score(P, V, alpha) - _orig_pw(P, V, alpha_orig)) < 1e-12


@test
def test_golden_reference_prefilter_khop_era5_arch():
    """Ban loc cung cua era5_arch_hydro:430-437 phai tai tao duoc y nguyen.

    Code goc: keep = argsort(e_phys)[:K]; pick = argmin(energy[keep]).
    """
    rng = np.random.default_rng(11)
    n = 20
    e_phys = rng.random(n) * 5
    zt, zf, zs = (rng.normal(size=n) for _ in range(3))
    K = 8
    keep = np.argsort(e_phys)[:K]

    def orig_pick(energy):
        return int(keep[int(np.argmin(energy[keep]))])

    orig = {
        "bon_physics": int(np.argmin(e_phys)),
        "trend": orig_pick(zt),
        "frequency": orig_pick(zt + zf),
        "spatial": orig_pick(zt + zf + zs),
    }
    en = tc.UnitEnergies(e_phys=e_phys, e_trend=np.zeros(n), e_freq=np.zeros(n),
                         e_spatial=np.zeros(n))
    en.z_trend, en.z_freq, en.z_spatial = zt, zf, zs
    mine = tc.select_indices(en, k_physics=K, n_candidates=n)
    assert mine == orig, (mine, orig)


# ---------------------------------------------------------------------------

def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    n_pass = n_fail = 0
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
    print(f"\n{n_pass} pass, {n_fail} fail")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
