"""Core dung chung cho moi backbone: pool candidate + verifier + luat chon.

File nay chua phan "khong phu thuoc model": tu quantile cua backbone dung ra pool
candidate, tinh cac diem verifier, roi ap 6 luat chon. Nho vay 4 backbone dung
chung DUNG MOT ban logic, khong con 5 ban chep tay lech nhau.

Thiet ke da chot (docs/DESIGN_backbone_parameterized_kernel.md, quyet dinh 3):
  - PHYSICS LA PRE-FILTER (giu top-K), giong hinh ve trong paper, cho CA main
    va ablation. Truoc day v13 cong mem con era5_arch thi loc cung -> hai kernel
    khong so sanh duoc. Tu day chi con mot dinh nghia.

Quy uoc don vi:
  - `pool[var][i]` shape (N, horizon): N candidate cho don vi i (tram hoac o luoi),
    DA DENORMALIZE (don vi vat ly goc).
  - `coarse[var][i]` shape (N_COARSE, horizon_coarse): moc neo tho.
  - Greedy (zero-shot) KHONG nam trong pool; no la point forecast rieng.

Nguon cong thuc (giu nguyen, khong tu che):
  - DTW / FFT low-freq / zscore / moving_avg_decompose:
    datasets/era5/reports/kaggle_kernel_era5_arch_hydro.py:160-192
  - hydrostatic_score: cung file :154-157
  - pw_score (L_pw) + fit alpha OLS: datasets/weather5k/reports/kaggle_kernel_v13_arch_ablation_timesfm3.py:181-184
  - copula_u / copula_pool / inverse_cdf: era5_arch_hydro.py:90-148
  - E_spatial cluster-anchor per-unit: era5_arch_hydro.py:421-426
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------------------
# Hang so vat ly
# ---------------------------------------------------------------------------

R_DRY = 287.0          # J/(kg.K)
LN2 = float(np.log(2.0))


# ---------------------------------------------------------------------------
# Tien ich so
# ---------------------------------------------------------------------------

def zscore(a) -> np.ndarray:
    """z-chuan hoa. Hang so -> zeros (khong chia 0). Nguon: era5_arch_hydro:189-192."""
    a = np.asarray(a, dtype=np.float64)
    s = a.std()
    return (a - a.mean()) / s if s > 1e-12 else np.zeros_like(a)


def moving_avg_decompose(x, k):
    """Tach trend (moving average) + seasonal (residual). Nguon: era5_arch_hydro:160-166."""
    x = np.asarray(x, dtype=np.float64)
    if k < 2:
        return x.copy(), np.zeros_like(x)
    pad = k // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    trend = np.convolve(xp, np.ones(k) / k, mode="valid")[:len(x)]
    return trend, x - trend


def dtw_distance(a, b, band=None) -> float:
    """DTW day du (khong window neu band=None). Nguon: era5_arch_hydro:169-179."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n, m = len(a), len(b)
    band = max(n, m) if band is None else band
    INF = 1e18
    D = np.full((n + 1, m + 1), INF)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(max(1, i - band), min(m, i + band) + 1):
            cost = abs(a[i - 1] - b[j - 1])
            D[i, j] = cost + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return float(D[n, m])


FREQ_MODES = ("mag4", "fredf")


def fft_lowfreq_dist(a, b, n_low=4, mode: str = "mag4") -> float:
    """Khoang cach pho tan so cua phan seasonal. Nguon: era5_arch_hydro:182-186.

    mode="mag4" (mac dinh): MSE giua MAGNITUDE cua `n_low` he so rFFT dau.
        Bat bien voi dich thoi gian (bo pha), chi nhin hai hai tan so thap nhat.
        LUU Y: [:n_low] tinh ca DC (k=0), va khong chuan hoa theo do dai F.

    mode="fredf": |rFFT(a) - rFFT(b)| lay trung binh tren toan pho - dung dang
        loss tan so cua FreDF (modulus cua hieu PHUC, tuc CO pha). Nguon:
        https://github.com/Master-PLC/FreDF
            loss_feq = (torch.fft.rfft(outputs) - torch.fft.rfft(batch_y)).abs().mean()
        FreDF dung no lam loss luc train; o day dung lam so hang xep hang luc
        inference (khong co gradient), nen la mot suy dien chu khong phai nguyen ban.

    Hai che do KHAC nhau ve ban chat, khong chi khac hang so:
        |Fa - Fb|^2 = |Fa|^2 + |Fb|^2 - 2|Fa||Fb|cos(dphi)
    mag4 bo han so hang cos(dphi); fredf giu no.
    """
    if mode not in FREQ_MODES:
        raise ValueError(f"freq mode khong ho tro: {mode!r} (dung {list(FREQ_MODES)})")
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if mode == "fredf":
        fa = np.fft.rfft(a)
        fb = np.fft.rfft(b)
        L = min(len(fa), len(fb))
        return float(np.mean(np.abs(fa[:L] - fb[:L])))
    fa = np.abs(np.fft.rfft(a))[:n_low]
    fb = np.abs(np.fft.rfft(b))[:n_low]
    L = min(len(fa), len(fb))
    return float(np.mean((fa[:L] - fb[:L]) ** 2))


# ---------------------------------------------------------------------------
# Physics
# ---------------------------------------------------------------------------

def hydrostatic_score(z500, z1000, t850) -> float:
    """Can bang thuy tinh / hypsometric. THAP = thoa vat ly.

        r = (z500 - z1000) - R_dry * t850 * ln(2)
    Nguon: era5_arch_hydro:154-157. Dung cho ERA5 (z500, z1000, t850).
    """
    r = (np.asarray(z500, float) - np.asarray(z1000, float)
         - R_DRY * np.asarray(t850, float) * LN2)
    return float(np.mean(r ** 2))


def hydrostatic_residual(z500, z1000, t850) -> np.ndarray:
    """Residual tho (khong binh phuong) de bao cao |r| trung binh."""
    return (np.asarray(z500, float) - np.asarray(z1000, float)
            - R_DRY * np.asarray(t850, float) * LN2)


def fit_alpha(history_P, history_V, eps: float = 1e-8) -> float:
    """Fit alpha cho L_pw bang OLS dang dong (KHONG train lap):

        alpha = argmin_a sum_t (dP_t - a dV_t)^2 = <dP, dV> / <dV, dV>

    Nguon: datasets/weather5k/physics_verifier.py:55-67 va
    v13_arch_ablation:314. Fit 1 lan tren lich su THAT cua chinh don vi do.
    """
    P = np.asarray(history_P, float)
    V = np.asarray(history_V, float)
    dP = P[1:] - P[:-1]
    dV = V[1:] - V[:-1]
    return float(np.sum(dP * dV) / (np.sum(dV * dV) + eps))


def pw_score(P_c, V_c, alpha) -> float:
    """L_pw: pressure-wind consistency cho MOT candidate. THAP = tot.

        mean( (dP - alpha*dV)^2 )

    Nguon: v13_arch_ablation:181-184. Dung cho WEATHER-5K (SLP, WND_RATE).
    """
    P_c = np.asarray(P_c, float)
    V_c = np.asarray(V_c, float)
    dP = P_c[1:] - P_c[:-1]
    dV = V_c[1:] - V_c[:-1]
    return float(np.mean((dP - alpha * dV) ** 2))


# ---------------------------------------------------------------------------
# Sinh pool candidate: Gaussian copula tren quantile
# ---------------------------------------------------------------------------

def inverse_cdf(u, q_levels, q_values):
    """Noi suy nghich dao CDF tren luoi quantile. Nguon: era5_arch_hydro:90-107."""
    q_levels = np.asarray(q_levels, float)
    u = np.clip(u, q_levels[0], q_levels[-1])
    idx = np.clip(np.searchsorted(q_levels, u, side="right") - 1, 0, len(q_levels) - 2)
    l0, l1 = q_levels[idx], q_levels[idx + 1]
    v0 = np.take_along_axis(q_values, idx[..., None], -1)[..., 0]
    v1 = np.take_along_axis(q_values, (idx + 1)[..., None], -1)[..., 0]
    w = (u - l0) / (l1 - l0 + 1e-12)
    return v0 + w * (v1 - v0)


def copula_u(n_draw, pred, rng, hist_series=None, rho=None,
             rho_clip=(0.3, 0.97)) -> np.ndarray:
    """Correlated-uniform u (n_draw, pred) qua Gaussian copula AR(1).

    Cho candidate MUOT thay vi i.i.d. uniform. refer: Baron et al. arXiv:2510.02224.
    Nguon: era5_arch_hydro:110-131.
    """
    from scipy.stats import norm

    if rho is None:
        hs = None if hist_series is None else np.asarray(hist_series, float)
        if hs is not None and hs.size > 2 and hs.std() > 0:
            x = hs - hs.mean()
            rho = float(np.corrcoef(x[:-1], x[1:])[0, 1])
        else:
            rho = 0.9
    if not np.isfinite(rho):
        rho = 0.9
    rho = float(np.clip(rho, rho_clip[0], rho_clip[1]))
    k = np.arange(pred)
    Sigma = rho ** np.abs(k[:, None] - k[None, :])
    L = np.linalg.cholesky(Sigma + 1e-6 * np.eye(pred))
    z = (L @ rng.standard_normal((pred, n_draw))).T
    return norm.cdf(z)


def build_pool_from_quantiles(q_by_var, levels, n_candidates, rng,
                              history_by_var=None, u_shared=None):
    """Dung pool candidate tu quantile cua backbone.

    q_by_var: dict var -> (n_units, horizon, n_levels)  [da denormalize]
    u_shared: tuy chon, (n_candidates-1, horizon) uniform DA VE SAN.

    Neu `u_shared` duoc truyen, MOI bien dung CHUNG dung ma tran u do => index j
    la MOT kich ban nhat quan giua cac bien (dieu kien de "joint-1-index" co
    nghia). Neu khong truyen, moi bien tu ve u rieng tu `rng` -> cac bien doc lap,
    candidate j KHONG con la mot kich ban nhat quan.

    Tra ve dict var -> (n_units, N, horizon). Candidate cuoi cung la median.
    Nguon: copula_pool era5_arch_hydro:134-148, mo rong cho nhieu don vi.
    """
    out = {}
    n_draw = max(1, int(n_candidates) - 1)
    if u_shared is not None:
        u_shared = np.asarray(u_shared, dtype=np.float64)
    for v, qv in q_by_var.items():
        qv = np.asarray(qv, dtype=np.float64)
        n_units, horizon, _n_q = qv.shape
        units = []
        for i in range(n_units):
            if u_shared is not None:
                u = u_shared
            else:
                hist = None
                if history_by_var is not None and v in history_by_var:
                    hist = history_by_var[v][i]
                u = copula_u(n_draw, horizon, rng, hist_series=hist)
            median = inverse_cdf(np.full(horizon, 0.5), levels, qv[i])
            qvb = np.broadcast_to(qv[i][None], (n_draw, horizon, len(levels)))
            samples = inverse_cdf(u, levels, qvb)
            units.append(np.vstack([samples, median[None]]).astype(np.float32))
        out[v] = np.stack(units, axis=0)   # (n_units, N, horizon)
    return out


def build_coarse_pool_from_quantiles(q_by_var, levels, n_coarse, rng,
                                     history_by_var=None, u_shared=None):
    """Moc neo tho: cung cong thuc copula nhung so luong n_coarse."""
    return build_pool_from_quantiles(q_by_var, levels, n_coarse, rng,
                                     history_by_var=history_by_var,
                                     u_shared=u_shared)


# ---------------------------------------------------------------------------
# Verifier: cac thanh phan diem
# ---------------------------------------------------------------------------

@dataclass
class VerifierWeights:
    trend: float = 1.0
    freq: float = 1.0
    spatial: float = 1.0

    def as_dict(self):
        return {"w_trend": self.trend, "w_freq": self.freq, "spatial": self.spatial}


@dataclass
class UnitEnergies:
    """Diem cua MOI candidate tai MOT don vi. Moi truong shape (N,)."""
    e_phys: np.ndarray
    e_trend: np.ndarray
    e_freq: np.ndarray
    e_spatial: np.ndarray
    z_trend: np.ndarray = field(default=None, repr=False)
    z_freq: np.ndarray = field(default=None, repr=False)
    z_spatial: np.ndarray = field(default=None, repr=False)

    def znormalize(self):
        self.z_trend = zscore(self.e_trend)
        self.z_freq = zscore(self.e_freq)
        self.z_spatial = zscore(self.e_spatial)
        return self


# ===========================================================================
# [COMMENTED 2026-10-21] compute_energies BAN CU .
# Ly do comment (xem khoi [MOI 2026-10-21] ngay duoi):
#   1. coarse_unit la anchor ha mau THOI GIAN cua CHINH o do, khong phai
#      anchor vung gom tu M tam cum nhu ban thao (muc Candidate Generation).
#   2. e_trend/e_freq so candidate voi anchor cua chinh o -> chi la nhat quan
#      da ti le THOI GIAN, khong phai khong gian (ban thao: Cross-scale
#      decomposition, trend/frequency phai chay tren Y_global).
#   3. e_spatial do |do lech khoi nen cum cua POOL|, khong phai normalized
#      Dirichlet energy cua Y_local tren do thi G (ban thao: Spatial
#      consistency).
# ===========================================================================
# def compute_energies(pool_unit, coarse_unit, e_phys, bg_fore, ref_dev,
#                      vars_, kernel_fine, downsample,
#                      weights: VerifierWeights | None = None) -> UnitEnergies:
#     """Tinh 3 thanh phan verifier cho MOT don vi.
#
#     pool_unit  : dict var -> (N, horizon)
#     coarse_unit: dict var -> (N_COARSE, horizon_coarse)
#     e_phys     : (N,) diem physics, THAP = thoa vat ly
#     bg_fore    : dict var -> (horizon,) nen du bao cum (median greedy cac don vi trong cum)
#     ref_dev    : dict var -> scalar, muc don vi nay THUONG lech khoi nen (tren lich su)
#     vars_      : danh sach ten bien dung cho verifier (thu tu co dinh)
#
#     Nguon: era5_arch_hydro:412-427. Giu nguyen cong thuc, chi tach thanh ham.
#     """
#     N = len(e_phys)
#     e_trend = np.zeros(N)
#     e_freq = np.zeros(N)
#     e_spatial = np.zeros(N)
#
#     k_coarse = max(2, int(kernel_fine) // int(downsample))
#     for v in vars_:
#         anchors = [coarse_unit[v][a] for a in range(coarse_unit[v].shape[0])]
#         anch_ts = [moving_avg_decompose(a, k_coarse) for a in anchors]
#         for j in range(N):
#             tj, sj = moving_avg_decompose(pool_unit[v][j], kernel_fine)
#             e_trend[j] += min(dtw_distance(tj, ta) for ta, _ in anch_ts)
#             e_freq[j] += min(fft_lowfreq_dist(sj, sa) for _, sa in anch_ts)
#
#     for v in vars_:
#         rd = float(ref_dev[v])
#         for j in range(N):
#             dev = float(np.mean(np.abs(pool_unit[v][j] - bg_fore[v])))
#             e_spatial[j] += abs(dev - rd) / (rd + 1e-6)
#
#     return UnitEnergies(e_phys=np.asarray(e_phys, float),
#                         e_trend=e_trend, e_freq=e_freq, e_spatial=e_spatial)


# ===========================================================================
# [MOI 2026-10-21] Kien truc theo BAN THAO: cum khong gian, Y_global/Y_local,
# normalized Dirichlet energy tren do thi, anchor vung o thang cum.
#
# Thay cho compute_energies ban cu (da comment o tren). Ba diem sua:
#   1. Coarse branch: anchor vung = M tam cum (trung binh theo cum) roi moi ha
#      mau thoi gian bang average pooling, khong phai ha mau tung o.
#   2. Cross-scale decomposition: Y_global = A Y (candidate gom ve M cum),
#      Y_local = Y - S A Y (phan du trong cum). trend/frequency chay tren
#      Y_global va so voi anchor vung; spatial chay tren Y_local.
#   3. E_spatial = normalized Dirichlet energy cua Y_local tren do thi G, so voi
#      do tho tuong ung trong lich su (khong dung nen cum cua pool nhu ban cu).
# ===========================================================================


def average_pool_time(series, factor):
    """Average pooling theo thoi gian (ban thao: coarse branch downsample bang
    average pooling). series (..., T) -> (..., T // factor)."""
    x = np.asarray(series, dtype=np.float64)
    factor = max(1, int(factor))
    n = (x.shape[-1] // factor) * factor
    if n < factor:
        return x[..., :1].copy()
    return x[..., :n].reshape(x.shape[:-1] + (n // factor, factor)).mean(axis=-1)


def cluster_members(labels, n_clusters):
    """Danh sach chi so thanh vien cua tung cum (M phan tu)."""
    lab = np.asarray(labels).reshape(-1)
    return [np.where(lab == c)[0] for c in range(int(n_clusters))]


def aggregate_to_clusters(field, labels, n_clusters):
    """Y_global = A Y: trung binh truong theo tung cum.

    field (V,) hoac (V, T) -> (M,) hoac (M, T). Cum rong -> 0.
    """
    f = np.asarray(field, dtype=np.float64)
    out = np.zeros((int(n_clusters),) + f.shape[1:], dtype=np.float64)
    for c, mem in enumerate(cluster_members(labels, n_clusters)):
        if mem.size:
            out[c] = f[mem].mean(axis=0)
    return out


def within_cluster_residual(field, labels, n_clusters):
    """Y_local = Y - S A Y: phan du trong cum, cung shape voi field."""
    f = np.asarray(field, dtype=np.float64)
    means = aggregate_to_clusters(f, labels, n_clusters)
    lab = np.asarray(labels).reshape(-1)
    return f - means[lab]


def normalized_dirichlet(field, W):
    """Normalized Dirichlet energy tren do thi G - dung Eq. (dirichlet) cua ban
    thao Overleaf moi nhat:

        Q(z) = sum_ij W_ij (z_i - z_j)^2 / sum_i d_i z_i^2,   d_i = sum_j W_ij

    field (V,) hoac (V, T) -> scalar (trung binh qua cac buoc thoi gian).
    Tinh dang rut gon, khong bao gio dung mang (V, V, T).

    [SUA 2026-10-21b] Ban 2026-10-21a tra ve 1 - (x^T W x)/(x^T D x) = Q/2, vi
    voi W doi xung: sum_ij W_ij (z_i - z_j)^2 = 2 (x^T D x - x^T W x). Nhan 2 cho
    khop Eq. (dirichlet). Xep hang candidate khong doi (V_spat = |Q - Q_hist|
    nhan 2 ca hai ve), chi gia tri in ra thay doi.
    """
    X = np.asarray(field, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    Wm = np.asarray(W, dtype=np.float64)
    d = Wm.sum(axis=1)
    dX2 = np.einsum("i,it->t", d, X ** 2)
    cross = np.einsum("it,it->t", X, Wm @ X)
    # return float(np.mean((dX2 - cross) / (dX2 + 1e-18)))   # ban 2026-10-21a = Q/2
    return float(np.mean(2.0 * (dX2 - cross) / (dX2 + 1e-18)))


# ===========================================================================
# [COMMENTED 2026-10-21b] compute_energies_cluster BAN 2026-10-21a - KHONG XOA.
# Ly do: ban nay dua tren manuscript.md (07/11) va paper/elsarticle-template-num.tex
# (22/11), ca hai deu CU. Ban Overleaf moi nhat (doc 06/12) da viet lai:
#   1. Anchor vung KHONG ha mau thoi gian: gom cum -> full history -> backbone
#      -> MOT forecast moi cum. Bo average_pool_time va bo N_C anchor.
#   2. V_trend/V_freq lay TRUNG BINH 1/C qua cac cum, khong lay min tren N_C
#      anchor, va khong ha mau seasonal truoc FFT (hai ve cung thang thoi gian).
#   3. Anchor dung cung cua so moving-average voi candidate (k_coarse = kernel_fine),
#      khong con chia cho downsample.
# ===========================================================================
# def compute_energies_cluster(pool, anchors, e_phys, labels, n_clusters, hist_rough,
#                              vars_, kernel_fine, downsample, W,
#                              weights: VerifierWeights | None = None) -> UnitEnergies:
#     """Verifier theo BAN THAO, tinh o cap TRUONG (field-level).
#
#     pool      : dict var -> (V, N, F)      candidate o do phan giai day du
#     anchors   : dict var -> (M, N_C, F_c)  anchor vung (M tam cum, thoi gian thua)
#     e_phys    : (N,) diem physics (THAP = thoa vat ly)
#     hist_rough: dict var -> scalar, do tho Dirichlet cua Y_local tren lich su
#     weights   : dung de chon anchor khop nhat (min cua Eq.2 tren N_C anchor)
#
#     Tra UnitEnergies voi e_* shape (N,). Nguon: ban thao muc Composite Verifier
#     va Selection (Eq. reward, Eq. selection2).
#     """
#     weights = weights or VerifierWeights()
#     N = int(len(e_phys))
#     e_trend = np.zeros(N)
#     e_freq = np.zeros(N)
#     e_spatial = np.zeros(N)
#     k_coarse = max(2, int(kernel_fine) // max(1, int(downsample)))
#
#     for v in vars_:
#         P = np.asarray(pool[v], dtype=np.float64)      # (V, N, F)
#         A = np.asarray(anchors[v], dtype=np.float64)   # (M, N_C, F_c)
#         M, n_c, F_c = A.shape
#         # Y_global cua tung candidate: (N, M, F)
#         G = np.stack([aggregate_to_clusters(P[:, j, :], labels, n_clusters)
#                       for j in range(N)], axis=0)
#         cand_dec = [[moving_avg_decompose(G[j, c], kernel_fine) for c in range(M)]
#                     for j in range(N)]
#         anch_dec = [[moving_avg_decompose(A[c, a], k_coarse) for a in range(n_c)]
#                     for c in range(M)]
#         for j in range(N):
#             # Ban thao: ha mau seasonal cua candidate ve thang anchor truoc khi FFT.
#             sj_ds = [cand_dec[j][c][1][::int(downsample)][:F_c] for c in range(M)]
#             best = None
#             for a in range(n_c):
#                 t_a = 0.0
#                 f_a = 0.0
#                 for c in range(M):
#                     ta, sa = anch_dec[c][a]
#                     t_a += dtw_distance(cand_dec[j][c][0], ta)
#                     f_a += fft_lowfreq_dist(sj_ds[c], sa)
#                 score = weights.trend * t_a + weights.freq * f_a
#                 if best is None or score < best[0]:
#                     best = (score, t_a, f_a)
#             e_trend[j] += best[1]
#             e_freq[j] += best[2]
#         # E_spatial: do tho cua Y_local, so voi do tho Y_local trong lich su.
#         rd = float(hist_rough[v])
#         for j in range(N):
#             loc = within_cluster_residual(P[:, j, :], labels, n_clusters)
#             e_spatial[j] += abs(normalized_dirichlet(loc, W) - rd) / (rd + 1e-6)
#
#     return UnitEnergies(e_phys=np.asarray(e_phys, dtype=np.float64),
#                         e_trend=e_trend, e_freq=e_freq, e_spatial=e_spatial)


def anchor_from_quantiles(q_by_var, levels, horizon):
    """Anchor vung = MOT forecast moi cum (ban thao moi nhat: "the resulting
    forecast of each cluster"), lay median cua quantile head.

    q_by_var: dict var -> (C, horizon, n_levels)  ->  dict var -> (C, horizon).
    Khong sampling: khac ban cu dung N_C candidate copula lam anchor.
    """
    out = {}
    for v, qv in q_by_var.items():
        qv = np.asarray(qv, dtype=np.float64)
        # u phai cung so chieu voi qv (C, horizon, n_levels) cho take_along_axis.
        u = np.full((qv.shape[0], int(horizon)), 0.5)
        out[v] = inverse_cdf(u, levels, qv)
    return out


def compute_energies_cluster(pool, anchors, e_phys, labels, n_clusters, hist_rough,
                             vars_, kernel_fine, W,
                             weights: VerifierWeights | None = None,
                             freq_mode: str = "mag4",
                             relative: bool = False) -> UnitEnergies:
    """Verifier theo BAN THAO Overleaf moi nhat, tinh o cap TRUONG.

    relative=True: chia V_trend va V_freq cho thang lay tu CHINH anchor cua
    cua so (mean|trend| va cong suat pho thap cua seasonal). Muc dich: ba so
    hang cung khong thu nguyen truoc khi cong voi lambda, giong dung cach
    V_spat da lam tu truoc (chia Q_hist). Thang nay khong phu thuoc pool va
    khong phu thuoc candidate nao khac, nen diem van la ham co dinh cua MOT
    candidate -> dung duoc cho search baseline. Xem score_norm="rel".

    pool      : dict var -> (V, N, F)   candidate o do phan giai day du
    anchors   : dict var -> (C, F)      MOT anchor moi cum, CUNG do phan giai F
    e_phys    : (N,) diem physics (THAP = thoa vat ly)
    hist_rough: dict var -> scalar, Q_hist cua Y_local tren lich su
    weights   : giu de dong bo API; ban moi nhat chi co MOT anchor moi cum nen
                khong con buoc chon anchor theo trong so

        V_trend = (1/C) sum_c DTW(trend_c(x^F), tau_c)
        V_freq  = (1/C) sum_c d_spectral(seas_c(x^F), sigma_c)   [freq_mode]
        V_spat  = |Q(Y_local) - Q_hist| / (Q_hist + eps)   [xem ghi chu]

    Ghi chu con lech: ban thao viet V_spat = |Q(Y_local) - Q_hist| (khong chia).
    Code chia cho Q_hist de moi bien dong gop cung thang do khi cong don qua nhieu
    bien. Da ghi vao docs/NOTE_align_overleaf_20261206.md.
    """
    N = int(len(e_phys))
    e_trend = np.zeros(N)
    e_freq = np.zeros(N)
    e_spatial = np.zeros(N)

    for v in vars_:
        P = np.asarray(pool[v], dtype=np.float64)      # (V, N, F)
        A = np.asarray(anchors[v], dtype=np.float64)   # (C, F)
        C, _F = A.shape
        # Y_global cua tung candidate: (N, C, F)
        G = np.stack([aggregate_to_clusters(P[:, j, :], labels, n_clusters)
                      for j in range(N)], axis=0)
        anch_dec = [moving_avg_decompose(A[c], kernel_fine) for c in range(C)]
        # [MOI] Thang chuan hoa cho V_trend / V_freq khi relative=True. Lay tu
        # chinh anchor cua cua so: mean|trend| va cong suat pho thap cua
        # seasonal. Khong phu thuoc pool, khong phu thuoc candidate khac.
        if relative:
            t_scale = [float(np.mean(np.abs(ta))) + 1e-12 for ta, _ in anch_dec]
            if freq_mode == "fredf":
                f_scale = [float(np.mean(np.abs(np.fft.rfft(sa)))) + 1e-12
                           for _, sa in anch_dec]
            else:
                f_scale = [float(np.mean(np.abs(np.fft.rfft(sa))[:4] ** 2)) + 1e-12
                           for _, sa in anch_dec]
        else:
            t_scale = f_scale = None
        for j in range(N):
            t_sum = 0.0
            f_sum = 0.0
            for c in range(C):
                tj, sj = moving_avg_decompose(G[j, c], kernel_fine)
                ta, sa = anch_dec[c]
                d_t = dtw_distance(tj, ta)
                d_f = fft_lowfreq_dist(sj, sa, mode=freq_mode)
                if relative:
                    d_t /= t_scale[c]
                    d_f /= f_scale[c]
                t_sum += d_t
                f_sum += d_f
            e_trend[j] += t_sum / C
            e_freq[j] += f_sum / C
        # E_spatial: do tho cua Y_local, so voi Q_hist cua chinh bien do.
        rd = float(hist_rough[v])
        for j in range(N):
            loc = within_cluster_residual(P[:, j, :], labels, n_clusters)
            e_spatial[j] += abs(normalized_dirichlet(loc, W) - rd) / (rd + 1e-6)

    return UnitEnergies(e_phys=np.asarray(e_phys, dtype=np.float64),
                        e_trend=e_trend, e_freq=e_freq, e_spatial=e_spatial)


# ---------------------------------------------------------------------------
# Chon: physics PRE-FILTER + composite energy
# ---------------------------------------------------------------------------

SELECTION_METHODS = [
    "greedy", "bon_physics", "trend", "frequency", "spatial", "oracle",
]


def energy_vectors(en: UnitEnergies, score_norm: str = "none"):
    """Tra (t, f, s) = ba so hang verifier theo che do diem.

    "none" (mac dinh, khop Eq. (composite) cua ban thao 4/12):
        E = l1*V_trend + l2*V_freq + l3*V_spat tren GIA TRI THO. Ham diem la ham
        CO DINH cua candidate, khong phu thuoc pool -> dung duoc cho search
        (moi query chi co 1 candidate) va so sanh duoc giua cac cua so.

    "z" (hanh vi cu ): z-chuan hoa tung so hang TRONG POOL.
        Giu lai de tai lap so cu; KHONG dung duoc cho search vi z cua 1 phan tu
        luon bang 0. Vi E phu thuoc cac candidate khac trong pool, che do nay
        khong khop mo ta "fixed, non-learned score" trong ban thao.
    """
    if score_norm == "z":
        en = en.znormalize() if en.z_trend is None else en
        return en.z_trend, en.z_freq, en.z_spatial
    if score_norm == "none":
        return en.e_trend, en.e_freq, en.e_spatial
    if score_norm == "rel":
        # e_trend/e_freq da duoc chia cho thang lay tu anchor ngay khi dung
        # (compute_energies_cluster(relative=True)); e_spatial da la ti le
        # tuong doi tu truoc. Ca ba cung khong thu nguyen.
        return en.e_trend, en.e_freq, en.e_spatial
    raise ValueError(f"score_norm khong ho tro: {score_norm!r} "
                     f"(dung 'none', 'rel' hoac 'z')")


def select_indices(en: UnitEnergies, k_physics: int, n_candidates: int,
                   weights: VerifierWeights | None = None,
                   pool_for_oracle=None, gt=None,
                   score_norm: str = "none") -> dict:
    """Ap 6 luat chon tren CUNG mot pool + cung mot pre-filter.

    Quyet dinh 3: physics la PRE-FILTER (giu top-K thoa vat ly nhat) cho MOI
    hang, ke ca `bon_physics`. Hang `trend/frequency/spatial` cong don dan
    trong so tren tap da loc, dung nhu mo ta trong paper.

    Hai quy uoc can biet (co test rieng):
      1. Cach gop ba so hang do `score_norm` quyet dinh: "none" = gia tri tho
         (mac dinh, khop Eq. composite), "z" = z-chuan hoa trong pool (hanh vi
         cu). Xem `energy_vectors`.
      2. Hoa diem duoc pha theo THU TU VAT LY: `keep` sap theo e_phys tang dan va
         `np.argmin` tra ve vi tri dau tien, nen candidate thoa vat ly nhat trong
         nhom hoa diem se duoc chon. Khong phai ngau nhien.

    Nguon: era5_arch_hydro:429-443 (ban loc cung). Rieng v13 truoc day cong mem
    (`W_PHYS * zp`) - da bo theo quyet dinh 3.
    """
    weights = weights or VerifierWeights()
    z_trend, z_freq, z_spatial = energy_vectors(en, score_norm)
    k = int(max(1, min(k_physics, n_candidates)))
    keep = np.argsort(en.e_phys)[:k]

    def pick(energy):
        return int(keep[int(np.argmin(energy[keep]))])

    sel = {
        "bon_physics": int(np.argmin(en.e_phys)),
        "trend": pick(weights.trend * z_trend),
        "frequency": pick(weights.trend * z_trend + weights.freq * z_freq),
        "spatial": pick(weights.trend * z_trend + weights.freq * z_freq
                        + weights.spatial * z_spatial),
    }
    if pool_for_oracle is not None and gt is not None:
        jmse = np.zeros(n_candidates)
        for v, arr in pool_for_oracle.items():
            a = np.asarray(arr, dtype=np.float64)
            g = np.asarray(gt[v], dtype=np.float64)
            if a.ndim == 3:
                # [MOI 2026-10-21] Field-level: pool (V, N, F), gt (V, F).
                jmse += np.mean((a - g[:, None, :]) ** 2, axis=(0, 2))
            else:
                # Ban cu: pool (N, F), gt (F,).
                jmse += np.mean((a - g[None]) ** 2, axis=1)
        sel["oracle"] = int(np.argmin(jmse))
    return sel


def physics_prefilter_report(en: UnitEnergies, k_physics: int) -> dict:
    """Thong tin de bao cao: pre-filter giu bao nhieu / tong bao nhieu."""
    k = int(max(1, min(k_physics, len(en.e_phys))))
    order = np.argsort(en.e_phys)
    return {
        "k_physics": k,
        "n_candidates": int(len(en.e_phys)),
        "kept_frac": float(k / len(en.e_phys)),
        "e_phys_min": float(en.e_phys[order[0]]),
        "e_phys_max": float(en.e_phys[order[-1]]),
    }


# ---------------------------------------------------------------------------
# Ablation: sinh cac bien the cua verifier
# ---------------------------------------------------------------------------
# Hai ho bien the, phuc vu hai bang khac nhau trong ban thao:
#   - CUMULATIVE (bang kien truc): cong don dan tung thanh phan.
#     greedy -> bon_physics -> trend -> frequency -> spatial
#   - LEAVE-ONE-OUT (bang tab:ablation_verifier): bo tung thanh phan khoi cau
#     hinh day du. Ban thao da hua voi nguoi doc la lam kieu nay
#     (elsarticle-template-num.tex:399 "in turn remove ...").
# Ca hai deu duoc sinh tu CUNG mot pool + cung mot pre-filter.

CUMULATIVE_VARIANTS = [
    ("bon_physics", {"trend": 0.0, "freq": 0.0, "spatial": 0.0}, True),
    ("trend", {"trend": 1.0, "freq": 0.0, "spatial": 0.0}, True),
    ("frequency", {"trend": 1.0, "freq": 1.0, "spatial": 0.0}, True),
    ("spatial", {"trend": 1.0, "freq": 1.0, "spatial": 1.0}, True),
]

LEAVE_ONE_OUT_VARIANTS = [
    ("full", {"trend": 1.0, "freq": 1.0, "spatial": 1.0}, True),
    ("wo_trend", {"trend": 0.0, "freq": 1.0, "spatial": 1.0}, True),
    ("wo_freq", {"trend": 1.0, "freq": 0.0, "spatial": 1.0}, True),
    ("wo_spatial", {"trend": 1.0, "freq": 1.0, "spatial": 0.0}, True),
    ("wo_physics_filter", {"trend": 1.0, "freq": 1.0, "spatial": 1.0}, False),
]


def select_variants(en: UnitEnergies, n_candidates: int, k_physics: int,
                    variants=None, rng=None, score_norm: str = "none") -> dict:
    """Sinh nhieu bien the lua chon tren cung mot pool.

    variants: danh sach (ten, trong_so, dung_pre_filter). Mac dinh = leave-one-out
    (dung cho bang tab:ablation_verifier). Truyen CUMULATIVE_VARIANTS cho bang
    kien truc.

    score_norm: "none" (mac dinh, khop Eq. composite) hoac "z" (hanh vi cu).
    Xem `energy_vectors`.

    Them hai hang dac biet luon duoc tinh:
      - "bon_physics": argmin e_phys tren TOAN pool (khong loc, vi chinh no la
        tieu chi vat ly). Day la baseline "Best-of-N + physics".
      - "random_selection": chon deu ngau nhien trong pool da loc. Day la hang
        chong phan bien "chi can sample nhieu la du"; KHONG duoc bo.
    """
    z_trend, z_freq, z_spatial = energy_vectors(en, score_norm)
    k = int(max(1, min(k_physics, n_candidates)))
    keep = np.argsort(en.e_phys)[:k]
    full = np.arange(n_candidates)

    def pick(energy, allowed):
        return int(allowed[int(np.argmin(energy[allowed]))])

    out = {"bon_physics": int(np.argmin(en.e_phys))}
    for item in (variants if variants is not None else LEAVE_ONE_OUT_VARIANTS):
        name, w, use_filter = item
        allowed = keep if use_filter else full
        energy = (w["trend"] * z_trend + w["freq"] * z_freq
                  + w["spatial"] * z_spatial)
        out[name] = pick(energy, allowed)
    if rng is not None:
        out["random_selection"] = int(rng.choice(keep))
    return out


# ---------------------------------------------------------------------------
# Chon theo TUNG O (ban kernel era5_arch_hydro:396-450)
# ---------------------------------------------------------------------------
# Khac ban chon theo TRUONG o tren: moi o co bo nang luong rieng va tu chon
# candidate cho no. Dung khi can tai lap cach chon cua kernel cu, va khi
# candidate duoc dinh nghia la "du bao tai MOT vi tri".

def compute_energies_per_unit(pool, anchors, e_phys_unit, labels, n_clusters,
                              hist_w, vars_, kernel_fine, W,
                              freq_mode: str = "mag4",
                              relative: bool = False) -> UnitEnergies:
    """Nang luong verifier theo TUNG O. Tra UnitEnergies voi e_* shape (V, N).

    pool        : dict var -> (V, N, F)
    anchors     : dict var -> (C, F)   anchor vung, cung do phan giai F
    e_phys_unit : (V, N) diem physics tung o (xem run_main.physics_per_unit)
    hist_w      : dict var -> (V, H) lich su, lam moc do lech cua o so voi nen cum
    W           : giu de dong bo API (ban theo o khong dung Dirichlet)

        V_trend(i,j) = DTW(trend(x_ij), trend(anchor_c(i)))
        V_freq(i,j)  = d_spectral(seas(x_ij), seas(anchor_c(i)))
        V_spat(i,j)  = |dev_ij - ref_dev_i| / ref_dev_i
                       dev_ij   = mean_t |x_ij(t) - bg_fore_c(t)|
                       ref_dev_i = mean_t |hist_i(t) - bg_hist_c(t)|
    voi c = cum cua o i, bg_fore_c = median du bao greedy trong cum,
    bg_hist_c = median lich su trong cum. Nguon: era5_arch_hydro:381-389, 421-426.

    relative=True: chia V_trend/V_freq cho thang lay tu anchor (nhu ban theo
    truong), de ba so hang cung khong thu nguyen.
    """
    lab = np.asarray(labels).reshape(-1)
    V = int(lab.size)
    N = int(np.asarray(e_phys_unit).shape[1])
    e_trend = np.zeros((V, N))
    e_freq = np.zeros((V, N))
    e_spatial = np.zeros((V, N))

    for v in vars_:
        P = np.asarray(pool[v], dtype=np.float64)      # (V, N, F)
        A = np.asarray(anchors[v], dtype=np.float64)   # (C, F)
        H = np.asarray(hist_w[v], dtype=np.float64)    # (V, Hh)
        C, F_ = A.shape
        anch_dec = [moving_avg_decompose(A[c], kernel_fine) for c in range(C)]
        # nen cum: du bao greedy (candidate cuoi) va lich su
        bg_fore = np.zeros((C, F_))
        ref_dev = np.zeros(V)
        for c, mem in enumerate(cluster_members(lab, C)):
            if mem.size == 0:
                continue
            bg_fore[c] = np.median(P[mem, N - 1, :], axis=0)
            hc = np.median(H[mem], axis=0)
            ref_dev[mem] = np.mean(np.abs(H[mem] - hc[None, :]), axis=1)
        if relative:
            t_scale = np.array([np.mean(np.abs(ta)) + 1e-12 for ta, _ in anch_dec])
            if freq_mode == "fredf":
                f_scale = np.array([np.mean(np.abs(np.fft.rfft(sa))) + 1e-12
                                    for _, sa in anch_dec])
            else:
                f_scale = np.array([np.mean(np.abs(np.fft.rfft(sa))[:4] ** 2) + 1e-12
                                    for _, sa in anch_dec])
        for i in range(V):
            c = int(lab[i])
            ta, sa = anch_dec[c]
            for j in range(N):
                tj, sj = moving_avg_decompose(P[i, j], kernel_fine)
                d_t = dtw_distance(tj, ta)
                d_f = fft_lowfreq_dist(sj, sa, mode=freq_mode)
                if relative:
                    d_t /= t_scale[c]
                    d_f /= f_scale[c]
                e_trend[i, j] += d_t
                e_freq[i, j] += d_f
            dev = np.mean(np.abs(P[i] - bg_fore[c][None, :]), axis=1)
            e_spatial[i] += np.abs(dev - ref_dev[i]) / (ref_dev[i] + 1e-6)

    return UnitEnergies(e_phys=np.asarray(e_phys_unit, dtype=np.float64),
                        e_trend=e_trend, e_freq=e_freq, e_spatial=e_spatial)


def select_per_unit(en: UnitEnergies, k_physics: int, n_candidates: int,
                    variants=None, weights: VerifierWeights | None = None,
                    pool_for_oracle=None, gt=None, score_norm: str = "none",
                    rng=None) -> dict:
    """Chon RIENG cho tung o. Tra dict ten hang -> (V,) chi so candidate.

    Cung bo luat nhu select_indices + select_variants, nhung pre-filter va
    argmin chay doc lap tren tung o. Hang "oracle" la candidate tot nhat cho
    tung o theo MSE that.
    """
    weights = weights or VerifierWeights()
    z_t, z_f, z_s = energy_vectors(en, score_norm)
    e_phys = np.asarray(en.e_phys, dtype=np.float64)
    V = int(e_phys.shape[0])
    k = int(max(1, min(k_physics, n_candidates)))
    keep = np.argsort(e_phys, axis=1)[:, :k]                      # (V, k)
    full = np.broadcast_to(np.arange(n_candidates), (V, n_candidates))
    rows = np.arange(V)

    def pick(energy, allowed):
        return allowed[rows, np.argmin(np.take_along_axis(energy, allowed, axis=1),
                                       axis=1)]

    out = {
        "bon_physics": np.argmin(e_phys, axis=1),
        "trend": pick(weights.trend * z_t, keep),
        "frequency": pick(weights.trend * z_t + weights.freq * z_f, keep),
        "spatial": pick(weights.trend * z_t + weights.freq * z_f
                        + weights.spatial * z_s, keep),
    }
    if pool_for_oracle is not None and gt is not None:
        jmse = np.zeros((V, n_candidates))
        for v, arr in pool_for_oracle.items():
            a = np.asarray(arr, dtype=np.float64)        # (V, N, F)
            g = np.asarray(gt[v], dtype=np.float64)      # (V, F)
            jmse += np.mean((a - g[:, None, :]) ** 2, axis=2)
        out["oracle"] = np.argmin(jmse, axis=1)
    for name, w, use_filter in (variants if variants is not None
                                else LEAVE_ONE_OUT_VARIANTS):
        allowed = keep if use_filter else full
        energy = (w["trend"] * z_t + w["freq"] * z_f + w["spatial"] * z_s)
        out[name] = pick(energy, allowed)
    if rng is not None:
        out["random_selection"] = keep[rows, rng.integers(0, k, size=V)]
    return out


# ---------------------------------------------------------------------------
# Moran's I (nhat quan khong gian)
# ---------------------------------------------------------------------------

def moran_i(field, W, S0) -> float:
    """Moran's I cua mot truong 1 chieu. Nguon: era5_arch_hydro:231-238."""
    x = np.asarray(field, float) - np.mean(field)
    denom = np.sum(x ** 2)
    if denom < 1e-18 or S0 < 1e-18:
        return float("nan")
    return float((len(x) / S0) * (x @ (W @ x)) / denom)


def field_moran(field_2d, W, S0) -> float:
    """Moran's I trung binh qua cac buoc thoi gian. Nguon: era5_arch_hydro:240-242."""
    field_2d = np.asarray(field_2d, float)
    return float(np.mean([moran_i(field_2d[:, t], W, S0)
                          for t in range(field_2d.shape[1])]))


# ===========================================================================
# Metric cua ban thao Overleaf 4/12 (Eq. nmse) + budget B (Eq. budget)
# ===========================================================================


def node_variance(val_hist) -> np.ndarray:
    """s^2_{v,j}: phuong sai lich su cua TUNG don vi, tinh MOT LAN tren tap
    validation roi giu co dinh cho moi backbone va moi phuong phap (Eq. nmse).

    val_hist: (V, T) -> (V,). Dung ddof=0 (phuong sai quan the).
    """
    X = np.asarray(val_hist, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"val_hist phai 2 chieu (V, T), nhan {X.shape}")
    return X.var(axis=1)


def node_variance_by_var(val_hist_by_var) -> dict:
    """Ap `node_variance` cho dict var -> (V, T)."""
    return {v: node_variance(h) for v, h in val_hist_by_var.items()}


def nmse_per_var(pred_by_var, gt_by_var, var_by_var, eps: float = 1e-12) -> dict:
    """nMSE RIENG cho tung bien: (1/|V|) sum_v MSE_{v,j} / s^2_{v,j}.

    Day la ban tach theo bien cua Eq. (nmse); `nmse` chi lay trung binh tiep qua
    cac bien. Dung cho bang per-variable trong phu luc.
    """
    out = {}
    for v in pred_by_var:
        p = np.asarray(pred_by_var[v], dtype=np.float64)
        g = np.asarray(gt_by_var[v], dtype=np.float64)
        s2 = np.asarray(var_by_var[v], dtype=np.float64)
        mse_v = np.mean((p - g) ** 2, axis=1)              # (V,)
        out[v] = float(np.mean(mse_v / np.maximum(s2, eps)))
    return out


def nmse(pred_by_var, gt_by_var, var_by_var, eps: float = 1e-12) -> float:
    """Eq. (nmse) cua ban thao 4/12:

        nMSE = (1 / (|V| J)) * sum_v sum_j MSE_{v,j} / s^2_{v,j}

    Chuan hoa TUNG don vi va TUNG bien TRUOC khi lay trung binh; KHONG chuan hoa
    sau khi da gop qua cac don vi (dung nguyen tac trong ban thao).
    pred_by_var/gt_by_var: var -> (V, F). var_by_var: var -> (V,).
    """
    per_var = nmse_per_var(pred_by_var, gt_by_var, var_by_var, eps)
    return float(np.mean(list(per_var.values()))) if per_var else float("nan")


def latitude_weights(lat) -> np.ndarray:
    """alpha(h) = cos(h) / mean(cos h) (WeatherBench / GraphCast convention)."""
    c = np.cos(np.radians(np.asarray(lat, dtype=np.float64)))
    return c / np.mean(c)


def mae(pred, gt, node_w=None) -> float:
    """MAE tren truong (V, F); node_w (V,) la trong so vi do (tuy chon)."""
    p = np.asarray(pred, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    e = np.abs(p - g).mean(axis=1)                          # (V,)
    if node_w is None:
        return float(np.mean(e))
    w = np.asarray(node_w, dtype=np.float64)
    return float(np.sum(w * e) / np.sum(w))


def rmse(pred, gt, node_w=None) -> float:
    """RMSE tren truong (V, F); node_w (V,) la trong so vi do (tuy chon)."""
    p = np.asarray(pred, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    e = ((p - g) ** 2).mean(axis=1)                         # (V,)
    if node_w is None:
        return float(np.sqrt(np.mean(e)))
    w = np.asarray(node_w, dtype=np.float64)
    return float(np.sqrt(np.sum(w * e) / np.sum(w)))


def budget_B(n_candidates: int, n_clusters: int, n_units: int) -> float:
    """Eq. (budget): B = N + C/|V|. Don vi = so lan forecast TOAN truong."""
    return float(n_candidates) + float(n_clusters) / float(n_units)


# ===========================================================================
# Baseline search test-time (bang "Comparison of Test-Time Search Strategies")
#
# Port tu chronos1_multivar/search_strategies.py (random/cem/surrogate_cem/
# best_of_n_select) va datasets/weather5k/turbo1_search.py (TuRBO-1 bang
# sklearn GP). Cac ham o day THUAN TUY tren mot objective den (minimize),
# khong phu thuoc backbone/physics -> unit-test duoc bang ham synthetic.
#
# QUY UOC (giong file goc):
#   - objective(theta: np.ndarray[dim]) -> float, CANG NHO CANG TOT.
#   - budget = TONG so lan goi objective (so query scorer), de so cong bang.
#   - bounds = (lb, ub), moi cai shape (dim,).
#   - rng = np.random.Generator (seed co dinh de tai lap).
#   - Moi chien luoc tra ve dict {best_theta, best_val, n_queries, history}.
# ===========================================================================


class _BudgetedObjective:
    """Boc objective de DEM so lan goi va CHAN khi vuot budget."""

    def __init__(self, fn, budget):
        self.fn = fn
        self.budget = int(budget)
        self.n = 0
        self.best_val = np.inf
        self.best_theta = None
        self.history = []

    def __call__(self, theta):
        if self.n >= self.budget:
            raise StopIteration("budget exhausted")
        val = float(self.fn(np.asarray(theta, dtype=np.float64)))
        self.n += 1
        self.history.append(val)
        if val < self.best_val:
            self.best_val = val
            self.best_theta = np.array(theta, dtype=np.float64)
        return val

    def result(self):
        return {
            "best_theta": self.best_theta,
            "best_val": self.best_val,
            "n_queries": self.n,
            "history": self.history,
        }


def _clip(x, lb, ub):
    return np.minimum(np.maximum(x, lb), ub)


def random_search(objective, dim, bounds, budget, rng):
    """Random search: lay mau deu trong [lb, ub]^dim, giu diem tot nhat."""
    lb, ub = bounds
    obj = _BudgetedObjective(objective, budget)
    try:
        for _ in range(int(budget)):
            obj(rng.uniform(lb, ub))
    except StopIteration:
        pass
    return obj.result()


def cem(objective, dim, bounds, budget, rng, pop=None, elite_frac=0.25,
        init_sigma_frac=0.25):
    """Direct CEM (de Boer et al. 2005): lap Gaussian proposal tren elite."""
    lb, ub = bounds
    pop = int(pop or max(5, int(budget) // 4))
    n_elite = max(1, int(round(pop * elite_frac)))
    mu = (np.asarray(lb, float) + np.asarray(ub, float)) / 2.0
    sigma = (np.asarray(ub, float) - np.asarray(lb, float)) * init_sigma_frac
    obj = _BudgetedObjective(objective, budget)
    try:
        while obj.n < int(budget):
            cur_pop = min(pop, int(budget) - obj.n)
            samples = _clip(rng.normal(mu, np.maximum(sigma, 1e-9), size=(cur_pop, dim)),
                            lb, ub)
            vals = np.array([obj(s) for s in samples])
            elites = samples[np.argsort(vals)[:n_elite]]
            mu = elites.mean(axis=0)
            sigma = elites.std(axis=0) + 1e-6
    except StopIteration:
        pass
    return obj.result()


def surrogate_cem(objective, dim, bounds, budget, rng, pop_virtual=256,
                  real_per_iter=4, elite_frac=0.25, init_sigma_frac=0.25,
                  n_warmup=None):
    """Surrogate CEM: CEM nhung cham so bo bang surrogate re, chi ton query that
    cho vai ung vien tot nhat moi vong."""
    lb, ub = bounds
    n_warmup = int(n_warmup or max(4, int(budget) // 3))
    n_warmup = min(n_warmup, int(budget))
    obj = _BudgetedObjective(objective, budget)
    X, y = [], []
    try:
        for _ in range(n_warmup):
            theta = rng.uniform(lb, ub)
            X.append(theta)
            y.append(obj(theta))
    except StopIteration:
        return obj.result()

    def fit_surrogate(X, y):
        try:
            from sklearn.gaussian_process import GaussianProcessRegressor
            from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
            k = ConstantKernel(1.0) * RBF(length_scale=np.ones(dim)) + WhiteKernel(1e-3)
            m = GaussianProcessRegressor(kernel=k, normalize_y=True,
                                         n_restarts_optimizer=0)
            m.fit(np.array(X), np.array(y))
            return lambda Z: m.predict(Z)
        except Exception:  # noqa: BLE001 - fallback: ridge tren RBF features
            Xa = np.array(X)
            ya = np.array(y)
            centers = Xa[rng.choice(len(Xa), size=min(len(Xa), 64), replace=False)]
            gamma = 1.0 / (dim * (Xa.std() + 1e-6) ** 2)

            def feat(Z):
                d2 = ((Z[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
                return np.exp(-gamma * d2)

            F = feat(Xa)
            w = np.linalg.lstsq(F.T @ F + 1e-3 * np.eye(F.shape[1]), F.T @ ya,
                                rcond=None)[0]
            return lambda Z: feat(Z) @ w

    mu = np.array(X)[int(np.argmin(y))].copy()
    sigma = (np.asarray(ub, float) - np.asarray(lb, float)) * init_sigma_frac
    n_elite = max(1, int(round(pop_virtual * elite_frac)))
    try:
        while obj.n < int(budget):
            surrogate = fit_surrogate(X, y)
            virt = _clip(rng.normal(mu, np.maximum(sigma, 1e-9),
                                    size=(pop_virtual, dim)), lb, ub)
            order = np.argsort(np.asarray(surrogate(virt)))
            k_real = min(real_per_iter, int(budget) - obj.n)
            for theta in virt[order[:k_real]]:
                X.append(theta)
                y.append(obj(theta))
            elites = virt[order[:n_elite]]
            mu = elites.mean(axis=0)
            sigma = elites.std(axis=0) + 1e-6
    except StopIteration:
        pass
    return obj.result()


def turbo1(objective, dim, bounds, budget, rng, n_init=None, length_init=0.8,
           length_min=0.05, length_max=1.6, success_tol=3, n_candidates=500):
    """TuRBO-1 (1 trust region, Eriksson et al. 2019) bang sklearn GP.

    Port tu datasets/weather5k/turbo1_search.py (ban da dung cho ket qua
    WEATHER-5K cua du an), doi signature cho dong nhat voi random_search/cem:
    nhan (lb, ub) va tra ve cung mot dict ket qua. GP Matern(nu=2.5) ISOTROPIC,
    n_restarts_optimizer=0 - ban don gian hoa CO CHU DICH cho budget nho, khong
    phai ban chuan cua Eriksson (xem ghi chu trong file goc).
    """
    lb, ub = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
    span = np.maximum(ub - lb, 1e-12)
    n_init = int(n_init or max(4, min(2 * dim, int(budget) // 2)))
    n_init = min(n_init, int(budget))
    obj = _BudgetedObjective(objective, budget)
    trng = np.random.default_rng(int(rng.integers(0, 2 ** 31 - 1)))

    def to_real(z):
        return lb + (z + 1.0) / 2.0 * span

    Z = trng.uniform(-1.0, 1.0, size=(n_init, dim))
    y = np.array([obj(to_real(z)) for z in Z], dtype=np.float64)
    center = Z[int(np.argmin(y))].copy()
    best_y = float(np.min(y))
    length = float(length_init)
    fail_tol = max(1, dim)
    n_success = n_fail = 0

    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, WhiteKernel

    try:
        while obj.n < int(budget):
            kernel = (Matern(nu=2.5, length_scale=1.0, length_scale_bounds=(1e-2, 1e2))
                      + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-6, 1e0)))
            gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                          n_restarts_optimizer=0)
            gp.fit(Z, y)
            lo = np.clip(center - length / 2.0, -1.0, 1.0)
            hi = np.clip(center + length / 2.0, -1.0, 1.0)
            cand = trng.uniform(lo, hi, size=(n_candidates, dim))
            mu, std = gp.predict(cand, return_std=True)
            thompson = mu + std * trng.standard_normal(size=mu.shape)
            z_next = cand[int(np.argmin(thompson))]
            y_next = obj(to_real(z_next))
            Z = np.vstack([Z, z_next[None, :]])
            y = np.append(y, y_next)
            if y_next < best_y - 1e-12:
                best_y = float(y_next)
                center = z_next.copy()
                n_success += 1
                n_fail = 0
            else:
                n_fail += 1
                n_success = 0
            if n_success >= success_tol:
                length = min(length_max, 2.0 * length)
                n_success = 0
            elif n_fail >= fail_tol:
                length = max(length_min, length / 2.0)
                n_fail = 0
    except StopIteration:
        pass
    res = obj.result()
    if res["best_theta"] is not None:
        res["best_theta"] = to_real(res["best_theta"])
    return res


def best_of_n_select(candidate_scores):
    """Best-of-N: chon argmin trong tap candidate cho truoc (nho = tot)."""
    scores = np.asarray(candidate_scores, dtype=np.float64)
    i = int(np.argmin(scores))
    return {"best_index": i, "best_val": float(scores[i]), "n_queries": len(scores),
            "history": scores.tolist()}


SEARCH_REGISTRY = {
    "random_search": random_search,
    "cem": cem,
    "surrogate_cem": surrogate_cem,
    "turbo1": turbo1,
}
