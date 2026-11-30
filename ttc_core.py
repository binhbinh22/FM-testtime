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


def fft_lowfreq_dist(a, b, n_low=4) -> float:
    """Khoang cach pho tan so thap. Nguon: era5_arch_hydro:182-186."""
    fa = np.abs(np.fft.rfft(np.asarray(a, dtype=np.float64)))[:n_low]
    fb = np.abs(np.fft.rfft(np.asarray(b, dtype=np.float64)))[:n_low]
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


def compute_energies(pool_unit, coarse_unit, e_phys, bg_fore, ref_dev,
                     vars_, kernel_fine, downsample,
                     weights: VerifierWeights | None = None) -> UnitEnergies:
    """Tinh 3 thanh phan verifier cho MOT don vi.

    pool_unit  : dict var -> (N, horizon)
    coarse_unit: dict var -> (N_COARSE, horizon_coarse)
    e_phys     : (N,) diem physics, THAP = thoa vat ly
    bg_fore    : dict var -> (horizon,) nen du bao cum (median greedy cac don vi trong cum)
    ref_dev    : dict var -> scalar, muc don vi nay THUONG lech khoi nen (tren lich su)
    vars_      : danh sach ten bien dung cho verifier (thu tu co dinh)

    Nguon: era5_arch_hydro:412-427. Giu nguyen cong thuc, chi tach thanh ham.
    """
    N = len(e_phys)
    e_trend = np.zeros(N)
    e_freq = np.zeros(N)
    e_spatial = np.zeros(N)

    k_coarse = max(2, int(kernel_fine) // int(downsample))
    for v in vars_:
        anchors = [coarse_unit[v][a] for a in range(coarse_unit[v].shape[0])]
        anch_ts = [moving_avg_decompose(a, k_coarse) for a in anchors]
        for j in range(N):
            tj, sj = moving_avg_decompose(pool_unit[v][j], kernel_fine)
            e_trend[j] += min(dtw_distance(tj, ta) for ta, _ in anch_ts)
            e_freq[j] += min(fft_lowfreq_dist(sj, sa) for _, sa in anch_ts)

    for v in vars_:
        rd = float(ref_dev[v])
        for j in range(N):
            dev = float(np.mean(np.abs(pool_unit[v][j] - bg_fore[v])))
            e_spatial[j] += abs(dev - rd) / (rd + 1e-6)

    return UnitEnergies(e_phys=np.asarray(e_phys, float),
                        e_trend=e_trend, e_freq=e_freq, e_spatial=e_spatial)


# ---------------------------------------------------------------------------
# Chon: physics PRE-FILTER + composite energy
# ---------------------------------------------------------------------------

SELECTION_METHODS = [
    "greedy", "bon_physics", "trend", "frequency", "spatial", "oracle",
]


def select_indices(en: UnitEnergies, k_physics: int, n_candidates: int,
                   weights: VerifierWeights | None = None,
                   pool_for_oracle=None, gt=None) -> dict:
    """Ap 6 luat chon tren CUNG mot pool + cung mot pre-filter.

    Quyet dinh 3: physics la PRE-FILTER (giu top-K thoa vat ly nhat) cho MOI
    hang, ke ca `bon_physics`. Hang `trend/frequency/spatial` cong don dan
    trong so tren tap da loc, dung nhu mo ta trong paper.

    Hai quy uoc can biet (co test rieng):
      1. Neu `en.z_*` chua duoc dat (None), ham TU GOI znormalize() va dung ban
         da chuan hoa. Neu da dat san thi dung nguyen gia tri do.
      2. Hoa diem duoc pha theo THU TU VAT LY: `keep` sap theo e_phys tang dan va
         `np.argmin` tra ve vi tri dau tien, nen candidate thoa vat ly nhat trong
         nhom hoa diem se duoc chon. Khong phai ngau nhien.

    Nguon: era5_arch_hydro:429-443 (ban loc cung). Rieng v13 truoc day cong mem
    (`W_PHYS * zp`) - da bo theo quyet dinh 3.
    """
    weights = weights or VerifierWeights()
    en = en.znormalize() if en.z_trend is None else en
    k = int(max(1, min(k_physics, n_candidates)))
    keep = np.argsort(en.e_phys)[:k]

    def pick(energy):
        return int(keep[int(np.argmin(energy[keep]))])

    sel = {
        "bon_physics": int(np.argmin(en.e_phys)),
        "trend": pick(weights.trend * en.z_trend),
        "frequency": pick(weights.trend * en.z_trend + weights.freq * en.z_freq),
        "spatial": pick(weights.trend * en.z_trend + weights.freq * en.z_freq
                        + weights.spatial * en.z_spatial),
    }
    if pool_for_oracle is not None and gt is not None:
        jmse = np.zeros(n_candidates)
        for v, arr in pool_for_oracle.items():
            jmse += np.mean((arr - np.asarray(gt[v])[None]) ** 2, axis=1)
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
                    variants=None, rng=None) -> dict:
    """Sinh nhieu bien the lua chon tren cung mot pool.

    variants: danh sach (ten, trong_so, dung_pre_filter). Mac dinh = leave-one-out
    (dung cho bang tab:ablation_verifier). Truyen CUMULATIVE_VARIANTS cho bang
    kien truc.

    Them hai hang dac biet luon duoc tinh:
      - "bon_physics": argmin e_phys tren TOAN pool (khong loc, vi chinh no la
        tieu chi vat ly). Day la baseline "Best-of-N + physics".
      - "random_selection": chon deu ngau nhien trong pool da loc. Day la hang
        chong phan bien "chi can sample nhieu la du"; KHONG duoc bo.
    """
    en = en.znormalize() if en.z_trend is None else en
    k = int(max(1, min(k_physics, n_candidates)))
    keep = np.argsort(en.e_phys)[:k]
    full = np.arange(n_candidates)

    def pick(energy, allowed):
        return int(allowed[int(np.argmin(energy[allowed]))])

    out = {"bon_physics": int(np.argmin(en.e_phys))}
    for item in (variants if variants is not None else LEAVE_ONE_OUT_VARIANTS):
        name, w, use_filter = item
        allowed = keep if use_filter else full
        energy = (w["trend"] * en.z_trend + w["freq"] * en.z_freq
                  + w["spatial"] * en.z_spatial)
        out[name] = pick(energy, allowed)
    if rng is not None:
        out["random_selection"] = int(rng.choice(keep))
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
