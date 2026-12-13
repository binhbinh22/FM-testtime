"""Runner tham so hoa: `--backbone` x `--dataset` cho bang main + ablation.

THAY THE 5 kernel chep tay (era5_main_hydro, era5_arch_hydro, v13, v14, v15).
Mot entry point duy nhat, chon backbone va dataset bang tham so:

    # ERA5, mac dinh TimesFM-3.0
    python run_main.py --backbone timesfm3 --dataset era5 --out-dir out/

    # WEATHER-5K, Moirai-2.0
    python run_main.py --backbone moirai2 --dataset weather5k --out-dir out/

    # Quet ca 4 backbone (chay rieng tung lan vi TimesFM-2.0 can python<=3.11)
    for b in timesfm3 chronos2 moirai2; do
      python run_main.py --backbone $b --dataset era5 --out-dir out/ ; done

Tren Kaggle: them `--data-root /kaggle/input/...`. Tren may co file san: de trong.

Phan KHONG phu thuoc model nam trong ttc_core.py; phan boc model nam trong
fm_backbones.py. File nay chi con: doc du lieu, clustering, va vong lap.

Quyet dinh da chot (docs/DESIGN_backbone_parameterized_kernel.md):
  - Q1: physics la PRE-FILTER top-K cho CA main va ablation (quyet dinh 3).
  - Q2: TimesFM-2.0 chay python<=3.11 voi timesfm v1 (quyet dinh 4).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ttc_core as tc  # noqa: E402
from fm_backbones import BACKBONE_REGISTRY, DEFAULT_LEVELS, get_adapter  # noqa: E402

# ---------------------------------------------------------------------------
# Cau hinh theo dataset
# ---------------------------------------------------------------------------

DATASET_CFG = {
    "era5": {
        "vars": ["z500", "z1000", "t850"],
        "physics": "hydrostatic",
        "history_steps": 512,
        "prediction_steps": 64,
        "n_clusters": 32,
        "k_neighbors": 8,
        "n_windows": 3,
        "freq": 0,
    },
    "weather5k": {
        # 4 bien nhu ban thao 4/12 (tram do 5 truong, bo WND_ANGLE). DEW duoc
        # verifier cham (trend/freq/spatial) nhung KHONG vao residual physics:
        # V_pw chi dung SLP + WND_RATE (xem node_physics_score).
        "vars": ["TMP", "DEW", "WND_RATE", "SLP"],
        "physics": "pw",
        "history_steps": 48,
        "prediction_steps": 24,
        "n_clusters": 64,
        "k_neighbors": 12,
        "n_windows": 6,
        "freq": 0,
    },
}


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------

def _haversine_matrix(lat, lon):
    EARTH_R = 6371.0088
    lat_r, lon_r = np.radians(lat), np.radians(lon)
    dlat = lat_r[:, None] - lat_r[None, :]
    dlon = lon_r[:, None] - lon_r[None, :]
    a = (np.sin(dlat / 2) ** 2
         + np.cos(lat_r[:, None]) * np.cos(lat_r[None, :]) * np.sin(dlon / 2) ** 2)
    return EARTH_R * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def grid_spectral_clusters(lat_flat, lon_flat, n_clusters, k_neighbors, seed=0):
    """Spectral clustering tren do thi kNN Gaussian (great-circle).

    Chep nguyen tu era5_arch_hydro:210-228 de giu dung ket qua cu.
    """
    from sklearn.cluster import SpectralClustering

    D = _haversine_matrix(lat_flat, lon_flat)
    V = D.shape[0]
    knn = np.sort(D, axis=1)[:, 1:k_neighbors + 1]
    sigma = float(np.median(knn)) + 1e-9
    Wfull = np.exp(-D ** 2 / (2 * sigma ** 2))
    idx = np.argsort(D, axis=1)[:, 1:k_neighbors + 1]
    mask = np.zeros_like(Wfull)
    mask[np.repeat(np.arange(V), k_neighbors), idx.reshape(-1)] = 1.0
    mask = np.maximum(mask, mask.T)
    W = Wfull * mask
    labels = SpectralClustering(
        n_clusters=n_clusters, affinity="precomputed",
        assign_labels="kmeans", random_state=seed,
    ).fit_predict(W)
    members = [np.where(labels == c)[0] for c in range(n_clusters)]
    return labels, members, W


def station_clusters(lat, lon, n_clusters, k_neighbors, seed=0):
    """Clustering tram: uy quyen cho module canonical da test local.

    `spectral_cluster_stations` tra ve (labels, S, W_gaussian) - phai unpack,
    khong duoc dung ca tuple lam labels (loi 0-d array).
    """
    from datasets.weather5k.station_clustering import spectral_cluster_stations

    labels, _S, W = spectral_cluster_stations(lat, lon, n_clusters,
                                              k_neighbors=k_neighbors, seed=seed)
    labels = np.asarray(labels).reshape(-1)
    members = [np.where(labels == c)[0] for c in range(n_clusters)]
    return labels, members, W


def cluster_units(lat, lon, n_clusters, k_neighbors, method="spectral",
                  dataset="era5", seed=0):
    """Gom cum theo `method`, tra (labels, members, W).

    `method` phuc vu bang clustering (tab:ablation_clustering). Bản thảo liet ke
    4 cach; `physiographic` (toa do + do cao + dia hinh) CHUA co du lieu do cao
    trong repo, nen hien raise ro rang thay vi lang le tra ve ket qua sai.

    W (do thi kNN Gaussian) luon duoc tinh de dung cho E_spatial / Moran's I,
    doc lap voi cach gom cum.
    """
    labels = None
    if method == "spectral":
        if dataset == "era5":
            labels, members, W = grid_spectral_clusters(lat, lon, n_clusters,
                                                        k_neighbors, seed=seed)
            return labels, members, W
        return station_clusters(lat, lon, n_clusters, k_neighbors, seed=seed)

    # Cac cach con lai: tinh W truoc, roi gom cum theo toa do.
    D = _haversine_matrix(lat, lon)
    V = D.shape[0]
    knn = np.sort(D, axis=1)[:, 1:k_neighbors + 1]
    sigma = float(np.median(knn)) + 1e-9
    Wfull = np.exp(-D ** 2 / (2 * sigma ** 2))
    idx = np.argsort(D, axis=1)[:, 1:k_neighbors + 1]
    mask = np.zeros_like(Wfull)
    mask[np.repeat(np.arange(V), k_neighbors), idx.reshape(-1)] = 1.0
    mask = np.maximum(mask, mask.T)
    W = Wfull * mask

    if method == "kmeans":
        # k-means tren toa do 3D don vi (tranh giai NaN o hai cuc)
        from datasets.weather5k.station_clustering import latlon_to_unit_xyz
        from sklearn.cluster import KMeans
        X = latlon_to_unit_xyz(lat, lon)
        labels = KMeans(n_clusters=n_clusters, n_init=10,
                        random_state=seed).fit_predict(X)
    elif method == "knn":
        # gom tho: vung lan can cuc bo (BFS region-growing), khong dung eigenvector.
        # Tra ve (labels, S) - phai unpack.
        from datasets.weather5k.station_clustering import naive_knn_grouping
        labels, _S_knn = naive_knn_grouping(lat, lon, n_clusters,
                                            k_neighbors=k_neighbors, seed=seed)
    elif method == "physiographic":
        raise NotImplementedError(
            "phuong phap 'physiographic' (toa do + do cao + dia hinh) can du lieu "
            "do cao, hien KHONG co trong repo. Xem docs/DESIGN... muc 3.7: ban thao "
            "liet ke 4 cach gom cum, trong do hang thu 4 la physiographic. Phai bo "
            "sung du lieu do cao hoac sua ban thao cho khop."
        )
    else:
        raise ValueError(f"cluster method khong ho tro: {method}")

    labels = np.asarray(labels).reshape(-1)
    members = [np.where(labels == c)[0] for c in range(n_clusters)]
    return labels, members, W


# ---------------------------------------------------------------------------
# Nap du lieu
# ---------------------------------------------------------------------------

def _find(root, name):
    """Tim file theo ten trong vai duong dan thuong gap."""
    cands = [
        os.path.join(root, name),
        os.path.join(root, "processed", name),
        os.path.join(root, "datasets", "weather5k", "processed", name),
        name,
    ]
    for c in cands:
        if os.path.exists(c):
            return c
    raise FileNotFoundError(f"khong thay {name} (da thu: {cands})")


def _even_indices(n, target):
    """Chon `target` chi so rai deu tren [0, n). target<=0 hoac >=n -> lay het."""
    if target is None or target <= 0 or target >= n:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, int(target)).round().astype(int))


def load_era5(root, cfg, max_units=None):
    """Tra ve (hist_by_var, gt_by_var, lat, lon, starts, grid_shape).

    hist[v] shape (n_windows, n_units, history_steps), gt[v] (n_windows, n_units, pred).
    `grid_shape = (n_lat, n_lon)` de dung lai truong 2D cho Moran's I.
    `max_units` gioi han so o luoi lay mau (rai deu theo ca lat lan lon), dung de
    chay thu nhanh. Mac dinh None = dung toan bo luoi 32x64.
    """
    import xarray as xr

    path = _find(root, "era5_test_2017_2018_hydro.nc")
    ds = xr.open_dataset(path)
    lat = ds["latitude"].values
    lon = ds["longitude"].values
    H, F = cfg["history_steps"], cfg["prediction_steps"]
    # QUAN TRONG: trong file .nc nay, mang cua bien co thu tu (time, lon, lat) -
    # do duoc la z500 shape (2920, 64, 32) trong khi lat=32, lon=64. Phai
    # transpose tuong minh ve (time, lat, lon), neu khong moi thu dung sau
    # (haversine, Moran's I, thu tu flatten) se lech truc.
    data = {v: ds[v].transpose("time", "latitude", "longitude").values
            for v in cfg["vars"]}                   # (time, lat, lon)
    T = data[cfg["vars"][0]].shape[0]
    starts = [int(s) for s in np.linspace(0, T - H - F - 1, cfg["n_windows"])]

    # Chon o luoi TRUOC, roi moi duoi ve (V, T). Lam nguoc se cat nham truc thoi gian.
    n_lat_full, n_lon_full = len(lat), len(lon)
    if max_units and max_units < n_lat_full * n_lon_full:
        # rai deu tren luoi 2D: chon theo ti le ca hai truc
        ratio = (max_units / (n_lat_full * n_lon_full)) ** 0.5
        n_lat = max(1, int(round(n_lat_full * ratio)))
        n_lon = max(1, int(round(n_lon_full * ratio)))
        lat_i = _even_indices(n_lat_full, n_lat)
        lon_i = _even_indices(n_lon_full, n_lon)
    else:
        lat_i = np.arange(n_lat_full)
        lon_i = np.arange(n_lon_full)
    n_lat, n_lon = len(lat_i), len(lon_i)

    hist, gt = {}, {}
    for v in cfg["vars"]:
        # Fancy indexing dong thoi lat va lon (broadcast). Chuoi
        # `[:, lat_i][:, :, lon_i]` se ap index thu hai len mang DA bi cat -> sai.
        arr = data[v][:, lat_i[:, None], lon_i[None, :]]   # (time, n_lat, n_lon)
        hh = np.stack([arr[s:s + H].reshape(H, n_lat * n_lon).T
                       for s in starts], axis=0)     # (W, V, H)
        gg = np.stack([arr[s + H:s + H + F].reshape(F, n_lat * n_lon).T
                       for s in starts], axis=0)     # (W, V, F)
        hist[v] = hh
        gt[v] = gg
    la = np.repeat(lat[lat_i], n_lon)
    lo = np.tile(lon[lon_i], n_lat)
    ds.close()

    # val_hist: dung cho Eq. (nmse) - phuong sai lich su tung o/bien, tinh MOT
    # LAN tren tap validation (2015-2016) roi giu co dinh cho moi backbone va
    # moi phuong phap, dung nhu ban thao 4/12 muc Metrics.
    vpath = _find(root, "era5_val_2015_2016_hydro.nc")
    vds = xr.open_dataset(vpath)
    val = {v: vds[v].transpose("time", "latitude", "longitude").values
           for v in cfg["vars"]}
    val_hist = {
        v: val[v][:, lat_i[:, None], lon_i[None, :]].reshape(
            val[v].shape[0], n_lat * n_lon).T
        for v in cfg["vars"]
    }
    vds.close()
    return hist, gt, la, lo, starts, val_hist, (n_lat, n_lon)


def load_weather5k(root, cfg, max_units=None):
    """Tra ve (hist_by_var, gt_by_var, lat, lon, starts, val_hist).

    hist[v] (W, S, H), gt[v] (W, S, F), val_hist[v] (S, T_val) tren TOAN BO nam
    validation: dung cho CA hai viec - fit alpha (L_pw) va phuong sai s^2_{v,j}
    cua Eq. (nmse), giong ERA5. [SUA : truoc day cat con H buoc cuoi.]
    `max_units` gioi han so tram lay mau, dung de chay thu nhanh.
    """
    test = np.load(_find(root, "test_2023.npz"), allow_pickle=True)
    val = np.load(_find(root, "val_2022.npz"), allow_pickle=True)
    variables = [str(v) for v in test["variables"]]
    vix = {v: variables.index(v) for v in cfg["vars"]}
    H, F = cfg["history_steps"], cfg["prediction_steps"]
    T = test["data"].shape[1]
    starts = [int(s) for s in np.linspace(0, T - H - F - 1, cfg["n_windows"])]

    n_stations_full = test["data"].shape[0]
    st_i = _even_indices(n_stations_full, max_units or 0)

    hist, gt = {}, {}
    for v in cfg["vars"]:
        arr = test["data"][:, :, vix[v]][st_i]          # (S, time)
        hist[v] = np.stack([arr[:, s:s + H] for s in starts], axis=0)
        gt[v] = np.stack([arr[:, s + H:s + H + F] for s in starts], axis=0)
    lat = test["latitude"][st_i]
    lon = test["longitude"][st_i]

    # [SUA ] Lay CA chuoi validation, KHONG cat con H buoc cuoi: Eq.
    # (nmse) chuan hoa bang phuong sai lich su tren TAP validation (giong ERA5),
    # va alpha cua L_pw cung fit tren toan bo lich su val cua tram.
    val_hist = {v: val["data"][:, :, vix[v]][st_i] for v in cfg["vars"]}
    # Tram la diem roi rac -> khong co luoi 2D; Moran's I dung do thi kNN W.
    return hist, gt, lat, lon, starts, val_hist, None


# ---------------------------------------------------------------------------
# Vong lap chinh
# ---------------------------------------------------------------------------

# ===========================================================================
# [COMMENTED 2026-10-21] run_one_window BAN CU.
# Ly do comment:
#   1. Coarse branch (dong quantiles hist_w[v][i][::downsample]) ha mau thoi
#      gian cua tung o, khong gom lich su ve M tam cum -> khong phai
#      "coarse regional anchors" cua ban thao.
#   2. Cham diem va CHON RIENG cho tung o (vong lap for i in range(n_units)),
#      trong khi ban thao Eq.2 chon MOT candidate cho ca truong:
#      xhat = argmin_i min_j E(x_i; a_j).
#   3. Goi tc.compute_energies (da comment o ttc_core.py) voi anchor theo o.
# Duong thay the: run_one_window_paper() ngay duoi.
# ===========================================================================
# def run_one_window(adapter, hist_w, gt_w, coarse_q_by_var, cfg, members, labels,
#                    alpha_by_unit, bg_hist, n_samples, n_coarse, k_physics,
#                    kernel_fine, downsample, weights, rng, seed, lat, lon,
#                    do_oracle=True, ablation="leave_one_out"):
#     """Chay 1 cua so: dung pool, cham diem, chon. Tra (results, greedy, pool, sel_field).
#
#     ablation: "leave_one_out" (mac dinh, cho bang tab:ablation_verifier) hoac
#     "cumulative" (cho bang kien truc). Ca hai dung CUNG pool + CUNG pre-filter.
#
#     Tra them `timing` (giay) trong `results["__timing__"]`:
#       - backbone_s: tong thoi gian goi backbone (forward + lay quantile)
#       - verifier_s: thong gian cham diem + chon (search overhead)
#       - total_s
#     Do theo tung cua so, de bang budget bao duoc latency that.
#     """
#     vars_ = cfg["vars"]
#     n_units = hist_w[vars_[0]].shape[0]
#     F = cfg["prediction_steps"]
#     t_start = time.time()
#
#     # 1. quantile cho tung bien -> pool
#     q_pool, q_coarse = {}, {}
#     t_bb = time.time()
#     for v in vars_:
#         Q, levels = adapter.quantiles([hist_w[v][i] for i in range(n_units)], F)
#         q_pool[v] = Q
#         qc, _ = adapter.quantiles([hist_w[v][i][::downsample] for i in range(n_units)],
#                                   max(1, F // downsample))
#         q_coarse[v] = qc
#     backbone_s = time.time() - t_bb
#
#     u = tc.copula_u(n_samples - 1, F, rng)
#     pool = tc.build_pool_from_quantiles(q_pool, levels, n_samples, rng, u_shared=u)
#     uc = tc.copula_u(n_coarse - 1, max(1, F // downsample), rng)
#     coarse = tc.build_pool_from_quantiles(q_coarse, levels, n_coarse, rng, u_shared=uc)
#
#     # 2. nen du bao cum (median greedy) + muc lech lich su
#     bg_fore, ref_dev = {}, {}
#     for v in vars_:
#         bg_fore[v] = np.zeros((len(members), F))
#         for c, mem in enumerate(members):
#             bg_fore[v][c] = np.median(np.median(pool[v][mem], axis=1), axis=0)
#         rd = np.zeros(n_units)
#         for c, mem in enumerate(members):
#             bg_h = np.median(bg_hist[v][mem], axis=0)
#             rd[mem] = np.mean(np.abs(bg_hist[v][mem] - bg_h[None]), axis=1)
#         ref_dev[v] = rd
#
#     # 3. cham diem + chon cho tung don vi
#     # LUU Y: `greedy` (zero-shot) KHONG nam trong res. No la median cua pool
#     # (candidate cuoi), khong qua verifier, nen phai duoc ghi rieng. Neu de
#     # `greedy` trong res thi vong lap tong hop se ghi no HAI LAN (mot lan tu
#     # `greedy`, mot lan tu `res`) -> so sai.
#     methods = [m for m in tc.SELECTION_METHODS if m != "greedy"]
#     variants = (tc.CUMULATIVE_VARIANTS if ablation == "cumulative"
#                 else tc.LEAVE_ONE_OUT_VARIANTS)
#     variant_names = [n for n, _w, _f in variants]
#     all_rows = methods + [n for n in variant_names if n not in methods] + ["random_selection"]
#     results = {m: {v: np.zeros((n_units, F)) for v in vars_} for m in all_rows}
#     greedy = {v: np.zeros((n_units, F)) for v in vars_}
#     for v in vars_:
#         greedy[v] = pool[v][:, -1]   # candidate cuoi = median = zero-shot
#
#     # Luu truong da chon + chi so da chon de tinh Moran's I va physics residual.
#     sel_field = {m: {v: np.zeros((n_units, F), np.float32) for v in vars_}
#                  for m in list(results) + ["greedy"]}
#     sel_idx = {m: np.zeros(n_units, dtype=int) for m in results}
#
#     verifier_s = 0.0
#     for i in range(n_units):
#         pu = {v: pool[v][i] for v in vars_}
#         cu = {v: coarse[v][i] for v in vars_}
#         bgf = {v: bg_fore[v][labels[i]] for v in vars_}
#         rdf = {v: ref_dev[v][i] for v in vars_}
#         t_ver = time.time()
#
#         if cfg["physics"] == "hydrostatic":
#             e_phys = np.array([tc.hydrostatic_score(pu["z500"][j], pu["z1000"][j],
#                                                     pu["t850"][j])
#                                for j in range(n_samples)])
#         else:
#             a = float(alpha_by_unit[i])
#             e_phys = np.array([tc.pw_score(pu["SLP"][j], pu["WND_RATE"][j], a)
#                                for j in range(n_samples)])
#
#         en = tc.compute_energies(pu, cu, e_phys, bgf, rdf, vars_,
#                                  kernel_fine=kernel_fine, downsample=downsample)
#         gt_i = {v: gt_w[v][i] for v in vars_} if do_oracle else None
#         # (a) 5 hang cua bang main (bon_physics, trend, frequency, spatial, oracle)
#         sel = tc.select_indices(en, k_physics, n_samples, weights=weights,
#                                 pool_for_oracle=pu if do_oracle else None,
#                                 gt=gt_i)
#         # (b) cac hang ablation (leave-one-out hoac cumulative) + random control
#         sel.update(tc.select_variants(en, n_candidates=n_samples, k_physics=k_physics,
#                                       variants=variants, rng=rng))
#         for m, j in sel.items():
#             if m not in results:
#                 continue
#             for v in vars_:
#                 results[m][v][i] = pu[v][j]
#             sel_idx[m][i] = j
#             for v in vars_:
#                 sel_field[m][v][i] = pu[v][j]
#         for v in vars_:
#             sel_field["greedy"][v][i] = greedy[v][i]
#         verifier_s += time.time() - t_ver
#
#     # 4. metric: MSE per bien (don vi goc), Moran's I, |residual| physics
#     results["__timing__"] = {
#         "backbone_s": float(backbone_s),
#         "verifier_s": float(verifier_s),
#         "total_s": float(time.time() - t_start),
#         "n_units": int(n_units),
#         # latency bao theo "s/sample" nhu ban thao yeu cau (tab:ablation_compute)
#         "verifier_s_per_sample": float(verifier_s / max(1, n_units)),
#         "backbone_s_per_sample": float(backbone_s / max(1, n_units)),
#     }
#     return results, greedy, pool, sel_field


# ===========================================================================
# [MOI 2026-10-21] Duong BAN THAO (thay run_one_window ban cu o tren).
# ===========================================================================


# ===========================================================================
# [COMMENTED 2026-10-21b] build_cluster_anchors / cluster_physics_score /
# run_one_window_paper BAN 2026-10-21a - KHONG XOA. Ly do:
#   1. Anchor: bo average pooling thoi gian, bo N_C=5 anchor copula -> MOT anchor
#      moi cum (median cua quantile head), cung do phan giai F voi candidate.
#   2. Physics: tra ve THANG O (ban thao moi: V_hydro trung binh tren tung o v,
#      V_pw tren tung tram). Cham o thang cum chi can cho residual advection, ma
#      ban thao moi da bo advection, con V_hydro/V_pw la pointwise theo khong gian.
#   3. Bo tham so `downsample` khoi ca hai ham.
# ===========================================================================
# def build_cluster_anchors(adapter, hist_w, labels, n_clusters, downsample,
#                           n_coarse, F, rng):
#     """Coarse branch theo ban thao (muc Candidate Generation).
#
#     1. Gom lich su ve M tam cum qua S (trung binh theo cum).
#     2. Ha mau THOI GIAN bang average pooling.
#     3. Backbone forecast N_C candidate cho M chuoi tam cum -> anchor vung.
#
#     Tra dict var -> (M, N_C, F // downsample).
#     """
#     F_c = max(1, int(F) // int(downsample))
#     q_coarse = {}
#     levels = None
#     for v, h in hist_w.items():
#         hc = tc.aggregate_to_clusters(h, labels, n_clusters)     # (M, H)
#         hc_ds = tc.average_pool_time(hc, downsample)             # (M, H // ds)
#         Qc, levels = adapter.quantiles([hc_ds[c] for c in range(n_clusters)], F_c)
#         q_coarse[v] = Qc
#     uc = tc.copula_u(n_coarse - 1, F_c, rng)
#     return tc.build_pool_from_quantiles(q_coarse, levels, n_coarse, rng,
#                                         u_shared=uc)
#
#
# def cluster_physics_score(pool, labels, n_clusters, alpha_by_unit, cfg, j):
#     """Physics residual o THANG CUM (ban thao, muc Physical-plausibility filter):
#     gom candidate ve M tam cum roi moi cham residual, thay vi cham tung o."""
#     if cfg["physics"] == "hydrostatic":
#         z5 = tc.aggregate_to_clusters(pool["z500"][:, j, :], labels, n_clusters)
#         z1 = tc.aggregate_to_clusters(pool["z1000"][:, j, :], labels, n_clusters)
#         t8 = tc.aggregate_to_clusters(pool["t850"][:, j, :], labels, n_clusters)
#         return float(tc.hydrostatic_score(z5, z1, t8))
#     a_c = tc.aggregate_to_clusters(alpha_by_unit, labels, n_clusters)
#     P = tc.aggregate_to_clusters(pool["SLP"][:, j, :], labels, n_clusters)
#     Wd = tc.aggregate_to_clusters(pool["WND_RATE"][:, j, :], labels, n_clusters)
#     return float(np.mean([tc.pw_score(P[c], Wd[c], float(a_c[c]))
#                           for c in range(n_clusters)]))
#
#
# def run_one_window_paper(adapter, hist_w, gt_w, cfg, members, labels, alpha_by_unit,
#                          n_samples, n_coarse, k_physics, kernel_fine, downsample,
#                          weights, rng, W, do_oracle=True, ablation="leave_one_out"):
#     """Chay 1 cua so theo BAN THAO: chon MOT candidate cho CA TRUONG.
#
#     Khac ban cu (da comment): ban cu chon rieng tung o, nen khong con la
#     "the candidate with the lowest resulting score is returned" (Eq. selection2).
#     Tra (results, greedy, pool, sel_field); field shape (n_units, F).
#     """
#     vars_ = cfg["vars"]
#     n_units = hist_w[vars_[0]].shape[0]
#     n_clusters = len(members)
#     F = cfg["prediction_steps"]
#     t_start = time.time()
#
#     # 1. Fine branch: |V| chuoi song song o do phan giai day du.
#     q_pool = {}
#     levels = None
#     t_bb = time.time()
#     for v in vars_:
#         Q, levels = adapter.quantiles([hist_w[v][i] for i in range(n_units)], F)
#         q_pool[v] = Q
#     # 2. Coarse branch: M tam cum (ban thao).
#     anchors = build_cluster_anchors(adapter, hist_w, labels, n_clusters,
#                                     downsample, n_coarse, F, rng)
#     backbone_s = time.time() - t_bb
#
#     u = tc.copula_u(n_samples - 1, F, rng)
#     pool = tc.build_pool_from_quantiles(q_pool, levels, n_samples, rng, u_shared=u)
#
#     # 3. Physics pre-filter o thang cum + verifier field-level.
#     t_ver = time.time()
#     e_phys = np.array([cluster_physics_score(pool, labels, n_clusters,
#                                              alpha_by_unit, cfg, j)
#                        for j in range(n_samples)])
#     hist_rough = {v: tc.normalized_dirichlet(
#         tc.within_cluster_residual(hist_w[v], labels, n_clusters), W)
#         for v in vars_}
#     en = tc.compute_energies_cluster(pool, anchors, e_phys, labels, n_clusters,
#                                      hist_rough, vars_, kernel_fine, downsample,
#                                      W, weights)
#
#     variants = (tc.CUMULATIVE_VARIANTS if ablation == "cumulative"
#                 else tc.LEAVE_ONE_OUT_VARIANTS)
#     sel = tc.select_indices(en, k_physics, n_samples, weights=weights,
#                             pool_for_oracle=pool if do_oracle else None,
#                             gt={v: gt_w[v] for v in vars_} if do_oracle else None)
#     sel.update(tc.select_variants(en, n_candidates=n_samples, k_physics=k_physics,
#                                   variants=variants, rng=rng))
#     verifier_s = time.time() - t_ver
#
#     results = {m: {v: pool[v][:, j, :].copy() for v in vars_}
#                for m, j in sel.items()}
#     greedy = {v: pool[v][:, n_samples - 1, :].copy() for v in vars_}
#     sel_field = {m: {v: results[m][v].astype(np.float32) for v in vars_}
#                  for m in list(results)}
#     sel_field["greedy"] = {v: greedy[v].astype(np.float32) for v in vars_}
#     results["__timing__"] = {
#         "backbone_s": float(backbone_s),
#         "verifier_s": float(verifier_s),
#         "total_s": float(time.time() - t_start),
#         "n_units": int(n_units),
#         "verifier_s_per_sample": float(verifier_s / max(1, n_units)),
#         "backbone_s_per_sample": float(backbone_s / max(1, n_units)),
#     }
#     return results, greedy, pool, sel_field


# ===========================================================================
# [MOI 2026-10-21b] Duong BAN THAO Overleaf moi nhat (doc 06/12).
# Thay ban 2026-10-21a ngay tren (da comment). Khac biet:
#   - KHONG ha mau thoi gian: anchor cung do phan giai F voi candidate.
#   - MOT anchor moi cum (median cua quantile head), khong sampling N_C.
#   - Physics cham o THANG O (V_hydro trung binh tung o; V_pw tung tram).
# ===========================================================================


def build_cluster_anchors(adapter, hist_w, labels, n_clusters, F):
    """Coarse branch theo ban thao moi nhat (muc Candidate Generation and Regional
    Anchor): gom lich su ve C tam cum (trung binh theo cum), dua NGUYEN do phan
    giai thoi gian cho backbone, lay MOT forecast moi cum lam anchor vung.

    Khong average pooling, khong sampling N_C anchor.
    Tra dict var -> (C, F).
    """
    q_coarse = {}
    levels = None
    for v, h in hist_w.items():
        hc = tc.aggregate_to_clusters(h, labels, n_clusters)     # (C, H)
        Qc, levels = adapter.quantiles([hc[c] for c in range(n_clusters)], F)
        q_coarse[v] = Qc
    return tc.anchor_from_quantiles(q_coarse, levels, F)


def node_physics_score(pool, alpha_by_unit, cfg, j):
    """Physics residual o THANG O, dung ban thao moi nhat:

        V_hydro = (1/|V|) sum_v ((z500 - z1000)_v - R t850_v ln2)^2
        V_pw    = (1/(L_F-1)) sum_t (dp_t - alpha dw_t)^2, alpha rieng tung tram

    Khong gom cum: ca hai residual deu pointwise theo khong gian (cung mot o /
    cung mot tram), khong co dao ham khong gian.
    """
    if cfg["physics"] == "hydrostatic":
        return float(tc.hydrostatic_score(pool["z500"][:, j, :],
                                          pool["z1000"][:, j, :],
                                          pool["t850"][:, j, :]))
    P = np.asarray(pool["SLP"][:, j, :], dtype=np.float64)
    Wd = np.asarray(pool["WND_RATE"][:, j, :], dtype=np.float64)
    return float(np.mean([tc.pw_score(P[i], Wd[i], float(alpha_by_unit[i]))
                          for i in range(P.shape[0])]))


def physics_per_unit(pool, alpha_by_unit, cfg):
    """[MOI] Physics residual theo TUNG O, shape (V, N). Dung cho che do
    chon theo o (`--select-scope unit`).

    node_physics_score() o tren lay TRUNG BINH qua moi o nen chi con (N,) - mat
    thong tin tung o. Ban nay giu nguyen tung o, cung cong thuc:
        hydrostatic: r = (z500 - z1000) - R_dry * t850 * ln2, diem = mean_t r^2
        pw         : mean_t (dP - alpha_i dV)^2, alpha rieng tung tram
    """
    if cfg["physics"] == "hydrostatic":
        r = (np.asarray(pool["z500"], dtype=np.float64)
             - np.asarray(pool["z1000"], dtype=np.float64)
             - tc.R_DRY * np.asarray(pool["t850"], dtype=np.float64) * tc.LN2)
        return np.mean(r ** 2, axis=2)                   # (V, N)
    P = np.asarray(pool["SLP"], dtype=np.float64)        # (V, N, F)
    Wd = np.asarray(pool["WND_RATE"], dtype=np.float64)
    V, N = P.shape[0], P.shape[1]
    out = np.zeros((V, N))
    for i in range(V):
        a = float(alpha_by_unit[i])
        for j in range(N):
            out[i, j] = tc.pw_score(P[i, j], Wd[i, j], a)
    return out


def temporal_basis(horizon, n_basis):
    """K ham co so tron tru (DCT-I) tren horizon -> (horizon, K). Cot 0 = hang so.
    Nguon: chronos1_multivar/search_baselines.py:43-49."""
    t = np.arange(int(horizon))
    B = [np.ones(int(horizon))]
    for k in range(1, int(n_basis)):
        B.append(np.cos(np.pi * k * (t + 0.5) / int(horizon)))
    return np.stack(B, axis=1).astype(np.float64)


def candidate_energy(cand, anchors, labels, n_clusters, hist_rough, vars_,
                     kernel_fine, W, weights, freq_mode="mag4"):
    """E THO cua MOT candidate (khong z-chuan hoa).

    Ham diem cua search phai la ham CO DINH cua mot candidate don le: z-chuan hoa
    trong pool luon bang 0 voi pool 1 phan tu. Gia tri tho khop Eq. (composite)
    cua ban thao 4/12.
    """
    pool1 = {v: np.asarray(cand[v], dtype=np.float64)[:, None, :] for v in vars_}
    en = tc.compute_energies_cluster(pool1, anchors, np.zeros(1), labels,
                                     n_clusters, hist_rough, vars_, kernel_fine,
                                     W, weights, freq_mode=freq_mode)
    return float(weights.trend * en.e_trend[0] + weights.freq * en.e_freq[0]
                 + weights.spatial * en.e_spatial[0])


def run_search_baseline(name, base_field, hist_w, anchors, labels, n_clusters,
                        hist_rough, vars_, kernel_fine, W, weights, cfg,
                        alpha_by_unit, n_budget, rng, n_basis, bound_scale,
                        phys_weight, phys_scale, freq_mode="mag4"):
    """Chay MOT baseline search test-time trong khong gian forecast.

    Khong gian: theta in R^{J x K} = he so ham co so thoi gian (DCT-I) cho tung
    bien; decode = zero-shot (median quantile) + offset, broadcast cho MOI don
    vi (giong tinh than "perturb the zero-shot forecast" cua ban thao).

    Objective = E (tho) + phys_weight * V_phys / phys_scale, voi phys_scale la
    HANG SO lay tu pool cua cua so (median e_phys) nen objective van la ham co
    dinh cua candidate.

    Tra (field dict var -> (V, F), info dict).
    """
    F = cfg["prediction_steps"]
    B = temporal_basis(F, n_basis)
    scales = {}
    for v in vars_:
        h = np.asarray(hist_w[v], dtype=np.float64)          # (V, H)
        scales[v] = float(np.mean(np.std(h, axis=1))) * float(bound_scale) + 1e-9
    lb = np.array([-scales[v] for v in vars_ for _ in range(n_basis)])
    ub = np.array([+scales[v] for v in vars_ for _ in range(n_basis)])

    def decode(theta):
        th = np.asarray(theta, dtype=np.float64).reshape(len(vars_), n_basis)
        return {v: np.asarray(base_field[v], dtype=np.float64) + (B @ th[i])[None, :]
                for i, v in enumerate(vars_)}

    def objective(theta):
        cand = decode(theta)
        e = candidate_energy(cand, anchors, labels, n_clusters, hist_rough, vars_,
                             kernel_fine, W, weights, freq_mode=freq_mode)
        if phys_weight:
            vp = node_physics_score({v: cand[v][:, None, :] for v in vars_},
                                    alpha_by_unit, cfg, 0)
            e += float(phys_weight) * float(vp) / (float(phys_scale) + 1e-12)
        return e

    fn = tc.SEARCH_REGISTRY[name]
    res = fn(objective, dim=len(lb), bounds=(lb, ub), budget=int(n_budget), rng=rng)
    if res["best_theta"] is None:
        field = {v: np.asarray(base_field[v], dtype=np.float64) for v in vars_}
    else:
        field = decode(res["best_theta"])
    return field, {"best_val": float(res["best_val"]),
                   "n_queries": int(res["n_queries"])}


def _sync():
    """[MOI] Dong bo CUDA truoc khi doc dong ho.

    Kernel CUDA chay async: neu khong synchronize thi `time.time()` do thoi
    diem lenh duoc xep hang chu khong phai thoi diem tinh xong, va so forward
    se bi tinh thieu.
    """
    try:
        import torch  # noqa: PLC0415
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def _reset_peak_mem():
    """[MOI] Bat dau do lai dinh bo nho GPU cho cua so nay."""
    try:
        import torch  # noqa: PLC0415
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def _peak_mem_mb():
    """[MOI] (peak GPU MB, peak RSS tien trinh MB). GPU None neu khong co CUDA.

    Tren Linux `ru_maxrss` tinh bang KB.
    """
    gpu = None
    try:
        import torch  # noqa: PLC0415
        if torch.cuda.is_available():
            gpu = float(torch.cuda.max_memory_allocated() / 2 ** 20)
    except Exception:
        pass
    import resource  # noqa: PLC0415
    import sys  # noqa: PLC0415
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # Linux: KB. macOS: byte.
    cpu = rss / 1024.0 if sys.platform != "darwin" else rss / 2 ** 20
    return gpu, cpu


def run_one_window_paper(adapter, hist_w, gt_w, cfg, members, labels, alpha_by_unit,
                         n_samples, k_physics, kernel_fine, weights, rng, W,
                         do_oracle=True, ablation="leave_one_out",
                         score_norm="none", search_names=(),
                         n_basis=3, bound_scale=0.3, phys_weight=1.0,
                         freq_mode="mag4", dump_energies=False,
                         select_scope="field"):
    """Chay 1 cua so theo BAN THAO Overleaf 4/12: mot anchor moi cum o cung do
    phan giai thoi gian, chon MOT candidate cho CA TRUONG.

    search_names: danh sach baseline search test-time can chay them
    (bon_quantile, bon_sample, random_search, cem, turbo1, surrogate_cem).

    Tra (results, greedy, pool, sel_field); field shape (n_units, F).
    """
    vars_ = cfg["vars"]
    n_units = hist_w[vars_[0]].shape[0]
    n_clusters = len(members)
    F = cfg["prediction_steps"]
    t_start = time.time()
    _reset_peak_mem()

    # 1. Fine branch: |V| chuoi song song o do phan giai day du.
    # [SUA do thoi gian] Tach fine forward khoi anchor forward: truoc day mot
    # dong ho `t_bb` trum ca hai nen "backbone_s" gop ca hai loai goi.
    q_pool = {}
    levels = None
    t_bb = time.time()
    for v in vars_:
        Q, levels = adapter.quantiles([hist_w[v][i] for i in range(n_units)], F)
        q_pool[v] = Q
    _sync()
    fine_s = time.time() - t_bb
    # 2. Coarse branch: MOT anchor moi cum, cung do phan giai F.
    t_anc = time.time()
    anchors = build_cluster_anchors(adapter, hist_w, labels, n_clusters, F)
    _sync()
    anchor_s = time.time() - t_anc
    backbone_s = fine_s + anchor_s

    u = tc.copula_u(n_samples - 1, F, rng)
    pool = tc.build_pool_from_quantiles(q_pool, levels, n_samples, rng, u_shared=u)

    # 3. Physics pre-filter o thang o + verifier field-level.
    t_ver = time.time()
    e_phys = np.array([node_physics_score(pool, alpha_by_unit, cfg, j)
                       for j in range(n_samples)])
    hist_rough = {v: tc.normalized_dirichlet(
        tc.within_cluster_residual(hist_w[v], labels, n_clusters), W)
        for v in vars_}
    variants = (tc.CUMULATIVE_VARIANTS if ablation == "cumulative"
                else tc.LEAVE_ONE_OUT_VARIANTS)
    if select_scope == "unit":
        # [MOI] Chon RIENG tung o: nang luong va pre-filter tinh theo o, nhu
        # kernel era5_arch_hydro:396-450.
        e_phys_unit = physics_per_unit(pool, alpha_by_unit, cfg)
        en = tc.compute_energies_per_unit(pool, anchors, e_phys_unit, labels,
                                          n_clusters, hist_w, vars_, kernel_fine, W,
                                          freq_mode=freq_mode,
                                          relative=(score_norm == "rel"))
        sel = tc.select_per_unit(en, k_physics, n_samples, variants=variants,
                                 weights=weights,
                                 pool_for_oracle=pool if do_oracle else None,
                                 gt={v: gt_w[v] for v in vars_} if do_oracle else None,
                                 score_norm=score_norm, rng=rng)
    else:
        en = tc.compute_energies_cluster(pool, anchors, e_phys, labels, n_clusters,
                                         hist_rough, vars_, kernel_fine, W, weights,
                                         freq_mode=freq_mode,
                                         relative=(score_norm == "rel"))
        sel = tc.select_indices(en, k_physics, n_samples, weights=weights,
                                pool_for_oracle=pool if do_oracle else None,
                                gt={v: gt_w[v] for v in vars_} if do_oracle else None,
                                score_norm=score_norm)
        sel.update(tc.select_variants(en, n_candidates=n_samples, k_physics=k_physics,
                                      variants=variants, rng=rng,
                                      score_norm=score_norm))
    if dump_energies:
        med = int(n_samples - 1)
        print(f"[energies] scope={select_scope} N={n_samples} K={k_physics} "
              f"median_idx={med} score_norm={score_norm} (median = greedy)")
        if select_scope == "unit":
            for nm, arr in (("e_phys", en.e_phys), ("e_trend", en.e_trend),
                            ("e_freq", en.e_freq), ("e_spatial", en.e_spatial)):
                a = np.asarray(arr, dtype=np.float64)          # (V, N)
                am = np.argmin(a, axis=1)
                print(f"  {nm:9s} argmin==median o {int(np.sum(am == med))}"
                      f"/{a.shape[0]} | min={a.min():.6g} max={a.max():.6g}")
            for m, j in sel.items():
                jj = np.asarray(j)
                print(f"  {m:18s} chon median o {int(np.sum(jj == med))}/{jj.size}"
                      f" | so candidate khac nhau: {len(np.unique(jj))}")
            # [MOI] Verifier co skill khong? Tuong quan giua tung so hang va
            # MSE that theo TUNG O. Diem thap phai di voi sai so thap -> tuong
            # quan DUONG la tot. Neu ~0 hoac am thi doi trong so vo nghia.
            from scipy.stats import spearmanr  # noqa: PLC0415

            mse_u = np.zeros((n_units, n_samples))
            for v in vars_:
                mse_u += np.mean((np.asarray(pool[v], dtype=np.float64)
                                  - np.asarray(gt_w[v], dtype=np.float64)[:, None, :]
                                  ) ** 2, axis=2)
            comp = (weights.trend * en.e_trend + weights.freq * en.e_freq
                    + weights.spatial * en.e_spatial)
            for nm, arr in (("e_phys", en.e_phys), ("e_trend", en.e_trend),
                            ("e_freq", en.e_freq), ("e_spatial", en.e_spatial),
                            ("composite", comp)):
                a = np.asarray(arr, dtype=np.float64)
                cs = []
                for i in range(n_units):
                    if a[i].std() > 0 and mse_u[i].std() > 0:
                        cs.append(float(spearmanr(a[i], mse_u[i]).statistic))
                cs = np.asarray(cs)
                print(f"  corr({nm:9s}, MSE that) tung o: mean={np.nanmean(cs):+.4f}"
                      f" median={np.nanmedian(cs):+.4f}"
                      f" | so o co corr<0 (diem thap di voi loi cao): "
                      f"{int(np.sum(cs < 0))}/{cs.size}")
        else:
            for nm, arr in (("e_phys", en.e_phys), ("e_trend", en.e_trend),
                            ("e_freq", en.e_freq), ("e_spatial", en.e_spatial)):
                a = np.asarray(arr, dtype=np.float64)
                print(f"  {nm:9s} argmin={int(np.argmin(a)):3d} "
                      f"min={a.min():.6g} max={a.max():.6g} "
                      f"at_median={a[med]:.6g} ratio_max_min="
                      f"{(a.max() / (abs(a.min()) + 1e-30)):.4g}")
            print(f"  selected={{"
                  + ", ".join(f"{m}: {int(j)}" for m, j in sel.items()) + "}")

    # [SUA do thoi gian] Dong ho verifier dung TRUOC khoi search. Truoc day no
    # chay tiep qua khoi search nen "verifier_s" cong ca thoi gian CEM/TuRBO.
    _sync()
    verifier_s = time.time() - t_ver

    # 4. Baseline search test-time (tuy chon): cung pool, cung budget N.
    t_search = time.time()
    extra = {}
    search_info = {}
    if search_names:
        e_raw = (weights.trend * en.e_trend + weights.freq * en.e_freq
                 + weights.spatial * en.e_spatial)
        greedy_field = {v: pool[v][:, n_samples - 1, :].astype(np.float64)
                        for v in vars_}
        phys_scale = float(np.median(e_phys)) if len(e_phys) else 1.0
        per_item_s = {}
        if "bon_quantile" in search_names:
            # Best-of-N (quantile): argmin E tren TOAN pool, khong pre-filter.
            t_one = time.time()
            extra["bon_quantile"] = {
                v: pool[v][:, int(np.argmin(e_raw)), :].copy() for v in vars_}
            _sync()
            per_item_s["bon_quantile"] = float(time.time() - t_one)
            search_info["bon_quantile"] = {"n_queries": int(n_samples),
                                           "elapsed_s": per_item_s["bon_quantile"]}
        if "bon_sample" in search_names:
            # Best-of-N (sample): pool thu hai voi u doc lap tung don vi (khong
            # dung kich ban chung giua cac don vi nhu pool quantile).
            t_one = time.time()
            pool_s = tc.build_pool_from_quantiles(q_pool, levels, n_samples, rng)
            en_s = tc.compute_energies_cluster(pool_s, anchors, e_phys, labels,
                                               n_clusters, hist_rough, vars_,
                                               kernel_fine, W, weights,
                                               freq_mode=freq_mode)
            e_s = (weights.trend * en_s.e_trend + weights.freq * en_s.e_freq
                   + weights.spatial * en_s.e_spatial)
            extra["bon_sample"] = {
                v: pool_s[v][:, int(np.argmin(e_s)), :].copy() for v in vars_}
            _sync()
            per_item_s["bon_sample"] = float(time.time() - t_one)
            search_info["bon_sample"] = {"n_queries": int(n_samples),
                                         "elapsed_s": per_item_s["bon_sample"]}
        for nm in search_names:
            if nm not in tc.SEARCH_REGISTRY:
                continue
            # [MOI] Do rieng tung baseline: truoc day chi co MOT dong ho boc ca
            # vong lap nen khong tach duoc chi phi CEM / TuRBO / random.
            t_one = time.time()
            field, info = run_search_baseline(
                nm, greedy_field, hist_w, anchors, labels, n_clusters, hist_rough,
                vars_, kernel_fine, W, weights, cfg, alpha_by_unit, n_samples, rng,
                n_basis, bound_scale, phys_weight, phys_scale, freq_mode)
            _sync()
            per_item_s[nm] = float(time.time() - t_one)
            info = dict(info or {})
            info["elapsed_s"] = per_item_s[nm]
            extra[nm] = {v: field[v].astype(np.float32) for v in vars_}
            search_info[nm] = info
    else:
        per_item_s = {}
    _sync()
    search_s = time.time() - t_search

    # [MOI] Chi phi quy cho TUNG PHUONG PHAP, kieu DEFT Table 9 / LAFP Table 3.
    # Moi hang Best-of-N (bon_physics, trend, frequency, spatial, full, wo_*,
    # oracle, random_selection) dung CHUNG mot lan forward + MOT lan tinh nang
    # luong, nen chi phi cua chung bang nhau; chi cac baseline search co vong
    # lap rieng moi khac. Don vi: giay cho MOT cua so, tuc ca |V| node.
    shared_bon_s = float(fine_s + anchor_s + verifier_s)
    per_method_s = {"greedy": float(fine_s)}
    for m in sel:
        if m != "greedy":
            per_method_s[m] = shared_bon_s
    for nm, el in per_item_s.items():
        per_method_s[nm] = float(fine_s + anchor_s + el)

    if select_scope == "unit":
        # Moi o lay candidate rieng: pool[v][i, j_i, :] -> (V, F)
        rows = np.arange(n_units)
        results = {m: {v: pool[v][rows, np.asarray(j, dtype=int), :].copy()
                       for v in vars_} for m, j in sel.items()}
    else:
        results = {m: {v: pool[v][:, j, :].copy() for v in vars_}
                   for m, j in sel.items()}
    results.update(extra)
    greedy = {v: pool[v][:, n_samples - 1, :].copy() for v in vars_}
    sel_field = {m: {v: results[m][v].astype(np.float32) for v in vars_}
                 for m in list(results)}
    sel_field["greedy"] = {v: greedy[v].astype(np.float32) for v in vars_}
    _sync()
    peak_gpu_mb, peak_cpu_mb = _peak_mem_mb()
    results["__timing__"] = {
        "backbone_s": float(backbone_s),
        "fine_s": float(fine_s),
        "anchor_s": float(anchor_s),
        "verifier_s": float(verifier_s),
        "search_s": float(search_s),
        "total_s": float(time.time() - t_start),
        "n_units": int(n_units),
        "verifier_s_per_sample": float(verifier_s / max(1, n_units)),
        "backbone_s_per_sample": float(backbone_s / max(1, n_units)),
        "fine_s_per_sample": float(fine_s / max(1, n_units)),
        "anchor_s_per_sample": float(anchor_s / max(1, n_units)),
        "search_s_per_sample": float(search_s / max(1, n_units)),
        "peak_gpu_mb": peak_gpu_mb,
        "peak_cpu_mb": peak_cpu_mb,
        "per_method_s": per_method_s,
        "shared_bon_s": shared_bon_s,
        "timing_note": "fine_s = forward fine branch; anchor_s = forward C cum; "
                       "verifier_s = physics + cham diem + chon (KHONG gom search); "
                       "search_s = rieng baseline search; moi so deu da sync CUDA. "
                       "per_method_s = giay cho MOT cua so quy cho tung phuong phap "
                       "(kieu DEFT Table 9): greedy = fine_s; moi hang Best-of-N = "
                       "fine_s + anchor_s + verifier_s (dung chung mot lan tinh); "
                       "baseline search = fine_s + anchor_s + elapsed_s cua no.",
    }
    if search_info:
        results["__search_info__"] = search_info
    return results, greedy, pool, sel_field


def _budget_B_for(method: str, n_candidates: int, n_clusters: int,
                  n_units: int) -> float:
    """Eq. (budget) theo TUNG hang, khong dung chung mot gia tri cho moi hang.

    - "greedy" (zero-shot): khong candidate, khong anchor -> B = 1.
    - "bon_physics" (Best-of-N + physics): N candidate, khong anchor -> B = N.
    - moi hang con lai deu toi uu E nen co dung anchor -> B = N + C/|V|.
    """
    if method == "greedy":
        return 1.0
    if method == "bon_physics":
        return float(n_candidates)
    return tc.budget_B(n_candidates, n_clusters, n_units)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backbone", required=True, choices=list(BACKBONE_REGISTRY))
    p.add_argument("--dataset", required=True, choices=list(DATASET_CFG))
    p.add_argument("--data-root", default=".")
    p.add_argument("--out-dir", default=".")
    p.add_argument("--n-samples", type=int, default=20)
    p.add_argument("--history", type=int, default=None,
                   help="so buoc lich su L_H (vd --history 48); None = theo DATASET_CFG")
    p.add_argument("--prediction", type=int, default=None,
                   help="so buoc du bao L_F (vd --prediction 24); None = theo DATASET_CFG")
    p.add_argument("--score-norm", default="none", choices=["none", "z", "rel"],
                   help="cach gop 3 so hang verifier: 'none' = gia tri tho, khop Eq. "
                        "(composite) cua ban thao 4/12; 'rel' = chia V_trend/V_freq "
                        "cho thang lay tu anchor (V_spat da tuong doi tu truoc) nen "
                        "ca ba cung khong thu nguyen va lambda=1:1:1 moi co nghia, "
                        "diem van la ham co dinh cua mot candidate nen dung duoc cho "
                        "search; 'z' = z-chuan hoa trong pool (KHONG dung duoc cho "
                        "search)")
    p.add_argument("--dump-energies", action="store_true",
                   help="in e_trend/e_freq/e_spatial: argmin tung so hang, min/max, "
                        "gia tri tai candidate median, va chi so candidate duoc chon. "
                        "Dung de chan doan vi sao cac hang lua chon trung nhau.")
    p.add_argument("--select-scope", default="field", choices=["field", "unit"],
                   help="pham vi chon candidate: 'field' = MOT candidate cho ca "
                        "truong (thiet ke run_main hien tai); 'unit' = chon RIENG "
                        "cho tung o, nhu kernel era5_arch_hydro:396-450 va nhu dinh "
                        "nghia 'candidate = du bao tai mot vi tri' trong ban thao. "
                        "Che do 'unit' bo qua search baseline (chung la field-level).")
    p.add_argument("--freq-mode", default="mag4", choices=list(tc.FREQ_MODES),
                   help="dang cua so hang V_freq: 'mag4' = MSE magnitude cua 4 he so "
                        "rFFT dau (bo pha, dang da chay); 'fredf' = |rFFT(a)-rFFT(b)| "
                        "trung binh toan pho (giu pha, dung dang loss cua FreDF). "
                        "Xem ttc_core.fft_lowfreq_dist.")
    p.add_argument("--search-baselines", default="",
                   help="baseline search test-time, cach nhau bang dau phay, chon trong "
                        "random_search,cem,turbo1,surrogate_cem (rong = khong chay)")
    p.add_argument("--search-basis", type=int, default=3,
                   help="so ham co so thoi gian (DCT-I) cua khong gian search")
    p.add_argument("--search-bound-scale", type=float, default=0.3,
                   help="bien do edit = scale * std lich su cua tung bien")
    p.add_argument("--search-phys-weight", type=float, default=1.0,
                   help="trong so so hang physics trong objective cua search "
                        "(0 = chi dung composite verifier)")
    # [SUA 2026-10-21b] --n-coarse va --downsample KHONG CON DUNG: ban thao Overleaf
    # moi nhat chi co MOT anchor moi cum, va khong ha mau thoi gian (anchor cung do
    # phan giai F voi candidate). Giu lai de khong pha vo lenh cu trong
    # run_experiments.sh / notebook.
    p.add_argument("--n-coarse", type=int, default=5,
                   help="(khong con dung) truoc day la so anchor mau cho moi cum")
    p.add_argument("--k-physics", type=int, default=10,
                   help="PRE-FILTER: giu top-K candidate thoa vat ly nhat (quyet dinh 3)")
    p.add_argument("--kernel-fine", type=int, default=7)
    p.add_argument("--downsample", type=int, default=4,
                   help="(khong con dung) truoc day la he so ha mau thoi gian cua anchor")
    p.add_argument("--n-clusters", type=int, default=None)
    p.add_argument("--k-neighbors", type=int, default=None)
    p.add_argument("--n-windows", type=int, default=None)
    p.add_argument("--max-units", type=int, default=None,
                   help="gioi han so don vi lay mau (rai deu), dung de chay thu nhanh")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--w-trend", type=float, default=1.0)
    p.add_argument("--w-freq", type=float, default=1.0)
    p.add_argument("--w-spatial", type=float, default=1.0)
    p.add_argument("--tag", default=None, help="hau to ten file output")
    p.add_argument("--ablation", default="leave_one_out",
                   choices=["leave_one_out", "cumulative"],
                   help="kieu bang ablation: leave_one_out (tab:ablation_verifier) "
                        "hoac cumulative (bang kien truc)")
    p.add_argument("--cluster-method", default="spectral",
                   choices=["spectral", "kmeans", "knn", "physiographic"],
                   help="cach gom cum (bang clustering)")
    args = p.parse_args(argv)

    cfg = dict(DATASET_CFG[args.dataset])
    for key, val in (("n_clusters", args.n_clusters), ("k_neighbors", args.k_neighbors),
                     ("n_windows", args.n_windows),
                     ("history_steps", args.history),
                     ("prediction_steps", args.prediction)):
        if val is not None:
            cfg[key] = val
    search_names = [s.strip() for s in str(args.search_baselines).split(",")
                    if s.strip()]
    unknown = [s for s in search_names
               if s not in tc.SEARCH_REGISTRY and s not in ("bon_quantile", "bon_sample")]
    if unknown:
        raise SystemExit(f"--search-baselines khong ho tro: {unknown}")
    if args.select_scope == "unit" and search_names:
        print("!!! CANH BAO: --select-scope unit chon theo tung o, con search "
              "baseline (random_search/cem/turbo1) sinh MOT truong cho ca luoi. "
              "Hai loai nay khong so sanh truc tiep duoc; cot search chi de tham "
              "chieu.")
    if args.select_scope == "unit" and args.score_norm == "z":
        print("!!! CANH BAO: score_norm='z' chuan hoa trong pool va khong dung "
              "duoc voi search; voi che do unit thi z tinh rieng tung o.")

    os.makedirs(args.out_dir, exist_ok=True)
    weights = tc.VerifierWeights(args.w_trend, args.w_freq, args.w_spatial)

    print(f"=== {args.backbone} x {args.dataset} ===")
    print(f"checkpoint : {BACKBONE_REGISTRY[args.backbone]['checkpoint']}")
    print(f"api        : {BACKBONE_REGISTRY[args.backbone]['api']}")
    print(f"vars       : {cfg['vars']}  physics={cfg['physics']}")
    print(f"L_H={cfg['history_steps']} L_F={cfg['prediction_steps']} "
          f"C={cfg['n_clusters']} k={cfg['k_neighbors']} N={args.n_samples} "
          f"K={args.k_physics} kappa={args.kernel_fine} score_norm={args.score_norm} "
          f"freq_mode={args.freq_mode}")
    if search_names:
        print(f"search     : {search_names} (basis={args.search_basis}, "
              f"bound_scale={args.search_bound_scale}, "
              f"phys_weight={args.search_phys_weight})")
    # Quyet dinh 6 (2026-10-21): GIU pre-filter. Neu K >= N thi pre-filter thanh
    # vo nghia (giu het) -> canh bao ro, vi lam vay la vo hieu hoa lua chon cua
    # chu du an va khong con khop mo ta trong ban thao.
    if args.k_physics >= args.n_samples:
        print(f"[CANH BAO] k_physics={args.k_physics} >= n_samples={args.n_samples} "
              f"=> pre-filter BI VO HIEU (giu toan bo pool). Quyet dinh 6 la GIU "
              f"pre-filter; chi dat K=N khi co y do ro rang (vi du chay doi chung).")
    print(f"pre-filter : K={args.k_physics} / N={args.n_samples} "
          f"(quyet dinh 6: giu pre-filter)")
    # [COMMENTED 2026-10-21b] Canh bao n_coarse khong con y nghia: ban thao Overleaf
    # moi nhat chi co MOT anchor moi cum, khong sampling N_C anchor.
    # if args.n_coarse >= args.n_samples:
    #     print(f"[CANH BAO] n_coarse={args.n_coarse} >= n_samples={args.n_samples}; "
    #           f"coarse anchors khong con la ban 'tho' nua.")

    t0 = time.time()
    if args.dataset == "era5":
        hist, gt, lat, lon, starts, val_hist, grid_shape = load_era5(
            args.data_root, cfg, args.max_units)
    else:
        hist, gt, lat, lon, starts, val_hist, grid_shape = load_weather5k(
            args.data_root, cfg, args.max_units)
    # s^2_{v,j} cho Eq. (nmse): tinh MOT LAN tren tap validation, dung chung cho
    # moi backbone va moi phuong phap. lat_w = alpha(h) cho RMSE/MAE trong so vi do.
    var_by_var = tc.node_variance_by_var(val_hist)
    lat_w = tc.latitude_weights(lat)

    n_units = len(lat)
    # Guard PHAI chay TRUOC clustering: so cum khong the lon hon so don vi
    # (stride lon lam giam so don vi, va spectral clustering se raise).
    if cfg["n_clusters"] > n_units:
        print(f"[canh bao] n_clusters={cfg['n_clusters']} > n_units={n_units}; "
              f"giam n_clusters xuong {max(2, n_units // 4)}.")
        cfg["n_clusters"] = max(2, n_units // 4)
    if cfg["k_neighbors"] >= n_units:
        print(f"[canh bao] k_neighbors={cfg['k_neighbors']} >= n_units={n_units}; "
              f"giam xuong {max(1, n_units - 1)}.")
        cfg["k_neighbors"] = max(1, n_units - 1)
    print(f"units={n_units} windows={len(starts)} clusters={cfg['n_clusters']} "
          f"k={cfg['k_neighbors']}")

    labels, members, W = cluster_units(lat, lon, cfg["n_clusters"],
                                      cfg["k_neighbors"], args.cluster_method,
                                      args.dataset)
    if args.dataset == "era5":
        # alpha khong dung cho hydrostatic
        alpha_by_unit = np.zeros(len(lat))
    else:
        alpha_by_unit = np.array([
            tc.fit_alpha(val_hist["SLP"][i], val_hist["WND_RATE"][i])
            for i in range(len(lat))
        ])

    adapter = get_adapter(args.backbone, context_len=cfg["history_steps"])
    print("loading backbone...")
    adapter.load()
    print("loaded:", adapter.meta())

    per_seed = {}
    timing_per_seed = {}
    moran_seed = {}
    phys_seed = {}
    # Metric bo sung cua ban thao 4/12 (Eq. nmse + MAE/RMSE trong so vi do).
    # Cac accumulator nay luu RIENG TUNG BIEN (dict var -> gia tri), ban gop qua
    # bien duoc suy ra tu chung khi ghi output.
    nmse_seed = {}
    nmse_var_seed = {}
    mae_seed = {}
    rmse_seed = {}
    search_info_seed = {}
    # Cac hang = 5 hang bang main + cac hang ablation cua kieu dang chon.
    variants = (tc.CUMULATIVE_VARIANTS if args.ablation == "cumulative"
                else tc.LEAVE_ONE_OUT_VARIANTS)
    vnames = [n for n, _w, _f in variants]
    rows = [m for m in tc.SELECTION_METHODS if m != "greedy"]
    rows += [n for n in vnames if n not in rows] + ["random_selection"]
    rows += [nm for nm in search_names if nm not in rows]

    # [MOI] So node that, dung de quy chi phi tung phuong phap ra giay/node
    # (kieu "seconds per series" cua DEFT Table 9).
    n_units_all = int(hist[cfg["vars"][0]].shape[1])

    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        # `greedy` phai nam trong acc: no duoc ghi rieng (khong qua verifier) va
        # cung duoc dua vao per_seed/summary nhu moi hang khac.
        acc = {m: {v: [] for v in cfg["vars"]} for m in ["greedy"] + rows}
        nmse_acc = {m: [] for m in ["greedy"] + rows}
        nmse_var_acc = {m: {v: [] for v in cfg["vars"]} for m in ["greedy"] + rows}
        mae_acc = {m: {v: [] for v in cfg["vars"]} for m in ["greedy"] + rows}
        rmse_acc = {m: {v: [] for v in cfg["vars"]} for m in ["greedy"] + rows}
        moran_acc = {m: [] for m in ["greedy"] + rows}
        phys_acc = {m: [] for m in ["greedy"] + rows}
        tacc = []
        for wi, s in enumerate(starts):
            hist_w = {v: hist[v][wi] for v in cfg["vars"]}
            gt_w = {v: gt[v][wi] for v in cfg["vars"]}
            bg_hist = ({v: val_hist[v] for v in cfg["vars"]}
                       if val_hist is not None
                       else {v: hist_w[v] for v in cfg["vars"]})
            # [COMMENTED 2026-10-21] Duong cu (per-unit) lech ban thao; ca ham
            # run_one_window da duoc comment o tren. Duoi day la duong ban thao.
            # res, greedy, pool, sel_field = run_one_window(
            #     adapter, hist_w, gt_w, None, cfg, members, labels,
            #     alpha_by_unit, bg_hist, args.n_samples, args.n_coarse,
            #     args.k_physics, args.kernel_fine, args.downsample, weights,
            #     rng, seed, lat, lon, do_oracle=True, ablation=args.ablation)
            # [SUA 2026-10-21b] bo args.n_coarse va args.downsample: ban thao moi
            # nhat khong con anchor sampling va khong ha mau thoi gian.
            res, greedy, pool, sel_field = run_one_window_paper(
                adapter, hist_w, gt_w, cfg, members, labels,
                alpha_by_unit, args.n_samples,
                args.k_physics, args.kernel_fine, weights,
                rng, W, do_oracle=True, ablation=args.ablation,
                score_norm=args.score_norm, search_names=search_names,
                n_basis=args.search_basis, bound_scale=args.search_bound_scale,
                phys_weight=args.search_phys_weight, freq_mode=args.freq_mode,
                dump_energies=args.dump_energies, select_scope=args.select_scope)
            tacc.append(res.pop("__timing__", {}))
            search_info = res.pop("__search_info__", {})

            # Moran's I (nhat quan khong gian) + |residual| physics, moi hang.
            # W la do thi kNN tren toa do (luoi hoac tram), S0 = tong trong so.
            S0_g = float(W.sum())
            for m in ["greedy"] + rows:
                fld = sel_field.get(m)
                if fld is None:
                    continue
                vals = []
                for v in cfg["vars"]:
                    f2d = np.asarray(fld[v], float)      # (n_units, F)
                    vals.append(tc.field_moran(f2d, W, S0_g))
                moran_acc[m].append(float(np.mean(vals)))
                if cfg["physics"] == "hydrostatic":
                    rr = tc.hydrostatic_residual(fld["z500"], fld["z1000"], fld["t850"])
                    phys_acc[m].append(float(np.mean(np.abs(rr))))
            # Metric cua ban thao 4/12: nMSE (Eq. nmse, chuan hoa tung o/bien
            # TRUOC khi gop) + MAE/RMSE trong so vi do. LUU RIENG TUNG BIEN;
            # ban gop qua bien duoc suy ra tu chung khi ghi output (bang main
            # dung ban gop, phu luc per-variable dung ban tach).
            for m in ["greedy"] + rows:
                pred = {v: (greedy[v] if m == "greedy" else res[m][v])
                        for v in cfg["vars"]} if (m == "greedy" or m in res) else None
                if pred is None:
                    continue
                nv = tc.nmse_per_var(pred, gt_w, var_by_var)
                nmse_acc[m].append(float(np.mean(list(nv.values()))))
                for v in cfg["vars"]:
                    nmse_var_acc[m][v].append(float(nv[v]))
                    mae_acc[m][v].append(tc.mae(pred[v], gt_w[v], lat_w))
                    rmse_acc[m][v].append(tc.rmse(pred[v], gt_w[v], lat_w))
            for v in cfg["vars"]:
                g = gt_w[v]
                acc["greedy"][v].append(float(np.mean((greedy[v] - g) ** 2)))
                for m in rows:
                    if m in res:
                        acc[m][v].append(float(np.mean((res[m][v] - g) ** 2)))
            print(f"  seed{seed} window {wi + 1}/{len(starts)} "
                  f"({time.time() - t0:.0f}s)")
        per_seed[seed] = {m: {v: float(np.mean(acc[m][v])) if acc[m][v] else None
                              for v in cfg["vars"]}
                          for m in ["greedy"] + rows}
        moran_seed[seed] = {m: (float(np.mean(moran_acc[m])) if moran_acc[m] else None)
                            for m in ["greedy"] + rows}
        phys_seed[seed] = {m: (float(np.mean(phys_acc[m])) if phys_acc[m] else None)
                           for m in ["greedy"] + rows}
        nmse_seed[seed] = {m: (float(np.mean(nmse_acc[m])) if nmse_acc[m] else None)
                           for m in ["greedy"] + rows}
        nmse_var_seed[seed] = {
            m: {v: (float(np.mean(nmse_var_acc[m][v])) if nmse_var_acc[m][v] else None)
                for v in cfg["vars"]}
            for m in ["greedy"] + rows}
        mae_seed[seed] = {
            m: {v: (float(np.mean(mae_acc[m][v])) if mae_acc[m][v] else None)
                for v in cfg["vars"]}
            for m in ["greedy"] + rows}
        rmse_seed[seed] = {
            m: {v: (float(np.mean(rmse_acc[m][v])) if rmse_acc[m][v] else None)
                for v in cfg["vars"]}
            for m in ["greedy"] + rows}
        search_info_seed[seed] = search_info
        # latency: trung binh qua cac cua so (moi cua so do 1 lan).
        # LUU Y: cua so dau tien gom ca khoi tao CUDA context nen thuong cao hon;
        # `per_window` giu nguyen tung cua so de nhin thay warm-up.
        timing_per_seed[seed] = {
            k: (float(np.mean([t[k] for t in tacc if t.get(k) is not None]))
                if any(t.get(k) is not None for t in tacc) else None)
            for k in ("backbone_s", "fine_s", "anchor_s", "verifier_s", "search_s",
                      "total_s", "verifier_s_per_sample", "backbone_s_per_sample",
                      "fine_s_per_sample", "anchor_s_per_sample",
                      "search_s_per_sample", "peak_gpu_mb", "peak_cpu_mb")
        }
        timing_per_seed[seed]["per_window_total_s"] = [
            float(t.get("total_s", float("nan"))) for t in tacc]
        timing_per_seed[seed]["per_window_fine_s"] = [
            float(t.get("fine_s", float("nan"))) for t in tacc]
        # [MOI] Chi phi tung phuong phap, trung binh qua cua so.
        _pm_keys = sorted({m for t in tacc for m in t.get("per_method_s", {})})
        timing_per_seed[seed]["per_method_s"] = {
            m: float(np.mean([t["per_method_s"][m] for t in tacc
                              if m in t.get("per_method_s", {})]))
            for m in _pm_keys}
        timing_per_seed[seed]["per_method_per_node_s"] = {
            m: v / max(1, n_units_all)
            for m, v in timing_per_seed[seed]["per_method_s"].items()}

    # ---- tong hop mean/std qua seed ----
    methods = ["greedy"] + rows
    summary = {}
    for m in methods:
        summary[m] = {}
        for v in cfg["vars"]:
            vals = [per_seed[s][m][v] for s in args.seeds
                    if per_seed[s][m][v] is not None]
            summary[m][v] = (float(np.mean(vals)) if vals else None,
                             float(np.std(vals)) if vals else None)

    def _seed_mean(store, m):
        vals = [store[s][m] for s in args.seeds if store[s][m] is not None]
        return float(np.mean(vals)) if vals else None

    def _seed_std(store, m):
        vals = [store[s][m] for s in args.seeds if store[s][m] is not None]
        return float(np.std(vals)) if vals else None

    def _seed_mean_var(store, m, v):
        vals = [store[s][m][v] for s in args.seeds if store[s][m][v] is not None]
        return float(np.mean(vals)) if vals else None

    def _seed_std_var(store, m, v):
        vals = [store[s][m][v] for s in args.seeds if store[s][m][v] is not None]
        return float(np.std(vals)) if vals else None

    def _avg_var(store, m):
        """Trung binh qua cac bien cua ban per-variable (dung cho bang gop)."""
        vals = [store[m][v] for v in cfg["vars"] if store[m][v] is not None]
        return float(np.mean(vals)) if vals else None

    # Ban per-variable (phu luc + bang search strategies can MAE/RMSE tung bien)
    # va ban gop qua bien (bang main + bang backbone).
    nmse_pv = {m: {v: _seed_mean_var(nmse_var_seed, m, v) for v in cfg["vars"]}
               for m in methods}
    nmse_pv_std = {m: {v: _seed_std_var(nmse_var_seed, m, v) for v in cfg["vars"]}
                   for m in methods}
    mae_pv = {m: {v: _seed_mean_var(mae_seed, m, v) for v in cfg["vars"]}
              for m in methods}
    mae_pv_std = {m: {v: _seed_std_var(mae_seed, m, v) for v in cfg["vars"]}
                  for m in methods}
    rmse_pv = {m: {v: _seed_mean_var(rmse_seed, m, v) for v in cfg["vars"]}
               for m in methods}
    rmse_pv_std = {m: {v: _seed_std_var(rmse_seed, m, v) for v in cfg["vars"]}
                   for m in methods}

    meta = adapter.meta()
    out = {
        "config": {
            **meta,
            "dataset": args.dataset,
            "vars": cfg["vars"],
            "physics": cfg["physics"],
            "n_samples": args.n_samples,
            "n_coarse": args.n_coarse,          # khong con dung (giu de doi chieu log cu)
            "n_coarse_used": False,
            "downsample": args.downsample,      # khong con dung
            "downsample_used": False,
            "anchor_mode": "one_median_per_cluster_full_resolution",
            "selection_scope": "field",
            "k_physics": args.k_physics,
            "physics_role": "pre_filter",
            "score_norm": args.score_norm,
            "n_levels": len(DEFAULT_LEVELS),
            "levels": DEFAULT_LEVELS,
            "history_steps": cfg["history_steps"],
            "prediction_steps": cfg["prediction_steps"],
            "n_clusters": cfg["n_clusters"],
            "k_neighbors": cfg["k_neighbors"],
            "n_windows": len(starts),
            "max_units": args.max_units,
            "seeds": args.seeds,
            "weights": weights.as_dict(),
            "search_baselines": search_names,
            "search_basis": args.search_basis,
            "search_bound_scale": args.search_bound_scale,
            "search_phys_weight": args.search_phys_weight,
            "sigma_source": "TODO (xem DESIGN muc 11 Q3)",
        },
        "mse_per_var": {m: {v: summary[m][v][0] for v in cfg["vars"]}
                        for m in methods},
        "mse_std_per_var": {m: {v: summary[m][v][1] for v in cfg["vars"]}
                            for m in methods},
        # --- metric cua ban thao 4/12: nMSE (Eq. nmse) + MAE/RMSE + budget B ---
        "nmse": {m: _seed_mean(nmse_seed, m) for m in methods},
        "nmse_std": {m: _seed_std(nmse_seed, m) for m in methods},
        # Ban PER-VARIABLE (phu luc: z500/z1000/t850 hoac TMP/DEW/WND_RATE/SLP).
        "nmse_per_var": nmse_pv,
        "nmse_std_per_var": nmse_pv_std,
        "mae_per_var": mae_pv,
        "mae_std_per_var": mae_pv_std,
        "rmse_per_var": rmse_pv,
        "rmse_std_per_var": rmse_pv_std,
        # Ban GOP qua bien = trung binh cua ban per-variable (bang main/backbone).
        "mae": {m: _avg_var(mae_pv, m) for m in methods},
        "mae_std": {m: _avg_var(mae_pv_std, m) for m in methods},
        "rmse": {m: _avg_var(rmse_pv, m) for m in methods},
        "rmse_std": {m: _avg_var(rmse_pv_std, m) for m in methods},
        # [SUA ] B theo tung hang (xem _budget_B_for): greedy B=1,
        # bon_physics B=N, cac hang toi uu E B=N+C/|V|.
        "budget_B": {m: _budget_B_for(m, args.n_samples, cfg["n_clusters"], n_units)
                     for m in methods},
        "nmse_note": "Eq. (nmse): chia s^2_{v,j} (phuong sai lich su tren tap "
                     "validation) theo TUNG o va TUNG bien truoc khi lay trung binh",
        "search_info_per_seed": search_info_seed,
        "latency": {
            "per_seed": timing_per_seed,
            "verifier_s_per_sample_mean": float(np.mean(
                [timing_per_seed[s]["verifier_s_per_sample"] for s in args.seeds
                 if timing_per_seed[s]["verifier_s_per_sample"] is not None] or [float("nan")])),
            "backbone_s_per_sample_mean": float(np.mean(
                [timing_per_seed[s]["backbone_s_per_sample"] for s in args.seeds
                 if timing_per_seed[s]["backbone_s_per_sample"] is not None] or [float("nan")])),
            "fine_s_per_sample_mean": float(np.mean(
                [timing_per_seed[s]["fine_s_per_sample"] for s in args.seeds
                 if timing_per_seed[s]["fine_s_per_sample"] is not None] or [float("nan")])),
            "anchor_s_per_sample_mean": float(np.mean(
                [timing_per_seed[s]["anchor_s_per_sample"] for s in args.seeds
                 if timing_per_seed[s]["anchor_s_per_sample"] is not None] or [float("nan")])),
            "peak_gpu_mb_mean": float(np.mean(
                [timing_per_seed[s]["peak_gpu_mb"] for s in args.seeds
                 if timing_per_seed[s]["peak_gpu_mb"] is not None] or [float("nan")])),
            "peak_cpu_mb_mean": float(np.mean(
                [timing_per_seed[s]["peak_cpu_mb"] for s in args.seeds
                 if timing_per_seed[s]["peak_cpu_mb"] is not None] or [float("nan")])),
            # [MOI] Chi phi tung phuong phap (giay/cua so va giay/node), trung
            # binh qua seed. Day la so de dien bang latency kieu DEFT Table 9.
            "per_method_s_mean": {
                m: float(np.mean([timing_per_seed[s]["per_method_s"][m]
                                  for s in args.seeds
                                  if m in timing_per_seed[s].get("per_method_s", {})]))
                for m in sorted({m for s in args.seeds
                                 for m in timing_per_seed[s].get("per_method_s", {})})},
            "per_method_per_node_s_mean": {
                m: float(np.mean([timing_per_seed[s]["per_method_per_node_s"][m]
                                  for s in args.seeds
                                  if m in timing_per_seed[s].get(
                                      "per_method_per_node_s", {})]))
                for m in sorted({m for s in args.seeds
                                 for m in timing_per_seed[s].get(
                                     "per_method_per_node_s", {})})},
            "note": "fine_s = forward fine (|V| chuoi, hang so theo N voi quantile "
                    "head); anchor_s = forward C cum; verifier_s = physics + cham "
                    "diem + chon (KHONG gom search, tuyen tinh theo N); search_s = "
                    "rieng baseline search. Moi so deu sync CUDA truoc khi doc dong "
                    "ho. per_window_* cho thay cua so dau gom khoi tao CUDA context.",
        },
        "moran_I": {m: float(np.mean([moran_seed[s][m] for s in args.seeds
                                       if moran_seed[s][m] is not None]))
                    if any(moran_seed[s][m] is not None for s in args.seeds) else None
                    for m in methods},
        "moran_I_std": {m: float(np.std([moran_seed[s][m] for s in args.seeds
                                         if moran_seed[s][m] is not None]))
                        if any(moran_seed[s][m] is not None for s in args.seeds) else None
                        for m in methods},
        "phys_residual_abs_mean": {m: float(np.mean([phys_seed[s][m] for s in args.seeds
                                                     if phys_seed[s][m] is not None]))
                                   if any(phys_seed[s][m] is not None for s in args.seeds) else None
                                   for m in methods},
        "ablation_mode": args.ablation,
        "cluster_method": args.cluster_method,
        "runtime_s": time.time() - t0,
    }
    tag = args.tag or f"{args.dataset}_{args.backbone}"
    jpath = os.path.join(args.out_dir, f"main_{tag}.json")
    with open(jpath, "w") as f:
        json.dump(out, f, indent=2)

    def _fmt_metric(x):
        return "" if x is None else f"{x:.6f}"

    cpath = os.path.join(args.out_dir, f"main_{tag}.csv")
    with open(cpath, "w") as f:
        f.write("method," + ",".join(f"{v}_mean,{v}_std" for v in cfg["vars"])
                + "," + ",".join(f"{v}_mae,{v}_rmse,{v}_nmse" for v in cfg["vars"])
                + ",nmse,nmse_std,mae,rmse,budget_B,moran_mean,phys_resid_mean\n")
        for m in methods:
            row = [m]
            for v in cfg["vars"]:
                mu, sd = summary[m][v]
                row += ["" if mu is None else f"{mu:.6f}",
                        "" if sd is None else f"{sd:.6f}"]
            for v in cfg["vars"]:
                row += [_fmt_metric(out["mae_per_var"][m][v]),
                        _fmt_metric(out["rmse_per_var"][m][v]),
                        _fmt_metric(out["nmse_per_var"][m][v])]
            row += [_fmt_metric(out["nmse"][m]), _fmt_metric(out["nmse_std"][m]),
                    _fmt_metric(out["mae"][m]), _fmt_metric(out["rmse"][m]),
                    f"{out['budget_B'][m]:.6f}"]
            mo = np.mean([moran_seed[s][m] for s in args.seeds
                          if moran_seed[s][m] is not None] or [float("nan")])
            ph = np.mean([phys_seed[s][m] for s in args.seeds
                          if phys_seed[s][m] is not None] or [float("nan")])
            row += [f"{mo:.4f}", f"{ph:.4f}"]
            f.write(",".join(row) + "\n")

    print(f"\n=== {args.dataset} | {args.backbone} | MSE (thap = tot) ===")
    hdr = f"{'method':22s} " + " ".join(f"{v:>14s}" for v in cfg["vars"])
    print(hdr)
    for m in methods:
        cells = []
        for v in cfg["vars"]:
            mu, sd = summary[m][v]
            cells.append(f"{'--':>14s}" if mu is None else f"{mu:>14.4f}")
        mo = np.mean([moran_seed[s][m] for s in args.seeds
                      if moran_seed[s][m] is not None] or [float("nan")])
        nm = out["nmse"][m]
        print(f"{m:22s} " + " ".join(cells)
              + (f"   nMSE={'--':>8s}" if nm is None else f"   nMSE={nm:8.4f}")
              + f"   moran={mo:7.4f}")
    print(f"\n=== {args.dataset} | {args.backbone} | RMSE tung bien (thap = tot) ===")
    print(f"{'method':22s} " + " ".join(f"{v:>14s}" for v in cfg["vars"]))
    for m in methods:
        cells = []
        for v in cfg["vars"]:
            r = out["rmse_per_var"][m][v]
            cells.append(f"{'--':>14s}" if r is None else f"{r:>14.4f}")
        print(f"{m:22s} " + " ".join(cells))
    lat = out["latency"]
    print("\n=== THOI GIAN CHAY (giay, trung binh qua cua so) ===")
    print(f"{'seed':>5s} {'fine_s':>10s} {'anchor_s':>10s} {'verifier_s':>11s} "
          f"{'search_s':>10s} {'total_s':>10s} {'peakGPU_MB':>11s} {'peakCPU_MB':>11s}")
    for s in args.seeds:
        t = timing_per_seed.get(s, {})
        def _f(k):
            v = t.get(k)
            return "--" if v is None else f"{v:.3f}"
        print(f"{s:>5d} {_f('fine_s'):>10s} {_f('anchor_s'):>10s} "
              f"{_f('verifier_s'):>11s} {_f('search_s'):>10s} {_f('total_s'):>10s} "
              f"{_f('peak_gpu_mb'):>11s} {_f('peak_cpu_mb'):>11s}")
    print(f"  per-sample (s/o): fine={lat['fine_s_per_sample_mean']:.6g} "
          f"anchor={lat['anchor_s_per_sample_mean']:.6g} "
          f"verifier={lat['verifier_s_per_sample_mean']:.6g}")
    for s in args.seeds:
        pw = timing_per_seed.get(s, {}).get("per_window_total_s")
        if pw:
            print(f"  seed{s} total_s tung cua so: "
                  + ", ".join(f"{x:.1f}" for x in pw)
                  + "   <- cua so dau gom khoi tao CUDA")
    pm = lat.get("per_method_s_mean") or {}
    if pm:
        print("\n=== CHI PHI TUNG PHUONG PHAP (giay/cua so, ca |V| node) ===")
        print(f"{'method':22s} {'s/window':>10s} {'s/node':>12s}")
        for m in sorted(pm, key=lambda x: pm[x]):
            pn = (lat.get("per_method_per_node_s_mean") or {}).get(m)
            print(f"{m:22s} {pm[m]:10.3f} "
                  f"{('--' if pn is None else f'{pn:.6f}'):>12s}")
    print(f"\nsaved: {jpath}\n       {cpath}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
