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
        "vars": ["TMP", "WND_RATE", "SLP"],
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
    return hist, gt, la, lo, starts, (n_lat, n_lon)


def load_weather5k(root, cfg, max_units=None):
    """Tra ve (hist_by_var, gt_by_var, lat, lon, starts, val_hist).

    hist[v] (W, S, H), gt[v] (W, S, F), val_hist[v] (S, H) de fit alpha (L_pw).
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

    val_hist = {v: val["data"][:, :, vix[v]][st_i][:, -H:] for v in cfg["vars"]}
    # Tram la diem roi rac -> khong co luoi 2D; Moran's I dung do thi kNN W.
    return hist, gt, lat, lon, starts, val_hist, None


# ---------------------------------------------------------------------------
# Vong lap chinh
# ---------------------------------------------------------------------------

def run_one_window(adapter, hist_w, gt_w, coarse_q_by_var, cfg, members, labels,
                   alpha_by_unit, bg_hist, n_samples, n_coarse, k_physics,
                   kernel_fine, downsample, weights, rng, seed, lat, lon,
                   do_oracle=True, ablation="leave_one_out"):
    """Chay 1 cua so: dung pool, cham diem, chon. Tra (results, greedy, pool, sel_field).

    ablation: "leave_one_out" (mac dinh, cho bang tab:ablation_verifier) hoac
    "cumulative" (cho bang kien truc). Ca hai dung CUNG pool + CUNG pre-filter.

    Tra them `timing` (giay) trong `results["__timing__"]`:
      - backbone_s: tong thoi gian goi backbone (forward + lay quantile)
      - verifier_s: thong gian cham diem + chon (search overhead)
      - total_s
    Do theo tung cua so, de bang budget bao duoc latency that.
    """
    vars_ = cfg["vars"]
    n_units = hist_w[vars_[0]].shape[0]
    F = cfg["prediction_steps"]
    t_start = time.time()

    # 1. quantile cho tung bien -> pool
    q_pool, q_coarse = {}, {}
    t_bb = time.time()
    for v in vars_:
        Q, levels = adapter.quantiles([hist_w[v][i] for i in range(n_units)], F)
        q_pool[v] = Q
        qc, _ = adapter.quantiles([hist_w[v][i][::downsample] for i in range(n_units)],
                                  max(1, F // downsample))
        q_coarse[v] = qc
    backbone_s = time.time() - t_bb

    u = tc.copula_u(n_samples - 1, F, rng)
    pool = tc.build_pool_from_quantiles(q_pool, levels, n_samples, rng, u_shared=u)
    uc = tc.copula_u(n_coarse - 1, max(1, F // downsample), rng)
    coarse = tc.build_pool_from_quantiles(q_coarse, levels, n_coarse, rng, u_shared=uc)

    # 2. nen du bao cum (median greedy) + muc lech lich su
    bg_fore, ref_dev = {}, {}
    for v in vars_:
        bg_fore[v] = np.zeros((len(members), F))
        for c, mem in enumerate(members):
            bg_fore[v][c] = np.median(np.median(pool[v][mem], axis=1), axis=0)
        rd = np.zeros(n_units)
        for c, mem in enumerate(members):
            bg_h = np.median(bg_hist[v][mem], axis=0)
            rd[mem] = np.mean(np.abs(bg_hist[v][mem] - bg_h[None]), axis=1)
        ref_dev[v] = rd

    # 3. cham diem + chon cho tung don vi
    # LUU Y: `greedy` (zero-shot) KHONG nam trong res. No la median cua pool
    # (candidate cuoi), khong qua verifier, nen phai duoc ghi rieng. Neu de
    # `greedy` trong res thi vong lap tong hop se ghi no HAI LAN (mot lan tu
    # `greedy`, mot lan tu `res`) -> so sai.
    methods = [m for m in tc.SELECTION_METHODS if m != "greedy"]
    variants = (tc.CUMULATIVE_VARIANTS if ablation == "cumulative"
                else tc.LEAVE_ONE_OUT_VARIANTS)
    variant_names = [n for n, _w, _f in variants]
    all_rows = methods + [n for n in variant_names if n not in methods] + ["random_selection"]
    results = {m: {v: np.zeros((n_units, F)) for v in vars_} for m in all_rows}
    greedy = {v: np.zeros((n_units, F)) for v in vars_}
    for v in vars_:
        greedy[v] = pool[v][:, -1]   # candidate cuoi = median = zero-shot

    # Luu truong da chon + chi so da chon de tinh Moran's I va physics residual.
    sel_field = {m: {v: np.zeros((n_units, F), np.float32) for v in vars_}
                 for m in list(results) + ["greedy"]}
    sel_idx = {m: np.zeros(n_units, dtype=int) for m in results}

    verifier_s = 0.0
    for i in range(n_units):
        pu = {v: pool[v][i] for v in vars_}
        cu = {v: coarse[v][i] for v in vars_}
        bgf = {v: bg_fore[v][labels[i]] for v in vars_}
        rdf = {v: ref_dev[v][i] for v in vars_}
        t_ver = time.time()

        if cfg["physics"] == "hydrostatic":
            e_phys = np.array([tc.hydrostatic_score(pu["z500"][j], pu["z1000"][j],
                                                    pu["t850"][j])
                               for j in range(n_samples)])
        else:
            a = float(alpha_by_unit[i])
            e_phys = np.array([tc.pw_score(pu["SLP"][j], pu["WND_RATE"][j], a)
                               for j in range(n_samples)])

        en = tc.compute_energies(pu, cu, e_phys, bgf, rdf, vars_,
                                 kernel_fine=kernel_fine, downsample=downsample)
        gt_i = {v: gt_w[v][i] for v in vars_} if do_oracle else None
        # (a) 5 hang cua bang main (bon_physics, trend, frequency, spatial, oracle)
        sel = tc.select_indices(en, k_physics, n_samples, weights=weights,
                                pool_for_oracle=pu if do_oracle else None,
                                gt=gt_i)
        # (b) cac hang ablation (leave-one-out hoac cumulative) + random control
        sel.update(tc.select_variants(en, n_candidates=n_samples, k_physics=k_physics,
                                      variants=variants, rng=rng))
        for m, j in sel.items():
            if m not in results:
                continue
            for v in vars_:
                results[m][v][i] = pu[v][j]
            sel_idx[m][i] = j
            for v in vars_:
                sel_field[m][v][i] = pu[v][j]
        for v in vars_:
            sel_field["greedy"][v][i] = greedy[v][i]
        verifier_s += time.time() - t_ver

    # 4. metric: MSE per bien (don vi goc), Moran's I, |residual| physics
    results["__timing__"] = {
        "backbone_s": float(backbone_s),
        "verifier_s": float(verifier_s),
        "total_s": float(time.time() - t_start),
        "n_units": int(n_units),
        # latency bao theo "s/sample" nhu ban thao yeu cau (tab:ablation_compute)
        "verifier_s_per_sample": float(verifier_s / max(1, n_units)),
        "backbone_s_per_sample": float(backbone_s / max(1, n_units)),
    }
    return results, greedy, pool, sel_field


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backbone", required=True, choices=list(BACKBONE_REGISTRY))
    p.add_argument("--dataset", required=True, choices=list(DATASET_CFG))
    p.add_argument("--data-root", default=".")
    p.add_argument("--out-dir", default=".")
    p.add_argument("--n-samples", type=int, default=20)
    p.add_argument("--n-coarse", type=int, default=5)
    p.add_argument("--k-physics", type=int, default=10,
                   help="PRE-FILTER: giu top-K candidate thoa vat ly nhat (quyet dinh 3)")
    p.add_argument("--kernel-fine", type=int, default=7)
    p.add_argument("--downsample", type=int, default=4)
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
                     ("n_windows", args.n_windows)):
        if val is not None:
            cfg[key] = val

    os.makedirs(args.out_dir, exist_ok=True)
    weights = tc.VerifierWeights(args.w_trend, args.w_freq, args.w_spatial)

    print(f"=== {args.backbone} x {args.dataset} ===")
    print(f"checkpoint : {BACKBONE_REGISTRY[args.backbone]['checkpoint']}")
    print(f"api        : {BACKBONE_REGISTRY[args.backbone]['api']}")
    print(f"vars       : {cfg['vars']}  physics={cfg['physics']}")
    # Quyet dinh 6 (2026-12-01): GIU pre-filter. Neu K >= N thi pre-filter thanh
    # vo nghia (giu het) -> canh bao ro, vi lam vay la vo hieu hoa lua chon cua
    # chu du an va khong con khop mo ta trong ban thao.
    if args.k_physics >= args.n_samples:
        print(f"[CANH BAO] k_physics={args.k_physics} >= n_samples={args.n_samples} "
              f"=> pre-filter BI VO HIEU (giu toan bo pool). Quyet dinh 6 la GIU "
              f"pre-filter; chi dat K=N khi co y do ro rang (vi du chay doi chung).")
    print(f"pre-filter : K={args.k_physics} / N={args.n_samples} "
          f"(quyet dinh 6: giu pre-filter)")
    if args.n_coarse >= args.n_samples:
        print(f"[CANH BAO] n_coarse={args.n_coarse} >= n_samples={args.n_samples}; "
              f"coarse anchors khong con la ban 'tho' nua.")

    t0 = time.time()
    if args.dataset == "era5":
        hist, gt, lat, lon, starts, grid_shape = load_era5(args.data_root, cfg, args.max_units)
        val_hist = None
    else:
        hist, gt, lat, lon, starts, val_hist, grid_shape = load_weather5k(
            args.data_root, cfg, args.max_units)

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
    # Cac hang = 5 hang bang main + cac hang ablation cua kieu dang chon.
    variants = (tc.CUMULATIVE_VARIANTS if args.ablation == "cumulative"
                else tc.LEAVE_ONE_OUT_VARIANTS)
    vnames = [n for n, _w, _f in variants]
    rows = [m for m in tc.SELECTION_METHODS if m != "greedy"]
    rows += [n for n in vnames if n not in rows] + ["random_selection"]

    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        # `greedy` phai nam trong acc: no duoc ghi rieng (khong qua verifier) va
        # cung duoc dua vao per_seed/summary nhu moi hang khac.
        acc = {m: {v: [] for v in cfg["vars"]} for m in ["greedy"] + rows}
        moran_acc = {m: [] for m in ["greedy"] + rows}
        phys_acc = {m: [] for m in ["greedy"] + rows}
        tacc = []
        for wi, s in enumerate(starts):
            hist_w = {v: hist[v][wi] for v in cfg["vars"]}
            gt_w = {v: gt[v][wi] for v in cfg["vars"]}
            bg_hist = ({v: val_hist[v] for v in cfg["vars"]}
                       if val_hist is not None
                       else {v: hist_w[v] for v in cfg["vars"]})
            res, greedy, pool, sel_field = run_one_window(
                adapter, hist_w, gt_w, None, cfg, members, labels,
                alpha_by_unit, bg_hist, args.n_samples, args.n_coarse,
                args.k_physics, args.kernel_fine, args.downsample, weights,
                rng, seed, lat, lon, do_oracle=True, ablation=args.ablation)
            tacc.append(res.pop("__timing__", {}))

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
        # latency: trung binh qua cac cua so (moi cua so do 1 lan)
        timing_per_seed[seed] = {
            k: (float(np.mean([t[k] for t in tacc if k in t])) if tacc else None)
            for k in ("backbone_s", "verifier_s", "total_s",
                      "verifier_s_per_sample", "backbone_s_per_sample")
        }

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

    meta = adapter.meta()
    out = {
        "config": {
            **meta,
            "dataset": args.dataset,
            "vars": cfg["vars"],
            "physics": cfg["physics"],
            "n_samples": args.n_samples,
            "n_coarse": args.n_coarse,
            "k_physics": args.k_physics,
            "physics_role": "pre_filter",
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
            "sigma_source": "TODO (xem DESIGN muc 11 Q3)",
        },
        "mse_per_var": {m: {v: summary[m][v][0] for v in cfg["vars"]}
                        for m in methods},
        "mse_std_per_var": {m: {v: summary[m][v][1] for v in cfg["vars"]}
                            for m in methods},
        "latency": {
            "per_seed": timing_per_seed,
            "verifier_s_per_sample_mean": float(np.mean(
                [timing_per_seed[s]["verifier_s_per_sample"] for s in args.seeds
                 if timing_per_seed[s]["verifier_s_per_sample"] is not None] or [float("nan")])),
            "backbone_s_per_sample_mean": float(np.mean(
                [timing_per_seed[s]["backbone_s_per_sample"] for s in args.seeds
                 if timing_per_seed[s]["backbone_s_per_sample"] is not None] or [float("nan")])),
            "note": "verifier_s = search overhead (tuyen tinh theo N); "
                    "backbone_s = forward (hang so theo N voi quantile head)",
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

    cpath = os.path.join(args.out_dir, f"main_{tag}.csv")
    with open(cpath, "w") as f:
        f.write("method," + ",".join(f"{v}_mean,{v}_std" for v in cfg["vars"])
                + ",moran_mean,phys_resid_mean\n")
        for m in methods:
            row = [m]
            for v in cfg["vars"]:
                mu, sd = summary[m][v]
                row += ["" if mu is None else f"{mu:.6f}",
                        "" if sd is None else f"{sd:.6f}"]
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
        print(f"{m:22s} " + " ".join(cells) + f"   moran={mo:7.4f}")
    print(f"\nsaved: {jpath}\n       {cpath}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
