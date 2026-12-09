import numpy as np
from typing import Optional, Tuple

"""
Gom cum cho TRAM WEATHER-5K (diem roi rac tren mat cau, co lat/lon that),
phuc vu HAI thi nghiem ablation tren TimesFM-3.0:

  (A) Hang "+spatial (Ours)" cua ablation KIEN TRUC: can 1 phep gom cum de
      dung lam "nen cum" (cluster-anchor) khi cham E_spatial cross-tram.
  (B) Ablation CLUSTER: so sanh 3 cach gom cum o CUNG so cum M:
        - spatial_kmeans_stations : k-means tren toa do (xyz don vi cau)
        - naive_knn_grouping      : nhom theo lan can CUC BO tren do thi kNN
        - spectral_cluster_stations (Ours) : eigenvector Laplacian, cau truc
                                             TOAN CUC

File nay TU CHUA (khong import gi tu code ERA5): haversine + do thi kNN
Gaussian duoc viet lai o day de copy-paste thang vao kernel Kaggle (giong
quy uoc cac kernel WEATHER-5K khac - moi kernel la 1 file doc lap). Logic
haversine/kNN Gaussian giu DUNG cong thuc trong era5_graph.py de 2 ban khong
lech nhau.

CAN CU (khong tu bia):
  - Spectral clustering (eigenvector Laplacian do thi -> KMeans tren
    embedding): Ng, A. Y., Jordan, M. I., & Weiss, Y. (2002), "On Spectral
    Clustering: Analysis and an Algorithm", NeurIPS 14.
  - Do thi kNN + Gaussian similarity (1 sigma dung chung), va phan biet
    voi cac cach gom cum khac: Von Luxburg, U. (2007), "A Tutorial on
    Spectral Clustering", Statistics and Computing 17(4), 395-416.
  - Moran's I (do tu tuong quan khong gian): Moran, P. A. P. (1950),
    "Notes on Continuous Stochastic Phenomena", Biometrika 37(1/2).

KHAC BIET 3 PHUONG PHAP (de doi chieu voi mo ta trong paper):
  - spatial k-means : CHI nhin khoang cach toa do, bo qua cau truc do thi.
  - naive kNN       : CO dung do thi nhung chi lan vung lan can CUC BO
                      (region-growing), khong khai thac cau truc toan cuc.
  - spectral (Ours) : dung eigenvector Laplacian -> cum bam tinh LIEN THONG
                      TOAN CUC cua mang tram tren mat cau.
"""

EARTH_RADIUS_KM = 6371.0088


# ============================================================
# Do thi khong gian tren TRAM (haversine + Gaussian kNN) - tu chua
# ============================================================
def haversine_distance_matrix(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """
    Khoang cach great-circle (km) giua MOI cap trong N tram. Dung haversine
    (khong phai Euclid tho tren lat/lon) de dung o gan cuc va qua kinh tuyen
    180 - CUNG cong thuc voi era5_graph.haversine_distance_matrix.
    Return: (N, N) km, doi xung, duong cheo = 0.
    """
    lat_r = np.radians(np.asarray(lat, dtype=np.float64))
    lon_r = np.radians(np.asarray(lon, dtype=np.float64))
    dlat = lat_r[:, None] - lat_r[None, :]
    dlon = lon_r[:, None] - lon_r[None, :]
    a = (np.sin(dlat / 2.0) ** 2
         + np.cos(lat_r[:, None]) * np.cos(lat_r[None, :]) * np.sin(dlon / 2.0) ** 2)
    a = np.clip(a, 0.0, 1.0)
    return EARTH_RADIUS_KM * 2.0 * np.arcsin(np.sqrt(a))


def station_knn_graph(lat: np.ndarray, lon: np.ndarray, k: int = 8,
                      sigma_km: Optional[float] = None) -> np.ndarray:
    """
    Do thi kNN khong huong tren khoang cach great-circle, trong so Gaussian
    w_ij = exp(-d^2 / (2 sigma^2)) voi 1 sigma dung chung (Von Luxburg 2007,
    muc 2). sigma mac dinh = trung vi khoang cach toi lang gieng thu k.
    Symmetrize bang max(W, W^T). Return: W (N, N), >= 0, duong cheo = 0.
    """
    if k < 1:
        raise ValueError(f"k phai >= 1, nhan {k}")
    dist = haversine_distance_matrix(lat, lon)
    N = dist.shape[0]
    if k >= N:
        raise ValueError(f"k={k} phai < so tram N={N}")

    order = np.argsort(dist, axis=1)
    knn_idx = order[:, 1:k + 1]  # bo chinh no (cot 0, dist=0)

    if sigma_km is None:
        kth = np.take_along_axis(dist, knn_idx[:, -1:], axis=1)
        sigma_km = max(float(np.median(kth)), 1e-6)

    W = np.zeros((N, N), dtype=np.float64)
    rows = np.repeat(np.arange(N), k)
    cols = knn_idx.reshape(-1)
    W[rows, cols] = np.exp(-(dist[rows, cols] ** 2) / (2.0 * sigma_km ** 2))
    W = np.maximum(W, W.T)
    np.fill_diagonal(W, 0.0)
    return W


def labels_to_assignment(labels: np.ndarray, n_clusters: int) -> np.ndarray:
    """labels (N,) -> S (N, C) one-hot cung. Raise neu co cum rong."""
    N = labels.shape[0]
    S = np.zeros((N, n_clusters), dtype=np.float64)
    S[np.arange(N), labels] = 1.0
    empty = np.where(S.sum(axis=0) == 0)[0]
    if empty.size > 0:
        raise RuntimeError(
            f"Gom cum sinh ra cum rong: {empty.tolist()} (n_clusters={n_clusters} "
            f"co the qua lon so voi so tram / cau truc do thi).")
    return S


def latlon_to_unit_xyz(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """
    (lat, lon) do -> toa do Descartes tren mat cau don vi (N, 3). Dung cho
    spatial k-means: khoang cach Euclid tren xyz la day cung (chordal) - don
    dieu theo great-circle, nen k-means tren xyz gom cum DUNG theo khong gian
    cau (khong bi vo o kinh tuyen 180 hay 2 cuc nhu k-means tho tren lat/lon).
    """
    lat_r = np.radians(np.asarray(lat, dtype=np.float64))
    lon_r = np.radians(np.asarray(lon, dtype=np.float64))
    x = np.cos(lat_r) * np.cos(lon_r)
    y = np.cos(lat_r) * np.sin(lon_r)
    z = np.sin(lat_r)
    return np.stack([x, y, z], axis=1)


# ============================================================
# (1) Spatial k-means: chi nhin toa do
# ============================================================
def spatial_kmeans_stations(lat: np.ndarray, lon: np.ndarray, n_clusters: int,
                            seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Gom cum truc tiep theo toa do: k-means tren xyz don vi cau. Khong dung do
    thi, khong dung cau truc lien thong - don gian nhat, chi khoang cach.
    Return: (labels (N,), S (N, C)).
    """
    from sklearn.cluster import KMeans
    X = latlon_to_unit_xyz(lat, lon)
    labels = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit_predict(X)
    return labels, labels_to_assignment(labels, n_clusters)


# ============================================================
# (2) Naive kNN grouping: lan vung lan can CUC BO tren do thi kNN
# ============================================================
def naive_knn_grouping(lat: np.ndarray, lon: np.ndarray, n_clusters: int,
                       k_neighbors: int = 8, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """
    "Nhom theo vung lan can cuc bo": dung do thi kNN NHUNG chi lan vung (BFS
    region-growing) tu cac hat giong, KHONG dung eigenvector/cau truc toan
    cuc. Moi cum lon den ~N/C tram roi dung, lap den khi phu het.

    Co chu dich la 1 baseline "ngay tho": no THAY do thi (lan theo canh kNN)
    nhung chi o muc lan can truc tiep, nen cum co the bi lech/khong can doi o
    vung mat do tram khong deu - dung de lam noi bat loi ich cua cau truc
    toan cuc trong spectral (Ours).

    Return: (labels (N,), S (N, C)).
    """
    dist = haversine_distance_matrix(lat, lon)
    N = dist.shape[0]
    if n_clusters > N:
        raise ValueError(f"n_clusters={n_clusters} > so tram N={N}")
    order = np.argsort(dist, axis=1)
    knn_idx = order[:, 1:k_neighbors + 1]  # (N, k) lang gieng cuc bo

    rng = np.random.default_rng(seed)
    labels = np.full(N, -1, dtype=int)
    target = int(np.ceil(N / n_clusters))  # kich thuoc cum muc tieu
    # Hat giong trai deu: chon ngau nhien 1 hat chua gan, lan BFS tu do.
    unassigned = set(range(N))
    for c in range(n_clusters):
        if not unassigned:
            break
        # hat giong = tram chua gan XA nhat khoi cac tram da gan (trai deu),
        # vong dau chon ngau nhien de khong phu thuoc thu tu index.
        if c == 0:
            seed_node = int(rng.integers(N))
        else:
            assigned = np.where(labels >= 0)[0]
            cand = np.array(sorted(unassigned))
            seed_node = int(cand[np.argmax(dist[cand][:, assigned].min(axis=1))])
        # BFS lan theo canh kNN, uu tien tram gan, dung khi day cum.
        frontier = [seed_node]
        while frontier and (labels == c).sum() < target:
            node = frontier.pop(0)
            if labels[node] >= 0:
                continue
            labels[node] = c
            unassigned.discard(node)
            # them lang gieng kNN chua gan, sap theo khoang cach tang dan
            nbrs = [int(nb) for nb in knn_idx[node] if labels[nb] < 0]
            nbrs.sort(key=lambda nb: dist[node, nb])
            frontier.extend(nbrs)
    # Tram con sot (do thi kNN khong lien thong hoac het target): gan vao cum
    # cua lang gieng gan nhat da co nhan.
    leftover = np.where(labels < 0)[0]
    for node in leftover:
        nearest = order[node]
        for nb in nearest[1:]:
            if labels[nb] >= 0:
                labels[node] = labels[nb]
                break
        if labels[node] < 0:
            labels[node] = int(rng.integers(n_clusters))
    return labels, labels_to_assignment(labels, n_clusters)


# ============================================================
# (3) Spectral (Ours): eigenvector Laplacian -> cau truc TOAN CUC
# ============================================================
def knn_binary_graph(lat: np.ndarray, lon: np.ndarray, k: int) -> np.ndarray:
    """
    Do thi kNN NHI PHAN (connectivity) khong huong: A_ij = 1 neu j la 1 trong
    k lang gieng gan nhat cua i HOAC nguoc lai. Dung lam affinity cho spectral
    clustering tren TRAM.

    VI SAO khong dung Gaussian weight o day: mat do tram WEATHER-5K RAT KHONG
    DEU (day dac o My/Au, thua o noi khac). Gaussian 1-sigma dung chung lam
    trong so cac canh dai ~0 va trai hang tram bac do lon -> normalized
    Laplacian SUY BIEN: spectral sinh 1 cum khong lo + nhieu cum le (da do
    truc tiep). Do thi kNN nhi phan (Von Luxburg 2007, muc 2.2 "k-nearest
    neighbor graphs") on dinh hon han va cho cum CAN DOI tren mat do khong
    deu. (Luoi ERA5 deu nen khong gap loi nay - xem spectral_clustering.py.)
    """
    dist = haversine_distance_matrix(lat, lon)
    N = dist.shape[0]
    knn_idx = np.argsort(dist, axis=1)[:, 1:k + 1]
    A = np.zeros((N, N), dtype=np.float64)
    rows = np.repeat(np.arange(N), k)
    A[rows, knn_idx.reshape(-1)] = 1.0
    A = np.maximum(A, A.T)
    np.fill_diagonal(A, 0.0)
    return A


def spectral_cluster_stations(lat: np.ndarray, lon: np.ndarray, n_clusters: int,
                              k_neighbors: int = 8, sigma_km: Optional[float] = None,
                              seed: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Spectral clustering tren do thi kNN NHI PHAN cua TRAM (Ng-Jordan-Weiss
    2002; affinity kNN connectivity theo Von Luxburg 2007). eigen_solver=
    'arpack' cho on dinh so (solver mac dinh co the ra NaN voi affinity nay).
    Tra ve ca W Gaussian (station_knn_graph) de TAI DUNG cho E_spatial /
    Moran's I - 2 thu do la WEIGHTING/metric, khong phai spectral embedding
    nen Gaussian o do van tot.
    Return: (labels (N,), S (N, C), W_gaussian (N, N)).
    """
    from sklearn.cluster import SpectralClustering
    A = knn_binary_graph(lat, lon, k=k_neighbors)
    labels = SpectralClustering(
        n_clusters=n_clusters, affinity="precomputed", assign_labels="kmeans",
        random_state=seed, eigen_solver="arpack",
    ).fit_predict(A)
    W = station_knn_graph(lat, lon, k=k_neighbors, sigma_km=sigma_km)
    return labels, labels_to_assignment(labels, n_clusters), W


# ============================================================
# Metric gan ket khong gian: Moran's I
# ============================================================
def morans_I(values: np.ndarray, W: np.ndarray) -> float:
    """
    Moran's I cho 1 truong vo huong tren mang tram (values (N,), W (N,N) la
    do thi trong so khong gian):

        I = (N / sum_ij w_ij) * (sum_ij w_ij (x_i-xbar)(x_j-xbar)) / sum_i (x_i-xbar)^2

    I ~ +1: truong rat gan ket khong gian (tram gan nhau gia tri giong nhau);
    I ~ 0 : ngau nhien. Dung de do "do coherence khong gian" cua ket qua du
    bao ung voi tung cach gom cum (Moran 1950). Return NaN neu phuong sai 0.
    """
    x = np.asarray(values, dtype=np.float64)
    N = x.size
    xbar = x.mean()
    dx = x - xbar
    denom = float(np.sum(dx ** 2))
    if denom < 1e-12:
        return float("nan")
    s_w = float(np.sum(W))
    if s_w < 1e-12:
        return float("nan")
    numer = float(dx @ W @ dx)
    return (N / s_w) * (numer / denom)


def modularity(A: np.ndarray, labels: np.ndarray) -> float:
    """
    Modularity Q (Newman-Girvan 2004) cua phan hoach `labels` tren do thi A
    (dung do thi kNN NHI PHAN):

        Q = sum_c [ (canh trong cum c)/(2m) - (tong bac cum c / 2m)^2 ]

    Q cang CAO: phan hoach cang bam cau truc COMMUNITY cua do thi (nhieu canh
    trong cum, it canh cat giua cum). Day la metric DUNG de do "cum co bam
    cau truc mang khong" - khac Moran's I tren NHAN cum (nhan la so nguyen
    tuy y nen Moran tren nhan khong co y nghia). Spectral (toi uu normalized
    cut) thuong cho Q cao hon k-means toa do / naive.
    """
    deg = A.sum(axis=1)
    m2 = float(A.sum())  # = 2m
    if m2 < 1e-12:
        return float("nan")
    Q = 0.0
    for c in np.unique(labels):
        mask = labels == c
        Q += A[np.ix_(mask, mask)].sum() / m2 - (deg[mask].sum() / m2) ** 2
    return float(Q)


def cluster_pooling_matrix(S: np.ndarray) -> np.ndarray:
    """P = D_S^{-1} S^T (C, N): trung binh trong tung cum. X_c = X @ P^T."""
    size = S.sum(axis=0)
    if np.any(size == 0):
        raise ValueError("cluster_pooling_matrix: co cum rong trong S.")
    return (S / size[None, :]).T


if __name__ == "__main__":
    # Test local (khong GPU): sinh N tram ngau nhien tren mat cau, kiem tra
    # ca 3 phuong phap gom cum deu chay, khong cum rong, va kich thuoc hop ly.
    rng = np.random.default_rng(0)
    N, M, k = 300, 8, 10

    # Tram ngau nhien tren mat cau (phan bo deu dien tich): lat tu arcsin(u).
    lon = rng.uniform(-180, 180, size=N)
    lat = np.degrees(np.arcsin(rng.uniform(-1, 1, size=N)))

    print(f"=== {N} tram, M={M} cum, k={k} ===\n")

    for name, fn in [
        ("spatial_kmeans", lambda: spatial_kmeans_stations(lat, lon, M, seed=0)[0]),
        ("naive_knn", lambda: naive_knn_grouping(lat, lon, M, k_neighbors=k, seed=0)[0]),
        ("spectral(Ours)", lambda: spectral_cluster_stations(lat, lon, M, k_neighbors=k, seed=0)[0]),
    ]:
        labels = fn()
        sizes = np.bincount(labels, minlength=M)
        assert labels.min() >= 0 and labels.max() < M, f"{name}: nhan ngoai [0,M)"
        assert (sizes > 0).all(), f"{name}: co cum rong {sizes.tolist()}"
        print(f"[{name:16s}] sizes={sizes.tolist()}  "
              f"(min={sizes.min()}, max={sizes.max()}, std={sizes.std():.1f})")

    # Moran's I: truong "bam cum" (gan ket) phai co I CAO hon truong ngau nhien.
    _, S, W = spectral_cluster_stations(lat, lon, M, k_neighbors=k, seed=0)
    labels = S.argmax(axis=1)
    field_clustered = labels.astype(float) + rng.normal(0, 0.05, size=N)  # gia tri ~ theo cum
    field_random = rng.normal(0, 1, size=N)
    I_clustered = morans_I(field_clustered, W)
    I_random = morans_I(field_random, W)
    print(f"\nMoran's I: truong theo-cum = {I_clustered:.3f} | ngau nhien = {I_random:.3f}")
    assert I_clustered > I_random, "Moran's I truong gan ket phai > truong ngau nhien"

    print("\nOK - 3 phuong phap gom cum + Moran's I chay dung.")
