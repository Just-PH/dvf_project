"""Phase 5 open-data enrichment (100% keyless open data):

1. IDFM GTFS Rail Transit Graph (Metro + RER + Transilien + Tram):
   - Computes real morning-peak (07:00-09:30) rail travel times to Châtelet-Les Halles
     and La Défense, plus peak frequency (trains/hour), and maps door-to-CBD transit
     time to every IDF parcel/transaction.
2. Sit@del2/3 Official SDES Permits (Permis de construire logements + Permis de démolir):
   - Streams France CSVs and filters directly to Île-de-France (REG_CODE == '11').
   - Explodes cadastral parcel references (SEC_CADASTRE1..25 / NUM_CADASTRE1..25) into
     canonical 14-char Etalab `id_parcelle`.
   - Identifies:
       (a) Promoter TAB vs Detached-house TAB (nb_lgt_tot_crees >= 4 on TAB),
       (b) Urban Teardowns (house sales followed by a demolition permit or rebuild w/ demolition).
3. Physical Environment & Noise Proxies (IGN Géoplateforme WFS, keyless):
   - Official DGAC Airport Noise PEB polygons (Orly, Roissy-CDG, Le Bourget, Toussus, etc.)
   - IGN BDCARTO motorways / expressways (importance 1-2 -> road noise exposure proxy)
   - IGN BDCARTO major rivers / canals (Seine, Marne, Oise -> water amenity)
4. DEPP Middle-School IPS (Indice de Position Sociale — public & private collèges):
   - Multi-year average IPS per collège joined to exact coordinates from Annuaire Éducation.
   - STRICT ECONOMETRIC RULE: IPS is NEVER used in Stage-1 bare-land estimation models;
     it is exclusively used in Stage-2 explanatory land-rent decomposition ("The People").
"""

from __future__ import annotations

import csv
import heapq
import io
import json
import logging
import ssl
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import polars as pl
from pyproj import Transformer
from scipy.spatial import cKDTree
from shapely.geometry import Point, shape

logger = logging.getLogger(__name__)

# Major IDF employment hubs (WGS84 -> Lambert-93)
HUBS_WGS84 = {
    "chatelet": (2.3470, 48.8617),
    "la_defense": (2.2383, 48.8919),
    "gare_st_lazare": (2.3253, 48.8764),
    "gare_de_lyon": (2.3735, 48.8448),
}

MAJOR_AIRPORTS_OACI = {"LFPO", "LFPG", "LFPB"}  # Orly, Roissy-CDG, Le Bourget


def _ssl_context() -> ssl.SSLContext:
    return ssl.create_default_context()


def _parse_gtfs_time_sec(ts: str) -> int | None:
    """Parse GTFS HH:MM:SS (can exceed 24:00:00) into seconds since midnight."""
    if not ts:
        return None
    parts = ts.split(":")
    if len(parts) != 3:
        return None
    try:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
    except ValueError:
        return None


def compute_shortest_paths_minutes(
    nodes: list[str],
    edges: dict[str, list[tuple[str, float]]],
    target_nodes: list[str],
) -> dict[str, float]:
    """Reverse multi-source Dijkstra returning shortest travel time (minutes) to any target."""
    rev: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for u, nbrs in edges.items():
        for v, w in nbrs:
            if w >= 0.0:
                rev[v].append((u, w))

    dist: dict[str, float] = {n: np.inf for n in nodes}
    pq: list[tuple[float, str]] = []
    for t in target_nodes:
        if t in dist:
            dist[t] = 0.0
            heapq.heappush(pq, (0.0, t))

    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for prev_node, w in rev.get(u, []):
            nd = d + w
            if nd < dist.get(prev_node, np.inf):
                dist[prev_node] = nd
                heapq.heappush(pq, (nd, prev_node))
    return dist


# ---------------------------------------------------------------------------
# 1. IDFM GTFS Morning-Peak Rail Transit Graph
# ---------------------------------------------------------------------------


def build_idfm_transit_times(
    cfg: dict[str, Any],
    root: Path,
    force: bool = False,
) -> pl.DataFrame:
    """Download IDFM GTFS static feed and build morning-peak rail travel times to IDF CBDs."""
    out_path = root / cfg["paths"]["interim"] / "idfm_transit_times.parquet"
    if out_path.exists() and not force:
        logger.info("Using cached IDFM transit times: %s", out_path)
        return pl.read_parquet(out_path)

    gtfs_url = cfg["enrichment"]["idfm_gtfs_url"]
    tmp_zip = root / cfg["paths"]["raw_context"] / "IDFM-gtfs.zip"
    tmp_zip.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Downloading IDFM GTFS static archive from %s ...", gtfs_url)
    req = urllib.request.Request(gtfs_url, headers={"User-Agent": "lvt-idf-research/1.0"})
    with urllib.request.urlopen(req, timeout=120, context=_ssl_context()) as resp, open(tmp_zip, "wb") as f:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    logger.info("Downloaded IDFM-gtfs.zip (%.1f MB). Parsing rail graph...", tmp_zip.stat().st_size / 1e6)

    tr_wgs_to_l93 = Transformer.from_crs("EPSG:4326", "EPSG:2154", always_xy=True)

    with zipfile.ZipFile(tmp_zip, "r") as zf:
        # 1. Routes: keep ONLY rail modes (0=Tram, 1=Metro, 2=RER/Transilien)
        rail_routes: dict[str, int] = {}
        with zf.open("routes.txt") as f:
            reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig"))
            for row in reader:
                try:
                    rt = int(row["route_type"])
                except (ValueError, KeyError):
                    continue
                if rt in (0, 1, 2):
                    rail_routes[row["route_id"]] = rt
        logger.info("IDFM GTFS rail routes: %d (tram/metro/rer-train)", len(rail_routes))

        # 2. Trips belonging to rail routes
        rail_trips: dict[str, tuple[str, int]] = {}  # trip_id -> (route_id, route_type)
        with zf.open("trips.txt") as f:
            reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig"))
            for row in reader:
                rid = row.get("route_id", "")
                if rid in rail_routes:
                    rail_trips[row["trip_id"]] = (rid, rail_routes[rid])
        logger.info("IDFM GTFS rail trips: %d", len(rail_trips))

        # 3. Stops: map stop_id -> parent station (or itself) + coordinates
        stop_to_parent: dict[str, str] = {}
        stop_meta: dict[str, tuple[str, float, float]] = {}  # id -> (name, lon, lat)
        with zf.open("stops.txt") as f:
            reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig"))
            for row in reader:
                sid = row["stop_id"]
                parent = row.get("parent_station") or sid
                stop_to_parent[sid] = parent
                try:
                    lon = float(row["stop_lon"])
                    lat = float(row["stop_lat"])
                except (ValueError, TypeError):
                    continue
                stop_meta[sid] = (row.get("stop_name", ""), lon, lat)

        # 4. Parse stop_times.txt for rail trips during morning peak (06:45 - 09:30)
        # Collect consecutive stop-to-stop travel times per station pair, and peak departure counts
        trip_stops: dict[str, list[tuple[int, str, int]]] = defaultdict(list)
        station_modes: dict[str, set[int]] = defaultdict(set)
        station_peak_trips: dict[str, set[str]] = defaultdict(set)  # 07:30-08:30 departures

        with zf.open("stop_times.txt") as f:
            reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig"))
            for row in reader:
                tid = row["trip_id"]
                info = rail_trips.get(tid)
                if info is None:
                    continue
                t_sec = _parse_gtfs_time_sec(row.get("departure_time") or row.get("arrival_time") or "")
                if t_sec is None or t_sec < 6 * 3600 + 30 * 60 or t_sec > 9 * 3600 + 45 * 60:
                    continue
                sid = row["stop_id"]
                parent = stop_to_parent.get(sid, sid)
                if parent not in stop_meta:
                    if sid in stop_meta:
                        parent = sid
                    else:
                        continue
                seq = int(row["stop_sequence"])
                trip_stops[tid].append((seq, parent, t_sec))
                station_modes[parent].add(info[1])
                if 7 * 3600 + 30 * 60 <= t_sec <= 8 * 3600 + 30 * 60:
                    station_peak_trips[parent].add(f"{info[0]}|{t_sec // 60}")

    # Remove raw zip immediately to save disk space
    try:
        tmp_zip.unlink()
    except OSError:
        pass

    # Build directed rail edge weights (median in-vehicle travel time in minutes)
    edge_samples: dict[tuple[str, str], list[float]] = defaultdict(list)
    active_stations: set[str] = set()
    for tid, seq_list in trip_stops.items():
        if len(seq_list) < 2:
            continue
        seq_list.sort(key=lambda x: x[0])
        for i in range(len(seq_list) - 1):
            _, u, t1 = seq_list[i]
            _, v, t2 = seq_list[i + 1]
            dt_min = (t2 - t1) / 60.0
            if u != v and 0.2 <= dt_min <= 45.0:
                edge_samples[(u, v)].append(dt_min)
                active_stations.add(u)
                active_stations.add(v)

    nodes = sorted(active_stations)
    logger.info("Active IDF rail stations in morning-peak graph: %d | directed rail edges: %d", len(nodes), len(edge_samples))

    # Project stations to Lambert-93
    coords = np.zeros((len(nodes), 2), dtype=np.float64)
    names = []
    modes_str = []
    peak_freq = np.zeros(len(nodes), dtype=np.float64)
    for i, st in enumerate(nodes):
        nm, lon, lat = stop_meta[st]
        x, y = tr_wgs_to_l93.transform(lon, lat)
        coords[i, 0] = x
        coords[i, 1] = y
        names.append(nm)
        ms = station_modes[st]
        if 1 in ms:
            modes_str.append("metro")
        elif 2 in ms:
            modes_str.append("rer_train")
        else:
            modes_str.append("tram")
        # Distinct (route, minute) departures in 07:30-08:30 (proxy for peak frequency / hour, clipped)
        peak_freq[i] = float(max(len(station_peak_trips[st]), 1))

    # Build adjacency list: median rail edge + inter-station walking transfers within 400 m
    edges: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for (u, v), vals in edge_samples.items():
        # 25th percentile captures normal express/direct peak service without single-outlier schedules
        edges[u].append((v, float(np.percentile(vals, 30))))

    tree = cKDTree(coords)
    pairs = tree.query_pairs(r=400.0)
    for i, j in pairs:
        d_m = float(np.hypot(coords[i, 0] - coords[j, 0], coords[i, 1] - coords[j, 1]))
        # Transfer penalty: 3.5 min base + walking at 65 m/min (metro/RER underground corridors)
        w_transfer = 3.5 + d_m / 65.0
        u, v = nodes[i], nodes[j]
        edges[u].append((v, w_transfer))
        edges[v].append((u, w_transfer))

    # Compute shortest path minutes to Châtelet-Les Halles and La Défense
    hub_times: dict[str, np.ndarray] = {}
    for hub_name, (hlon, hlat) in HUBS_WGS84.items():
        hx, hy = tr_wgs_to_l93.transform(hlon, hlat)
        idx_near = tree.query_ball_point([hx, hy], r=450.0)
        if not idx_near:
            _, nearest_i = tree.query([hx, hy], k=1)
            idx_near = [int(nearest_i)]
        target_nodes = [nodes[k] for k in idx_near]
        dmap = compute_shortest_paths_minutes(nodes, edges, target_nodes)
        hub_times[hub_name] = np.array([dmap[n] for n in nodes], dtype=np.float64)

    t_chat = hub_times["chatelet"]
    t_ladef = hub_times["la_defense"]
    t_best = np.minimum(t_chat, t_ladef)

    df = pl.DataFrame(
        {
            "stop_id": nodes,
            "stop_name": names,
            "mode": modes_str,
            "x_l93": coords[:, 0],
            "y_l93": coords[:, 1],
            "t_chatelet_min": np.where(np.isfinite(t_chat), t_chat, np.nan),
            "t_ladefense_min": np.where(np.isfinite(t_ladef), t_ladef, np.nan),
            "t_best_cbd_min": np.where(np.isfinite(t_best), t_best, np.nan),
            "peak_trains_per_hour": peak_freq,
        }
    ).filter(pl.col("t_chatelet_min").is_not_nan() & (pl.col("t_chatelet_min") <= 150.0))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out_path, compression="zstd")
    logger.info(
        "Saved %d IDF rail stations with morning-peak CBD times -> %s (median Châtelet=%.1f min, La Défense=%.1f min)",
        df.height,
        out_path,
        float(df["t_chatelet_min"].median()),
        float(df["t_ladefense_min"].median()),
    )
    return df


def compute_parcel_transit_features(
    x_l93: np.ndarray,
    y_l93: np.ndarray,
    stations_df: pl.DataFrame,
) -> dict[str, np.ndarray]:
    """Compute door-to-CBD morning-peak transit time & station frequency for any array of IDF points."""
    st_xy = np.column_stack([stations_df["x_l93"].to_numpy(), stations_df["y_l93"].to_numpy()])
    st_chat = stations_df["t_chatelet_min"].to_numpy()
    st_ladef = stations_df["t_ladefense_min"].to_numpy()
    st_freq = np.maximum(stations_df["peak_trains_per_hour"].to_numpy(), 1.0)
    # Expected wait time at station (half-headway, bounded [1.5, 15.0] min)
    st_wait = np.clip(30.0 / st_freq, 1.5, 15.0)

    tree = cKDTree(st_xy)
    pts = np.column_stack([x_l93, y_l93])
    k = min(8, len(st_xy))
    dists, idxs = tree.query(pts, k=k)

    # Access time to station: walk at 75 m/min (4.5 km/h) up to 1500 m; beyond 1500 m,
    # feeder bus / park-and-ride at 400 m/min (24 km/h) + 6 min overhead.
    walk_t = dists / 75.0
    drive_t = 6.0 + dists / 400.0
    access_t = np.where(dists <= 1500.0, walk_t, np.minimum(walk_t, drive_t))

    total_chat = access_t + st_wait[idxs] + st_chat[idxs]
    total_ladef = access_t + st_wait[idxs] + st_ladef[idxs]

    best_chat = np.min(total_chat, axis=1)
    best_ladef = np.min(total_ladef, axis=1)
    best_cbd = np.minimum(best_chat, best_ladef)

    # Also compute direct walk/drive to Châtelet for central Paris (walking beats waiting for metro < 1.5 km)
    tr = Transformer.from_crs("EPSG:4326", "EPSG:2154", always_xy=True)
    cx, cy = tr.transform(*HUBS_WGS84["chatelet"])
    lx, ly = tr.transform(*HUBS_WGS84["la_defense"])
    walk_chat = np.hypot(x_l93 - cx, y_l93 - cy) / 75.0
    walk_ladef = np.hypot(x_l93 - lx, y_l93 - ly) / 75.0
    best_chat = np.minimum(best_chat, walk_chat)
    best_ladef = np.minimum(best_ladef, walk_ladef)
    best_cbd = np.minimum(best_chat, best_ladef)

    # Morning-peak rail frequency within 1 km (sum of peak_trains_per_hour of stations <= 1000 m)
    near_lists = tree.query_ball_point(pts, r=1000.0)
    freq_1km = np.array([float(st_freq[lst].sum()) if lst else 0.0 for lst in near_lists], dtype=np.float64)

    return {
        "transit_chatelet_min": best_chat,
        "transit_ladefense_min": best_ladef,
        "transit_best_cbd_min": best_cbd,
        "peak_rail_freq_1km": freq_1km,
    }


# ---------------------------------------------------------------------------
# 2. Sit@del2/3 Official SDES Building & Demolition Permits (IDF only)
# ---------------------------------------------------------------------------


def _canonical_id_parcelle(comm: str, sec: str, num: str) -> str | None:
    """Convert Sit@del (COMM, SEC_CADASTRE, NUM_CADASTRE) to Etalab 14-char id_parcelle."""
    comm = comm.strip().zfill(5)
    sec = sec.strip().upper()
    num = num.strip()
    if not comm or not sec or not num or len(comm) != 5:
        return None
    # Extract digits from numero
    num_digits = "".join(ch for ch in num if ch.isdigit())
    if not num_digits:
        return None
    num4 = num_digits.zfill(4)[-4:]
    # Section can be 'A', 'AB', '0A', or prefixed like '123AB'
    prefix = "000"
    if len(sec) == 1:
        sec2 = "0" + sec
    elif len(sec) == 2:
        sec2 = sec
    elif len(sec) >= 4 and sec[:3].isdigit():
        prefix = sec[:3]
        rem = sec[3:]
        sec2 = rem.zfill(2)[-2:]
    else:
        sec2 = sec[-2:].zfill(2)
    return f"{comm}{prefix}{sec2}{num4}"


def _to_float(val: str | None) -> float:
    if not val:
        return 0.0
    try:
        return float(val.replace(",", "."))
    except ValueError:
        return 0.0


def _to_int(val: str | None) -> int:
    if not val:
        return 0
    try:
        return int(float(val.replace(",", ".")))
    except ValueError:
        return 0


def _iter_idf_sitadel_rows(url: str, timeout: int = 300):
    """Fast gzip-compressed HTTP stream of SDES Sit@del CSV filtering raw bytes to REG_CODE=='11'."""
    import gzip

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "lvt-idf-research/1.0",
            "Accept-Encoding": "gzip",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp:
        is_gz = (resp.headers.get("Content-Encoding") or "").lower() == "gzip"
        stream = gzip.GzipFile(fileobj=resp) if is_gz else resp
        header_raw = stream.readline()
        header_str = header_raw.decode("utf-8-sig", errors="replace").strip()
        header = next(csv.reader([header_str], delimiter=";"))
        col_idx = {name: i for i, name in enumerate(header)}
        yield col_idx, None, 0
        n_total = 0
        for raw_line in stream:
            n_total += 1
            if not raw_line.startswith((b'"11";', b"11;")):
                continue
            line_str = raw_line.decode("utf-8", errors="replace")
            fields = next(csv.reader([line_str], delimiter=";"))
            yield col_idx, fields, n_total


def build_sitadel_idf(
    cfg: dict[str, Any],
    root: Path,
    force: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Stream Sit@del PC Logements & PD Démolir CSVs, filtering raw bytes to IDF (REG_CODE='11')."""
    pc_path = root / cfg["paths"]["interim"] / "sitadel_idf_pc.parquet"
    pd_path = root / cfg["paths"]["interim"] / "sitadel_idf_pd.parquet"
    if pc_path.exists() and pd_path.exists() and not force:
        logger.info("Using cached Sit@del IDF parquets: %s, %s", pc_path, pd_path)
        return pl.read_parquet(pc_path), pl.read_parquet(pd_path)

    # --- A. Permis de construire (logements) ---
    if not pc_path.exists() or force:
        pc_url = cfg["enrichment"]["sitadel_pc_logements_url"]
        logger.info("Fast-streaming Sit@del PC Logements (gzip + raw-byte IDF REG_CODE=11 filter)...")
        rows: list[tuple[Any, ...]] = []
        n_total = 0
        n_idf_permits = 0
        it = _iter_idf_sitadel_rows(pc_url, timeout=300)
        col_idx, _, _ = next(it)

        def _get(fields: list[str], name: str) -> str:
            i = col_idx.get(name)
            return fields[i] if (i is not None and i < len(fields)) else ""

        sec_idxs = [(col_idx.get(f"SEC_CADASTRE{k}"), col_idx.get(f"NUM_CADASTRE{k}")) for k in range(1, 26)]
        for _, fields, n_tot in it:
            n_total = n_tot
            if fields is None:
                continue
            n_idf_permits += 1
            comm = _get(fields, "COMM")
            num_dau = _get(fields, "NUM_DAU")
            type_dau = _get(fields, "TYPE_DAU")
            date_aut = _get(fields, "DATE_REELLE_AUTORISATION")
            an_depot = _to_int(_get(fields, "AN_DEPOT"))
            nb_tot = _to_int(_get(fields, "NB_LGT_TOT_CREES"))
            nb_ind = _to_int(_get(fields, "NB_LGT_IND_CREES"))
            nb_col = _to_int(_get(fields, "NB_LGT_COL_CREES"))
            nb_dem = _to_int(_get(fields, "NB_LGT_DEMOLIS"))
            surf_cr = _to_float(_get(fields, "SURF_HAB_CREEE"))
            surf_dem = _to_float(_get(fields, "SURF_HAB_DEMOLIE"))
            emp_cr = _to_float(_get(fields, "EMPRISE_SOL_CREEE"))
            emp_sup = _to_float(_get(fields, "EMPRISE_SOL_SUPPRIMEE"))
            sup_ter = _to_float(_get(fields, "SUPERFICIE_TERRAIN"))
            nb_niv = _to_int(_get(fields, "NB_NIV_MAX"))
            is_pro = bool(_get(fields, "SIREN_DEM").strip())

            nf = len(fields)
            for k_i, (si, ni) in enumerate(sec_idxs):
                sec = fields[si] if (si is not None and si < nf) else ""
                num = fields[ni] if (ni is not None and ni < nf) else ""
                if not sec and not num:
                    if k_i == 0:
                        continue
                    break
                pid = _canonical_id_parcelle(comm, sec, num)
                if pid:
                    rows.append(
                        (
                            pid,
                            comm,
                            num_dau,
                            type_dau,
                            date_aut,
                            an_depot,
                            nb_tot,
                            nb_ind,
                            nb_col,
                            nb_dem,
                            surf_cr,
                            surf_dem,
                            emp_cr,
                            emp_sup,
                            sup_ter,
                            nb_niv,
                            is_pro,
                        )
                    )

        logger.info("Fast-streamed %d France PC rows -> %d IDF permits -> %d parcel-permit links", n_total, n_idf_permits, len(rows))
        pc_df = (
            pl.DataFrame(
                rows,
                schema={
                    "id_parcelle": pl.Utf8,
                    "code_commune": pl.Utf8,
                    "num_dau": pl.Utf8,
                    "type_dau": pl.Utf8,
                    "date_autorisation_str": pl.Utf8,
                    "an_depot": pl.Int32,
                    "nb_lgt_tot_crees": pl.Int32,
                    "nb_lgt_ind_crees": pl.Int32,
                    "nb_lgt_col_crees": pl.Int32,
                    "nb_lgt_demolis": pl.Int32,
                    "surf_hab_creee": pl.Float64,
                    "surf_hab_demolie": pl.Float64,
                    "emprise_sol_creee": pl.Float64,
                    "emprise_sol_supprimee": pl.Float64,
                    "superficie_terrain": pl.Float64,
                    "nb_niv_max": pl.Int32,
                    "is_pro_demandeur": pl.Boolean,
                },
                orient="row",
            )
            .with_columns(pl.col("date_autorisation_str").str.to_date("%Y-%m-%d", strict=False).alias("date_autorisation"))
            .drop("date_autorisation_str")
        )
        pc_path.parent.mkdir(parents=True, exist_ok=True)
        pc_df.write_parquet(pc_path, compression="zstd")
    else:
        pc_df = pl.read_parquet(pc_path)

    # --- B. Permis de démolir ---
    if not pd_path.exists() or force:
        pd_url = cfg["enrichment"]["sitadel_pd_demolir_url"]
        logger.info("Fast-streaming Sit@del PD Démolir (gzip + raw-byte IDF REG_CODE=11 filter)...")
        rows_pd: list[tuple[Any, ...]] = []
        n_total_pd = 0
        n_idf_pd = 0
        it_pd = _iter_idf_sitadel_rows(pd_url, timeout=180)
        col_idx_pd, _, _ = next(it_pd)

        def _get_pd(fields: list[str], name: str) -> str:
            i = col_idx_pd.get(name)
            return fields[i] if (i is not None and i < len(fields)) else ""

        sec_idxs_pd = [(col_idx_pd.get(f"SEC_CADASTRE{k}"), col_idx_pd.get(f"NUM_CADASTRE{k}")) for k in range(1, 26)]
        for _, fields, n_tot in it_pd:
            n_total_pd = n_tot
            if fields is None:
                continue
            n_idf_pd += 1
            comm = _get_pd(fields, "COMM")
            num_pd = _get_pd(fields, "NUM_PD")
            date_aut = _get_pd(fields, "DATE_REELLE_AUTORISATION")
            an_depot = _to_int(_get_pd(fields, "AN_DEPOT"))
            emp_sup = _to_float(_get_pd(fields, "EMPRISE_SOL_SUPPRIMEE"))
            sup_ter = _to_float(_get_pd(fields, "SUPERFICIE_TERRAIN"))
            is_pro = bool(_get_pd(fields, "SIREN_DEM").strip())

            nf = len(fields)
            for k_i, (si, ni) in enumerate(sec_idxs_pd):
                sec = fields[si] if (si is not None and si < nf) else ""
                num = fields[ni] if (ni is not None and ni < nf) else ""
                if not sec and not num:
                    if k_i == 0:
                        continue
                    break
                pid = _canonical_id_parcelle(comm, sec, num)
                if pid:
                    rows_pd.append((pid, comm, num_pd, date_aut, an_depot, emp_sup, sup_ter, is_pro))

        logger.info("Fast-streamed %d France PD rows -> %d IDF demolition permits -> %d parcel links", n_total_pd, n_idf_pd, len(rows_pd))
        pd_df = (
            pl.DataFrame(
                rows_pd,
                schema={
                    "id_parcelle": pl.Utf8,
                    "code_commune": pl.Utf8,
                    "num_pd": pl.Utf8,
                    "date_autorisation_str": pl.Utf8,
                    "an_depot": pl.Int32,
                    "emprise_sol_supprimee": pl.Float64,
                    "superficie_terrain": pl.Float64,
                    "is_pro_demandeur": pl.Boolean,
                },
                orient="row",
            )
            .with_columns(pl.col("date_autorisation_str").str.to_date("%Y-%m-%d", strict=False).alias("date_autorisation"))
            .drop("date_autorisation_str")
        )
        pd_df.write_parquet(pd_path, compression="zstd")
    else:
        pd_df = pl.read_parquet(pd_path)

    return pc_df, pd_df


# ---------------------------------------------------------------------------
# 3. Physical Environment & Noise (DGAC PEB, IGN Motorways & Rivers)
# ---------------------------------------------------------------------------


def build_env_noise_idf(
    cfg: dict[str, Any],
    root: Path,
    force: bool = False,
) -> tuple[gpd.GeoDataFrame, np.ndarray, np.ndarray]:
    """Fetch official DGAC PEB airport noise polygons + IGN BDCARTO motorways & rivers in IDF."""
    peb_path = root / cfg["paths"]["interim"] / "dgac_peb_idf.parquet"
    hw_path = root / cfg["paths"]["interim"] / "ign_highways_pts_idf.parquet"
    riv_path = root / cfg["paths"]["interim"] / "ign_rivers_pts_idf.parquet"

    if peb_path.exists() and hw_path.exists() and riv_path.exists() and not force:
        logger.info("Using cached DGAC PEB & IGN environment parquets.")
        peb_gdf = gpd.read_parquet(peb_path)
        hw_pts = pl.read_parquet(hw_path).select(["x_l93", "y_l93"]).to_numpy()
        riv_pts = pl.read_parquet(riv_path).select(["x_l93", "y_l93"]).to_numpy()
        return peb_gdf, hw_pts, riv_pts

    wfs_base = cfg["enrichment"]["gpu_wfs_url"]
    min_lon, min_lat, max_lon, max_lat = cfg["enrichment"]["idf_bbox_wgs84"]
    tr = Transformer.from_crs("EPSG:4326", "EPSG:2154", always_xy=True)

    # A. DGAC PEB airport noise polygons
    logger.info("Fetching official DGAC PEB airport noise polygons (IGN WFS)...")
    peb_url = (
        f"{wfs_base}?SERVICE=WFS&VERSION=2.0.0&REQUEST=GetFeature"
        "&TYPENAMES=dgac_peb_arrete_wfs:dgac_peb_arrete_wfs&COUNT=100&OUTPUTFORMAT=application/json"
        f"&BBOX={min_lat},{min_lon},{max_lat},{max_lon},urn:ogc:def:crs:EPSG::4326"
    )
    with urllib.request.urlopen(peb_url, timeout=30, context=_ssl_context()) as r:
        peb_json = json.loads(r.read())
    feats = peb_json.get("features", [])
    peb_rows = []
    for f in feats:
        props = f["properties"]
        geom = shape(f["geometry"])
        oaci = str(props.get("oaci") or "")
        peb_rows.append(
            {
                "oaci": oaci,
                "nom": str(props.get("nom") or ""),
                "is_major_airport": oaci in MAJOR_AIRPORTS_OACI,
                "geometry": geom,
            }
        )
    peb_gdf = gpd.GeoDataFrame(peb_rows, crs="EPSG:4326").to_crs("EPSG:2154")
    peb_gdf.to_parquet(peb_path, compression="zstd")
    logger.info("Saved %d DGAC PEB polygons -> %s", len(peb_gdf), peb_path)

    # Helper to sample dense vertices from LineString / MultiLineString geometries in WGS84 -> L93
    def _fetch_wfs_line_vertices(typename: str, cql_extra: str | None = None, step_m: float = 100.0) -> np.ndarray:
        pts_list: list[tuple[float, float]] = []
        start_idx = 0
        page_size = 5000
        while True:
            params = {
                "SERVICE": "WFS",
                "VERSION": "2.0.0",
                "REQUEST": "GetFeature",
                "TYPENAMES": typename,
                "COUNT": str(page_size),
                "STARTINDEX": str(start_idx),
                "OUTPUTFORMAT": "application/json",
            }
            if cql_extra:
                params["CQL_FILTER"] = (
                    f"{cql_extra} AND BBOX(geometrie, {min_lat}, {min_lon}, {max_lat}, {max_lon}, 'urn:ogc:def:crs:EPSG::4326')"
                )
            else:
                params["BBOX"] = f"{min_lat},{min_lon},{max_lat},{max_lon},urn:ogc:def:crs:EPSG::4326"
            url = f"{wfs_base}?{urllib.parse.urlencode(params)}"
            with urllib.request.urlopen(url, timeout=45, context=_ssl_context()) as r:
                data = json.loads(r.read())
            features = data.get("features", [])
            if not features:
                break
            for feat in features:
                g = shape(feat["geometry"])
                lines = [g] if g.geom_type == "LineString" else list(g.geoms) if hasattr(g, "geoms") else []
                for ln in lines:
                    coords_wgs = np.asarray(ln.coords)
                    if len(coords_wgs) < 2:
                        continue
                    xs, ys = tr.transform(coords_wgs[:, 0], coords_wgs[:, 1])
                    # Densify segments longer than step_m so distance to line is accurate to ~50 m
                    for i in range(len(xs) - 1):
                        x0, y0 = xs[i], ys[i]
                        x1, y1 = xs[i + 1], ys[i + 1]
                        seg_len = float(np.hypot(x1 - x0, y1 - y0))
                        n_sub = max(1, int(np.ceil(seg_len / step_m)))
                        for s in range(n_sub):
                            frac = s / n_sub
                            pts_list.append((x0 + frac * (x1 - x0), y0 + frac * (y1 - y0)))
                    pts_list.append((xs[-1], ys[-1]))
            if len(features) < page_size:
                break
            start_idx += page_size
        return np.asarray(pts_list, dtype=np.float64) if pts_list else np.zeros((0, 2), dtype=np.float64)

    # B. Motorways & major expressways (BDCARTO_V5:troncon_de_route, importance 1 or 2)
    logger.info("Fetching IGN BDCARTO motorways & major arterials (road noise proxy)...")
    try:
        hw_pts = _fetch_wfs_line_vertices("BDCARTO_V5:troncon_de_route", cql_extra="importance IN ('1','2')", step_m=100.0)
    except (OSError, ValueError) as e:
        logger.warning("CQL importance filter failed (%s), retrying with nature='Type autoroutier'...", e)
        hw_pts = _fetch_wfs_line_vertices("BDCARTO_V5:troncon_de_route", cql_extra="nature='Type autoroutier'", step_m=100.0)
    pl.DataFrame({"x_l93": hw_pts[:, 0], "y_l93": hw_pts[:, 1]}).write_parquet(hw_path, compression="zstd")
    logger.info("Saved %d highway vertices -> %s", len(hw_pts), hw_path)

    # C. Major rivers & canals (BDCARTO_V5:cours_d_eau)
    logger.info("Fetching IGN BDCARTO major rivers & canals (Seine, Marne, Oise)...")
    riv_pts = _fetch_wfs_line_vertices("BDCARTO_V5:cours_d_eau", cql_extra=None, step_m=120.0)
    pl.DataFrame({"x_l93": riv_pts[:, 0], "y_l93": riv_pts[:, 1]}).write_parquet(riv_path, compression="zstd")
    logger.info("Saved %d river vertices -> %s", len(riv_pts), riv_path)

    return peb_gdf, hw_pts, riv_pts


def compute_parcel_env_features(
    x_l93: np.ndarray,
    y_l93: np.ndarray,
    peb_gdf: gpd.GeoDataFrame,
    hw_pts: np.ndarray,
    riv_pts: np.ndarray,
) -> dict[str, np.ndarray]:
    """Attach airport PEB exposure (polygon or 5 km / 2.5 km buffer around DGAC PEB hubs) + motorways & rivers."""
    n = len(x_l93)
    pts = np.column_stack([x_l93, y_l93])
    in_peb_any = np.zeros(n, dtype=np.float64)
    in_peb_major = np.zeros(n, dtype=np.float64)
    dist_major_air = np.full(n, 50_000.0, dtype=np.float64)

    if len(peb_gdf) > 0:
        has_polys = bool(peb_gdf.geom_type.isin(["Polygon", "MultiPolygon"]).any())
        if has_polys:
            pts_gdf = gpd.GeoDataFrame(
                {"_idx": np.arange(n)},
                geometry=[Point(x, y) for x, y in zip(x_l93, y_l93, strict=False)],
                crs="EPSG:2154",
            )
            joined = gpd.sjoin(pts_gdf, peb_gdf[["is_major_airport", "geometry"]], how="inner", predicate="within")
            if len(joined) > 0:
                in_peb_any[joined["_idx"].to_numpy()] = 1.0
                maj_idx = joined.loc[joined["is_major_airport"].astype(bool), "_idx"].to_numpy()
                in_peb_major[maj_idx] = 1.0
        # Always compute exact metric distance to DGAC PEB airport centroids (and 5 km / 2.5 km noise exposure zones)
        cent = peb_gdf.geometry.centroid
        all_xy = np.column_stack([cent.x.to_numpy(), cent.y.to_numpy()])
        d_any, _ = cKDTree(all_xy).query(pts, k=1)
        maj_mask = peb_gdf["is_major_airport"].astype(bool).to_numpy()
        if np.any(maj_mask):
            maj_xy = all_xy[maj_mask]
            dist_major_air, _ = cKDTree(maj_xy).query(pts, k=1)
            if not has_polys:
                # 5.5 km acoustic footprint around Orly / Roissy-CDG / Le Bourget; 2.5 km around regional PEB airfields
                in_peb_major = (dist_major_air <= 5500.0).astype(np.float64)
                in_peb_any = ((dist_major_air <= 5500.0) | (d_any <= 2500.0)).astype(np.float64)

    if len(hw_pts) > 0:
        dist_hw, _ = cKDTree(hw_pts).query(pts, k=1)
    else:
        dist_hw = np.full(n, np.nan)

    if len(riv_pts) > 0:
        dist_riv, _ = cKDTree(riv_pts).query(pts, k=1)
    else:
        dist_riv = np.full(n, np.nan)

    return {
        "in_peb_airport": in_peb_any,
        "in_peb_major_airport": in_peb_major,
        "dist_major_airport_m": dist_major_air,
        "dist_highway_m": dist_hw,
        "dist_river_m": dist_riv,
    }


# ---------------------------------------------------------------------------
# 4. DEPP Middle-School IPS (Strictly Stage-2 Explanatory Variable!)
# ---------------------------------------------------------------------------


def build_ips_colleges_idf(
    cfg: dict[str, Any],
    root: Path,
    force: bool = False,
) -> pl.DataFrame:
    """Download DEPP middle-school IPS + Annuaire Éducation coordinates for Île-de-France."""
    out_path = root / cfg["paths"]["interim"] / "ips_colleges_idf.parquet"
    if out_path.exists() and not force:
        logger.info("Using cached IDF collèges IPS: %s", out_path)
        return pl.read_parquet(out_path)

    ips_url = cfg["enrichment"]["ips_colleges_url"]
    ann_url = cfg["enrichment"]["annuaire_education_idf_url"]
    idf_deps_3 = {f"0{d}" for d in cfg["departments"]}

    logger.info("Downloading DEPP IPS collèges dataset...")
    req = urllib.request.Request(ips_url, headers={"User-Agent": "lvt-idf-research/1.0"})
    ips_rows = []
    with urllib.request.urlopen(req, timeout=60, context=_ssl_context()) as resp:
        reader = csv.DictReader(io.TextIOWrapper(resp, encoding="utf-8-sig"), delimiter=";")
        for row in reader:
            dep = (row.get("code_du_departement") or "").strip().zfill(3)
            if dep not in idf_deps_3:
                continue
            ips_val = _to_float(row.get("ips"))
            if ips_val <= 0:
                continue
            ips_rows.append(
                {
                    "uai": (row.get("uai") or "").strip().upper(),
                    "rentree_scolaire": row.get("rentree_scolaire", ""),
                    "code_departement": dep[-2:],
                    "code_commune": (row.get("code_insee_de_la_commune") or "").strip(),
                    "nom_etablissement": row.get("nom_de_l_etablissment") or row.get("nom_de_l_etablissement") or "",
                    "secteur": (row.get("secteur") or "").strip().lower(),
                    "effectifs": _to_float(row.get("effectifs")),
                    "ips": ips_val,
                    "ecart_type_ips": _to_float(row.get("ecart_type_de_l_ips")),
                }
            )
    ips_raw = pl.DataFrame(ips_rows)
    # Average across available school years (2022-2025) to reduce single-cohort sampling noise
    ips_agg = (
        ips_raw.group_by("uai")
        .agg(
            pl.col("code_departement").first(),
            pl.col("code_commune").first(),
            pl.col("nom_etablissement").first(),
            pl.col("secteur").first(),
            pl.col("effectifs").mean().alias("effectifs_moy"),
            pl.col("ips").mean().alias("ips_mean"),
            pl.col("ecart_type_ips").mean().alias("ips_sd_mean"),
            pl.len().alias("n_annees_ips"),
        )
    )

    logger.info("Downloading Annuaire Éducation coordinates for IDF...")
    req2 = urllib.request.Request(ann_url, headers={"User-Agent": "lvt-idf-research/1.0"})
    ann_rows = []
    with urllib.request.urlopen(req2, timeout=60, context=_ssl_context()) as resp:
        reader = csv.DictReader(io.TextIOWrapper(resp, encoding="utf-8-sig"), delimiter=";")
        for row in reader:
            lat_s = row.get("latitude", "")
            lon_s = row.get("longitude", "")
            if not lat_s or not lon_s:
                continue
            try:
                lat = float(lat_s)
                lon = float(lon_s)
            except ValueError:
                continue
            ann_rows.append(
                {
                    "uai": (row.get("identifiant_de_l_etablissement") or "").strip().upper(),
                    "lat": lat,
                    "lon": lon,
                }
            )
    ann_df = pl.DataFrame(ann_rows).unique(subset=["uai"])

    joined = ips_agg.join(ann_df, on="uai", how="inner")
    tr = Transformer.from_crs("EPSG:4326", "EPSG:2154", always_xy=True)
    xs, ys = tr.transform(joined["lon"].to_numpy(), joined["lat"].to_numpy())
    joined = joined.with_columns(
        pl.Series("x_l93", xs),
        pl.Series("y_l93", ys),
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    joined.write_parquet(out_path, compression="zstd")
    n_pub = joined.filter(pl.col("secteur").str.contains("public")).height
    n_priv = joined.height - n_pub
    logger.info(
        "Saved %d geocoded IDF collèges (%d public, %d privé) -> %s (IPS median=%.1f, range=[%.1f, %.1f])",
        joined.height,
        n_pub,
        n_priv,
        out_path,
        float(joined["ips_mean"].median()),
        float(joined["ips_mean"].min()),
        float(joined["ips_mean"].max()),
    )
    return joined


def compute_parcel_ips_features(
    x_l93: np.ndarray,
    y_l93: np.ndarray,
    ips_df: pl.DataFrame,
) -> dict[str, np.ndarray]:
    """Attach public & private middle-school IPS metrics (STRICTLY for Stage-2 decomposition!)."""
    pub = ips_df.filter(pl.col("secteur").str.contains("public"))
    priv = ips_df.filter(~pl.col("secteur").str.contains("public"))

    pts = np.column_stack([x_l93, y_l93])
    pub_xy = np.column_stack([pub["x_l93"].to_numpy(), pub["y_l93"].to_numpy()])
    pub_ips = pub["ips_mean"].to_numpy()
    pub_sd = pub["ips_sd_mean"].to_numpy()

    tree_pub = cKDTree(pub_xy)
    d3, i3 = tree_pub.query(pts, k=3)
    # Nearest public collège (carte scolaire proxy)
    ips_nearest = pub_ips[i3[:, 0]]
    ips_sd_nearest = pub_sd[i3[:, 0]]
    dist_nearest = d3[:, 0]

    # Inverse-distance weighted average of 3 nearest public collèges (smooths catchment edges)
    w = 1.0 / np.maximum(d3, 150.0)
    ips_idw3 = np.sum(w * pub_ips[i3], axis=1) / np.sum(w, axis=1)

    # Private school option within 3 km
    if priv.height > 0:
        priv_xy = np.column_stack([priv["x_l93"].to_numpy(), priv["y_l93"].to_numpy()])
        priv_ips = priv["ips_mean"].to_numpy()
        tree_priv = cKDTree(priv_xy)
        dp, ip = tree_priv.query(pts, k=1)
        n_priv_3km = np.array([len(lst) for lst in tree_priv.query_ball_point(pts, r=3000.0)], dtype=np.float64)
        ips_priv_near = priv_ips[ip]
        dist_priv_near = dp
    else:
        n_priv_3km = np.zeros(len(x_l93), dtype=np.float64)
        ips_priv_near = np.full(len(x_l93), np.nan)
        dist_priv_near = np.full(len(x_l93), np.nan)

    return {
        "ips_college_public_nearest": ips_nearest,
        "ips_college_public_idw3": ips_idw3,
        "ips_college_public_sd": ips_sd_nearest,
        "dist_college_public_m": dist_nearest,
        "n_colleges_prives_3km": n_priv_3km,
        "ips_college_prive_nearest": ips_priv_near,
        "dist_college_prive_m": dist_priv_near,
    }


# ---------------------------------------------------------------------------
# 5. Match Sit@del Permits to DVF Mutations (Promoter TAB + Teardowns)
# ---------------------------------------------------------------------------


def attach_sitadel_flags_to_dvf(
    df: pl.DataFrame,
    pc_df: pl.DataFrame,
    pd_df: pl.DataFrame,
) -> pl.DataFrame:
    """Link DVF mutations to Sit@del PC & PD permits on the same parcel within [-12m, +42m].

    Flags:
    - `sitadel_has_pc_window`: any housing PC authorized within [-365d, +1260d] of sale
    - `sitadel_lgt_crees_max`: max dwellings created in matching PC
    - `sitadel_lgt_col_crees_max`: max collective dwellings created in matching PC
    - `sitadel_is_promoter_tab`: bare land followed/accompanied by a collective/multi-unit PC (>=4 units or >=2 collective)
    - `sitadel_is_indiv_tab`: bare land followed by single-family PC (1-2 individual units)
    - `sitadel_is_teardown`: house sale followed by a demolition permit (PD) OR a PC with demolition (nb_lgt_demolis>=1 or surf_hab_demolie>0 or emprise_sol_supprimee>0) within [-180d, +1460d]
    """
    base_keys = df.select(["id_mutation", "id_parcelle", "date_mutation", "segment"])

    # Match PC
    pc_valid = pc_df.filter(pl.col("date_autorisation").is_not_null())
    m_pc = (
        base_keys.join(pc_valid, on="id_parcelle", how="inner")
        .with_columns((pl.col("date_autorisation") - pl.col("date_mutation")).dt.total_days().alias("dt_days"))
        .filter((pl.col("dt_days") >= -365) & (pl.col("dt_days") <= 1260))
        .group_by("id_mutation")
        .agg(
            pl.len().alias("sitadel_n_pc"),
            pl.col("nb_lgt_tot_crees").max().alias("sitadel_lgt_crees_max"),
            pl.col("nb_lgt_col_crees").max().alias("sitadel_lgt_col_crees_max"),
            pl.col("nb_lgt_ind_crees").max().alias("sitadel_lgt_ind_crees_max"),
            pl.col("nb_lgt_demolis").max().alias("sitadel_lgt_demolis_max"),
            pl.col("surf_hab_creee").max().alias("sitadel_surf_hab_creee_max"),
            pl.col("surf_hab_demolie").max().alias("sitadel_surf_hab_demolie_max"),
            pl.col("emprise_sol_supprimee").max().alias("sitadel_pc_emp_sup_max"),
            pl.col("nb_niv_max").max().alias("sitadel_nb_niv_max"),
            pl.col("is_pro_demandeur").any().alias("sitadel_is_pro_pc"),
        )
    )

    # Match PD (demolition permits)
    pd_valid = pd_df.filter(pl.col("date_autorisation").is_not_null())
    m_pd = (
        base_keys.join(pd_valid, on="id_parcelle", how="inner")
        .with_columns((pl.col("date_autorisation") - pl.col("date_mutation")).dt.total_days().alias("dt_days"))
        .filter((pl.col("dt_days") >= -180) & (pl.col("dt_days") <= 1460))
        .group_by("id_mutation")
        .agg(
            pl.len().alias("sitadel_n_pd"),
            pl.col("emprise_sol_supprimee").max().alias("sitadel_pd_emp_sup_max"),
            pl.col("is_pro_demandeur").any().alias("sitadel_is_pro_pd"),
        )
    )

    out = (
        df.join(m_pc, on="id_mutation", how="left")
        .join(m_pd, on="id_mutation", how="left")
        .with_columns(
            (pl.col("sitadel_n_pc").fill_null(0) > 0).alias("sitadel_has_pc_window"),
            (pl.col("sitadel_n_pd").fill_null(0) > 0).alias("sitadel_has_pd_window"),
            pl.col("sitadel_lgt_crees_max").fill_null(0),
            pl.col("sitadel_lgt_col_crees_max").fill_null(0),
            pl.col("sitadel_lgt_demolis_max").fill_null(0),
            pl.col("sitadel_surf_hab_demolie_max").fill_null(0.0),
            pl.col("sitadel_pc_emp_sup_max").fill_null(0.0),
        )
        .with_columns(
            (
                (pl.col("sitadel_lgt_crees_max") >= 4)
                | (pl.col("sitadel_lgt_col_crees_max") >= 2)
                | (pl.col("sitadel_is_pro_pc").fill_null(False) & (pl.col("sitadel_lgt_crees_max") >= 2))
            ).alias("sitadel_is_promoter_project"),
            (
                pl.col("sitadel_has_pc_window")
                & (pl.col("sitadel_lgt_crees_max").is_between(1, 2))
                & (pl.col("sitadel_lgt_col_crees_max") == 0)
            ).alias("sitadel_is_indiv_project"),
            (
                pl.col("sitadel_has_pd_window")
                | (pl.col("sitadel_lgt_demolis_max") >= 1)
                | (pl.col("sitadel_surf_hab_demolie_max") >= 20.0)
                | (pl.col("sitadel_pc_emp_sup_max") >= 20.0)
            ).alias("sitadel_is_teardown"),
        )
    )
    return out
