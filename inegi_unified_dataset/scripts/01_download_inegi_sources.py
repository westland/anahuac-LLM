#!/usr/bin/env python3
"""
Step 1: Official INEGI 9-Dataset Open-Data Downloader & DENUE 32-State Stream Aggregator.

Downloads 100% official public INEGI releases (2024-2026) directly from inegi.org.mx:
  1. ENIGH 2024 (conjunto_de_datos_enigh2024_ns_csv.zip, ~95 MB)
  2. ENG 2025 (conjunto_de_datos_eng2025_csv.zip, ~27 MB)
  3. EMEC 2018-2026 (National + By State open data ZIPs)
  4. Censos Económicos 2024 (National + all 32 states open data ZIPs)
  5. DENUE 2026 (Streams all 33 state ZIPs [01..14, 15_1, 15_2, 16..32] directly
     into exact 6-digit SCIAN x State x Municipality x Employee-Size aggregations
     covering all ~6M active businesses while keeping disk footprint lean)
  6. IMCP 2018-2026 (Monthly Private Consumption open data ZIP + XLSX)
  7. ENDUTIH 2025 (Full 2025 ICT & E-commerce open data ZIP)
  8. ENCO (Monthly Consumer Confidence & Complementary Willingness-to-Buy XLSX)
  9. INPC (Historical monthly CSV ZIP + live product-class/city JSON CA55-CA72)

Resumable: skips already-downloaded files. Writes raw/download_manifest.json.
"""

from __future__ import annotations

import base64
import csv
import io
import json
import os
import re
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "raw"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) INEGI-Research/1.0"}

STATIC_FILES = [
    # 1. ENIGH 2024
    ("enigh2024", "conjunto_de_datos_enigh2024_ns_csv.zip",
     "https://www.inegi.org.mx/contenidos/programas/enigh/nc/2024/datosabiertos/conjunto_de_datos_enigh2024_ns_csv.zip"),
    # 2. ENG 2025
    ("eng2025", "conjunto_de_datos_eng2025_csv.zip",
     "https://www.inegi.org.mx/contenidos/programas/eng/datosabiertos/conjunto_de_datos_eng2025_csv.zip"),
    # 3. EMEC 2018-2026
    ("emec", "conjunto_de_datos_emec_mensual_nacional_csv.zip",
     "https://www.inegi.org.mx/contenidos/programas/emec/2018/datosabiertos/conjunto_de_datos_emec_mensual_nacional_csv.zip"),
    ("emec", "conjunto_de_datos_emec_mensual_entidad_federativa_csv.zip",
     "https://www.inegi.org.mx/contenidos/programas/emec/2018/datosabiertos/conjunto_de_datos_emec_mensual_entidad_federativa_csv.zip"),
    # 6. IMCP 2018-2026
    ("imcp", "conjunto_de_datos_imcp_mensual_csv.zip",
     "https://www.inegi.org.mx/contenidos/programas/imcp/2018/datosabiertos/conjunto_de_datos_imcp_mensual_csv.zip"),
    ("imcp", "cp_indice.xlsx",
     "https://www.inegi.org.mx/contenidos/programas/imcp/2018/tabulados/des/cp_indice.xlsx"),
    ("imcp", "cp_var_anual.xlsx",
     "https://www.inegi.org.mx/contenidos/programas/imcp/2018/tabulados/des/cp_var_anual.xlsx"),
    # 7. ENDUTIH 2025
    ("endutih2025", "conjunto_de_datos_endutih_2025_csv.zip",
     "https://www.inegi.org.mx/contenidos/programas/endutih/2025/datosabiertos/conjunto_de_datos_endutih_2025_csv.zip"),
    # 8. ENCO (through 2026)
    ("enco", "enco_b_indicador_de_confianza_del_consumidor.xlsx",
     "https://www.inegi.org.mx/contenidos/programas/enco/tabulados/enco_b_indicador_de_confianza_del_consumidor.xlsx"),
    ("enco", "enco_d_indicadores_complementarios.xlsx",
     "https://www.inegi.org.mx/contenidos/programas/enco/tabulados/enco_d_indicadores_complementarios.xlsx"),
    ("enco", "enco_ampliada_nuevos_desgloses_de_informacion.xlsx",
     "https://www.inegi.org.mx/contenidos/programas/enco/tabulados/enco_ampliada_nuevos_desgloses_de_informacion.xlsx"),
    ("enco", "enco_ampliada_indicadores_complementarios.xlsx",
     "https://www.inegi.org.mx/contenidos/programas/enco/tabulados/enco_ampliada_indicadores_complementarios.xlsx"),
    # 9. INPC historical CSV
    ("inpc", "inpc_indicador_mensual_csv.zip",
     "https://www.inegi.org.mx/contenidos/programas/inpc/2018/datosabiertos/inpc_indicador_mensual_csv.zip"),
]

# Employee size bracket midpoints (official INEGI DENUE per_ocu strata)
PER_OCU_MIDPOINT = {
    "0 a 5 personas": 2.5,
    "6 a 10 personas": 8.0,
    "11 a 30 personas": 20.5,
    "31 a 50 personas": 40.5,
    "51 a 100 personas": 75.5,
    "101 a 250 personas": 175.5,
    "251 y más personas": 400.0,
    "251 y mas personas": 400.0,
}


def download_file(url: str, dest: Path, retries: int = 4) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        return {"file": str(dest.relative_to(ROOT)), "bytes": dest.stat().st_size, "status": "cached"}

    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            with httpx.Client(headers=HEADERS, follow_redirects=True, timeout=180.0) as client:
                with client.stream("GET", url) as resp:
                    if resp.status_code != 200:
                        raise RuntimeError(f"HTTP {resp.status_code}")
                    total = 0
                    with tmp.open("wb") as f:
                        for chunk in resp.iter_bytes(chunk_size=1 << 17):
                            f.write(chunk)
                            total += len(chunk)
            if total < 500:
                raise RuntimeError(f"Suspiciously tiny download ({total} bytes)")
            tmp.replace(dest)
            return {"file": str(dest.relative_to(ROOT)), "bytes": total, "status": "downloaded"}
        except Exception as exc:
            last_err = exc
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Failed downloading {url}: {last_err}")


def fetch_ce2024_urls() -> list[tuple[str, str]]:
    """Query INEGI's official CE 2024 open-data list for all 33 CSV ZIPs (nac + 32 states)."""
    b64_todas = base64.b64encode(b"Todas").decode()
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    with httpx.Client(headers=HEADERS, follow_redirects=True, timeout=30.0) as client:
        for desde in (1, 101, 201):
            url = (
                "https://www.inegi.org.mx/app/api/descarga/componente/descargamasiva/lista/archivoscompaginacion"
                f"?tema=0&subtema=0&areaGeografica=0&proyecto=0&anio=0&tipodocto=12"
                f"&agrupacion={b64_todas}&idBiinegi=3366&desde={desde}&hasta={desde+99}"
                "&textoBuscar=&ordenar=orden&ingles=0&datosAbiertos=1&orden="
            )
            items = client.get(url).json()
            for it in items:
                p = it.get("pathLogico", "")
                if "_2024" in p and p not in seen:
                    seen.add(p)
                    f = (it.get("formato", "") or "").split("|")[0]
                    ext = f.split("&")[0] if "&" in f else "_csv.zip"
                    full_url = f"https://www.inegi.org.mx/contenidos{p}{ext}"
                    fname = Path(p + ext).name
                    out.append((fname, full_url))
    return sorted(out)


def fetch_inpc_live_json_tables() -> list[dict[str, Any]]:
    """Fetch official INPC product-class, subindex, and city summary JSON tables (CA55..CA70)."""
    inpc_dir = RAW_DIR / "inpc"
    inpc_dir.mkdir(parents=True, exist_ok=True)
    saved: list[dict[str, Any]] = []
    with httpx.Client(headers=HEADERS, timeout=30.0) as client:
        for num in range(55, 73):
            nc = f"CA{num}_2018"
            dest = inpc_dir / f"inpc_{nc.lower()}.json"
            if dest.exists() and dest.stat().st_size > 100:
                saved.append({"table": nc, "bytes": dest.stat().st_size, "status": "cached"})
                continue
            url = (
                "https://www.inegi.org.mx/app/tabulados/inp2/serviciocuadros/"
                f"wsDataService.svc/obtienetabuladoinp/{nc}/4/1"
            )
            try:
                r = client.get(url)
                if r.status_code == 200 and len(r.text) > 100 and r.text.strip().startswith("{"):
                    dest.write_text(r.text, encoding="utf-8")
                    saved.append({"table": nc, "bytes": len(r.text), "status": "downloaded"})
            except Exception:
                pass
    return saved


def process_denue_state_zip(zip_name: str, url: str, tmp_dir: Path) -> dict[str, Any]:
    """
    Download one DENUE state ZIP, stream-aggregate all rows by:
      (cve_ent, entidad, cve_mun, municipio, codigo_act, per_ocu)
    and capture unique SCIAN descriptions, then remove temp ZIP to keep disk clean.
    """
    tmp_zip = tmp_dir / zip_name
    download_file(url, tmp_zip)

    agg: dict[tuple[str, str, str, str, str, str], list[float]] = defaultdict(
        lambda: [0.0, 0.0, 0.0, 0.0, 0.0]  # [count, est_emp, sum_lat, sum_lon, geo_cnt]
    )
    scian_desc: dict[str, str] = {}
    rows_total = 0

    with zipfile.ZipFile(tmp_zip, "r") as zf:
        csv_members = [
            m for m in zf.namelist()
            if m.lower().endswith(".csv") and "conjunto_de_datos" in m.lower()
        ]
        if not csv_members:
            csv_members = [m for m in zf.namelist() if m.lower().endswith(".csv")]

        for member in csv_members:
            with zf.open(member, "r") as raw_f:
                # INEGI DENUE CSVs are typically latin-1 or utf-8-sig
                text_stream = io.TextIOWrapper(raw_f, encoding="latin-1", errors="replace", newline="")
                reader = csv.DictReader(text_stream)
                # Normalize column names to lowercase
                if not reader.fieldnames:
                    continue
                col_map = {c.strip().lower().lstrip("\ufeff"): c for c in reader.fieldnames}
                c_ent = col_map.get("cve_ent")
                c_ent_nom = col_map.get("entidad")
                c_mun = col_map.get("cve_mun")
                c_mun_nom = col_map.get("municipio")
                c_act = col_map.get("codigo_act")
                c_act_nom = col_map.get("nombre_act")
                c_per = col_map.get("per_ocu")
                c_lat = col_map.get("latitud")
                c_lon = col_map.get("longitud")
                if not (c_ent and c_act):
                    continue

                for row in reader:
                    rows_total += 1
                    ent_code = (row.get(c_ent) or "").strip().zfill(2)
                    ent_name = (row.get(c_ent_nom) or "").strip() if c_ent_nom else ""
                    mun_code = (row.get(c_mun) or "").strip().zfill(3) if c_mun else "000"
                    mun_name = (row.get(c_mun_nom) or "").strip() if c_mun_nom else ""
                    act_code = (row.get(c_act) or "").strip()
                    act_name = (row.get(c_act_nom) or "").strip() if c_act_nom else ""
                    per_ocu = (row.get(c_per) or "No especificado").strip() if c_per else "No especificado"

                    if act_code and act_name and act_code not in scian_desc:
                        scian_desc[act_code] = act_name

                    key = (ent_code, ent_name, mun_code, mun_name, act_code, per_ocu)
                    bucket = agg[key]
                    bucket[0] += 1.0
                    bucket[1] += PER_OCU_MIDPOINT.get(per_ocu, 3.0)
                    if c_lat and c_lon:
                        try:
                            lat = float(row[c_lat])
                            lon = float(row[c_lon])
                            if 14.0 <= lat <= 33.5 and -119.0 <= lon <= -86.0:
                                bucket[2] += lat
                                bucket[3] += lon
                                bucket[4] += 1.0
                        except (ValueError, TypeError):
                            pass

    # Delete temporary DENUE raw ZIP right away to conserve disk space
    tmp_zip.unlink(missing_ok=True)
    return {
        "zip_name": zip_name,
        "rows_total": rows_total,
        "agg": agg,
        "scian_desc": scian_desc,
    }


def download_and_aggregate_denue_all_states() -> dict[str, Any]:
    """Stream all 32 states (33 official ZIPs) of DENUE into compact CSV tables."""
    denue_dir = RAW_DIR / "denue"
    denue_dir.mkdir(parents=True, exist_ok=True)
    out_state_scian = denue_dir / "denue2026_state_scian_size.csv"
    out_mun_scian = denue_dir / "denue2026_municipality_scian.csv"
    out_catalog = denue_dir / "denue2026_scian_catalog.csv"

    if out_state_scian.exists() and out_mun_scian.exists() and out_catalog.exists():
        print("[DENUE] Already stream-aggregated; skipping re-download.")
        return {"status": "cached"}

    tmp_dir = denue_dir / "_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # All 32 Mexican states (Estado de México = 15_1 + 15_2)
    denue_zips: list[tuple[str, str]] = []
    for st in range(1, 33):
        if st == 15:
            for part in ("15_1", "15_2"):
                fn = f"denue_{part}_csv.zip"
                denue_zips.append((fn, f"https://www.inegi.org.mx/contenidos/masiva/denue/{fn}"))
        else:
            fn = f"denue_{st:02d}_csv.zip"
            denue_zips.append((fn, f"https://www.inegi.org.mx/contenidos/masiva/denue/{fn}"))

    state_size_agg: dict[tuple[str, str, str, str], list[float]] = defaultdict(
        lambda: [0.0, 0.0, 0.0, 0.0, 0.0]
    )
    mun_scian_agg: dict[tuple[str, str, str, str, str], list[float]] = defaultdict(
        lambda: [0.0, 0.0, 0.0, 0.0, 0.0]
    )
    scian_catalog: dict[str, str] = {}
    total_businesses = 0
    states_done = 0

    t0 = time.time()
    print(f"[DENUE] Streaming all {len(denue_zips)} official state ZIPs (all 32 states)...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {
            ex.submit(process_denue_state_zip, fn, url, tmp_dir): fn
            for fn, url in denue_zips
        }
        for fut in as_completed(futs):
            fn = futs[fut]
            res = fut.result()
            states_done += 1
            total_businesses += res["rows_total"]
            scian_catalog.update(res["scian_desc"])

            for (ent_c, ent_n, mun_c, mun_n, act_c, per_ocu), vals in res["agg"].items():
                sk = (ent_c, ent_n, act_c, per_ocu)
                sb = state_size_agg[sk]
                for i in range(5):
                    sb[i] += vals[i]

                mk = (ent_c, ent_n, mun_c, mun_n, act_c)
                mb = mun_scian_agg[mk]
                for i in range(5):
                    mb[i] += vals[i]

            if states_done % 5 == 0 or states_done == len(denue_zips):
                print(
                    f"  [DENUE {states_done}/{len(denue_zips)}] {fn} | "
                    f"cumulative={total_businesses:,} businesses | "
                    f"unique_scian={len(scian_catalog)} | elapsed={time.time()-t0:.0f}s",
                    flush=True,
                )

    # Write clean UTF-8 CSV outputs
    with out_state_scian.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "state_code", "state_name", "scian_6", "scian_name", "size_bracket",
            "establishments", "est_employment", "centroid_lat", "centroid_lon",
        ])
        for (ent_c, ent_n, act_c, per_ocu), vals in sorted(state_size_agg.items()):
            cnt, emp, slat, slon, gcnt = vals
            lat = round(slat / gcnt, 5) if gcnt > 0 else ""
            lon = round(slon / gcnt, 5) if gcnt > 0 else ""
            w.writerow([
                ent_c, ent_n, act_c, scian_catalog.get(act_c, ""), per_ocu,
                int(cnt), round(emp, 1), lat, lon,
            ])

    with out_mun_scian.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "state_code", "state_name", "mun_code", "mun_name", "scian_6",
            "establishments", "est_employment", "centroid_lat", "centroid_lon",
        ])
        for (ent_c, ent_n, mun_c, mun_n, act_c), vals in sorted(mun_scian_agg.items()):
            cnt, emp, slat, slon, gcnt = vals
            lat = round(slat / gcnt, 5) if gcnt > 0 else ""
            lon = round(slon / gcnt, 5) if gcnt > 0 else ""
            w.writerow([
                ent_c, ent_n, mun_c, mun_n, act_c,
                int(cnt), round(emp, 1), lat, lon,
            ])

    with out_catalog.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scian_6", "scian_name"])
        for code, desc in sorted(scian_catalog.items()):
            w.writerow([code, desc])

    # Remove empty tmp dir
    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    return {
        "status": "aggregated",
        "total_businesses": total_businesses,
        "unique_scian_6": len(scian_catalog),
        "state_scian_size_rows": len(state_size_agg),
        "mun_scian_rows": len(mun_scian_agg),
        "elapsed_sec": round(time.time() - t0, 1),
    }


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    manifest: dict[str, Any] = {"static": [], "ce2024": [], "inpc_json": [], "denue": {}}

    print("=== A. Downloading ENIGH 2024, ENG 2025, EMEC, IMCP, ENDUTIH 2025, ENCO, INPC ===", flush=True)
    with ThreadPoolExecutor(max_workers=5) as ex:
        futs = {
            ex.submit(download_file, url, RAW_DIR / sub / fname): (sub, fname, url)
            for sub, fname, url in STATIC_FILES
        }
        for fut in as_completed(futs):
            sub, fname, url = futs[fut]
            res = fut.result()
            manifest["static"].append({**res, "dataset": sub, "url": url})
            print(
                f"  [{res['status']:10s}] {sub:12s} {fname} ({res['bytes']/(1024*1024):.2f} MB)",
                flush=True,
            )

    print("\n=== B. Fetching live INPC product-class & city JSON tables (CA55..CA72) ===", flush=True)
    manifest["inpc_json"] = fetch_inpc_live_json_tables()
    print(f"  Fetched {len(manifest['inpc_json'])} INPC live JSON tables.", flush=True)

    print("\n=== C. Downloading Censos Económicos 2024 (National + all 32 states) ===", flush=True)
    ce_urls = fetch_ce2024_urls()
    print(f"  Discovered {len(ce_urls)} official CE 2024 CSV ZIPs.", flush=True)
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {
            ex.submit(download_file, url, RAW_DIR / "ce2024" / fname): (fname, url)
            for fname, url in ce_urls
        }
        for fut in as_completed(futs):
            fname, url = futs[fut]
            res = fut.result()
            manifest["ce2024"].append({**res, "url": url})
    ce_mb = sum(x["bytes"] for x in manifest["ce2024"]) / (1024 * 1024)
    print(f"  CE 2024 complete: {len(manifest['ce2024'])} ZIPs ({ce_mb:.1f} MB total).", flush=True)

    print("\n=== D. Downloading & Stream-Aggregating DENUE 2026 (all 32 states) ===", flush=True)
    manifest["denue"] = download_and_aggregate_denue_all_states()
    print("  DENUE summary:", json.dumps(manifest["denue"], indent=2), flush=True)

    manifest["total_elapsed_sec"] = round(time.time() - t_start, 1)
    (RAW_DIR / "download_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n=== ALL 9 OFFICIAL INEGI DATASETS DOWNLOADED IN {manifest['total_elapsed_sec']}s ===")


if __name__ == "__main__":
    main()
