#!/usr/bin/env python3
"""
Step 2: Unified 9-Dataset INEGI Consumer & Market ETL Pipeline
Organized by Canonical Industry (SCIAN) and Product Class (CCIF/COICOP 2018).

Integrates ALL 9 official INEGI datasets downloaded in raw/:
  Demand Side:
    1. ENIGH 2024 (gastoshogar + gastospersona + concentradohogar; weighted MXN, deciles, channels, payments)
    2. ENG 2025 (gastoshogar + gastospersona; 2025 Q1-Q4 seasonality by product class & state)
  Supply / Business Side:
    3. Censos Económicos 2024 (National + all 32 states by SCIAN 2/3/4/6-digit)
    4. DENUE 2026 (All 32 states: 6.15M businesses by 6-digit SCIAN x State x Size & Municipality)
    5. EMEC 2008-2026 (Monthly Wholesale SCIAN 43 & Retail SCIAN 46 indices, national & by state)
  Macro, E-Commerce, Confidence & Prices:
    6. IMCP 1993-2026 (Monthly Private Consumption by domestic durable/semi/non-durable/services & imported)
    7. ENDUTIH 2025 (Weighted e-commerce adoption, 20 online product categories, barriers, delivery & payment)
    8. ENCO 2001-2026 (Monthly Consumer Confidence ICC & complementary willingness-to-buy series)
    9. INPC 2003-2026 (Monthly CPI & inflation by subindex, Objeto del Gasto product groups, 55 cities, movers)

Produces:
  - inegi_mexico_market_master.db                        (Single unified SQLite database + FTS5 index)
  - exports/master_unified_by_product_class.csv          (Wide unified table per 4-digit CCIF Product Class)
  - exports/master_unified_by_industry_scian.csv         (Wide unified table per SCIAN Industry Class)
  - exports/master_unified_long_facts.csv.gz             (Single tidy long-format dataset across all 9 sources)
  - exports/fact_*.csv                                   (Clean per-pillar normalized CSVs)
  - exports/dim_taxonomy_crosswalk.csv                   (Explicit CCIF Product Class <-> SCIAN Industry bridge)
  - exports/unsloth_studio_inegi_industry_profiles.jsonl (Structured profiles ready for Unsloth Studio / RAG)
  - exports/unsloth_studio_inegi_profiles.csv
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import math
import re
import sqlite3
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import openpyxl

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "raw"
EXPORT_DIR = ROOT / "exports"
DB_PATH = ROOT / "inegi_mexico_market_master.db"

# ---------------------------------------------------------------------------
# 1. Official Mexican States (00 = Nacional, 01..32)
# ---------------------------------------------------------------------------
STATES = {
    "00": ("Nacional", "NAC"),
    "01": ("Aguascalientes", "AGS"),
    "02": ("Baja California", "BC"),
    "03": ("Baja California Sur", "BCS"),
    "04": ("Campeche", "CAMP"),
    "05": ("Coahuila de Zaragoza", "COAH"),
    "06": ("Colima", "COL"),
    "07": ("Chiapas", "CHIS"),
    "08": ("Chihuahua", "CHIH"),
    "09": ("Ciudad de México", "CDMX"),
    "10": ("Durango", "DGO"),
    "11": ("Guanajuato", "GTO"),
    "12": ("Guerrero", "GRO"),
    "13": ("Hidalgo", "HGO"),
    "14": ("Jalisco", "JAL"),
    "15": ("Estado de México", "MEX"),
    "16": ("Michoacán de Ocampo", "MICH"),
    "17": ("Morales" if False else "Morelos", "MOR"),
    "18": ("Nayarit", "NAY"),
    "19": ("Nuevo León", "NL"),
    "20": ("Oaxaca", "OAX"),
    "21": ("Puebla", "PUE"),
    "22": ("Querétaro", "QRO"),
    "23": ("Quintana Roo", "QROO"),
    "24": ("San Luis Potosí", "SLP"),
    "25": ("Sinaloa", "SIN"),
    "26": ("Sonora", "SON"),
    "27": ("Tabasco", "TAB"),
    "28": ("Tamaulipas", "TAMPS"),
    "29": ("Tlaxcala", "TLAX"),
    "30": ("Veracruz de Ignacio de la Llave", "VER"),
    "31": ("Yucatán", "YUC"),
    "32": ("Zacatecas", "ZAC"),
}

# ---------------------------------------------------------------------------
# 2. Canonical CCIF/COICOP 2018 Divisions & Explicit SCIAN Industry Crosswalk
# ---------------------------------------------------------------------------
CCIF_DIVISIONS: dict[str, dict[str, Any]] = {
    "01": {
        "name_es": "Alimentos y bebidas no alcohólicas",
        "name_en": "Food and Non-Alcoholic Beverages",
        "primary_scian_3": "461",
        "secondary_scian_3": "431,311,462",
        "imcp_bucket": "Nacional|Bienes|No duradero",
        "inpc_obj_group": "1. Alimentos, bebidas y tabaco",
        "enco_indicator": "P7_alimentos_ropa_calzado",
        "endutih_cat_codes": "P7_24_6",
    },
    "02": {
        "name_es": "Bebidas alcohólicas y tabaco",
        "name_en": "Alcoholic Beverages and Tobacco",
        "primary_scian_3": "461",
        "secondary_scian_3": "431,312",
        "imcp_bucket": "Nacional|Bienes|No duradero",
        "inpc_obj_group": "1. Alimentos, bebidas y tabaco",
        "enco_indicator": "P7_alimentos_ropa_calzado",
        "endutih_cat_codes": "P7_24_6",
    },
    "03": {
        "name_es": "Prendas de vestir y calzado",
        "name_en": "Clothing and Footwear",
        "primary_scian_3": "463",
        "secondary_scian_3": "432,315,316,462",
        "imcp_bucket": "Nacional|Bienes|Semi duradero",
        "inpc_obj_group": "2. Ropa, calzado y accesorios",
        "enco_indicator": "P7_alimentos_ropa_calzado",
        "endutih_cat_codes": "P7_24_12",
    },
    "04": {
        "name_es": "Vivienda, agua, electricidad, gas y combustibles",
        "name_en": "Housing, Water, Electricity, Gas and Fuels",
        "primary_scian_3": "221",
        "secondary_scian_3": "531,467,236,468",
        "imcp_bucket": "Nacional|Servicios",
        "inpc_obj_group": "3. Vivienda",
        "enco_indicator": "P15_comprar_remodelar_casa",
        "endutih_cat_codes": "",
    },
    "05": {
        "name_es": "Muebles, artículos para el hogar y mantenimiento doméstico",
        "name_en": "Furnishings, Household Equipment and Maintenance",
        "primary_scian_3": "466",
        "secondary_scian_3": "467,337,335,435",
        "imcp_bucket": "Nacional|Bienes|Duradero",
        "inpc_obj_group": "4. Muebles, aparatos y accesorios domésticos",
        "enco_indicator": "P8_bienes_duraderos",
        "endutih_cat_codes": "P7_24_13,P7_24_10",
    },
    "06": {
        "name_es": "Salud (medicamentos, consultas y servicios médicos)",
        "name_en": "Health (Pharmaceuticals, Medical & Hospital Services)",
        "primary_scian_3": "464",
        "secondary_scian_3": "621,622,433,325",
        "imcp_bucket": "Nacional|Servicios",
        "inpc_obj_group": "5. Salud y cuidado personal",
        "enco_indicator": "ICC_general",
        "endutih_cat_codes": "P7_24_17",
    },
    "07": {
        "name_es": "Transporte (vehículos, combustibles y movilidad)",
        "name_en": "Transport (Vehicles, Parts, Fuel and Mobility)",
        "primary_scian_3": "468",
        "secondary_scian_3": "485,481,436,336,811",
        "imcp_bucket": "Importado|Bienes|Duradero",
        "inpc_obj_group": "6. Transporte",
        "enco_indicator": "P14_comprar_automovil",
        "endutih_cat_codes": "P7_24_14,P7_24_19,P7_24_8",
    },
    "08": {
        "name_es": "Información y comunicaciones (telefonía, internet y equipos)",
        "name_en": "Information and Communications (Mobile, Internet, Devices)",
        "primary_scian_3": "517",
        "secondary_scian_3": "466,518,519,435",
        "imcp_bucket": "Nacional|Servicios",
        "inpc_obj_group": "6. Transporte",
        "enco_indicator": "P8_bienes_duraderos",
        "endutih_cat_codes": "P7_24_4,P7_24_3,P7_24_18",
    },
    "09": {
        "name_es": "Recreación, deporte, electrónica de consumo y cultura",
        "name_en": "Recreation, Sports, Consumer Electronics and Culture",
        "primary_scian_3": "465",
        "secondary_scian_3": "711,713,512,466,511",
        "imcp_bucket": "Nacional|Bienes|Semi duradero",
        "inpc_obj_group": "7. Educación y esparcimiento",
        "enco_indicator": "P9_vacaciones",
        "endutih_cat_codes": "P7_24_1,P7_24_2,P7_24_5,P7_24_7,P7_24_10,P7_24_16",
    },
    "10": {
        "name_es": "Servicios de educación",
        "name_en": "Education Services",
        "primary_scian_3": "611",
        "secondary_scian_3": "465,511",
        "imcp_bucket": "Nacional|Servicios",
        "inpc_obj_group": "7. Educación y esparcimiento",
        "enco_indicator": "ICC_general",
        "endutih_cat_codes": "P7_24_1",
    },
    "11": {
        "name_es": "Restaurantes y servicios de alojamiento",
        "name_en": "Restaurants and Accommodation Services",
        "primary_scian_3": "722",
        "secondary_scian_3": "721,461",
        "imcp_bucket": "Nacional|Servicios",
        "inpc_obj_group": "8. Otros servicios",
        "enco_indicator": "P9_vacaciones",
        "endutih_cat_codes": "P7_24_6,P7_24_9",
    },
    "12": {
        "name_es": "Seguros y servicios financieros",
        "name_en": "Insurance and Financial Services",
        "primary_scian_3": "522",
        "secondary_scian_3": "524,523",
        "imcp_bucket": "Nacional|Servicios",
        "inpc_obj_group": "8. Otros servicios",
        "enco_indicator": "P10_ahorro_actual",
        "endutih_cat_codes": "P7_24_15",
    },
    "13": {
        "name_es": "Cuidado personal, protección social y bienes diversos",
        "name_en": "Personal Care, Social Protection and Miscellaneous Goods",
        "primary_scian_3": "464",
        "secondary_scian_3": "812,465,463,469",
        "imcp_bucket": "Nacional|Bienes|No duradero",
        "inpc_obj_group": "5. Salud y cuidado personal",
        "enco_indicator": "P7_alimentos_ropa_calzado",
        "endutih_cat_codes": "P7_24_11,P7_24_20",
    },
    "17": {
        "name_es": "Artículos domésticos diversos y erogaciones auxiliares",
        "name_en": "Miscellaneous Household Goods and Auxiliary Outlays",
        "primary_scian_3": "466",
        "secondary_scian_3": "462,465,469",
        "imcp_bucket": "Nacional|Bienes|Semi duradero",
        "inpc_obj_group": "4. Muebles, aparatos y accesorios domésticos",
        "enco_indicator": "ICC_general",
        "endutih_cat_codes": "P7_24_13,P7_24_20",
    },
    "18": {
        "name_es": "Despensas, paquetes combinados y transferencias del hogar",
        "name_en": "Bundled Groceries, Packages and Household Transfers",
        "primary_scian_3": "462",
        "secondary_scian_3": "461,469",
        "imcp_bucket": "Nacional|Bienes|No duradero",
        "inpc_obj_group": "1. Alimentos, bebidas y tabaco",
        "enco_indicator": "ICC_general",
        "endutih_cat_codes": "P7_24_6,P7_24_20",
    },
    "T9": {
        "name_es": "Transferencias y regalos en especie entre hogares",
        "name_en": "In-Kind Transfers and Household Gifts",
        "primary_scian_3": "462",
        "secondary_scian_3": "461,463,465",
        "imcp_bucket": "Nacional|Bienes|No duradero",
        "inpc_obj_group": "Índice general",
        "enco_indicator": "ICC_general",
        "endutih_cat_codes": "",
    },
}

# Granular 3-digit / 4-digit CCIF overrides -> exact SCIAN 4-digit or 3-digit supplying industry
CCIF_PREFIX_TO_SCIAN4: dict[str, tuple[str, str]] = {
    "0111": ("4611", "Pan, cereales, tortillas y granos (Abarrotes / Panaderías)"),
    "0112": ("4611", "Carnes frescas y procesadas (Carnicerías / Autoservicio)"),
    "0113": ("4611", "Pescados y mariscos"),
    "0114": ("4611", "Leche, lácteos y huevo"),
    "0115": ("4611", "Aceites y grasas comestibles"),
    "0116": ("4611", "Frutas frescas y procesadas"),
    "0117": ("4611", "Verduras, legumbres y tubérculos"),
    "0118": ("4611", "Azúcar, confitería y postres"),
    "0119": ("4611", "Productos alimenticios diversos y condimentos"),
    "0121": ("4611", "Café, té y cacao"),
    "0122": ("4612", "Aguas, refrescos y jugos embotellados"),
    "0126": ("4612", "Refrescos, aguas y bebidas embotelladas"),
    "0211": ("4612", "Destilados y licores"),
    "0212": ("4612", "Vinos"),
    "0213": ("4612", "Cervezas"),
    "0230": ("4612", "Tabaco y cigarrillos"),
    "0311": ("4631", "Telas, mercería y materiales textiles"),
    "0312": ("4632", "Prendas de vestir (ropa hombre, mujer, niños)"),
    "0313": ("4632", "Otros artículos y accesorios de vestir"),
    "0314": ("8122", "Limpieza, lavandería y reparación de ropa"),
    "0321": ("4633", "Calzado"),
    "0322": ("8114", "Reparación y alquiler de calzado"),
    "0411": ("5311", "Alquiler de vivienda"),
    "0431": ("4671", "Materiales para mantenimiento y reparación de vivienda"),
    "0432": ("2389", "Servicios de mantenimiento y reparación de vivienda"),
    "0441": ("2213", "Suministro de agua"),
    "0451": ("2211", "Electricidad residencial"),
    "0452": ("4684", "Gas LP y gas natural doméstico"),
    "0462": ("5311", "Renta y alquiler de vivienda (efectivo y estimado)"),
    "0511": ("4661", "Muebles y artículos decorativos del hogar"),
    "0520": ("4661", "Textiles para el hogar (blancos, cortinas)"),
    "0531": ("4661", "Electrodomésticos grandes y línea blanca"),
    "0532": ("4661", "Electrodomésticos pequeños"),
    "0540": ("4661", "Cristalería, vajilla y utensilios domésticos"),
    "0551": ("4671", "Herramientas y equipo motorizado para hogar y jardín"),
    "0561": ("4611", "Artículos de limpieza y bienes no duraderos del hogar"),
    "0562": ("8141", "Servicios domésticos y de limpieza del hogar"),
    "0611": ("4641", "Medicamentos y productos farmacéuticos"),
    "0612": ("4641", "Productos médicos, lentes y ortopedia"),
    "0621": ("6211", "Consultas médicas ambulatorias"),
    "0622": ("6212", "Servicios odontológicos"),
    "0623": ("6215", "Laboratorios clínicos y diagnóstico"),
    "0631": ("6221", "Servicios hospitalarios"),
    "0711": ("4681", "Automóviles nuevos y usados"),
    "0712": ("4683", "Motocicletas"),
    "0713": ("4652", "Bicicletas y movilidad ligera"),
    "0721": ("4682", "Refacciones, llantas y accesorios automotrices"),
    "0722": ("4684", "Gasolinas, diésel y lubricantes"),
    "0723": ("8111", "Mantenimiento y reparación de vehículos"),
    "0731": ("4821", "Transporte ferroviario / metro"),
    "0732": ("4853", "Transporte urbano, autobús, taxi y apps (Uber/DiDi)"),
    "0733": ("4811", "Transporte aéreo de pasajeros"),
    "0811": ("4662", "Teléfonos celulares y equipo de comunicaciones"),
    "0813": ("4662", "Computadoras, laptops, tablets y periféricos"),
    "0814": ("4662", "Televisores y equipos de audio/video"),
    "0830": ("5173", "Servicios de telefonía móvil, fija e internet"),
    "0832": ("5173", "Telefonía celular y recargas de tiempo aire"),
    "0833": ("5173", "Servicios de acceso a internet residencial y móvil"),
    "0834": ("5173", "Paquetes triple-play, internet y TV de paga"),
    "0911": ("4662", "Cámaras y equipo fotográfico/óptico"),
    "0921": ("4652", "Artículos deportivos, campismo y juguetes"),
    "0931": ("4659", "Jardinería, plantas y flores"),
    "0932": ("4659", "Mascotas, alimento y servicios veterinarios"),
    "0941": ("7139", "Servicios deportivos y gimnasios"),
    "0942": ("7111", "Cine, espectáculos, conciertos y streaming"),
    "0951": ("4653", "Libros, revistas y papelería"),
    "0960": ("5615", "Paquetes turísticos y agencias de viajes"),
    "0974": ("4653", "Papelería, cuadernos y útiles escolares"),
    "1010": ("6111", "Educación preescolar y primaria"),
    "1020": ("6111", "Educación secundaria"),
    "1030": ("6111", "Educación media superior / bachillerato"),
    "1040": ("6113", "Educación superior / universitaria"),
    "1050": ("6116", "Cursos, idiomas y capacitación"),
    "1111": ("7225", "Restaurantes, fondas, cafés y comida fuera del hogar"),
    "1120": ("7211", "Hoteles, moteles y alojamiento temporal"),
    "1211": ("5241", "Seguros de vida, salud y automóvil"),
    "1221": ("5221", "Comisiones y servicios bancarios/financieros"),
    "1311": ("4641", "Cuidado personal, cosméticos y aparatos de belleza"),
    "1312": ("4641", "Artículos de higiene, aseo personal y cosméticos"),
    "1313": ("8121", "Estéticas, barberías y servicios personales"),
    "1321": ("4651", "Joyería, relojes y artículos personales"),
    "1390": ("5411", "Servicios profesionales, legales y administrativos"),
    "1716": ("9312", "Impuesto predial, tenencia vehicular y seguridad hogar"),
    "1731": ("4671", "Instalaciones domésticas, tanques de gas y paneles solares"),
    "1734": ("8131", "Cuotas, contribuciones y gastos comunitarios"),
    "1811": ("4621", "Despensas y paquetes combinados de alimentos y bebidas"),
    "T901": ("4611", "Regalos en especie de alimentos, bebidas y tabaco"),
}

# Reverse lookup: SCIAN 3-digit -> primary CCIF divisions
SCIAN3_TO_CCIF: dict[str, list[str]] = defaultdict(list)
for _div, _meta in CCIF_DIVISIONS.items():
    SCIAN3_TO_CCIF[_meta["primary_scian_3"]].append(_div)
    for _s in _meta["secondary_scian_3"].split(","):
        if _s.strip() and _div not in SCIAN3_TO_CCIF[_s.strip()]:
            SCIAN3_TO_CCIF[_s.strip()].append(_div)

# ENDUTIH 2025 P7_24_1..20 exact catalog + CCIF & SCIAN mapping
ENDUTIH_ECOMM_CATEGORIES = [
    ("P7_24_1", "Libros (incluye libros electrónicos)", "09", "0951", "4653"),
    ("P7_24_2", "Música y videos", "09", "0942", "5121"),
    ("P7_24_3", "Computadoras, laptops o tablets", "08", "0813", "4662"),
    ("P7_24_4", "Celulares o accesorios", "08", "0811", "4662"),
    ("P7_24_5", "Programas y/o aplicaciones (software)", "09", "0942", "5112"),
    ("P7_24_6", "Alimentos y bebidas", "01", "0119", "4611"),
    ("P7_24_7", "Entradas o reservaciones de eventos de entretenimiento", "09", "0942", "7111"),
    ("P7_24_8", "Productos de viaje (boletos, alquiler de autos)", "07", "0733", "5615"),
    ("P7_24_9", "Servicios de alojamiento y hospedaje (Airbnb, Booking)", "11", "1120", "7211"),
    ("P7_24_10", "Aparatos electrónicos", "05", "0531", "4662"),
    ("P7_24_11", "Productos de higiene personal, belleza y cosméticos", "13", "1311", "4641"),
    ("P7_24_12", "Artículos de uso personal, ropa y accesorios", "03", "0312", "4632"),
    ("P7_24_13", "Artículos para el hogar", "05", "0511", "4661"),
    ("P7_24_14", "Vehículos o refacciones", "07", "0721", "4682"),
    ("P7_24_15", "Productos financieros (acciones, seguros, planes)", "12", "1211", "5221"),
    ("P7_24_16", "Consolas de videojuegos y juegos", "09", "0921", "4652"),
    ("P7_24_17", "Artículos de salud (medicinas, ortopedia)", "06", "0611", "4641"),
    ("P7_24_18", "Equipo fotográfico, telecomunicaciones o audio/video", "08", "0814", "4662"),
    ("P7_24_19", "Transporte por plataforma (Uber, DiDi, Cabify)", "07", "0732", "4853"),
    ("P7_24_20", "Otro producto o servicio en línea", "13", "1390", "4691"),
]

ENDUTIH_BARRIERS = [
    ("P7_22_1", "Prefiere realizar la compra en persona"),
    ("P7_22_2", "No le interesa o no lo necesita"),
    ("P7_22_3", "Falta de recursos económicos"),
    ("P7_22_4", "Desconfía de la calidad del producto"),
    ("P7_22_5", "Desconfía de la seguridad del proceso/pago"),
    ("P7_22_6", "No cuenta con tarjeta o servicio financiero"),
    ("P7_22_7", "No sabe cómo hacerlo"),
    ("P7_22_8", "No le permiten realizarlo"),
    ("P7_22_9", "Considera no tener edad suficiente"),
    ("P7_22_10", "Otra razón"),
]

ENDUTIH_PAYMENTS = [
    ("P7_32_1", "Tarjeta de débito"),
    ("P7_32_2", "Tarjeta de crédito"),
    ("P7_32_3", "Transferencias bancarias"),
    ("P7_32_4", "PayPal / Mercado Pago / medios electrónicos"),
]

ENDUTIH_DELIVERY = [
    ("P7_25_1", "Servicio de paquetería / mensajería"),
    ("P7_25_2", "Entrega directa del vendedor"),
    ("P7_25_3", "Recolección en punto de venta"),
    ("P7_25_4", "Entrega en línea / descarga digital"),
    ("P7_25_5", "Otro medio de entrega"),
]

MONTH_ES_TO_NUM = {
    "enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6,
    "julio": 7, "agosto": 8, "septiembre": 9, "octubre": 10, "noviembre": 11, "diciembre": 12,
}


def ffloat(val: Any) -> float:
    if val is None:
        return 0.0
    s = str(val).strip().replace(",", "")
    if not s or s in ("ND", "NA", "N/A", "-", "*"):
        return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def load_csv_dict_from_zip(zf: zipfile.ZipFile, member: str, key_col: str, val_col: str) -> dict[str, str]:
    out: dict[str, str] = {}
    with zf.open(member) as f:
        rdr = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig", errors="replace"))
        for r in rdr:
            k = (r.get(key_col) or "").strip()
            v = (r.get(val_col) or "").strip()
            if k:
                out[k] = v
    return out


# ===========================================================================
# PILLAR 1: DEMAND SIDE — ENIGH 2024 & ENG 2025
# ===========================================================================
def parse_enigh2024() -> dict[str, Any]:
    t0 = time.time()
    zpath = RAW_DIR / "enigh2024/conjunto_de_datos_enigh2024_ns_csv.zip"
    print("[1/9] Parsing ENIGH 2024 (concentradohogar + gastoshogar + gastospersona)...", flush=True)

    with zipfile.ZipFile(zpath) as zf:
        gastos_cat = load_csv_dict_from_zip(
            zf, "conjunto_de_datos_gastoshogar_enigh2024_ns/catalogos/gastos.csv", "gastos", "descripcion"
        )
        gastos_cat_p = load_csv_dict_from_zip(
            zf, "conjunto_de_datos_gastospersona_enigh2024_ns/catalogos/gastos.csv", "gastos", "descripcion"
        )
        gastos_cat.update(gastos_cat_p)

        forma_cat = load_csv_dict_from_zip(
            zf, "conjunto_de_datos_gastoshogar_enigh2024_ns/catalogos/forma_pag.csv", "forma_pag", "descripcion"
        )
        lugar_cat = load_csv_dict_from_zip(
            zf, "conjunto_de_datos_gastoshogar_enigh2024_ns/catalogos/lugar_comp.csv", "lugar_comp", "descripcion"
        )

        # 1a. Read concentradohogar to compute exact weighted national Income Deciles (1..10)
        hh_rows: list[tuple[str, str, float, float, str]] = []
        with zf.open(
            "conjunto_de_datos_concentradohogar_enigh2024_ns/conjunto_de_datos/conjunto_de_datos_concentradohogar_enigh2024_ns.csv"
        ) as f:
            rdr = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig", errors="replace"))
            for r in rdr:
                key = f"{r['folioviv'].strip()}_{r['foliohog'].strip()}"
                ing = ffloat(r.get("ing_cor"))
                fac = ffloat(r.get("factor"))
                ent = (r.get("ubica_geo") or "")[:2].zfill(2)
                hh_rows.append((key, ent, ing, fac, r.get("est_socio", "").strip()))

        hh_rows.sort(key=lambda x: x[2])
        total_hh_weight = sum(x[3] for x in hh_rows)
        hh_decile: dict[str, int] = {}
        cum = 0.0
        for key, _ent, _ing, fac, _es in hh_rows:
            cum += fac
            dec = min(10, max(1, int(math.ceil(10.0 * cum / max(total_hh_weight, 1.0)))))
            hh_decile[key] = dec

        print(f"    ENIGH 2024 households: {len(hh_rows):,} sampled ({total_hh_weight:,.0f} weighted)", flush=True)

        # Aggregators
        # By (state, ccif_class_4, clave_6): [weighted_tri_mxn, weighted_nm_mxn, weighted_records,
        #                                    low_dec_mxn, mid_dec_mxn, high_dec_mxn,
        #                                    cash_mxn, card_dig_mxn, modern_mxn, trad_mxn, online_mxn]
        item_state_agg: dict[tuple[str, str, str], list[float]] = defaultdict(lambda: [0.0] * 11)
        class_state_agg: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0] * 11)
        # Track distinct buying households per 4-digit product class nationally
        class_hh_seen: dict[str, set[str]] = defaultdict(set)
        class_hh_weight: dict[str, float] = defaultdict(float)
        # Channel x Payment per 4-digit product class (national)
        chan_pay_agg: dict[tuple[str, str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])

        # Channel buckets for lugar_comp
        MODERN_CH = {"06", "07", "09", "10"}        # Supermarkets, Dept, Membership, Convenience
        TRAD_CH = {"01", "02", "03", "04", "15", "16"}  # Mercado, Tianguis, Ambulante, Abarrotes, Diconsa/Liconsa
        ONLINE_CH = {"18"}                          # Internet
        CASH_PAY = {"01"}                           # Efectivo
        DIGITAL_PAY = {"03", "04", "05", "06", "09"}  # Domiciliación, Transfer, Credit, Debit, Mobile Pay

        def ingest_gastos_csv(member: str, has_lugar: bool) -> int:
            n_rows = 0
            with zf.open(member) as f:
                rdr = csv.reader(io.TextIOWrapper(f, encoding="utf-8-sig", errors="replace"))
                hdr = [c.strip() for c in next(rdr)]
                idx = {c: i for i, c in enumerate(hdr)}
                i_viv, i_hog, i_clv = idx["folioviv"], idx["foliohog"], idx["clave"]
                i_ent, i_fac = idx["entidad"], idx["factor"]
                i_gtri, i_gnm = idx["gasto_tri"], idx["gas_nm_tri"]
                i_fp = idx["forma_pag1"]
                i_lc = idx.get("lugar_comp", -1) if has_lugar else -1
                for r in rdr:
                    n_rows += 1
                    clave = r[i_clv].strip()
                    if len(clave) < 4:
                        continue
                    cls4 = clave[:4]
                    ent = r[i_ent].strip().zfill(2)
                    s_gtri = r[i_gtri].strip()
                    s_gnm = r[i_gnm].strip()
                    g_tri = float(s_gtri) if s_gtri else 0.0
                    g_nm = float(s_gnm) if s_gnm else 0.0
                    if g_tri <= 0.0 and g_nm <= 0.0:
                        continue
                    fac = float(r[i_fac]) if r[i_fac].strip() else 0.0
                    w_mon = g_tri * fac
                    w_nm = g_nm * fac
                    hh_key = f"{r[i_viv].strip()}_{r[i_hog].strip()}"
                    dec = hh_decile.get(hh_key, 5)
                    fp = r[i_fp].strip().zfill(2) if r[i_fp].strip() else "00"
                    lc = (r[i_lc].strip().zfill(2) if (i_lc >= 0 and r[i_lc].strip()) else "00")

                    is_low = w_mon if dec <= 3 else 0.0
                    is_mid = w_mon if 4 <= dec <= 7 else 0.0
                    is_high = w_mon if dec >= 8 else 0.0
                    is_cash = w_mon if fp in CASH_PAY else 0.0
                    is_dig = w_mon if fp in DIGITAL_PAY else 0.0
                    is_mod = w_mon if lc in MODERN_CH else 0.0
                    is_trad = w_mon if lc in TRAD_CH else 0.0
                    is_onl = w_mon if lc in ONLINE_CH else 0.0

                    for target in (item_state_agg[(ent, cls4, clave)], item_state_agg[("00", cls4, clave)]):
                        target[0] += w_mon
                        target[1] += w_nm
                        target[2] += fac
                        target[3] += is_low
                        target[4] += is_mid
                        target[5] += is_high
                        target[6] += is_cash
                        target[7] += is_dig
                        target[8] += is_mod
                        target[9] += is_trad
                        target[10] += is_onl

                    for target in (class_state_agg[(ent, cls4)], class_state_agg[("00", cls4)]):
                        target[0] += w_mon
                        target[1] += w_nm
                        target[2] += fac
                        target[3] += is_low
                        target[4] += is_mid
                        target[5] += is_high
                        target[6] += is_cash
                        target[7] += is_dig
                        target[8] += is_mod
                        target[9] += is_trad
                        target[10] += is_onl

                    if w_mon > 0.0:
                        if hh_key not in class_hh_seen[cls4]:
                            class_hh_seen[cls4].add(hh_key)
                            class_hh_weight[cls4] += fac
                        cp = chan_pay_agg[(cls4, lc, fp)]
                        cp[0] += w_mon
                        cp[1] += fac
            return n_rows

        n_gh = ingest_gastos_csv(
            "conjunto_de_datos_gastoshogar_enigh2024_ns/conjunto_de_datos/conjunto_de_datos_gastoshogar_enigh2024_ns.csv",
            has_lugar=True,
        )
        n_gp = ingest_gastos_csv(
            "conjunto_de_datos_gastospersona_enigh2024_ns/conjunto_de_datos/conjunto_de_datos_gastospersona_enigh2024_ns.csv",
            has_lugar=False,
        )

    print(
        f"    ENIGH 2024 done in {time.time()-t0:.1f}s: {n_gh+n_gp:,} purchase records -> "
        f"{len(class_state_agg):,} class x state rows, {len(gastos_cat):,} catalog items",
        flush=True,
    )
    return {
        "gastos_cat": gastos_cat,
        "forma_cat": forma_cat,
        "lugar_cat": lugar_cat,
        "total_hh_weight": total_hh_weight,
        "item_state_agg": item_state_agg,
        "class_state_agg": class_state_agg,
        "class_hh_weight": class_hh_weight,
        "chan_pay_agg": chan_pay_agg,
        "raw_records": n_gh + n_gp,
    }


def parse_eng2025() -> dict[str, Any]:
    t0 = time.time()
    zpath = RAW_DIR / "eng2025/conjunto_de_datos_eng2025_csv.zip"
    print("[2/9] Parsing ENG 2025 (year-round Q1-Q4 seasonal expenditure microdata)...", flush=True)

    # (state, trimestre, cls4) -> [weighted_tri_mxn, weighted_records]
    seasonal_agg: dict[tuple[str, str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])
    # National item x quarter
    item_q_agg: dict[tuple[str, str, str], list[float]] = defaultdict(lambda: [0.0, 0.0])
    eng_cat: dict[str, str] = {}
    n_rows = 0

    with zipfile.ZipFile(zpath) as zf:
        for m in zf.namelist():
            if "gasto" in m.lower() and "catalogos/clave.csv" in m.lower():
                eng_cat.update(load_csv_dict_from_zip(zf, m, "clave", "descripcion"))

        for member in (
            "conjunto_de_datos_gastoshogar_eng2025/conjunto_de_datos/conjunto_de_datos_gastoshogar_eng2025.csv",
            "conjunto_de_datos_gastospersona_eng2025/conjunto_de_datos/conjunto_de_datos_gastospersona_eng2025.csv",
        ):
            with zf.open(member) as f:
                rdr = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig", errors="replace"))
                for r in rdr:
                    n_rows += 1
                    clave = (r.get("clave") or "").strip()
                    if not clave or len(clave) < 4:
                        continue
                    cls4 = clave[:4]
                    ent = (r.get("cve_ent") or "").strip().zfill(2)
                    trim = (r.get("trimestre") or "T1").strip().upper()
                    fac_t = ffloat(r.get("factor_t")) or ffloat(r.get("factor"))
                    g_tri = ffloat(r.get("gasto_tri"))
                    if g_tri <= 0 or fac_t <= 0:
                        continue
                    w_mon = g_tri * fac_t

                    for st in (ent, "00"):
                        b = seasonal_agg[(st, trim, cls4)]
                        b[0] += w_mon
                        b[1] += fac_t
                    iq = item_q_agg[(trim, cls4, clave)]
                    iq[0] += w_mon
                    iq[1] += fac_t

    print(
        f"    ENG 2025 done in {time.time()-t0:.1f}s: {n_rows:,} records -> "
        f"{len(seasonal_agg):,} state x quarter x class rows",
        flush=True,
    )
    return {
        "seasonal_agg": seasonal_agg,
        "item_q_agg": item_q_agg,
        "eng_cat": eng_cat,
        "raw_records": n_rows,
    }


# ===========================================================================
# PILLAR 2: SUPPLY / BUSINESS SIDE — CE 2024, DENUE 2026, EMEC 2008-2026
# ===========================================================================
def parse_ce2024() -> dict[str, Any]:
    t0 = time.time()
    ce_dir = RAW_DIR / "ce2024"
    print("[3/9] Parsing Censos Económicos 2024 (National + all 32 states)...", flush=True)

    scian_cat: dict[str, tuple[str, str]] = {}  # code -> (desc, level)
    rows_out: list[dict[str, Any]] = []

    zips = sorted(ce_dir.glob("conjunto_de_datos_ce_*_2024_csv.zip"))
    for zp in zips:
        is_nac = "_nac_" in zp.name.lower()
        with zipfile.ZipFile(zp) as zf:
            # Load SCIAN catalog from national ZIP
            if is_nac and "catalogos/tc_codigo_actividad.csv" in zf.namelist():
                with zf.open("catalogos/tc_codigo_actividad.csv") as f:
                    rdr = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig", errors="replace"))
                    for r in rdr:
                        c = (r.get("CODIGO") or "").strip()
                        d = (r.get("DESC_CODIGO") or "").strip()
                        lvl = (r.get("CLASIFICADOR_CODIGO") or "").strip()
                        if c and d:
                            scian_cat[c] = (d, lvl)

            data_members = [
                m for m in zf.namelist()
                if "conjunto_de_datos/" in m.lower() and m.lower().endswith(".csv")
            ]
            for dm in data_members:
                with zf.open(dm) as f:
                    rdr = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig", errors="replace"))
                    for r in rdr:
                        # Keep Total-across-size-strata rows (ID_ESTRATO == '') at National or State total level (E04 == '')
                        estrato = (r.get("ID_ESTRATO") or "").strip()
                        mun = (r.get("E04") or "").strip()
                        if estrato != "" or mun != "":
                            continue
                        code = (r.get("CODIGO") or "").strip()
                        if not code or not re.match(r"^\d{2,6}(-\d{2})?$", code):
                            continue
                        ent = (r.get("E03") or "").strip()
                        state_code = "00" if (is_nac or ent == "") else ent.zfill(2)
                        ue = int(ffloat(r.get("UE")))
                        emp = int(ffloat(r.get("H001A")))
                        rev = round(ffloat(r.get("M000A")), 3)
                        prod = round(ffloat(r.get("A111A")), 3)
                        va = round(ffloat(r.get("A131A")), 3)
                        wages = round(ffloat(r.get("J000A")), 3)
                        exp = round(ffloat(r.get("K000A")), 3)
                        assets = round(ffloat(r.get("Q000A")), 3)
                        it_assets = round(ffloat(r.get("Q400A")), 3)
                        ad_spend = round(ffloat(r.get("K810A")), 3)
                        freight = round(ffloat(r.get("K096A")), 3)
                        if ue == 0 and emp == 0 and rev == 0:
                            continue
                        rows_out.append({
                            "state_code": state_code,
                            "state_name": STATES.get(state_code, (state_code, ""))[0],
                            "scian_code": code,
                            "scian_level": len(code) if code.isdigit() else 2,
                            "ue": ue,
                            "employment": emp,
                            "revenues_m_mxn": rev,
                            "gross_production_m_mxn": prod,
                            "value_added_m_mxn": va,
                            "wages_m_mxn": wages,
                            "expenses_m_mxn": exp,
                            "fixed_assets_m_mxn": assets,
                            "it_assets_m_mxn": it_assets,
                            "ad_spend_m_mxn": ad_spend,
                            "freight_spend_m_mxn": freight,
                        })

    print(
        f"    CE 2024 done in {time.time()-t0:.1f}s: {len(rows_out):,} state x SCIAN rows, "
        f"{len(scian_cat):,} SCIAN catalog definitions",
        flush=True,
    )
    return {"rows": rows_out, "scian_cat": scian_cat}


def parse_denue2026() -> dict[str, Any]:
    t0 = time.time()
    denue_dir = RAW_DIR / "denue"
    print("[4/9] Loading DENUE 2026 32-state stream-aggregated tables...", flush=True)

    state_size_rows: list[dict[str, Any]] = []
    # Also roll up to national & state by 6-digit SCIAN and 3/4-digit SCIAN
    scian6_nat: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"est": 0, "emp": 0.0, "micro": 0, "small": 0, "med_large": 0, "states": set()}
    )
    scian_cat: dict[str, str] = {}

    with (denue_dir / "denue2026_state_scian_size.csv").open("r", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            st = r["state_code"].zfill(2)
            s6 = r["scian_6"].strip()
            sname = r["scian_name"].strip()
            sb = r["size_bracket"].strip()
            est = int(float(r["establishments"]))
            emp = float(r["est_employment"])
            lat = ffloat(r["centroid_lat"]) if r["centroid_lat"] else None
            lon = ffloat(r["centroid_lon"]) if r["centroid_lon"] else None
            if s6 and sname and s6 not in scian_cat:
                scian_cat[s6] = sname
            state_size_rows.append({
                "state_code": st,
                "state_name": STATES.get(st, (r["state_name"], ""))[0],
                "scian_6": s6,
                "scian_name": sname,
                "size_bracket": sb,
                "establishments": est,
                "est_employment": round(emp, 1),
                "centroid_lat": lat,
                "centroid_lon": lon,
            })
            b = scian6_nat[s6]
            b["est"] += est
            b["emp"] += emp
            b["states"].add(st)
            if "0 a 5" in sb or "6 a 10" in sb:
                b["micro"] += est
            elif "11 a 30" in sb or "31 a 50" in sb:
                b["small"] += est
            else:
                b["med_large"] += est

    mun_rows_count = 0
    with (denue_dir / "denue2026_municipality_scian.csv").open("r", encoding="utf-8") as f:
        mun_rows_count = sum(1 for _ in f) - 1

    print(
        f"    DENUE 2026 loaded in {time.time()-t0:.1f}s: {len(state_size_rows):,} state x SCIAN x size rows, "
        f"{mun_rows_count:,} mun x SCIAN rows, {len(scian6_nat):,} unique 6-digit SCIAN classes",
        flush=True,
    )
    return {
        "state_size_rows": state_size_rows,
        "scian6_nat": scian6_nat,
        "scian_cat": scian_cat,
        "mun_csv": denue_dir / "denue2026_municipality_scian.csv",
        "mun_rows_count": mun_rows_count,
    }


def parse_emec() -> dict[str, Any]:
    t0 = time.time()
    print("[5/9] Parsing EMEC (2008-2026 monthly Wholesale SCIAN 43 & Retail SCIAN 46)...", flush=True)
    emec_cat: dict[str, str] = {}
    rows_out: list[dict[str, Any]] = []

    # National (by 2/3/4/5/6-digit SCIAN commercial branch)
    with zipfile.ZipFile(RAW_DIR / "emec/conjunto_de_datos_emec_mensual_nacional_csv.zip") as zf:
        emec_cat.update(load_csv_dict_from_zip(zf, "catalogos/tc_actividad.csv", "CODIGO_ACTIVIDAD", "DESCRIPCION_ACTIVIDAD"))
        with zf.open("conjunto_de_datos/tr_emec_nacional_indice_2008_2026.csv") as f:
            rdr = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig", errors="replace"))
            for r in rdr:
                code = (r.get("CODIGO_ACTIVIDAD") or "").strip()
                anio = int(ffloat(r.get("ANIO")))
                mes = int(ffloat(r.get("MES")))
                if not code or anio == 0 or mes == 0:
                    continue
                rows_out.append({
                    "geo_level": "national",
                    "state_code": "00",
                    "state_name": "Nacional",
                    "scian_code": code,
                    "scian_name": emec_cat.get(code, ""),
                    "year": anio,
                    "month": mes,
                    "period": f"{anio:04d}-{mes:02d}",
                    "revenue_index": round(ffloat(r.get("M000A")), 4),
                    "merch_purchase_index": round(ffloat(r.get("K100A")), 4),
                    "employment_index": round(ffloat(r.get("H000A_I000A")), 4),
                    "avg_wage_index": round(ffloat(r.get("REMUNERACION_MEDIA")), 4),
                    "status": (r.get("ESTATUS") or "").strip(),
                })

    # State-level (SCIAN 43 & 46 across all 32 states)
    with zipfile.ZipFile(RAW_DIR / "emec/conjunto_de_datos_emec_mensual_entidad_federativa_csv.zip") as zf:
        with zf.open("conjunto_de_datos/tr_emec_entidad_federativa_indice_2008_2026.csv") as f:
            rdr = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig", errors="replace"))
            for r in rdr:
                code = (r.get("CODIGO_ACTIVIDAD") or "").strip()
                anio = int(ffloat(r.get("ANIO")))
                mes = int(ffloat(r.get("MES")))
                st = (r.get("CVE_ENT") or "").strip().zfill(2)
                if not code or anio == 0 or mes == 0:
                    continue
                rows_out.append({
                    "geo_level": "state",
                    "state_code": st,
                    "state_name": STATES.get(st, ((r.get("NOM_ENT") or "").strip(), ""))[0],
                    "scian_code": code,
                    "scian_name": emec_cat.get(code, ""),
                    "year": anio,
                    "month": mes,
                    "period": f"{anio:04d}-{mes:02d}",
                    "revenue_index": round(ffloat(r.get("M000W")), 4),
                    "merch_purchase_index": round(ffloat(r.get("K100W")), 4),
                    "employment_index": round(ffloat(r.get("H000W_I000W")), 4),
                    "avg_wage_index": round(ffloat(r.get("REMUNERACION_MEDIA")), 4),
                    "status": (r.get("ESTATUS") or "").strip(),
                })

    print(f"    EMEC done in {time.time()-t0:.1f}s: {len(rows_out):,} monthly rows across {len(emec_cat)} SCIAN branches", flush=True)
    return {"rows": rows_out, "emec_cat": emec_cat}


# ===========================================================================
# PILLAR 3: MACRO, E-COMMERCE, CONFIDENCE & CPI — IMCP, ENDUTIH 2025, ENCO, INPC
# ===========================================================================
def parse_imcp() -> list[dict[str, Any]]:
    t0 = time.time()
    print("[6/9] Parsing IMCP (1993-2026 monthly private consumption by durability/origin)...", flush=True)
    rows_out: list[dict[str, Any]] = []
    with zipfile.ZipFile(RAW_DIR / "imcp/conjunto_de_datos_imcp_mensual_csv.zip") as zf:
        csv_m = [m for m in zf.namelist() if "conjunto_de_datos_imcp_imcp" in m.lower()][0]
        with zf.open(csv_m) as f:
            rdr = csv.reader(io.TextIOWrapper(f, encoding="utf-8-sig", errors="replace"))
            hdr = next(rdr)
            # Parse period headers like "2026|Septiembre<P>" or "2025|Noviembre<R>"
            col_periods: list[tuple[int, str, int, int]] = []
            for idx, col in enumerate(hdr[1:], start=1):
                clean_col = re.sub(r"<[^>]+>", "", col).strip()
                parts = clean_col.split("|")
                if len(parts) == 2 and parts[0].strip().isdigit():
                    yr = int(parts[0].strip())
                    mn = MONTH_ES_TO_NUM.get(parts[1].strip().lower(), 0)
                    if yr >= 2015 and mn > 0:
                        col_periods.append((idx, f"{yr:04d}-{mn:02d}", yr, mn))

            for row in rdr:
                if not row:
                    continue
                desc = row[0].strip().replace("<C1>", "").strip()
                if desc.startswith("Índice de volumen físico, base 2018=100|"):
                    metric = "volume_index_2018_100"
                    cat = desc.split("|", 1)[1].strip()
                elif desc.startswith("Variación porcentual anual|"):
                    metric = "yoy_pct_change"
                    cat = desc.split("|", 1)[1].strip()
                else:
                    continue

                for idx, period, yr, mn in col_periods:
                    if idx < len(row) and row[idx].strip():
                        val = ffloat(row[idx])
                        rows_out.append({
                            "period": period,
                            "year": yr,
                            "month": mn,
                            "product_group": cat,
                            "metric": metric,
                            "value": round(val, 4),
                        })

    print(f"    IMCP done in {time.time()-t0:.1f}s: {len(rows_out):,} monthly rows", flush=True)
    return rows_out


def parse_endutih2025() -> list[dict[str, Any]]:
    t0 = time.time()
    print("[7/9] Parsing ENDUTIH 2025 (weighted e-commerce adoption, 20 product classes, barriers, payments)...", flush=True)
    zpath = RAW_DIR / "endutih2025/conjunto_de_datos_endutih_2025_csv.zip"

    # Weighted accumulators per state (including '00' Nacional)
    pop_total: dict[str, float] = defaultdict(float)
    inet_users: dict[str, float] = defaultdict(float)
    ecomm_buyers: dict[str, float] = defaultdict(float)
    ecomm_nonbuyers: dict[str, float] = defaultdict(float)
    cat_buyers: dict[tuple[str, str], float] = defaultdict(float)
    barrier_cnt: dict[tuple[str, str], float] = defaultdict(float)
    pay_cnt: dict[tuple[str, str], float] = defaultdict(float)
    deliv_cnt: dict[tuple[str, str], float] = defaultdict(float)

    n_rows = 0
    with zipfile.ZipFile(zpath) as zf:
        with zf.open("conjunto_de_datos/tr_endutih_usuarios_anual_2025.csv") as f:
            rdr = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig", errors="replace"))
            for r in rdr:
                n_rows += 1
                w = ffloat(r.get("FAC_PER"))
                if w <= 0:
                    continue
                st = (r.get("CVE_ENT") or "").strip().zfill(2)
                is_inet = (r.get("P7_1") or "").strip() == "1"
                bought_online = (r.get("P7_21") or "").strip() == "1"
                did_not_buy = (r.get("P7_21") or "").strip() == "2"

                for g in (st, "00"):
                    pop_total[g] += w
                    if is_inet:
                        inet_users[g] += w
                    if bought_online:
                        ecomm_buyers[g] += w
                        for col, *_ in ENDUTIH_ECOMM_CATEGORIES:
                            if (r.get(col) or "").strip() == "1":
                                cat_buyers[(g, col)] += w
                        for col, _ in ENDUTIH_DELIVERY:
                            if (r.get(col) or "").strip() == "1":
                                deliv_cnt[(g, col)] += w
                    elif did_not_buy:
                        ecomm_nonbuyers[g] += w
                        for col, _ in ENDUTIH_BARRIERS:
                            if (r.get(col) or "").strip() == "1":
                                barrier_cnt[(g, col)] += w

                    for col, _ in ENDUTIH_PAYMENTS:
                        if (r.get(col) or "").strip() == "1":
                            pay_cnt[(g, col)] += w

    rows_out: list[dict[str, Any]] = []
    for st in sorted(pop_total.keys()):
        st_name = STATES.get(st, (st, ""))[0]
        p_tot = pop_total[st]
        p_inet = inet_users[st]
        p_buy = ecomm_buyers[st]
        p_nobuy = ecomm_nonbuyers[st]

        # Overall adoption headline
        rows_out.append({
            "state_code": st,
            "state_name": st_name,
            "dimension": "overall_adoption",
            "item_code": "P7_21",
            "item_name": "Compradores por internet (últimos 12 meses)",
            "ccif_div": "ALL",
            "ccif_class": "ALL",
            "scian_4": "4691",
            "weighted_users": round(p_buy, 0),
            "pct_of_internet_users": round(100.0 * p_buy / max(p_inet, 1.0), 2),
            "pct_of_online_buyers": 100.0,
            "pct_of_total_pop": round(100.0 * p_buy / max(p_tot, 1.0), 2),
        })

        for col, label, cdiv, ccls, s4 in ENDUTIH_ECOMM_CATEGORIES:
            cnt = cat_buyers[(st, col)]
            rows_out.append({
                "state_code": st,
                "state_name": st_name,
                "dimension": "product_category_bought_online",
                "item_code": col,
                "item_name": label,
                "ccif_div": cdiv,
                "ccif_class": ccls,
                "scian_4": s4,
                "weighted_users": round(cnt, 0),
                "pct_of_internet_users": round(100.0 * cnt / max(p_inet, 1.0), 2),
                "pct_of_online_buyers": round(100.0 * cnt / max(p_buy, 1.0), 2),
                "pct_of_total_pop": round(100.0 * cnt / max(p_tot, 1.0), 2),
            })

        for col, label in ENDUTIH_BARRIERS:
            cnt = barrier_cnt[(st, col)]
            rows_out.append({
                "state_code": st,
                "state_name": st_name,
                "dimension": "ecommerce_barrier",
                "item_code": col,
                "item_name": label,
                "ccif_div": "ALL",
                "ccif_class": "ALL",
                "scian_4": "4691",
                "weighted_users": round(cnt, 0),
                "pct_of_internet_users": round(100.0 * cnt / max(p_nobuy, 1.0), 2),
                "pct_of_online_buyers": 0.0,
                "pct_of_total_pop": round(100.0 * cnt / max(p_tot, 1.0), 2),
            })

        for col, label in ENDUTIH_PAYMENTS:
            cnt = pay_cnt[(st, col)]
            rows_out.append({
                "state_code": st,
                "state_name": st_name,
                "dimension": "online_payment_method",
                "item_code": col,
                "item_name": label,
                "ccif_div": "ALL",
                "ccif_class": "ALL",
                "scian_4": "5221",
                "weighted_users": round(cnt, 0),
                "pct_of_internet_users": round(100.0 * cnt / max(p_inet, 1.0), 2),
                "pct_of_online_buyers": round(100.0 * cnt / max(p_buy, 1.0), 2),
                "pct_of_total_pop": round(100.0 * cnt / max(p_tot, 1.0), 2),
            })

        for col, label in ENDUTIH_DELIVERY:
            cnt = deliv_cnt[(st, col)]
            rows_out.append({
                "state_code": st,
                "state_name": st_name,
                "dimension": "online_delivery_channel",
                "item_code": col,
                "item_name": label,
                "ccif_div": "ALL",
                "ccif_class": "ALL",
                "scian_4": "4921",
                "weighted_users": round(cnt, 0),
                "pct_of_internet_users": round(100.0 * cnt / max(p_inet, 1.0), 2),
                "pct_of_online_buyers": round(100.0 * cnt / max(p_buy, 1.0), 2),
                "pct_of_total_pop": round(100.0 * cnt / max(p_tot, 1.0), 2),
            })

    nat_rate = 100.0 * ecomm_buyers["00"] / max(inet_users["00"], 1.0)
    print(
        f"    ENDUTIH 2025 done in {time.time()-t0:.1f}s: {n_rows:,} respondents | "
        f"National online shoppers={ecomm_buyers['00']:,.0f} ({nat_rate:.1f}% of internet users)",
        flush=True,
    )
    return rows_out


def parse_enco() -> list[dict[str, Any]]:
    t0 = time.time()
    print("[8/9] Parsing ENCO (2001-2026 monthly ICC & willingness-to-buy indicators)...", flush=True)
    rows_out: list[dict[str, Any]] = []

    specs = [
        (
            "enco_b_indicador_de_confianza_del_consumidor.xlsx",
            {
                1: ("ICC_general", "Indicador de Confianza del Consumidor (ICC)", "ALL"),
                4: ("P3_hogar_pasado", "Situación económica del hogar hoy vs hace 12 meses", "ALL"),
                7: ("P4_hogar_futuro", "Situación económica esperada del hogar (próximos 12 meses)", "ALL"),
                10: ("P5_pais_pasado", "Situación económica del país hoy vs hace 12 meses", "ALL"),
                13: ("P6_pais_futuro", "Situación económica esperada del país (próximos 12 meses)", "ALL"),
                16: ("P8_bienes_duraderos", "Posibilidades actuales de comprar muebles/electrodomésticos/duraderos", "05,08,09"),
            },
        ),
        (
            "enco_d_indicadores_complementarios.xlsx",
            {
                1: ("P1_personal_pasado", "Situación económica personal hoy vs hace 12 meses", "ALL"),
                4: ("P2_personal_futuro", "Situación económica personal esperada (próximos 12 meses)", "ALL"),
                7: ("P7_alimentos_ropa_calzado", "Posibilidades actuales de comprar ropa, zapatos, alimentos", "01,02,03,13"),
                10: ("P9_vacaciones", "Posibilidad de salir de vacaciones en próximos 12 meses", "09,11"),
                13: ("P10_ahorro_actual", "Posibilidades actuales de ahorrar parte de sus ingresos", "12"),
                16: ("P11_ahorro_futuro", "Condiciones esperadas para ahorrar (próximos 12 meses)", "12"),
                19: ("P12_expectativa_precios", "Comportamiento esperado de precios (inflación)", "ALL"),
                22: ("P13_empleo_pais", "Expectativa de empleo en el país (próximos 12 meses)", "ALL"),
                25: ("P14_comprar_automovil", "Planeación de compra de automóvil nuevo o usado (12 meses)", "07"),
                28: ("P15_comprar_remodelar_casa", "Planeación de comprar, construir o remodelar casa (24 meses)", "04"),
            },
        ),
    ]

    for fname, col_defs in specs:
        wb = openpyxl.load_workbook(RAW_DIR / "enco" / fname, read_only=True, data_only=True)
        ws = wb["Total"]
        cur_year = 0
        for row in ws.iter_rows(min_row=11, values_only=True):
            if not row or row[0] is None:
                continue
            cell0 = str(row[0]).strip()
            if re.match(r"^\d{4}$", cell0):
                cur_year = int(cell0)
                continue
            mn = MONTH_ES_TO_NUM.get(cell0.lower().split("/")[0].strip(), 0)
            if cur_year >= 2015 and mn > 0:
                period = f"{cur_year:04d}-{mn:02d}"
                for ci, (code, label, ccif_divs) in col_defs.items():
                    if ci < len(row) and row[ci] is not None:
                        val = ffloat(row[ci])
                        yoy = ffloat(row[ci + 1]) if (ci + 1 < len(row) and row[ci + 1] not in (None, "ND", "")) else None
                        if val > 0:
                            rows_out.append({
                                "period": period,
                                "year": cur_year,
                                "month": mn,
                                "indicator_code": code,
                                "indicator_name": label,
                                "ccif_divs": ccif_divs,
                                "index_value": round(val, 3),
                                "yoy_diff_pts": round(yoy, 3) if yoy is not None else None,
                            })
        wb.close()

    print(f"    ENCO done in {time.time()-t0:.1f}s: {len(rows_out):,} monthly indicator rows (2015-2026)", flush=True)
    return rows_out


def parse_inpc() -> dict[str, Any]:
    t0 = time.time()
    print("[9/9] Parsing INPC (historical monthly CSV + live product-class/city/generic JSON CA55-CA72)...", flush=True)
    hist_rows: list[dict[str, Any]] = []
    live_rows: list[dict[str, Any]] = []

    # 1. Historical monthly CSV
    with zipfile.ZipFile(RAW_DIR / "inpc/inpc_indicador_mensual_csv.zip") as zf:
        with zf.open("conjunto_de_datos/conjunto_de_datos_inpc_mensual.csv") as f:
            rdr = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig", errors="replace"))
            for r in rdr:
                fecha = (r.get("FECHA") or "").strip()
                if fecha < "2015-01-01":
                    continue
                concept = (r.get("CONCEPTO") or "").strip()
                val = ffloat(r.get("VALOR"))
                # Shorten concept label to last meaningful segment
                short_name = concept.split(",")[-1].strip() if "," in concept else concept
                hist_rows.append({
                    "period": fecha[:7],
                    "concept_full": concept,
                    "product_group": short_name,
                    "annual_inflation_pct": round(val, 4),
                    "unit": (r.get("UNIDAD_MEDIDA") or "%").strip(),
                })

    # 2. Live 2026 JSON tables (CA55=subindices, CA57=Objeto del Gasto, CA59=55 cities, CA63/65/67/69/71=top generic items)
    ca_meta = {
        "inpc_ca55_2018.json": ("subindex_monthly", "ALL"),
        "inpc_ca57_2018.json": ("objeto_del_gasto_monthly", "OBJ"),
        "inpc_ca59_2018.json": ("city_monthly", "CITY"),
        "inpc_ca63_2018.json": ("top_generic_mercancias", "01,03,05,13"),
        "inpc_ca65_2018.json": ("top_generic_servicios", "07,09,11"),
        "inpc_ca67_2018.json": ("top_generic_frutas_verduras", "01"),
        "inpc_ca69_2018.json": ("top_generic_pecuarios", "01"),
        "inpc_ca71_2018.json": ("top_generic_energeticos", "04,07"),
    }
    obj_to_ccif = {
        "1.": "01,02",
        "2.": "03",
        "3.": "04",
        "4.": "05,17",
        "5.": "06,13",
        "6.": "07,08",
        "7.": "09,10",
        "8.": "11,12",
    }
    for fname, (ttype, default_ccif) in ca_meta.items():
        fp = RAW_DIR / "inpc" / fname
        if not fp.exists():
            continue
        d = json.loads(fp.read_text(encoding="utf-8"))
        periodo = ""
        if isinstance(d.get("Encabezados"), list) and d["Encabezados"]:
            periodo = str(d["Encabezados"][0])
        elif d.get("Periodo"):
            periodo = str(d["Periodo"])
        for row in d.get("Datos") or []:
            desc = (row.get("descripcion") or "").strip()
            if not desc:
                continue
            ccif_div = default_ccif
            if ttype == "objeto_del_gasto_monthly":
                ccif_div = "ALL"
                for pref, divs in obj_to_ccif.items():
                    if desc.startswith(pref):
                        ccif_div = divs
                        break
            live_rows.append({
                "table_type": ttype,
                "source_table": fname.replace("inpc_", "").replace(".json", "").upper(),
                "period_label": periodo or "Latest_2026",
                "item_name": desc,
                "ccif_divs": ccif_div,
                "monthly_var_pct": round(ffloat(row.get("valor_mensual")), 4),
                "ytd_var_pct": round(ffloat(row.get("valor_acumulada")), 4),
                "annual_var_pct": round(ffloat(row.get("valor_anual")), 4),
                "incidence_pts": round(ffloat(row.get("valor_incidencia")), 4),
            })

    print(
        f"    INPC done in {time.time()-t0:.1f}s: {len(hist_rows):,} monthly historical rows + "
        f"{len(live_rows):,} live product-class/city/generic rows",
        flush=True,
    )
    return {"hist_rows": hist_rows, "live_rows": live_rows}


# ===========================================================================
# UNIFIED DATABASE, MASTER WIDE TABLES, LONG FACTS & UNSLOTH PROFILES
# ===========================================================================
def build_database_and_exports(
    enigh: dict[str, Any],
    eng: dict[str, Any],
    ce: dict[str, Any],
    denue: dict[str, Any],
    emec: dict[str, Any],
    imcp: list[dict[str, Any]],
    endutih: list[dict[str, Any]],
    enco: list[dict[str, Any]],
    inpc: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.time()
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")

    # --- Create canonical schema ---
    conn.executescript(
        """
        CREATE TABLE dim_states (
            state_code TEXT PRIMARY KEY,
            state_name TEXT NOT NULL,
            state_abbr TEXT NOT NULL
        );

        CREATE TABLE dim_industry_scian (
            scian_code TEXT PRIMARY KEY,
            scian_level INTEGER NOT NULL,
            sector_2 TEXT NOT NULL,
            subsector_3 TEXT NOT NULL,
            rama_4 TEXT NOT NULL,
            scian_name TEXT NOT NULL,
            mapped_ccif_divs TEXT NOT NULL
        );

        CREATE TABLE dim_product_class_ccif (
            product_class_code TEXT PRIMARY KEY,
            ccif_div TEXT NOT NULL,
            ccif_div_name_es TEXT NOT NULL,
            ccif_div_name_en TEXT NOT NULL,
            product_class_name TEXT NOT NULL,
            item_count INTEGER NOT NULL,
            primary_scian_3 TEXT NOT NULL,
            primary_scian_4 TEXT NOT NULL,
            secondary_scian_3 TEXT NOT NULL,
            imcp_bucket TEXT NOT NULL,
            inpc_obj_group TEXT NOT NULL,
            enco_indicator TEXT NOT NULL,
            endutih_cat_codes TEXT NOT NULL
        );

        CREATE TABLE dim_product_items_6d (
            clave_6 TEXT PRIMARY KEY,
            product_class_code TEXT NOT NULL,
            ccif_div TEXT NOT NULL,
            item_name TEXT NOT NULL,
            source_catalog TEXT NOT NULL
        );

        CREATE TABLE fact_enigh2024_by_class_state (
            state_code TEXT NOT NULL,
            state_name TEXT NOT NULL,
            product_class_code TEXT NOT NULL,
            ccif_div TEXT NOT NULL,
            quarterly_mon_m_mxn REAL NOT NULL,
            annualized_mon_m_mxn REAL NOT NULL,
            quarterly_nonmon_m_mxn REAL NOT NULL,
            low_decile_share_pct REAL NOT NULL,
            mid_decile_share_pct REAL NOT NULL,
            high_decile_share_pct REAL NOT NULL,
            cash_share_pct REAL NOT NULL,
            card_digital_share_pct REAL NOT NULL,
            modern_retail_share_pct REAL NOT NULL,
            trad_tianguis_share_pct REAL NOT NULL,
            online_share_pct REAL NOT NULL,
            PRIMARY KEY (state_code, product_class_code)
        );

        CREATE TABLE fact_enigh2024_by_item_national (
            clave_6 TEXT PRIMARY KEY,
            product_class_code TEXT NOT NULL,
            ccif_div TEXT NOT NULL,
            item_name TEXT NOT NULL,
            annualized_mon_m_mxn REAL NOT NULL,
            cash_share_pct REAL NOT NULL,
            card_digital_share_pct REAL NOT NULL,
            modern_retail_share_pct REAL NOT NULL,
            trad_tianguis_share_pct REAL NOT NULL,
            online_share_pct REAL NOT NULL,
            high_decile_share_pct REAL NOT NULL
        );

        CREATE TABLE fact_enigh2024_channel_payment (
            product_class_code TEXT NOT NULL,
            channel_code TEXT NOT NULL,
            channel_name TEXT NOT NULL,
            payment_code TEXT NOT NULL,
            payment_name TEXT NOT NULL,
            annualized_mon_m_mxn REAL NOT NULL,
            PRIMARY KEY (product_class_code, channel_code, payment_code)
        );

        CREATE TABLE fact_eng2025_seasonal (
            state_code TEXT NOT NULL,
            state_name TEXT NOT NULL,
            quarter TEXT NOT NULL,
            product_class_code TEXT NOT NULL,
            ccif_div TEXT NOT NULL,
            quarterly_mon_m_mxn REAL NOT NULL,
            PRIMARY KEY (state_code, quarter, product_class_code)
        );

        CREATE TABLE fact_ce2024_industry (
            state_code TEXT NOT NULL,
            state_name TEXT NOT NULL,
            scian_code TEXT NOT NULL,
            scian_level INTEGER NOT NULL,
            ue INTEGER NOT NULL,
            employment INTEGER NOT NULL,
            revenues_m_mxn REAL NOT NULL,
            gross_production_m_mxn REAL NOT NULL,
            value_added_m_mxn REAL NOT NULL,
            wages_m_mxn REAL NOT NULL,
            expenses_m_mxn REAL NOT NULL,
            fixed_assets_m_mxn REAL NOT NULL,
            it_assets_m_mxn REAL NOT NULL,
            ad_spend_m_mxn REAL NOT NULL,
            freight_spend_m_mxn REAL NOT NULL,
            PRIMARY KEY (state_code, scian_code)
        );

        CREATE TABLE fact_denue2026_state_size (
            state_code TEXT NOT NULL,
            state_name TEXT NOT NULL,
            scian_6 TEXT NOT NULL,
            scian_name TEXT NOT NULL,
            size_bracket TEXT NOT NULL,
            establishments INTEGER NOT NULL,
            est_employment REAL NOT NULL,
            centroid_lat REAL,
            centroid_lon REAL,
            PRIMARY KEY (state_code, scian_6, size_bracket)
        );

        CREATE TABLE fact_denue2026_municipality (
            state_code TEXT NOT NULL,
            state_name TEXT NOT NULL,
            mun_code TEXT NOT NULL,
            mun_name TEXT NOT NULL,
            scian_6 TEXT NOT NULL,
            establishments INTEGER NOT NULL,
            est_employment REAL NOT NULL,
            centroid_lat REAL,
            centroid_lon REAL
        );

        CREATE TABLE fact_emec_monthly (
            geo_level TEXT NOT NULL,
            state_code TEXT NOT NULL,
            state_name TEXT NOT NULL,
            scian_code TEXT NOT NULL,
            scian_name TEXT NOT NULL,
            year INTEGER NOT NULL,
            month INTEGER NOT NULL,
            period TEXT NOT NULL,
            revenue_index REAL NOT NULL,
            merch_purchase_index REAL NOT NULL,
            employment_index REAL NOT NULL,
            avg_wage_index REAL NOT NULL,
            status TEXT NOT NULL
        );

        CREATE TABLE fact_imcp_monthly (
            period TEXT NOT NULL,
            year INTEGER NOT NULL,
            month INTEGER NOT NULL,
            product_group TEXT NOT NULL,
            metric TEXT NOT NULL,
            value REAL NOT NULL
        );

        CREATE TABLE fact_endutih2025_ecommerce (
            state_code TEXT NOT NULL,
            state_name TEXT NOT NULL,
            dimension TEXT NOT NULL,
            item_code TEXT NOT NULL,
            item_name TEXT NOT NULL,
            ccif_div TEXT NOT NULL,
            ccif_class TEXT NOT NULL,
            scian_4 TEXT NOT NULL,
            weighted_users REAL NOT NULL,
            pct_of_internet_users REAL NOT NULL,
            pct_of_online_buyers REAL NOT NULL,
            pct_of_total_pop REAL NOT NULL
        );

        CREATE TABLE fact_enco_monthly (
            period TEXT NOT NULL,
            year INTEGER NOT NULL,
            month INTEGER NOT NULL,
            indicator_code TEXT NOT NULL,
            indicator_name TEXT NOT NULL,
            ccif_divs TEXT NOT NULL,
            index_value REAL NOT NULL,
            yoy_diff_pts REAL
        );

        CREATE TABLE fact_inpc_history (
            period TEXT NOT NULL,
            concept_full TEXT NOT NULL,
            product_group TEXT NOT NULL,
            annual_inflation_pct REAL NOT NULL,
            unit TEXT NOT NULL
        );

        CREATE TABLE fact_inpc_live_breakdown (
            table_type TEXT NOT NULL,
            source_table TEXT NOT NULL,
            period_label TEXT NOT NULL,
            item_name TEXT NOT NULL,
            ccif_divs TEXT NOT NULL,
            monthly_var_pct REAL NOT NULL,
            ytd_var_pct REAL NOT NULL,
            annual_var_pct REAL NOT NULL,
            incidence_pts REAL NOT NULL
        );

        CREATE TABLE master_unified_by_product_class (
            product_class_code TEXT PRIMARY KEY,
            ccif_div TEXT NOT NULL,
            ccif_div_name_es TEXT NOT NULL,
            ccif_div_name_en TEXT NOT NULL,
            product_class_name TEXT NOT NULL,
            sample_items TEXT NOT NULL,
            enigh2024_annual_spend_m_mxn REAL NOT NULL,
            enigh2024_buying_households INTEGER NOT NULL,
            enigh2024_avg_annual_per_buyer_mxn REAL NOT NULL,
            enigh2024_high_decile_share_pct REAL NOT NULL,
            enigh2024_cash_share_pct REAL NOT NULL,
            enigh2024_card_digital_share_pct REAL NOT NULL,
            enigh2024_modern_retail_share_pct REAL NOT NULL,
            enigh2024_trad_tianguis_share_pct REAL NOT NULL,
            enigh2024_online_share_pct REAL NOT NULL,
            eng2025_q1_m_mxn REAL NOT NULL,
            eng2025_q2_m_mxn REAL NOT NULL,
            eng2025_q3_m_mxn REAL NOT NULL,
            eng2025_q4_m_mxn REAL NOT NULL,
            eng2025_peak_quarter TEXT NOT NULL,
            eng2025_seasonality_peak_trough_ratio REAL NOT NULL,
            inpc_group_name TEXT NOT NULL,
            inpc_latest_annual_inflation_pct REAL,
            endutih2025_online_buyer_pct REAL,
            endutih2025_online_shoppers_m REAL,
            imcp_bucket TEXT NOT NULL,
            imcp_latest_index_2018_100 REAL,
            imcp_latest_yoy_pct REAL,
            enco_indicator TEXT NOT NULL,
            enco_latest_index REAL,
            primary_scian_3 TEXT NOT NULL,
            primary_scian_4 TEXT NOT NULL,
            secondary_scian_3 TEXT NOT NULL,
            supply_denue2026_establishments INTEGER NOT NULL,
            supply_ce2024_revenues_m_mxn REAL NOT NULL,
            supply_ce2024_employment INTEGER NOT NULL,
            supply_emec_latest_rev_index REAL
        );

        CREATE TABLE master_unified_by_industry_scian (
            scian_code TEXT PRIMARY KEY,
            scian_level INTEGER NOT NULL,
            sector_2 TEXT NOT NULL,
            subsector_3 TEXT NOT NULL,
            rama_4 TEXT NOT NULL,
            scian_name TEXT NOT NULL,
            denue2026_establishments INTEGER NOT NULL,
            denue2026_est_employment REAL NOT NULL,
            denue2026_micro_firms INTEGER NOT NULL,
            denue2026_small_firms INTEGER NOT NULL,
            denue2026_med_large_firms INTEGER NOT NULL,
            denue2026_states_present INTEGER NOT NULL,
            ce2024_ue INTEGER NOT NULL,
            ce2024_employment INTEGER NOT NULL,
            ce2024_revenues_m_mxn REAL NOT NULL,
            ce2024_gross_production_m_mxn REAL NOT NULL,
            ce2024_value_added_m_mxn REAL NOT NULL,
            ce2024_wages_m_mxn REAL NOT NULL,
            ce2024_fixed_assets_m_mxn REAL NOT NULL,
            ce2024_it_assets_m_mxn REAL NOT NULL,
            ce2024_ad_spend_m_mxn REAL NOT NULL,
            ce2024_freight_spend_m_mxn REAL NOT NULL,
            ce2024_rev_per_firm_m_mxn REAL NOT NULL,
            ce2024_va_per_worker_k_mxn REAL NOT NULL,
            emec_latest_period TEXT,
            emec_latest_rev_index REAL,
            emec_latest_emp_index REAL,
            emec_rev_yoy_pct REAL,
            mapped_ccif_divs TEXT NOT NULL,
            mapped_enigh2024_demand_m_mxn REAL NOT NULL,
            mapped_endutih2025_online_pct REAL,
            mapped_inpc_annual_pct REAL
        );
        """
    )

    with conn:
        # 1. dim_states
        conn.executemany(
            "INSERT INTO dim_states VALUES (?, ?, ?)",
            [(k, v[0], v[1]) for k, v in sorted(STATES.items())],
        )

        # 2. dim_industry_scian (union of CE 2024, DENUE 2026, EMEC catalogs)
        all_scian: dict[str, str] = {}
        for c, (d, _lvl) in ce["scian_cat"].items():
            if re.match(r"^\d{2,6}(-\d{2})?$", c):
                all_scian[c] = d
        for c, d in emec["emec_cat"].items():
            if c not in all_scian and re.match(r"^\d{2,6}$", c):
                all_scian[c] = d
        for c, d in denue["scian_cat"].items():
            if c not in all_scian and re.match(r"^\d{2,6}$", c):
                all_scian[c] = d

        dim_scian_rows = []
        for c, name in sorted(all_scian.items()):
            lvl = len(c) if c.isdigit() else 2
            s2 = c[:2]
            s3 = c[:3] if len(c) >= 3 and c[:3].isdigit() else s2
            s4 = c[:4] if len(c) >= 4 and c[:4].isdigit() else s3
            m_divs = ",".join(SCIAN3_TO_CCIF.get(s3, []))
            dim_scian_rows.append((c, lvl, s2, s3, s4, name, m_divs))
        conn.executemany("INSERT OR REPLACE INTO dim_industry_scian VALUES (?, ?, ?, ?, ?, ?, ?)", dim_scian_rows)

        # 3. dim_product_items_6d & dim_product_class_ccif
        merged_items: dict[str, tuple[str, str]] = {}
        for k, v in enigh["gastos_cat"].items():
            merged_items[k] = (v, "ENIGH2024")
        for k, v in eng["eng_cat"].items():
            if k not in merged_items:
                merged_items[k] = (v, "ENG2025")

        items_by_cls4: dict[str, list[str]] = defaultdict(list)
        item_dim_rows = []
        for k, (desc, src) in sorted(merged_items.items()):
            if len(k) < 4:
                continue
            cls4 = k[:4]
            div = k[:2]
            items_by_cls4[cls4].append(desc)
            item_dim_rows.append((k, cls4, div, desc, src))
        conn.executemany("INSERT OR REPLACE INTO dim_product_items_6d VALUES (?, ?, ?, ?, ?)", item_dim_rows)

        # Collect all observed 4-digit product classes across ENIGH & ENG
        all_cls4 = sorted(
            set(items_by_cls4.keys())
            | {k[1] for k in enigh["class_state_agg"].keys()}
            | {k[2] for k in eng["seasonal_agg"].keys()}
        )
        cls_dim_rows = []
        cls_meta_lookup: dict[str, dict[str, Any]] = {}
        for cls4 in all_cls4:
            div = cls4[:2]
            dmeta = CCIF_DIVISIONS.get(div, CCIF_DIVISIONS["17"])
            override = CCIF_PREFIX_TO_SCIAN4.get(cls4)
            s4 = override[0] if override else (dmeta["primary_scian_3"] + "1")
            s3 = s4[:3]
            sample_list = items_by_cls4.get(cls4, [])
            cls_name = override[1] if override else (
                f"{dmeta['name_es']} — {sample_list[0][:55]}" if sample_list else f"Clase CCIF {cls4} ({dmeta['name_es']})"
            )
            cls_meta_lookup[cls4] = {
                "ccif_div": div,
                "ccif_div_name_es": dmeta["name_es"],
                "ccif_div_name_en": dmeta["name_en"],
                "product_class_name": cls_name,
                "sample_items": "; ".join(sample_list[:5]),
                "primary_scian_3": s3,
                "primary_scian_4": s4,
                "secondary_scian_3": dmeta["secondary_scian_3"],
                "imcp_bucket": dmeta["imcp_bucket"],
                "inpc_obj_group": dmeta["inpc_obj_group"],
                "enco_indicator": dmeta["enco_indicator"],
                "endutih_cat_codes": dmeta["endutih_cat_codes"],
            }
            cls_dim_rows.append((
                cls4, div, dmeta["name_es"], dmeta["name_en"], cls_name, len(sample_list),
                s3, s4, dmeta["secondary_scian_3"], dmeta["imcp_bucket"],
                dmeta["inpc_obj_group"], dmeta["enco_indicator"], dmeta["endutih_cat_codes"],
            ))
        conn.executemany(
            "INSERT OR REPLACE INTO dim_product_class_ccif VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            cls_dim_rows,
        )

        # 4. Load ENIGH 2024 facts
        enigh_cls_rows = []
        for (st, cls4), v in sorted(enigh["class_state_agg"].items()):
            w_mon, w_nm, _wrec, low, mid, high, cash, dig, mod, trad, onl = v
            tot_m = max(w_mon, 1e-9)
            enigh_cls_rows.append((
                st, STATES.get(st, (st, ""))[0], cls4, cls4[:2],
                round(w_mon / 1e6, 3), round((w_mon * 4.0) / 1e6, 3), round(w_nm / 1e6, 3),
                round(100.0 * low / tot_m, 2), round(100.0 * mid / tot_m, 2), round(100.0 * high / tot_m, 2),
                round(100.0 * cash / tot_m, 2), round(100.0 * dig / tot_m, 2),
                round(100.0 * mod / tot_m, 2), round(100.0 * trad / tot_m, 2), round(100.0 * onl / tot_m, 2),
            ))
        conn.executemany(
            "INSERT OR REPLACE INTO fact_enigh2024_by_class_state VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            enigh_cls_rows,
        )

        enigh_item_rows = []
        for (st, cls4, clave), v in sorted(enigh["item_state_agg"].items()):
            if st != "00":
                continue
            w_mon, _wnm, _wrec, _low, _mid, high, cash, dig, mod, trad, onl = v
            if w_mon <= 0:
                continue
            tot_m = max(w_mon, 1e-9)
            enigh_item_rows.append((
                clave, cls4, cls4[:2], merged_items.get(clave, (f"Item {clave}", ""))[0],
                round((w_mon * 4.0) / 1e6, 3),
                round(100.0 * cash / tot_m, 2), round(100.0 * dig / tot_m, 2),
                round(100.0 * mod / tot_m, 2), round(100.0 * trad / tot_m, 2),
                round(100.0 * onl / tot_m, 2), round(100.0 * high / tot_m, 2),
            ))
        conn.executemany(
            "INSERT OR REPLACE INTO fact_enigh2024_by_item_national VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            enigh_item_rows,
        )

        cp_rows = []
        for (cls4, lc, fp), (w_mon, _wrec) in sorted(enigh["chan_pay_agg"].items()):
            if w_mon <= 0:
                continue
            cp_rows.append((
                cls4, lc, enigh["lugar_cat"].get(lc, f"Canal {lc}"),
                fp, enigh["forma_cat"].get(fp, f"Pago {fp}"),
                round((w_mon * 4.0) / 1e6, 3),
            ))
        conn.executemany(
            "INSERT OR REPLACE INTO fact_enigh2024_channel_payment VALUES (?,?,?,?,?,?)",
            cp_rows,
        )

        # 5. Load ENG 2025 seasonal facts
        eng_rows = []
        for (st, trim, cls4), (w_mon, _wrec) in sorted(eng["seasonal_agg"].items()):
            eng_rows.append((
                st, STATES.get(st, (st, ""))[0], trim, cls4, cls4[:2], round(w_mon / 1e6, 3)
            ))
        conn.executemany("INSERT OR REPLACE INTO fact_eng2025_seasonal VALUES (?,?,?,?,?,?)", eng_rows)

        # 6. Load CE 2024 facts
        ce_tuples = [
            (
                r["state_code"], r["state_name"], r["scian_code"], r["scian_level"],
                r["ue"], r["employment"], r["revenues_m_mxn"], r["gross_production_m_mxn"],
                r["value_added_m_mxn"], r["wages_m_mxn"], r["expenses_m_mxn"],
                r["fixed_assets_m_mxn"], r["it_assets_m_mxn"], r["ad_spend_m_mxn"], r["freight_spend_m_mxn"],
            )
            for r in ce["rows"]
        ]
        conn.executemany(
            "INSERT OR REPLACE INTO fact_ce2024_industry VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ce_tuples,
        )

        # 7. Load DENUE 2026 state x size & municipality tables
        denue_tuples = [
            (
                r["state_code"], r["state_name"], r["scian_6"], r["scian_name"],
                r["size_bracket"], r["establishments"], r["est_employment"],
                r["centroid_lat"], r["centroid_lon"],
            )
            for r in denue["state_size_rows"]
        ]
        conn.executemany(
            "INSERT OR REPLACE INTO fact_denue2026_state_size VALUES (?,?,?,?,?,?,?,?,?)",
            denue_tuples,
        )
        # Stream municipality CSV straight into SQLite (407k rows in ~2s)
        with denue["mun_csv"].open("r", encoding="utf-8") as f:
            rdr = csv.DictReader(f)
            batch = []
            for r in rdr:
                batch.append((
                    r["state_code"].zfill(2),
                    STATES.get(r["state_code"].zfill(2), (r["state_name"], ""))[0],
                    r["mun_code"].zfill(3),
                    r["mun_name"],
                    r["scian_6"],
                    int(float(r["establishments"])),
                    float(r["est_employment"]),
                    ffloat(r["centroid_lat"]) if r["centroid_lat"] else None,
                    ffloat(r["centroid_lon"]) if r["centroid_lon"] else None,
                ))
                if len(batch) >= 20000:
                    conn.executemany("INSERT INTO fact_denue2026_municipality VALUES (?,?,?,?,?,?,?,?,?)", batch)
                    batch.clear()
            if batch:
                conn.executemany("INSERT INTO fact_denue2026_municipality VALUES (?,?,?,?,?,?,?,?,?)", batch)

        # 8. Load EMEC, IMCP, ENDUTIH 2025, ENCO, INPC
        conn.executemany(
            "INSERT INTO fact_emec_monthly VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                (
                    r["geo_level"], r["state_code"], r["state_name"], r["scian_code"], r["scian_name"],
                    r["year"], r["month"], r["period"], r["revenue_index"], r["merch_purchase_index"],
                    r["employment_index"], r["avg_wage_index"], r["status"],
                )
                for r in emec["rows"]
            ],
        )
        conn.executemany(
            "INSERT INTO fact_imcp_monthly VALUES (?,?,?,?,?,?)",
            [(r["period"], r["year"], r["month"], r["product_group"], r["metric"], r["value"]) for r in imcp],
        )
        conn.executemany(
            "INSERT INTO fact_endutih2025_ecommerce VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                (
                    r["state_code"], r["state_name"], r["dimension"], r["item_code"], r["item_name"],
                    r["ccif_div"], r["ccif_class"], r["scian_4"], r["weighted_users"],
                    r["pct_of_internet_users"], r["pct_of_online_buyers"], r["pct_of_total_pop"],
                )
                for r in endutih
            ],
        )
        conn.executemany(
            "INSERT INTO fact_enco_monthly VALUES (?,?,?,?,?,?,?,?)",
            [
                (
                    r["period"], r["year"], r["month"], r["indicator_code"], r["indicator_name"],
                    r["ccif_divs"], r["index_value"], r["yoy_diff_pts"],
                )
                for r in enco
            ],
        )
        conn.executemany(
            "INSERT INTO fact_inpc_history VALUES (?,?,?,?,?)",
            [(r["period"], r["concept_full"], r["product_group"], r["annual_inflation_pct"], r["unit"]) for r in inpc["hist_rows"]],
        )
        conn.executemany(
            "INSERT INTO fact_inpc_live_breakdown VALUES (?,?,?,?,?,?,?,?,?)",
            [
                (
                    r["table_type"], r["source_table"], r["period_label"], r["item_name"],
                    r["ccif_divs"], r["monthly_var_pct"], r["ytd_var_pct"], r["annual_var_pct"], r["incidence_pts"],
                )
                for r in inpc["live_rows"]
            ],
        )

    # --- Build lookup maps for Master Unified Wide Joins ---
    # Latest INPC annual inflation by Objeto del Gasto group
    inpc_obj_latest: dict[str, float] = {}
    for r in inpc["live_rows"]:
        if r["table_type"] == "objeto_del_gasto_monthly":
            inpc_obj_latest[r["item_name"]] = r["annual_var_pct"]

    # Latest IMCP index & YoY % by product_group
    imcp_idx_latest: dict[str, tuple[str, float]] = {}
    imcp_yoy_latest: dict[str, tuple[str, float]] = {}
    for r in imcp:
        pg, per, val = r["product_group"], r["period"], r["value"]
        if r["metric"] == "volume_index_2018_100":
            if pg not in imcp_idx_latest or per > imcp_idx_latest[pg][0]:
                imcp_idx_latest[pg] = (per, val)
        elif r["metric"] == "yoy_pct_change":
            if pg not in imcp_yoy_latest or per > imcp_yoy_latest[pg][0]:
                imcp_yoy_latest[pg] = (per, val)

    # Latest ENCO value per indicator_code
    enco_latest: dict[str, tuple[str, float]] = {}
    for r in enco:
        ic, per, val = r["indicator_code"], r["period"], r["index_value"]
        if ic not in enco_latest or per > enco_latest[ic][0]:
            enco_latest[ic] = (per, val)

    # ENDUTIH 2025 national by item_code
    endutih_nat: dict[str, dict[str, Any]] = {
        r["item_code"]: r for r in endutih if r["state_code"] == "00"
    }

    # Latest EMEC national by scian_code + YoY calculation
    emec_nat_series: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in emec["rows"]:
        if r["geo_level"] == "national":
            emec_nat_series[r["scian_code"]][r["period"]] = r
    emec_latest: dict[str, dict[str, Any]] = {}
    for sc, pmap in emec_nat_series.items():
        latest_p = max(pmap.keys())
        cur = pmap[latest_p]
        prev_yr_p = f"{cur['year']-1:04d}-{cur['month']:02d}"
        yoy = None
        if prev_yr_p in pmap and pmap[prev_yr_p]["revenue_index"] > 0:
            yoy = round(100.0 * (cur["revenue_index"] / pmap[prev_yr_p]["revenue_index"] - 1.0), 2)
        emec_latest[sc] = {
            "period": latest_p,
            "rev_index": cur["revenue_index"],
            "emp_index": cur["employment_index"],
            "rev_yoy_pct": yoy,
        }

    # CE 2024 national by scian_code
    ce_nat_by_scian: dict[str, dict[str, Any]] = {
        r["scian_code"]: r for r in ce["rows"] if r["state_code"] == "00"
    }

    # DENUE 2026 rollups at 2/3/4/6-digit national
    denue_rollup: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"est": 0, "emp": 0.0, "micro": 0, "small": 0, "med_large": 0, "states": set()}
    )
    for s6, b in denue["scian6_nat"].items():
        prefixes = [s6]
        if len(s6) >= 4:
            prefixes.append(s6[:4])
        if len(s6) >= 3:
            prefixes.append(s6[:3])
        if len(s6) >= 2:
            prefixes.append(s6[:2])
        for pref in set(prefixes):
            dst = denue_rollup[pref]
            dst["est"] += b["est"]
            dst["emp"] += b["emp"]
            dst["micro"] += b["micro"]
            dst["small"] += b["small"]
            dst["med_large"] += b["med_large"]
            dst["states"].update(b["states"])

    # --- A. Build MASTER UNIFIED BY PRODUCT CLASS (4-digit CCIF) ---
    master_product_rows: list[dict[str, Any]] = []
    enigh_div_totals: dict[str, float] = defaultdict(float)

    for cls4 in all_cls4:
        m = cls_meta_lookup[cls4]
        v = enigh["class_state_agg"].get(("00", cls4), [0.0] * 11)
        w_mon, _wnm, _wrec, _low, _mid, high, cash, dig, mod, trad, onl = v
        ann_m = round((w_mon * 4.0) / 1e6, 3)
        enigh_div_totals[m["ccif_div"]] += ann_m
        tot_m = max(w_mon, 1e-9)
        hh_buy = int(round(enigh["class_hh_weight"].get(cls4, 0.0)))
        avg_per_hh = round((w_mon * 4.0) / max(hh_buy, 1), 2) if hh_buy > 0 else 0.0

        # ENG 2025 Q1..Q4
        q_vals = {
            q: round(eng["seasonal_agg"].get(("00", q, cls4), [0.0, 0.0])[0] / 1e6, 3)
            for q in ("T1", "T2", "T3", "T4")
        }
        pos_qs = [val for val in q_vals.values() if val > 0]
        peak_q = max(q_vals, key=lambda k: q_vals[k]) if pos_qs else "N/A"
        season_ratio = round(max(pos_qs) / min(pos_qs), 3) if len(pos_qs) >= 2 and min(pos_qs) > 0 else 1.0

        # INPC, ENDUTIH, IMCP, ENCO lookups
        inpc_val = inpc_obj_latest.get(m["inpc_obj_group"])
        end_codes = [c for c in m["endutih_cat_codes"].split(",") if c and c in endutih_nat]
        end_pct = round(max(endutih_nat[c]["pct_of_online_buyers"] for c in end_codes), 2) if end_codes else None
        end_users_m = round(max(endutih_nat[c]["weighted_users"] for c in end_codes) / 1e6, 3) if end_codes else None

        imcp_idx = imcp_idx_latest.get(m["imcp_bucket"], ("", None))[1]
        imcp_yoy = imcp_yoy_latest.get(m["imcp_bucket"], ("", None))[1]
        enco_val = enco_latest.get(m["enco_indicator"], ("", None))[1]

        # Linked supply-side industry metrics (prefer 4-digit SCIAN, fallback 3-digit)
        s4, s3 = m["primary_scian_4"], m["primary_scian_3"]
        d_sup = denue_rollup.get(s4) or denue_rollup.get(s3) or {"est": 0}
        ce_sup = ce_nat_by_scian.get(s4) or ce_nat_by_scian.get(s3) or {}
        em_sup = emec_latest.get(s4) or emec_latest.get(s3) or emec_latest.get(s3[:2]) or {}

        row = {
            "product_class_code": cls4,
            "ccif_div": m["ccif_div"],
            "ccif_div_name_es": m["ccif_div_name_es"],
            "ccif_div_name_en": m["ccif_div_name_en"],
            "product_class_name": m["product_class_name"],
            "sample_items": m["sample_items"],
            "enigh2024_annual_spend_m_mxn": ann_m,
            "enigh2024_buying_households": hh_buy,
            "enigh2024_avg_annual_per_buyer_mxn": avg_per_hh,
            "enigh2024_high_decile_share_pct": round(100.0 * high / tot_m, 2) if w_mon > 0 else 0.0,
            "enigh2024_cash_share_pct": round(100.0 * cash / tot_m, 2) if w_mon > 0 else 0.0,
            "enigh2024_card_digital_share_pct": round(100.0 * dig / tot_m, 2) if w_mon > 0 else 0.0,
            "enigh2024_modern_retail_share_pct": round(100.0 * mod / tot_m, 2) if w_mon > 0 else 0.0,
            "enigh2024_trad_tianguis_share_pct": round(100.0 * trad / tot_m, 2) if w_mon > 0 else 0.0,
            "enigh2024_online_share_pct": round(100.0 * onl / tot_m, 2) if w_mon > 0 else 0.0,
            "eng2025_q1_m_mxn": q_vals["T1"],
            "eng2025_q2_m_mxn": q_vals["T2"],
            "eng2025_q3_m_mxn": q_vals["T3"],
            "eng2025_q4_m_mxn": q_vals["T4"],
            "eng2025_peak_quarter": peak_q,
            "eng2025_seasonality_peak_trough_ratio": season_ratio,
            "inpc_group_name": m["inpc_obj_group"],
            "inpc_latest_annual_inflation_pct": inpc_val,
            "endutih2025_online_buyer_pct": end_pct,
            "endutih2025_online_shoppers_m": end_users_m,
            "imcp_bucket": m["imcp_bucket"],
            "imcp_latest_index_2018_100": imcp_idx,
            "imcp_latest_yoy_pct": imcp_yoy,
            "enco_indicator": m["enco_indicator"],
            "enco_latest_index": enco_val,
            "primary_scian_3": s3,
            "primary_scian_4": s4,
            "secondary_scian_3": m["secondary_scian_3"],
            "supply_denue2026_establishments": int(d_sup.get("est", 0)),
            "supply_ce2024_revenues_m_mxn": float(ce_sup.get("revenues_m_mxn", 0.0)),
            "supply_ce2024_employment": int(ce_sup.get("employment", 0)),
            "supply_emec_latest_rev_index": em_sup.get("rev_index"),
        }
        master_product_rows.append(row)

    # --- B. Build MASTER UNIFIED BY INDUSTRY (SCIAN 2/3/4/6-digit) ---
    master_industry_rows: list[dict[str, Any]] = []
    for c, lvl, s2, s3, s4, name, m_divs in dim_scian_rows:
        d_info = denue_rollup.get(c, {"est": 0, "emp": 0.0, "micro": 0, "small": 0, "med_large": 0, "states": set()})
        ce_info = ce_nat_by_scian.get(c, {})
        em_info = emec_latest.get(c) or emec_latest.get(s4) or emec_latest.get(s3) or {}

        ue = int(ce_info.get("ue", 0))
        emp = int(ce_info.get("employment", 0))
        rev = float(ce_info.get("revenues_m_mxn", 0.0))
        va = float(ce_info.get("value_added_m_mxn", 0.0))
        if d_info["est"] == 0 and ue == 0 and not em_info:
            continue

        # Linked consumer demand across mapped CCIF divisions
        div_list = [x for x in m_divs.split(",") if x]
        mapped_demand = round(sum(enigh_div_totals.get(dv, 0.0) for dv in div_list), 3)
        mapped_onl_vals = []
        mapped_inpc_vals = []
        for dv in div_list:
            dm = CCIF_DIVISIONS.get(dv)
            if not dm:
                continue
            iv = inpc_obj_latest.get(dm["inpc_obj_group"])
            if iv is not None:
                mapped_inpc_vals.append(iv)
            for ec in dm["endutih_cat_codes"].split(","):
                if ec and ec in endutih_nat:
                    mapped_onl_vals.append(endutih_nat[ec]["pct_of_online_buyers"])

        master_industry_rows.append({
            "scian_code": c,
            "scian_level": lvl,
            "sector_2": s2,
            "subsector_3": s3,
            "rama_4": s4,
            "scian_name": name,
            "denue2026_establishments": int(d_info["est"]),
            "denue2026_est_employment": round(float(d_info["emp"]), 1),
            "denue2026_micro_firms": int(d_info["micro"]),
            "denue2026_small_firms": int(d_info["small"]),
            "denue2026_med_large_firms": int(d_info["med_large"]),
            "denue2026_states_present": len(d_info["states"]),
            "ce2024_ue": ue,
            "ce2024_employment": emp,
            "ce2024_revenues_m_mxn": rev,
            "ce2024_gross_production_m_mxn": float(ce_info.get("gross_production_m_mxn", 0.0)),
            "ce2024_value_added_m_mxn": va,
            "ce2024_wages_m_mxn": float(ce_info.get("wages_m_mxn", 0.0)),
            "ce2024_fixed_assets_m_mxn": float(ce_info.get("fixed_assets_m_mxn", 0.0)),
            "ce2024_it_assets_m_mxn": float(ce_info.get("it_assets_m_mxn", 0.0)),
            "ce2024_ad_spend_m_mxn": float(ce_info.get("ad_spend_m_mxn", 0.0)),
            "ce2024_freight_spend_m_mxn": float(ce_info.get("freight_spend_m_mxn", 0.0)),
            "ce2024_rev_per_firm_m_mxn": round(rev / ue, 4) if ue > 0 else 0.0,
            "ce2024_va_per_worker_k_mxn": round((va * 1000.0) / emp, 2) if emp > 0 else 0.0,
            "emec_latest_period": em_info.get("period"),
            "emec_latest_rev_index": em_info.get("rev_index"),
            "emec_latest_emp_index": em_info.get("emp_index"),
            "emec_rev_yoy_pct": em_info.get("rev_yoy_pct"),
            "mapped_ccif_divs": m_divs,
            "mapped_enigh2024_demand_m_mxn": mapped_demand,
            "mapped_endutih2025_online_pct": round(max(mapped_onl_vals), 2) if mapped_onl_vals else None,
            "mapped_inpc_annual_pct": round(sum(mapped_inpc_vals) / len(mapped_inpc_vals), 2) if mapped_inpc_vals else None,
        })

    # Insert both master tables into SQLite + create analytical indexes + FTS5 search
    with conn:
        if master_product_rows:
            cols_p = list(master_product_rows[0].keys())
            q_p = f"INSERT OR REPLACE INTO master_unified_by_product_class ({','.join(cols_p)}) VALUES ({','.join(['?']*len(cols_p))})"
            conn.executemany(q_p, [tuple(r[k] for k in cols_p) for r in master_product_rows])

        if master_industry_rows:
            cols_i = list(master_industry_rows[0].keys())
            q_i = f"INSERT OR REPLACE INTO master_unified_by_industry_scian ({','.join(cols_i)}) VALUES ({','.join(['?']*len(cols_i))})"
            conn.executemany(q_i, [tuple(r[k] for k in cols_i) for r in master_industry_rows])

        conn.executescript(
            """
            CREATE INDEX idx_enigh_cls ON fact_enigh2024_by_class_state(product_class_code, state_code);
            CREATE INDEX idx_eng_q ON fact_eng2025_seasonal(product_class_code, quarter, state_code);
            CREATE INDEX idx_ce_scian ON fact_ce2024_industry(scian_code, state_code);
            CREATE INDEX idx_denue_s6 ON fact_denue2026_state_size(scian_6, state_code);
            CREATE INDEX idx_denue_mun ON fact_denue2026_municipality(state_code, mun_code, scian_6);
            CREATE INDEX idx_emec_scian ON fact_emec_monthly(scian_code, period, state_code);
            CREATE INDEX idx_endutih_dim ON fact_endutih2025_ecommerce(dimension, state_code, ccif_div);
            CREATE INDEX idx_enco_ind ON fact_enco_monthly(indicator_code, period);
            CREATE INDEX idx_inpc_grp ON fact_inpc_live_breakdown(table_type, ccif_divs);

            CREATE VIRTUAL TABLE fts_taxonomy_search USING fts5(
                entity_type,
                code,
                name,
                details,
                tokenize='unicode61 remove_diacritics 2'
            );
            """
        )
        fts_rows = []
        for r in master_product_rows:
            fts_rows.append((
                "PRODUCT_CLASS", r["product_class_code"], r["product_class_name"],
                f"{r['ccif_div_name_es']} | {r['ccif_div_name_en']} | {r['sample_items']} | SCIAN {r['primary_scian_4']}"
            ))
        for r in master_industry_rows:
            fts_rows.append((
                "INDUSTRY_SCIAN", r["scian_code"], r["scian_name"],
                f"Sector {r['sector_2']} Subsector {r['subsector_3']} | CCIF {r['mapped_ccif_divs']}"
            ))
        conn.executemany("INSERT INTO fts_taxonomy_search VALUES (?,?,?,?)", fts_rows)

    conn.execute("ANALYZE;")
    conn.close()

    # --- Export Clean Flat CSVs & Single Master Long-Format Compressed CSV ---
    def write_dicts_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        cols = list(rows[0].keys())
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)

    write_dicts_csv(EXPORT_DIR / "master_unified_by_product_class.csv", master_product_rows)
    write_dicts_csv(EXPORT_DIR / "master_unified_by_industry_scian.csv", master_industry_rows)

    # Taxonomy crosswalk CSV
    crosswalk_rows = [
        {
            "product_class_code": cls4,
            "ccif_div": m["ccif_div"],
            "ccif_div_name_es": m["ccif_div_name_es"],
            "ccif_div_name_en": m["ccif_div_name_en"],
            "product_class_name": m["product_class_name"],
            "primary_scian_3": m["primary_scian_3"],
            "primary_scian_4": m["primary_scian_4"],
            "secondary_scian_3": m["secondary_scian_3"],
            "imcp_bucket": m["imcp_bucket"],
            "inpc_obj_group": m["inpc_obj_group"],
            "enco_indicator": m["enco_indicator"],
            "endutih_cat_codes": m["endutih_cat_codes"],
        }
        for cls4, m in sorted(cls_meta_lookup.items())
    ]
    write_dicts_csv(EXPORT_DIR / "dim_taxonomy_crosswalk.csv", crosswalk_rows)

    # Per-pillar clean CSV exports (for fast Excel/pandas/R loading)
    write_dicts_csv(
        EXPORT_DIR / "fact_enigh2024_by_class_state.csv",
        [
            {
                "state_code": r[0], "state_name": r[1], "product_class_code": r[2], "ccif_div": r[3],
                "quarterly_mon_m_mxn": r[4], "annualized_mon_m_mxn": r[5], "quarterly_nonmon_m_mxn": r[6],
                "low_decile_share_pct": r[7], "mid_decile_share_pct": r[8], "high_decile_share_pct": r[9],
                "cash_share_pct": r[10], "card_digital_share_pct": r[11],
                "modern_retail_share_pct": r[12], "trad_tianguis_share_pct": r[13], "online_share_pct": r[14],
            }
            for r in enigh_cls_rows
        ],
    )
    write_dicts_csv(
        EXPORT_DIR / "fact_eng2025_seasonal_by_class.csv",
        [
            {"state_code": r[0], "state_name": r[1], "quarter": r[2], "product_class_code": r[3], "ccif_div": r[4], "quarterly_mon_m_mxn": r[5]}
            for r in eng_rows
        ],
    )
    write_dicts_csv(EXPORT_DIR / "fact_ce2024_by_scian_state.csv", ce["rows"])
    write_dicts_csv(EXPORT_DIR / "fact_denue2026_by_scian_state.csv", denue["state_size_rows"])
    write_dicts_csv(EXPORT_DIR / "fact_emec_monthly_by_scian_state.csv", emec["rows"])
    write_dicts_csv(EXPORT_DIR / "fact_imcp_monthly_by_product_group.csv", imcp)
    write_dicts_csv(EXPORT_DIR / "fact_endutih2025_ecommerce_by_category.csv", endutih)
    write_dicts_csv(EXPORT_DIR / "fact_enco_monthly_confidence.csv", enco)
    write_dicts_csv(EXPORT_DIR / "fact_inpc_live_by_product_class.csv", inpc["live_rows"])
    write_dicts_csv(EXPORT_DIR / "fact_inpc_monthly_history.csv", inpc["hist_rows"])

    # --- C. Build ONE Unified Long-Format Master Dataset (master_unified_long_facts.csv.gz) ---
    long_path = EXPORT_DIR / "master_unified_long_facts.csv.gz"
    long_count = 0
    long_hdr = [
        "source_dataset", "pillar", "period", "geo_level", "state_code", "state_name",
        "scian_code", "scian_name", "ccif_div", "product_class_code", "product_class_name",
        "segment_or_channel", "metric_name", "metric_value", "unit",
    ]
    with gzip.open(long_path, "wt", encoding="utf-8", newline="") as gz:
        w = csv.writer(gz)
        w.writerow(long_hdr)

        def emit(*vals: Any) -> None:
            nonlocal long_count
            w.writerow(vals)
            long_count += 1

        # 1. ENIGH 2024 (by class x state)
        for r in enigh_cls_rows:
            st, stn, cls4, div = r[0], r[1], r[2], r[3]
            geo = "national" if st == "00" else "state"
            cm = cls_meta_lookup.get(cls4, {})
            s4 = cm.get("primary_scian_4", "")
            sname = all_scian.get(s4, "")
            cname = cm.get("product_class_name", cls4)
            emit("ENIGH_2024", "demand", "2024", geo, st, stn, s4, sname, div, cls4, cname, "All", "annualized_household_spend", r[5], "M_MXN")
            if st == "00":
                for mname, val in (
                    ("cash_payment_share", r[10]), ("card_digital_payment_share", r[11]),
                    ("modern_retail_share", r[12]), ("traditional_tianguis_share", r[13]),
                    ("online_channel_share", r[14]), ("high_income_decile_share", r[9]),
                ):
                    emit("ENIGH_2024", "demand", "2024", "national", "00", "Nacional", s4, sname, div, cls4, cname, "All", mname, val, "pct")

        # 2. ENG 2025 (seasonal by class x quarter x state)
        for r in eng_rows:
            st, stn, q, cls4, div, val = r
            geo = "national" if st == "00" else "state"
            cm = cls_meta_lookup.get(cls4, {})
            s4 = cm.get("primary_scian_4", "")
            emit("ENG_2025", "demand", f"2025-{q}", geo, st, stn, s4, all_scian.get(s4, ""), div, cls4, cm.get("product_class_name", cls4), q, "quarterly_household_spend", val, "M_MXN")

        # 3. CE 2024 (by SCIAN x state)
        for r in ce["rows"]:
            sc = r["scian_code"]
            geo = "national" if r["state_code"] == "00" else "state"
            divs = ",".join(SCIAN3_TO_CCIF.get(sc[:3], []))
            sname = all_scian.get(sc, "")
            for mname, val, unit in (
                ("establishments_ue", r["ue"], "count"),
                ("employment", r["employment"], "workers"),
                ("total_revenues", r["revenues_m_mxn"], "M_MXN"),
                ("gross_value_added", r["value_added_m_mxn"], "M_MXN"),
            ):
                emit("CENSOS_ECONOMICOS_2024", "supply", "2024", geo, r["state_code"], r["state_name"], sc, sname, divs, "", "", "All", mname, val, unit)

        # 4. DENUE 2026 (state x 6-digit SCIAN x size bracket)
        for r in denue["state_size_rows"]:
            sc = r["scian_6"]
            divs = ",".join(SCIAN3_TO_CCIF.get(sc[:3], []))
            emit("DENUE_2026", "supply", "2026", "state", r["state_code"], r["state_name"], sc, r["scian_name"], divs, "", "", r["size_bracket"], "active_establishments", r["establishments"], "count")

        # 5. EMEC (2018-2026 monthly retail/wholesale)
        for r in emec["rows"]:
            if r["year"] < 2018:
                continue
            sc = r["scian_code"]
            divs = ",".join(SCIAN3_TO_CCIF.get(sc[:3], []))
            emit("EMEC", "supply", r["period"], r["geo_level"], r["state_code"], r["state_name"], sc, r["scian_name"], divs, "", "", "All", "revenue_index_2018_100", r["revenue_index"], "index_2018_100")

        # 6. IMCP (2018-2026 monthly macro consumption)
        for r in imcp:
            if r["year"] < 2018:
                continue
            emit("IMCP", "macro", r["period"], "national", "00", "Nacional", "", "", "ALL", "", r["product_group"], r["product_group"], r["metric"], r["value"], "index_or_pct")

        # 7. ENDUTIH 2025 (e-commerce by state & product class)
        for r in endutih:
            geo = "national" if r["state_code"] == "00" else "state"
            emit("ENDUTIH_2025", "ecommerce", "2025", geo, r["state_code"], r["state_name"], r["scian_4"], all_scian.get(r["scian_4"], ""), r["ccif_div"], r["ccif_class"], r["item_name"], r["dimension"], "pct_of_online_buyers_or_inet", r["pct_of_online_buyers"] if r["dimension"] == "product_category_bought_online" else r["pct_of_internet_users"], "pct")

        # 8. ENCO (2018-2026 monthly confidence & willingness to buy)
        for r in enco:
            if r["year"] < 2018:
                continue
            emit("ENCO", "sentiment", r["period"], "national", "00", "Nacional", "", "", r["ccif_divs"], "", r["indicator_name"], r["indicator_code"], "confidence_index", r["index_value"], "points")

        # 9. INPC (2018-2026 historical + live 2026 breakdowns)
        for r in inpc["hist_rows"]:
            if r["period"] < "2018-01":
                continue
            emit("INPC", "prices", r["period"], "national", "00", "Nacional", "", "", "ALL", "", r["product_group"], "monthly_history", "annual_inflation_pct", r["annual_inflation_pct"], "pct")
        for r in inpc["live_rows"]:
            emit("INPC", "prices", r["period_label"], "city" if r["table_type"] == "city_monthly" else "national", "00", "Nacional", "", "", r["ccif_divs"], "", r["item_name"], r["table_type"], "annual_inflation_pct", r["annual_var_pct"], "pct")

    # --- D. Bonus Export for Unsloth Studio / gim-llm RAG: Structured Industry & Product Class Dossiers ---
    profiles: list[dict[str, Any]] = []
    for r in sorted(master_product_rows, key=lambda x: x["enigh2024_annual_spend_m_mxn"], reverse=True):
        if r["enigh2024_annual_spend_m_mxn"] <= 0:
            continue
        text = (
            f"Clase de Producto CCIF {r['product_class_code']} — {r['product_class_name']} "
            f"(División {r['ccif_div']}: {r['ccif_div_name_es']} / {r['ccif_div_name_en']}). "
            f"Productos representativos: {r['sample_items']}. "
            f"DEMANDA (ENIGH 2024): Gasto monetario anualizado nacional de ${r['enigh2024_annual_spend_m_mxn']:,.1f} millones de MXN "
            f"entre {r['enigh2024_buying_households']:,} hogares compradores (promedio ${r['enigh2024_avg_annual_per_buyer_mxn']:,.0f} MXN/año por hogar comprador). "
            f"Concentración en deciles altos (VIII-X): {r['enigh2024_high_decile_share_pct']}%. "
            f"Medios de pago: {r['enigh2024_cash_share_pct']}% efectivo vs {r['enigh2024_card_digital_share_pct']}% tarjeta/transferencia/digital. "
            f"Canales de compra: {r['enigh2024_modern_retail_share_pct']}% canal moderno (autoservicio/departamental/conveniencia), "
            f"{r['enigh2024_trad_tianguis_share_pct']}% canal tradicional (abarrotes/tianguis/mercado), {r['enigh2024_online_share_pct']}% internet. "
            f"ESTACIONALIDAD (ENG 2025): Q1=${r['eng2025_q1_m_mxn']:,.1f}M, Q2=${r['eng2025_q2_m_mxn']:,.1f}M, "
            f"Q3=${r['eng2025_q3_m_mxn']:,.1f}M, Q4=${r['eng2025_q4_m_mxn']:,.1f}M MXN (trimestre pico: {r['eng2025_peak_quarter']}, "
            f"ratio pico/valle {r['eng2025_seasonality_peak_trough_ratio']}x). "
            f"INFLACIÓN (INPC — {r['inpc_group_name']}): variación anual {r['inpc_latest_annual_inflation_pct']}%. "
            f"E-COMMERCE (ENDUTIH 2025): {r['endutih2025_online_buyer_pct']}% de compradores en línea ({r['endutih2025_online_shoppers_m']} millones de personas). "
            f"OFERTA VINCULADA (SCIAN primario {r['primary_scian_4']} / {r['primary_scian_3']}): "
            f"{r['supply_denue2026_establishments']:,} establecimientos activos en DENUE 2026, "
            f"ingresos CE 2024 de ${r['supply_ce2024_revenues_m_mxn']:,.1f}M MXN y {r['supply_ce2024_employment']:,} trabajadores."
        )
        profiles.append({
            "profile_id": f"CCIF_{r['product_class_code']}",
            "entity_type": "product_class",
            "code": r["product_class_code"],
            "name": r["product_class_name"],
            "primary_scian": r["primary_scian_4"],
            "annual_demand_m_mxn": r["enigh2024_annual_spend_m_mxn"],
            "text": text,
        })

    for r in sorted(master_industry_rows, key=lambda x: x["ce2024_revenues_m_mxn"], reverse=True):
        if r["scian_level"] not in (3, 4, 6) or (r["denue2026_establishments"] < 50 and r["ce2024_revenues_m_mxn"] < 500):
            continue
        text = (
            f"Industria SCIAN {r['scian_code']} (Nivel {r['scian_level']} dígitos) — {r['scian_name']}. "
            f"DIRECTORIO DENUE 2026 (32 estados): {r['denue2026_establishments']:,} establecimientos activos en {r['denue2026_states_present']}/32 estados "
            f"({r['denue2026_micro_firms']:,} micro, {r['denue2026_small_firms']:,} pequeñas, {r['denue2026_med_large_firms']:,} medianas/grandes; "
            f"empleo estimado {r['denue2026_est_employment']:,.0f}). "
            f"CENSOS ECONÓMICOS 2024: {r['ce2024_ue']:,} unidades económicas, {r['ce2024_employment']:,} personal ocupado, "
            f"ingresos totales ${r['ce2024_revenues_m_mxn']:,.1f}M MXN, valor agregado ${r['ce2024_value_added_m_mxn']:,.1f}M MXN "
            f"(${r['ce2024_rev_per_firm_m_mxn']:,.2f}M MXN por empresa; ${r['ce2024_va_per_worker_k_mxn']:,.1f} mil MXN VA por trabajador), "
            f"activos fijos ${r['ce2024_fixed_assets_m_mxn']:,.1f}M MXN, activos TI ${r['ce2024_it_assets_m_mxn']:,.1f}M MXN, "
            f"gasto en publicidad ${r['ce2024_ad_spend_m_mxn']:,.1f}M MXN, fletes ${r['ce2024_freight_spend_m_mxn']:,.1f}M MXN. "
            f"DINÁMICA MENSUAL EMEC ({r['emec_latest_period'] or 'N/A'}): índice ingresos={r['emec_latest_rev_index']} (YoY {r['emec_rev_yoy_pct']}%). "
            f"DEMANDA DE HOGARES VINCULADA (CCIF {r['mapped_ccif_divs'] or 'B2B/Intermedio'}): "
            f"${r['mapped_enigh2024_demand_m_mxn']:,.1f}M MXN anuales ENIGH 2024, e-commerce ENDUTIH 2025={r['mapped_endutih2025_online_pct']}%, inflación INPC={r['mapped_inpc_annual_pct']}%."
        )
        profiles.append({
            "profile_id": f"SCIAN_{r['scian_code']}",
            "entity_type": "industry_scian",
            "code": r["scian_code"],
            "name": r["scian_name"],
            "primary_scian": r["scian_code"],
            "annual_demand_m_mxn": r["ce2024_revenues_m_mxn"],
            "text": text,
        })

    with (EXPORT_DIR / "unsloth_studio_inegi_industry_profiles.jsonl").open("w", encoding="utf-8") as f:
        for p in profiles:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    write_dicts_csv(EXPORT_DIR / "unsloth_studio_inegi_profiles.csv", profiles)

    summary = {
        "database_path": str(DB_PATH),
        "database_size_mb": round(DB_PATH.stat().st_size / (1024 * 1024), 2),
        "product_classes_unified": len(master_product_rows),
        "product_items_6d_catalog": len(item_dim_rows),
        "industries_scian_unified": len(master_industry_rows),
        "enigh2024_raw_records": enigh["raw_records"],
        "enigh2024_class_state_rows": len(enigh_cls_rows),
        "enigh2024_channel_payment_rows": len(cp_rows),
        "eng2025_raw_records": eng["raw_records"],
        "eng2025_seasonal_rows": len(eng_rows),
        "ce2024_industry_state_rows": len(ce_tuples),
        "denue2026_state_size_rows": len(denue_tuples),
        "denue2026_municipality_rows": denue["mun_rows_count"],
        "emec_monthly_rows": len(emec["rows"]),
        "imcp_monthly_rows": len(imcp),
        "endutih2025_rows": len(endutih),
        "enco_monthly_rows": len(enco),
        "inpc_history_rows": len(inpc["hist_rows"]),
        "inpc_live_breakdown_rows": len(inpc["live_rows"]),
        "master_long_facts_rows": long_count,
        "master_long_facts_gz_mb": round(long_path.stat().st_size / (1024 * 1024), 2),
        "unsloth_studio_profiles": len(profiles),
        "build_sec": round(time.time() - t0, 1),
    }
    (ROOT / "unified_dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== UNIFIED 9-DATASET INEGI BUILD COMPLETE ===")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    t_all = time.time()
    enigh = parse_enigh2024()
    eng = parse_eng2025()
    ce = parse_ce2024()
    denue = parse_denue2026()
    emec = parse_emec()
    imcp = parse_imcp()
    endutih = parse_endutih2025()
    enco = parse_enco()
    inpc = parse_inpc()
    build_database_and_exports(enigh, eng, ce, denue, emec, imcp, endutih, enco, inpc)
    print(f"Total end-to-end ETL time: {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
