"""Phase 1: Define the Punjab, Pakistan study area and verify city coverage.

Selects the 20 study cities (the 15 explicit roadmap cities + next 5 largest
Punjab PAK006 cities by population) from the World Bank Global PM2.5 Watch
location and coverage metadata, disambiguates duplicate city names via
GeoNames ID, and exports the geographic reference table.
"""
from pathlib import Path
import json
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = PROJECT_ROOT / "data" / "raw" / "wb_pm25"
LOCATIONS_CSV = SOURCE_DIR / "modeled_locations.csv"
COVERAGE_CSV = SOURCE_DIR / "modeled_city_coverage.csv"

# Canonical 15 roadmap cities with exact verified GeoNames IDs (disambiguating
# Sahiwal 1166548 Division HQ vs 1166547 Sargodha District town, and mapping
# GeoNames spelling "Shekhupura" -> "Sheikhupura").
ROADMAP_15_MAP = {
    "wb_geoname:PAK:1172451": "Lahore",
    "wb_geoname:PAK:1179400": "Faisalabad",
    "wb_geoname:PAK:1166993": "Rawalpindi",
    "wb_geoname:PAK:1169825": "Multan",
    "wb_geoname:PAK:1177662": "Gujranwala",
    "wb_geoname:PAK:1164909": "Sialkot",
    "wb_geoname:PAK:1183880": "Bahawalpur",
    "wb_geoname:PAK:1166000": "Sargodha",
    "wb_geoname:PAK:1165221": "Sheikhupura",
    "wb_geoname:PAK:1167460": "Rahim Yar Khan",
    "wb_geoname:PAK:1180289": "Dera Ghazi Khan",
    "wb_geoname:PAK:1175864": "Jhelum",
    "wb_geoname:PAK:1177654": "Gujrat",
    "wb_geoname:PAK:1166548": "Sahiwal",
    "wb_geoname:PAK:1174625": "Kasur",
}

ADDITIONAL_5_IDS = [
    "wb_geoname:PAK:1168718",   # Okara (pop 533,693)
    "wb_geoname:PAK:11785389",  # Wah Cantt (pop 400,733)
    "wb_geoname:PAK:1175892",   # Jhang Sadr (pop 341,210)
    "wb_geoname:PAK:1177384",   # Hafizabad (pop 318,621)
    "wb_geoname:PAK:1181096",   # Chiniot (pop 318,165)
]

SUBREGION_BY_CITY = {
    "Rawalpindi": "North Punjab",
    "Wah Cantt": "North Punjab",
    "Jhelum": "North Punjab",
    "Lahore": "Central Punjab",
    "Faisalabad": "Central Punjab",
    "Gujranwala": "Central Punjab",
    "Sialkot": "Central Punjab",
    "Sargodha": "Central Punjab",
    "Sheikhupura": "Central Punjab",
    "Gujrat": "Central Punjab",
    "Sahiwal": "Central Punjab",
    "Okara": "Central Punjab",
    "Kasur": "Central Punjab",
    "Jhang Sadr": "Central Punjab",
    "Hafizabad": "Central Punjab",
    "Chiniot": "Central Punjab",
    "Multan": "South Punjab",
    "Bahawalpur": "South Punjab",
    "Rahim Yar Khan": "South Punjab",
    "Dera Ghazi Khan": "South Punjab",
}


def main():
    loc = pd.read_csv(LOCATIONS_CSV)
    cov = pd.read_csv(COVERAGE_CSV)

    pk_punjab = loc[(loc["country_code"] == "PK") & (loc["adm1cd_c"] == "PAK006")].merge(
        cov[
            [
                "location_id",
                "rows",
                "valid_pm25",
                "missing_pm25",
                "negative_pm25",
                "nonfinite_pm25",
                "date_min",
                "date_max",
                "span_days",
                "calendar_gap_days",
                "pm25_min",
                "pm25_max",
                "source_archive",
            ]
        ],
        on="location_id",
        how="left",
    )

    selected_ids = list(ROADMAP_15_MAP.keys()) + ADDITIONAL_5_IDS
    ref = pk_punjab[pk_punjab["location_id"].isin(selected_ids)].copy()
    assert len(ref) == 20, f"Expected 20 selected cities, found {len(ref)}"

    ref["city_display"] = ref["location_id"].map(
        lambda lid: ROADMAP_15_MAP.get(lid, ref.loc[ref["location_id"] == lid, "city"].iloc[0])
    )
    ref["selection_tier"] = ref["location_id"].map(
        lambda lid: "roadmap_15" if lid in ROADMAP_15_MAP else "top_population_addon_5"
    )
    ref["subregion"] = ref["city_display"].map(SUBREGION_BY_CITY)
    ref["coverage_pct"] = (ref["valid_pm25"] / ref["span_days"] * 100.0).round(2)

    # Check ERA5 0.25-degree grid cell snapping (nearest 0.25 deg) for independence audit
    ref["era5_grid_lat"] = (ref["latitude"] * 4.0).round() / 4.0
    ref["era5_grid_lon"] = (ref["longitude"] * 4.0).round() / 4.0
    ref["era5_grid_id"] = (
        ref["era5_grid_lat"].map(lambda v: f"{v:.2f}")
        + "_"
        + ref["era5_grid_lon"].map(lambda v: f"{v:.2f}")
    )

    ref = ref.sort_values(["population"], ascending=False).reset_index(drop=True)
    cols = [
        "location_id",
        "geonameid",
        "city_display",
        "city",
        "adm1cd_c",
        "subregion",
        "selection_tier",
        "latitude",
        "longitude",
        "era5_grid_lat",
        "era5_grid_lon",
        "era5_grid_id",
        "population",
        "rows",
        "valid_pm25",
        "missing_pm25",
        "date_min",
        "date_max",
        "span_days",
        "calendar_gap_days",
        "coverage_pct",
        "pm25_min",
        "pm25_max",
        "source_archive",
    ]
    ref = ref[cols]

    out_csv = PROJECT_ROOT / "data" / "processed" / "punjab_cities_reference.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    ref.to_csv(out_csv, index=False)

    audit = {
        "phase": "Phase 1: Study Area Definition",
        "province": "Punjab, Pakistan (ADM1 = PAK006)",
        "total_punjab_cities_in_archive": int(len(pk_punjab)),
        "selected_city_count": int(len(ref)),
        "roadmap_15_cities": int((ref["selection_tier"] == "roadmap_15").sum()),
        "addon_5_cities": int((ref["selection_tier"] == "top_population_addon_5").sum()),
        "unique_era5_grid_cells_approx": int(ref["era5_grid_id"].nunique()),
        "bounding_box": {
            "north": float(ref["latitude"].max()),
            "south": float(ref["latitude"].min()),
            "west": float(ref["longitude"].min()),
            "east": float(ref["longitude"].max()),
        },
        "disambiguations": [
            "Sahiwal mapped strictly to wb_geoname:PAK:1166548 (30.666N, 73.102E, pop 538,344) rather than Sargodha tehsil 1166547.",
            "Sheikhupura matched to World Bank GeoNames spelling 'Shekhupura' (wb_geoname:PAK:1165221).",
        ],
        "coverage_summary": {
            "min_valid_days_per_city": int(ref["valid_pm25"].min()),
            "max_valid_days_per_city": int(ref["valid_pm25"].max()),
            "date_min": str(ref["date_min"].min()),
            "date_max": str(ref["date_max"].max()),
            "calendar_gap_days_per_city": int(ref["calendar_gap_days"].max()),
            "missing_dates_note": "94 month-end dates are systematically absent in the World Bank source and are never imputed.",
        },
    }
    out_json = PROJECT_ROOT / "reports" / "phase1_coverage_audit.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(audit, indent=2) + "\n")

    print(f"Saved {len(ref)} Punjab cities to {out_csv}")
    print(ref[["city_display", "subregion", "latitude", "longitude", "population", "valid_pm25", "coverage_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
