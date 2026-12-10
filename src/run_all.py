"""Convenience runner for the full Phases 1–8 Punjab forecasting pipeline."""
import phase1_study_area
import phase2_extract_pm25
import phase3_download_era5
import phase4_check_openaq
import phase5_fetch_gfs
import phase6_build_dataset
import phase7_train_models
import phase8_evaluate


def main():
    for name, mod in [
        ("Phase 1: Study Area", phase1_study_area),
        ("Phase 2: World Bank PM2.5", phase2_extract_pm25),
        ("Phase 3: ERA5 Historical Weather", phase3_download_era5),
        ("Phase 4: OpenAQ Ground Validation", phase4_check_openaq),
        ("Phase 5: NOAA GFS Forecast", phase5_fetch_gfs),
        ("Phase 6: Combined Dataset", phase6_build_dataset),
        ("Phase 7: Train ML Models", phase7_train_models),
        ("Phase 8: Evaluation", phase8_evaluate),
    ]:
        print(f"\n>>> Running {name} <<<", flush=True)
        mod.main()


if __name__ == "__main__":
    main()
