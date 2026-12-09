import importlib
import sys
import traceback

STEPS = [
    "fetch_planning_applications",
    "fetch_bcms_commencements",
    "fetch_census_small_areas",
    "fetch_small_area_boundaries",
    "fetch_property_price_index",
]


def main():
    selected = sys.argv[1:] or STEPS
    failed = []
    for step in selected:
        print(f"\n=== {step} ===")
        try:
            importlib.import_module(step).main()
        except Exception:
            traceback.print_exc()
            failed.append(step)
    if failed:
        print(f"\nFailed: {', '.join(failed)}")
        sys.exit(1)
    print("\nAll datasets downloaded into data/")


if __name__ == "__main__":
    main()
