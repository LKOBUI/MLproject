"""
Read and inspect the FeatureEngineering.json catalog.

Usage:
    python read_feature_engineering.py

Or import:
    from read_feature_engineering import load_feature_catalog, list_stages, find_method
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def load_feature_catalog(json_path: str = "FeatureEngineering.json") -> Dict[str, Any]:
    """Load the feature engineering catalog from a JSON file."""
    path = Path(json_path)
    with path.open("r", encoding="utf-8") as file:
        catalog = json.load(file)

    if "metadata" not in catalog or "stages" not in catalog:
        raise ValueError("Invalid catalog: expected 'metadata' and 'stages' keys.")

    return catalog


def list_stages(catalog: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return the list of feature engineering stages."""
    return catalog.get("stages", [])


def get_stage(catalog: Dict[str, Any], stage_key: str) -> Optional[Dict[str, Any]]:
    """Find one stage by its key or stage_id."""
    for stage in catalog.get("stages", []):
        if stage.get("key") == stage_key or stage.get("stage_id") == stage_key:
            return stage
    return None


def list_methods(catalog: Dict[str, Any], stage_key: str) -> List[Dict[str, Any]]:
    """Return methods belonging to a stage."""
    stage = get_stage(catalog, stage_key)
    return stage.get("methods", []) if stage else []


def find_method(catalog: Dict[str, Any], method_name_or_id: str) -> Optional[Dict[str, Any]]:
    """Find a method by exact method name or method_id."""
    target = method_name_or_id.strip().casefold()
    for stage in catalog.get("stages", []):
        for method in stage.get("methods", []):
            if (method.get("method_id", "").casefold() == target
                    or method.get("name", "").casefold() == target):
                result = dict(method)
                result["stage_key"] = stage.get("key")
                result["stage_name"] = stage.get("name")
                return result
    return None


def print_catalog_summary(catalog: Dict[str, Any]) -> None:
    """Print stage names and the number of methods in each stage."""
    print(f"Catalog: {catalog['metadata'].get('name')}")
    print(f"Version: {catalog['metadata'].get('version')}")
    print(f"Number of stages: {len(catalog.get('stages', []))}\n")

    for stage in list_stages(catalog):
        print(
            f"{stage['stage_id']} | {stage['name']} "
            f"| methods: {len(stage.get('methods', []))}"
        )


if __name__ == "__main__":
    # Example 1: Load JSON
    catalog = load_feature_catalog("FeatureEngineering.json")

    # Example 2: Print all stages
    print_catalog_summary(catalog)

    # Example 3: List methods in the feature selection stage
    print("\nFeature selection methods:")
    for method in list_methods(catalog, "feature_selection"):
        print(f"- {method['name']} ({method['method_id']})")
        print(f"  Functions: {', '.join(method.get('functions', []))}")

    # Example 4: Find one method by name
    print("\nLookup example:")
    selected = find_method(catalog, "Variance Inflation Factor")
    if selected:
        print(f"Stage: {selected['stage_name']}")
        print(f"Method ID: {selected['method_id']}")
        print(f"Functions: {selected['functions']}")
    else:
        print("Method not found.")
