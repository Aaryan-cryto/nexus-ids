import pytest

from nexus_ids.utils import path

HAVE_DATA = path("data/processed/cicids2017_flows.parquet").exists()
HAVE_MODELS = path("artifacts/cicids2017/runs/mlp/best.pt").exists()
HAVE_DEMO = path("data/demo/thursday_afternoon_infiltration_then_internal_scan.parquet").exists()


def pytest_collection_modifyitems(config, items):
    skip = pytest.mark.skip(reason="needs local dataset / trained artefacts (run the pipeline first)")
    for item in items:
        if "data" in item.keywords and not (HAVE_DATA and HAVE_MODELS):
            item.add_marker(skip)
