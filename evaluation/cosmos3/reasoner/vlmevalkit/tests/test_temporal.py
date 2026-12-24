# SPDX-License-Identifier: Apache-2.0

"""Exercise temporal scoring with local prediction files and no video downloads."""

import importlib
import json
import sys
import types
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture(scope="module")
def temporal():
    root = Path(__file__).resolve().parents[1] / "vlmeval"
    saved = {k: v for k, v in sys.modules.items() if k == "vlmeval" or k.startswith("vlmeval.")}
    # Skip the eager model and judge registries. Keep the real file I/O and evaluator.
    for name, path in (("vlmeval", root), ("vlmeval.dataset", root / "dataset")):
        package = types.ModuleType(name)
        package.__path__ = [str(path)]
        sys.modules[name] = package
    sys.modules["vlmeval.dataset.utils"] = types.SimpleNamespace(DEBUG_MESSAGE="", build_judge=None)
    try:
        yield importlib.import_module("vlmeval.dataset.metropolis_temporal").MetropolisTemporal
    finally:
        for name in list(sys.modules):
            if name == "vlmeval" or name.startswith("vlmeval."):
                del sys.modules[name]
        sys.modules.update(saved)


@pytest.mark.parametrize("prediction,expected", [
    ("<2> <8>", 1.0),
    ("<0> <1>", 0.0),
    ('{"start": "00:02", "end": "00:08"}', 1.0),
    ('{"start_time": "2", "end_time": "5"}', 0.5),
    ("Failed to obtain answer via API.", 0.0),
    ("<2>", 0.0),
    (None, 0.0),
])
def test_temporal_interval_scores(tmp_path, temporal, prediction, expected):
    dataset = object.__new__(temporal)
    dataset.verbose = False
    dataset.category_mapping = {"clip": "Traffic"}
    dataset.data = pd.DataFrame([{
        "index": 1, "video": "clip", "duration": 10, "answer": '{"start": "2", "end": "8"}',
    }])
    source = tmp_path / "predictions.tsv"
    pd.DataFrame([{"index": 1, "prediction": prediction}]).to_csv(source, sep="\t", index=False)
    result = dataset.evaluate(str(source))
    saved = json.loads((tmp_path / "predictions_metrics.json").read_text())
    assert saved["overall"] == result["overall"]
    assert result["overall"] == {"count": 1, "iou": expected, "precision@0.5": float(expected >= 0.5)}
    assert result["category_metrics"]["Traffic"] == result["overall"]
