# SPDX-License-Identifier: Apache-2.0

"""Exercise VANTAGE multiple-choice scoring with local prediction files and no video downloads."""

import importlib
import sys
import types
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture(scope="module")
def evaluators():
    root = Path(__file__).resolve().parents[1] / "vlmeval"
    saved = {k: v for k, v in sys.modules.items() if k == "vlmeval" or k.startswith("vlmeval.")}
    # Skip the eager model and judge registries. Keep the real file I/O and evaluator.
    for name, path in (("vlmeval", root), ("vlmeval.dataset", root / "dataset")):
        package = types.ModuleType(name)
        package.__path__ = [str(path)]
        sys.modules[name] = package
    sys.modules["vlmeval.dataset.utils"] = types.SimpleNamespace(DEBUG_MESSAGE="", build_judge=None)
    sys.modules["vlmeval.dataset.image_mcq"] = types.SimpleNamespace(ImageMCQDataset=object)
    try:
        yield {
            "VANTAGE_VQA": importlib.import_module("vlmeval.dataset.metropolis_vqa").MetropolisVQA,
            "VANTAGE_2DPointing": importlib.import_module("vlmeval.dataset.vantage_pointing").VANTAGE_2DPointing,
        }
    finally:
        for name in list(sys.modules):
            if name == "vlmeval" or name.startswith("vlmeval."):
                del sys.modules[name]
        sys.modules.update(saved)


@pytest.mark.parametrize("name", ["VANTAGE_VQA", "VANTAGE_2DPointing"])
@pytest.mark.parametrize("failure", [
    "Failed to obtain answer via API. ",
    "Failed to obtain answer via API. Error B",
    "VIDEO_LOAD_FAILED",
])
def test_failed_requests_stay_in_accuracy_denominator(tmp_path, evaluators, name, failure):
    dataset = object.__new__(evaluators[name])
    dataset.verbose = False
    dataset.category_mapping = {"clip": "Traffic"}
    dataset.data = pd.DataFrame({
        "index": [1, 2, 3, 4], "answer": ["A", "B", "D", "A"],
        "video": ["clip"] * 4, "category": ["Traffic"] * 4,
    })
    source = tmp_path / "predictions.tsv"
    pd.DataFrame({
        "index": [1, 2, 3, 4], "prediction": [failure, failure, failure, "(A)"],
    }).to_csv(source, sep="\t", index=False)
    scores = dataset.evaluate(str(source))
    assert scores["Overall"] == scores["Traffic"] == 0.25
    saved = pd.read_csv(tmp_path / "predictions_metrics.csv").set_index("Category")
    assert saved.loc["Overall", ["Correct", "Total"]].tolist() == [1, 4]
