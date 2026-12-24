# SPDX-License-Identifier: Apache-2.0

"""Resume video inference from the supplementary prediction cache on CPU."""

import importlib
import sys
import types
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def video(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    package = types.ModuleType("vlmeval")
    package.__path__ = [str(Path(__file__).resolve().parents[1] / "vlmeval")]
    monkeypatch.setitem(sys.modules, "vlmeval", package)
    monkeypatch.setitem(sys.modules, "vlmeval.config", types.SimpleNamespace(supported_VLM={}))
    torch = types.ModuleType("torch")
    torch.distributed = types.ModuleType("torch.distributed")
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.distributed", torch.distributed)

    def prepare(func, tasks, **kwargs):
        return [func(*task) for task in tasks]

    def generate(func, tasks, save, keys, **kwargs):
        assert len(tasks) == len(keys)
        results = module.load(save) if Path(save).exists() else {}
        for key, task in zip(keys, tasks):
            results[key] = func(**task)
        module.dump(results, save)

    workers = types.SimpleNamespace(track_progress_rich=prepare, track_progress_rich_new=generate)
    monkeypatch.setitem(sys.modules, "vlmeval.utils", workers)
    existing = set(sys.modules)
    try:
        module = importlib.import_module("vlmeval.inference_video")
        yield module
    finally:
        for name in set(sys.modules) - existing:
            if name.startswith("vlmeval."):
                del sys.modules[name]


@pytest.mark.parametrize("suffix", ["", " ", " Request timeout"])
def test_resume_retries_only_failed_video_inputs(video, tmp_path, suffix):
    calls = []
    failed = video.FAIL_MSG + suffix
    replies = iter(["A", failed, failed, "B"])

    def generate(message, dataset):
        calls.append((message, dataset))
        return next(replies)

    model = types.SimpleNamespace(is_api=True, VIDEO_LLM=True, generate=generate)
    dataset = types.SimpleNamespace(
        dataset_name="VANTAGE_VQA", nframe=8,
        data=pd.DataFrame({"index": ["one", "two"]}),
        build_prompt=lambda row, use_video: f"video-{row}",
    )
    args = dict(model=model, work_dir=str(tmp_path), model_name="cosmos", dataset=dataset)
    samples = {"one": 0, "two": 1}
    # Resume twice from the supplementary cache before writing the final output.
    for _ in range(2):
        assert video.infer_data_api(**args, samples_dict=samples) == {"one": "A", "two": failed}
    video.infer_data_job_video(**args, result_file_name="predictions.tsv")
    saved = pd.read_csv(tmp_path / "predictions.tsv", sep="\t")
    assert saved.set_index("index")["prediction"].to_dict() == {"one": "A", "two": "B"}
    assert video.infer_data_api(**args, samples_dict=samples) == {"one": "A", "two": "B"}
    assert calls == [("video-0", "VANTAGE_VQA")] + [("video-1", "VANTAGE_VQA")] * 3
