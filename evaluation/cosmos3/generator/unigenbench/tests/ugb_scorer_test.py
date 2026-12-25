# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""CPU regression tests for UniGenBench run-manifest validation and cache safety."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

SCORER_PATH = Path(__file__).resolve().parents[1] / "ugb_scorer.py"


def _ensure_optional_test_shims() -> None:
    """Provide minimal stdlib fallbacks only when bare system Python lacks tabulate/openai/loguru/tqdm."""
    try:
        import tabulate  # noqa: F401
    except ModuleNotFoundError:
        shim = types.ModuleType("tabulate")
        shim.tabulate = lambda rows, headers=(), tablefmt="simple": "\n".join(  # type: ignore[attr-defined]
            " | ".join(str(cell) for cell in row) for row in ([headers, *rows] if headers else rows)
        )
        sys.modules["tabulate"] = shim

    try:
        import loguru  # noqa: F401
    except ModuleNotFoundError:
        shim = types.ModuleType("loguru")

        class _Logger:
            def warning(self, *args, **kwargs):
                pass

        shim.logger = _Logger()  # type: ignore[attr-defined]
        sys.modules["loguru"] = shim

    try:
        import tqdm  # noqa: F401
    except ModuleNotFoundError:
        shim = types.ModuleType("tqdm")

        class _DummyTqdm:
            def __init__(self, *args, **kwargs):
                pass

            def update(self, n=1):
                pass

            def close(self):
                pass

        shim.tqdm = _DummyTqdm  # type: ignore[attr-defined]
        sys.modules["tqdm"] = shim

    try:
        import openai  # noqa: F401
    except ModuleNotFoundError:
        shim = types.ModuleType("openai")

        class _DummyAsyncOpenAI:
            is_test_shim = True

            def __init__(self, *args, **kwargs):
                self.init_args = args
                self.init_kwargs = kwargs

            async def close(self):
                pass

        shim.AsyncOpenAI = _DummyAsyncOpenAI  # type: ignore[attr-defined]
        sys.modules["openai"] = shim


def _load_scorer_module():
    _ensure_optional_test_shims()
    spec = importlib.util.spec_from_file_location("unigenbench_ugb_scorer", SCORER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _FakeGatewayVLM:
    instances: list[_FakeGatewayVLM] = []
    verdict_for_call: bool = True
    on_before_query = None
    fail_on_first_try: bool = False
    raise_in_init: Exception | None = None

    @classmethod
    def reset(cls, *, verdict: bool = True) -> None:
        cls.instances = []
        cls.verdict_for_call = verdict
        cls.on_before_query = None
        cls.fail_on_first_try = False
        cls.raise_in_init = None

    def __init__(self, gateway_url: str, gateway_api: str, model_str: str, num_concurrency: int = 4, **kwargs):
        if type(self).raise_in_init is not None:
            raise type(self).raise_in_init
        self.gateway_url = gateway_url
        self.gateway_api = gateway_api
        self.model_str = model_str
        self.num_concurrency = num_concurrency
        self.closed = False
        self.query_calls = 0
        type(self).instances.append(self)

    def build_request(self, *, system_prompt: str, content_prompt: str, image_bytes: bytes | None = None, **kwargs):
        return {
            "model": self.model_str,
            "content_prompt": content_prompt,
            "image_bytes": image_bytes,
        }

    def query(self, request_list: list[dict], pbar_desc: str | None = None) -> list[str]:
        self.query_calls += 1
        hook = type(self).on_before_query
        if hook is not None:
            hook(self.query_calls, request_list)
        if type(self).fail_on_first_try and self.query_calls == 1:
            return ["not valid yaml mapping" for _ in request_list]
        verdict_str = "true" if type(self).verdict_for_call else "false"
        return [f'- testpoint: "Style"\n  analysis: "ok"\n  verdict: {verdict_str}\n' for _ in request_list]

    def close(self) -> None:
        self.closed = True


class UniGenBenchScorerManifestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.scorer = _load_scorer_module()

    def setUp(self) -> None:
        super().setUp()
        _FakeGatewayVLM.reset(verdict=True)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()

        self.rows = [
            {
                "id": "orig0",
                "prompt": "Ink wash panda",
                "sub_dims": {
                    "Testpoints": ["Style"],
                    "Testpoint Description": ["ink wash"],
                },
            },
            {
                "id": "phi0",
                "prompt": "Neon cityscape",
                "sub_dims": {
                    "Testpoints": ["Style"],
                    "Testpoint Description": ["neon"],
                },
            },
        ]
        self.prompt_wrapped = self.root / "prompts_wrapped.json"
        self.prompt_wrapped.write_text(json.dumps({"benchmark": self.rows}, indent=2), encoding="utf-8")
        self.prompt_list = self.root / "prompts_list.json"
        self.prompt_list.write_text(json.dumps(self.rows, indent=2), encoding="utf-8")

        self.images_a = self.root / "images_a"
        self.images_a.mkdir()
        (self.images_a / "orig0_0.png").write_bytes(b"PNG-ORIG-A")
        (self.images_a / "phi0_0.png").write_bytes(b"PNG-PHI-A")

        self.result_path = self.root / "scores" / "result.json"

    def _invoke_main(
        self,
        *,
        image_folder: Path | None = None,
        prompt_file: Path | None = None,
        result_path: Path | None = None,
        gateway_url: str = "https://judge-a.example.com/v1",
        gateway_api: str = "sk-secret-token-never-persist",
        modelstr: str = "judge-A",
        extension: str = "png",
        max_retry: int = 3,
        batch_size: int = 1170,
        extra_args: list[str] | None = None,
    ) -> None:
        argv = [
            "ugb_scorer.py",
            "--image_folder",
            str(image_folder or self.images_a),
            "--benchmark_prompt_json",
            str(prompt_file or self.prompt_wrapped),
            "--output_score_json",
            str(result_path or self.result_path),
            "--gateway_url",
            gateway_url,
            "--gateway_api",
            gateway_api,
            "--modelstr",
            modelstr,
            "--extension",
            extension,
            "--max_retry",
            str(max_retry),
            "--batch_size",
            str(batch_size),
            *(extra_args or []),
        ]
        with mock.patch.object(self.scorer, "GatewayVLM", _FakeGatewayVLM), mock.patch.object(sys, "argv", argv):
            self.scorer.main()

    def test_swapped_testpoints_are_rejected_even_when_the_names_are_similar(self) -> None:
        for first, second in (
            ("Entity Layout - Two-Dimensional Space", "Entity Layout - Three-Dimensional Space"),
            ("Action - Contact Interaction", "Action - Non-contact Interaction"),
        ):
            with self.subTest(first=first, second=second):
                response = (
                    f'- testpoint: "{second}"\n  verdict: false\n'
                    f'- testpoint: "{first}"\n  verdict: true\n'
                )
                self.assertIsNone(self.scorer.parse_vlm_response(response, [first, second]))
                self.assertEqual(
                    self.scorer.parse_vlm_response(response, [second, first]),
                    (["", ""], [False, True]),
                )

    def test_unambiguous_testpoint_typo_still_matches(self) -> None:
        result = self.scorer.parse_vlm_response(
            '- testpoint: "Action - Contact Interacton"\n  verdict: true\n',
            ["Action - Contact Interaction"],
        )
        self.assertEqual(result, ([""], [True]))

    def test_both_prompt_schemas_score_once_and_reuse_when_identical(self) -> None:
        for label, prompt_path in (("wrapped", self.prompt_wrapped), ("list", self.prompt_list)):
            with self.subTest(schema=label):
                _FakeGatewayVLM.reset(verdict=True)
                out = self.root / f"result_{label}.json"
                self._invoke_main(prompt_file=prompt_path, result_path=out)
                self.assertEqual(len(_FakeGatewayVLM.instances), 1)
                self.assertTrue(_FakeGatewayVLM.instances[0].closed)

                raw_text = out.read_text(encoding="utf-8")
                self.assertNotIn("sk-secret-token-never-persist", raw_text)
                saved = json.loads(raw_text)
                self.assertEqual(saved["judge_model"], "judge-A")
                self.assertEqual(saved["stats"]["all"]["overall_accuracy"], 1.0)
                self.assertIn("run_manifest", saved)

                # Identical second invocation reuses cached result without instantiating GatewayVLM.
                self._invoke_main(prompt_file=prompt_path, result_path=out)
                self.assertEqual(len(_FakeGatewayVLM.instances), 1)

    def test_specula_witness_missing_inputs_and_different_judge_rejected_before_reuse(self) -> None:
        self._invoke_main(modelstr="judge-A")
        self.assertEqual(len(_FakeGatewayVLM.instances), 1)

        with self.assertRaises(FileNotFoundError):
            self._invoke_main(
                image_folder=self.root / "missing_images_dir",
                modelstr="judge-B",
            )
        with self.assertRaises(FileNotFoundError):
            self._invoke_main(
                prompt_file=self.root / "missing_prompts.json",
                modelstr="judge-B",
            )
        # Fake judge was never constructed on either rejected rerun.
        self.assertEqual(len(_FakeGatewayVLM.instances), 1)

    def test_each_identity_dimension_change_rejected_and_overwrite_recomputes(self) -> None:
        self._invoke_main(modelstr="judge-A")
        baseline = json.loads(self.result_path.read_text(encoding="utf-8"))
        self.assertEqual(baseline["stats"]["all"]["overall_accuracy"], 1.0)

        # 1. Judge model change.
        with self.assertRaisesRegex(ValueError, "judge"):
            self._invoke_main(modelstr="judge-B")

        # 2. Gateway endpoint change with identical --modelstr.
        with self.assertRaisesRegex(ValueError, "judge"):
            self._invoke_main(gateway_url="https://judge-b.example.com:8443/v1", modelstr="judge-A")

        # 3. Prompt file path change (wrapped vs list) and in-place prompt content edit.
        with self.assertRaisesRegex(ValueError, "prompt"):
            self._invoke_main(prompt_file=self.prompt_list)

        orig_prompt_bytes = self.prompt_wrapped.read_bytes()
        edited_rows = [dict(self.rows[0], prompt="Changed prompt text"), self.rows[1]]
        self.prompt_wrapped.write_text(json.dumps({"benchmark": edited_rows}, indent=2), encoding="utf-8")
        try:
            with self.assertRaisesRegex(ValueError, "prompt"):
                self._invoke_main()
        finally:
            self.prompt_wrapped.write_bytes(orig_prompt_bytes)

        # 4. Image folder path change, extension change, missing image, and in-place image byte change.
        images_b = self.root / "images_b"
        images_b.mkdir()
        (images_b / "orig0_0.png").write_bytes(b"PNG-ORIG-A")
        (images_b / "phi0_0.png").write_bytes(b"PNG-PHI-A")
        with self.assertRaisesRegex(ValueError, "images"):
            self._invoke_main(image_folder=images_b)

        with self.assertRaisesRegex(ValueError, "images"):
            self._invoke_main(extension="jpg")

        orig_img = (self.images_a / "orig0_0.png").read_bytes()
        (self.images_a / "orig0_0.png").write_bytes(b"PNG-ORIG-MODIFIED")
        try:
            with self.assertRaisesRegex(ValueError, "images"):
                self._invoke_main()
        finally:
            (self.images_a / "orig0_0.png").write_bytes(orig_img)

        # 5. Scorer rubric / max_retry change.
        with self.assertRaisesRegex(ValueError, "scorer"):
            self._invoke_main(max_retry=5)
        with mock.patch.object(self.scorer, "SYSTEM_PROMPT", self.scorer.SYSTEM_PROMPT + "\nextra rule"):
            with self.assertRaisesRegex(ValueError, "scorer"):
                self._invoke_main()

        # 6. Explicit --overwrite recomputes with judge-B (returning false -> 0.0 accuracy) and updates manifest.
        _FakeGatewayVLM.reset(verdict=False)
        self._invoke_main(modelstr="judge-B", extra_args=["--overwrite"])
        self.assertEqual(len(_FakeGatewayVLM.instances), 1)
        updated = json.loads(self.result_path.read_text(encoding="utf-8"))
        self.assertEqual(updated["judge_model"], "judge-B")
        self.assertEqual(updated["run_manifest"]["judge"]["model"], "judge-B")
        self.assertEqual(updated["stats"]["all"]["overall_accuracy"], 0.0)

    def test_query_bearing_and_credential_gateway_urls_and_deployment_separation(self) -> None:
        # Userinfo and fragments are always rejected.
        with self.assertRaisesRegex(ValueError, "credentials"):
            self._invoke_main(gateway_url="https://user:secret@judge.example.com/v1")
        with self.assertRaisesRegex(ValueError, "fragment"):
            self._invoke_main(gateway_url="https://judge.example.com/v1#frag")

        # Query-bearing URL without --judge_deployment is rejected so routes cannot silently collide.
        with self.assertRaisesRegex(ValueError, "--judge_deployment"):
            self._invoke_main(gateway_url="https://judge.example.com/v1?api-version=2025-01&key=topsecret")

        # With explicit --judge_deployment, query secret is never persisted and distinct deployments do not collide.
        out_q = self.root / "query_routed.json"
        self._invoke_main(
            result_path=out_q,
            gateway_url="https://judge.example.com/v1?api-version=2025-01&key=topsecret-query",
            extra_args=["--judge_deployment", "prod-route-a"],
        )
        raw = out_q.read_text(encoding="utf-8")
        self.assertNotIn("topsecret-query", raw)
        self.assertEqual(json.loads(raw)["run_manifest"]["judge"]["deployment"], "prod-route-a")

        with self.assertRaisesRegex(ValueError, "judge"):
            self._invoke_main(
                result_path=out_q,
                gateway_url="https://judge.example.com/v1?api-version=2025-01&key=topsecret-query",
                extra_args=["--judge_deployment", "prod-route-b"],
            )

    def test_legacy_nonfinite_and_malformed_cached_results_rejected(self) -> None:
        self._invoke_main()
        good = json.loads(self.result_path.read_text(encoding="utf-8"))

        # Legacy file without run_manifest.
        legacy = {k: v for k, v in good.items() if k != "run_manifest"}
        self.result_path.write_text(json.dumps(legacy), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing 'run_manifest'"):
            self._invoke_main()

        # Non-standard NaN token in cached JSON.
        bad_nan_text = json.dumps(good).replace('"overall_accuracy": 1.0', '"overall_accuracy": NaN', 1)
        self.result_path.write_text(bad_nan_text, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "non-strict JSON"):
            self._invoke_main()

        # Malformed stats: total_correct > total_count and bool accuracy.
        corrupt_counts = json.loads(json.dumps(good))
        corrupt_counts["stats"]["all"]["total_correct"] = 99
        self.result_path.write_text(json.dumps(corrupt_counts), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "total_correct"):
            self._invoke_main()

        corrupt_bool = json.loads(json.dumps(good))
        corrupt_bool["stats"]["orig"]["overall_accuracy"] = True
        self.result_path.write_text(json.dumps(corrupt_bool), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "overall_accuracy"):
            self._invoke_main()

        # Satish review witness: matching manifest with empty per-image breakdown, success_count "2/2" (or "1/1"),
        # and stats claiming 100% accuracy with 0/1 correct -> MUST be rejected!
        empty_breakdown = json.loads(json.dumps(good))
        empty_breakdown["breakdown"] = {}
        empty_breakdown["success_count"] = "2/2"
        empty_breakdown["stats"]["all"]["total_correct"] = 0
        empty_breakdown["stats"]["all"]["total_count"] = 1
        empty_breakdown["stats"]["all"]["overall_accuracy"] = 1.0
        self.result_path.write_text(json.dumps(empty_breakdown), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "disagrees with breakdown"):
            self._invoke_main()

        # Empty breakdown with matching "0/2" success_count, but non-zero cached totals/accuracy -> rejected!
        empty_bd_bad_stats = json.loads(json.dumps(good))
        empty_bd_bad_stats["breakdown"] = {}
        empty_bd_bad_stats["success_count"] = "0/2"
        empty_bd_bad_stats["stats"]["all"]["total_correct"] = 0
        empty_bd_bad_stats["stats"]["all"]["total_count"] = 1
        empty_bd_bad_stats["stats"]["all"]["overall_accuracy"] = 1.0
        self.result_path.write_text(json.dumps(empty_bd_bad_stats), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "disagree with breakdown|disagrees with breakdown"):
            self._invoke_main()

        # Valid breakdown entries, but tampered overall_accuracy (0.5 instead of 1.0) -> rejected!
        bad_acc = json.loads(json.dumps(good))
        bad_acc["stats"]["all"]["overall_accuracy"] = 0.5
        self.result_path.write_text(json.dumps(bad_acc), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "overall_accuracy .* disagrees with breakdown"):
            self._invoke_main()

        # Valid breakdown entries, but tampered big_class_stats accuracy -> rejected!
        bad_dim = json.loads(json.dumps(good))
        bad_dim["stats"]["orig"]["big_class_stats"]["Style"]["accuracy"] = 0.25
        self.result_path.write_text(json.dumps(bad_dim), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "big_class_stats.*disagrees with breakdown"):
            self._invoke_main()

        # Non-boolean verdict inside breakdown -> rejected!
        bad_verdict = json.loads(json.dumps(good))
        bad_verdict["breakdown"]["orig0_0.png"]["verdicts"] = "[1]"
        self.result_path.write_text(json.dumps(bad_verdict), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "list of booleans"):
            self._invoke_main()

        # Unexpected extra image key inside breakdown -> rejected!
        extra_key = json.loads(json.dumps(good))
        extra_key["breakdown"]["orig999_0.png"] = dict(good["breakdown"]["orig0_0.png"])
        extra_key["success_count"] = "3/2"
        self.result_path.write_text(json.dumps(extra_key), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "unexpected sample key"):
            self._invoke_main()

        # Mismatched testpoints inside breakdown -> rejected!
        bad_tp = json.loads(json.dumps(good))
        bad_tp["breakdown"]["orig0_0.png"]["testpoints"] = "['Attribute - Color']"
        self.result_path.write_text(json.dumps(bad_tp), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "disagree with benchmark prompt testpoints"):
            self._invoke_main()

        # Empty Testpoints list in an alternate prompt JSON is rejected consistently at input resolution
        # before invoking the judge or writing a cache that would later fail reuse validation.
        empty_tp_prompt = self.root / "prompts_empty_tp.json"
        empty_tp_prompt.write_text(
            json.dumps(
                [
                    {
                        "id": "orig0",
                        "prompt": "Empty testpoints row",
                        "sub_dims": {"Testpoints": [], "Testpoint Description": []},
                    }
                ]
            ),
            encoding="utf-8",
        )
        _FakeGatewayVLM.reset(verdict=True)
        out_empty_tp = self.root / "empty_tp_scores.json"
        with self.assertRaisesRegex(ValueError, "non-empty matching 'Testpoints'"):
            self._invoke_main(prompt_file=empty_tp_prompt, result_path=out_empty_tp)
        self.assertEqual(_FakeGatewayVLM.instances, [])
        self.assertFalse(out_empty_tp.exists())

    def test_midrun_image_mutation_aborts_and_closes_client_and_init_error_not_masked(self) -> None:
        # 1. Constructor failure in GatewayVLM propagates unmasked without calling close().
        _FakeGatewayVLM.reset()
        _FakeGatewayVLM.raise_in_init = RuntimeError("constructor boom")
        with self.assertRaisesRegex(RuntimeError, "constructor boom"):
            self._invoke_main(result_path=self.root / "init_fail.json")
        self.assertEqual(_FakeGatewayVLM.instances, [])

        # 2. Image mutated between batch 1 (fail_on_first_try) and retry #2 aborts and still closes GatewayVLM!
        _FakeGatewayVLM.reset(verdict=True)
        _FakeGatewayVLM.fail_on_first_try = True
        target_img = self.images_a / "orig0_0.png"

        def mutate_after_first_query(call_num: int, _reqs: list[dict]) -> None:
            if call_num == 1:
                target_img.write_bytes(b"TAMPERED-MID-RUN")

        _FakeGatewayVLM.on_before_query = mutate_after_first_query
        out_toctou = self.root / "toctou.json"
        with self.assertRaisesRegex(RuntimeError, "input image changed during scoring"):
            self._invoke_main(result_path=out_toctou, max_retry=2)
        self.assertEqual(len(_FakeGatewayVLM.instances), 1)
        self.assertTrue(_FakeGatewayVLM.instances[0].closed)
        self.assertFalse(out_toctou.exists())

    def test_gateway_vlm_wire_url_with_query_params_and_double_slash_path_distinction(self) -> None:
        # 1. Single trailing slash vs no trailing slash share canonical endpoint, while //v1// stays distinct.
        out_slash = self.root / "slash_endpoint.json"
        self._invoke_main(result_path=out_slash, gateway_url="https://judge.example.com/v1")
        _FakeGatewayVLM.reset(verdict=True)
        self._invoke_main(result_path=out_slash, gateway_url="https://judge.example.com/v1/")
        self.assertEqual(_FakeGatewayVLM.instances, [])

        with self.assertRaisesRegex(ValueError, "judge"):
            self._invoke_main(result_path=out_slash, gateway_url="https://judge.example.com/v1//")

        # 2. Verify GatewayVLM splits query parameters cleanly for AsyncOpenAI and hits exact wire URLs.
        import openai
        import utils as ugb_utils

        sdk_base, endpoint, query_map = ugb_utils.split_gateway_url(
            "https://judge.example.com/v1?api-version=2025-01&route=alpha"
        )
        self.assertEqual(sdk_base, "https://judge.example.com/v1/")
        self.assertEqual(endpoint, "https://judge.example.com/v1/")
        self.assertEqual(query_map, {"api-version": "2025-01", "route": "alpha"})

        if getattr(openai.AsyncOpenAI, "is_test_shim", False):
            real_vlm = ugb_utils.GatewayVLM(
                gateway_url="https://judge.example.com/v1?api-version=2025-01&route=alpha",
                gateway_api="sk-test",
                model_str="judge-A",
            )
            try:
                self.assertEqual(real_vlm.client.init_kwargs["base_url"], "https://judge.example.com/v1/")
                self.assertEqual(
                    real_vlm.client.init_kwargs["default_query"],
                    {"api-version": "2025-01", "route": "alpha"},
                )
            finally:
                real_vlm.close()
            return

        try:
            import httpx2 as httpx_mod
        except ModuleNotFoundError:
            import httpx as httpx_mod  # type: ignore[no-redef]

        captured_urls: list[str] = []
        sse_body = (
            b'data: {"id":"1","object":"chat.completion.chunk","created":1,"model":"judge-A",'
            b'"choices":[{"index":0,"delta":{"content":"- testpoint: \\"Style\\"\\n  analysis: \\"ok\\"\\n  verdict: true\\n"},"finish_reason":"stop"}]}\n\n'
            b"data: [DONE]\n\n"
        )

        for gw_url, expected_wire_url in (
            (
                "https://judge.example.com/v1?api-version=2025-01&route=alpha",
                "https://judge.example.com/v1/chat/completions?api-version=2025-01&route=alpha",
            ),
            (
                "https://judge.example.com/v1//",
                "https://judge.example.com/v1//chat/completions",
            ),
        ):
            captured_urls.clear()

            def _handler(request):
                captured_urls.append(str(request.url))
                return httpx_mod.Response(200, headers={"content-type": "text/event-stream"}, content=sse_body)

            http_client = httpx_mod.AsyncClient(transport=httpx_mod.MockTransport(_handler))
            real_vlm = ugb_utils.GatewayVLM(
                gateway_url=gw_url,
                gateway_api="sk-test",
                model_str="judge-A",
                num_concurrency=1,
                http_client=http_client,
            )
            try:
                req = real_vlm.build_request(system_prompt="sys", content_prompt="user")
                replies = real_vlm.query([req])
            finally:
                real_vlm.close()
            self.assertEqual(captured_urls, [expected_wire_url])
            self.assertEqual(len(replies), 1)
            self.assertIn("verdict: true", replies[0])

    def test_output_score_json_aliasing_inputs_rejected_even_with_overwrite(self) -> None:
        prompt_bytes = self.prompt_wrapped.read_bytes()
        orig_img = self.images_a / "orig0_0.png"
        img_bytes = orig_img.read_bytes()

        prompt_hardlink = self.root / "prompt_hardlink.json"
        image_hardlink = self.root / "image_hardlink.json"
        os.link(self.prompt_wrapped, prompt_hardlink)
        os.link(orig_img, image_hardlink)
        broken_link = self.root / "broken_score.json"
        broken_link.symlink_to(self.root / "does_not_exist.json")

        for bad_out in (
            self.prompt_wrapped,
            orig_img,
            self.images_a / "scores_in_images.json",
            self.images_a,
            prompt_hardlink,
            image_hardlink,
            broken_link,
            SCORER_PATH,
        ):
            with self.subTest(bad_out=str(bad_out)):
                _FakeGatewayVLM.reset(verdict=True)
                with self.assertRaises(ValueError):
                    self._invoke_main(result_path=bad_out, extra_args=["--overwrite"])
                self.assertEqual(_FakeGatewayVLM.instances, [])

        self.assertEqual(self.prompt_wrapped.read_bytes(), prompt_bytes)
        self.assertEqual(orig_img.read_bytes(), img_bytes)

    def test_duplicate_benchmark_sample_keys_rejected_before_scoring(self) -> None:
        dup_rows = [
            self.rows[0],
            {
                "index": "orig0",
                "prompt": "Second row colliding on orig0_0.png",
                "sub_dims": {
                    "Testpoints": ["Style"],
                    "Testpoint Description": ["duplicate id"],
                },
            },
            self.rows[1],
        ]
        dup_prompt = self.root / "prompts_dup.json"
        dup_prompt.write_text(json.dumps({"benchmark": dup_rows}, indent=2), encoding="utf-8")

        _FakeGatewayVLM.reset(verdict=True)
        out_dup = self.root / "dup_scores.json"
        with self.assertRaisesRegex(ValueError, "duplicate sample output key 'orig0_0.png'"):
            self._invoke_main(prompt_file=dup_prompt, result_path=out_dup)
        self.assertEqual(_FakeGatewayVLM.instances, [])
        self.assertFalse(out_dup.exists())

    def test_notebook_default_outputs_location_allowed_while_scorer_subtrees_and_outputs_symlink_rejected(self) -> None:
        real_scorer_dir = SCORER_PATH.resolve().parent
        fake_scorer_dir = self.root / "fake_unigenbench_skill"
        fake_scorer_dir.mkdir()
        shutil.copy2(real_scorer_dir / "ugb_scorer.py", fake_scorer_dir / "ugb_scorer.py")
        shutil.copy2(real_scorer_dir / "utils.py", fake_scorer_dir / "utils.py")
        (fake_scorer_dir / "assets").mkdir()
        shutil.copy2(
            real_scorer_dir / "assets" / "unigenbench_scorer_prompt.md",
            fake_scorer_dir / "assets" / "unigenbench_scorer_prompt.md",
        )
        (fake_scorer_dir / "tests").mkdir()
        (fake_scorer_dir / "tests" / "ugb_scorer_test.py").write_text("# test\n", encoding="utf-8")

        spec = importlib.util.spec_from_file_location("fake_unigenbench_ugb_scorer", fake_scorer_dir / "ugb_scorer.py")
        assert spec is not None and spec.loader is not None
        fake_scorer = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = fake_scorer
        spec.loader.exec_module(fake_scorer)

        def invoke_fake_main(*, image_folder: Path, result_path: Path, extra_args: list[str] | None = None) -> None:
            argv = [
                "ugb_scorer.py",
                "--image_folder",
                str(image_folder),
                "--benchmark_prompt_json",
                str(self.prompt_wrapped),
                "--output_score_json",
                str(result_path),
                "--gateway_url",
                "https://judge.example.com/v1",
                "--gateway_api",
                "sk-secret-token",
                "--modelstr",
                "judge-A",
                "--extension",
                "png",
                "--max_retry",
                "2",
                *(extra_args or []),
            ]
            with (
                mock.patch.object(fake_scorer, "GatewayVLM", _FakeGatewayVLM),
                mock.patch.object(sys, "argv", argv),
            ):
                fake_scorer.main()

        utils_file = fake_scorer_dir / "utils.py"
        utils_bytes = utils_file.read_bytes()

        # 1. Symlink bypass: outputs -> . (fake_scorer_dir) must NOT unlock utils.py or top-level helpers!
        outputs_slot = fake_scorer_dir / "outputs"
        outputs_slot.symlink_to(fake_scorer_dir)
        for sym_bad in (
            utils_file,
            outputs_slot / "utils.py",
            fake_scorer_dir / "new_helper.py",
            outputs_slot / "new_helper.py",
        ):
            with self.subTest(outputs_symlink=str(sym_bad)):
                _FakeGatewayVLM.reset(verdict=True)
                with self.assertRaises(ValueError):
                    invoke_fake_main(image_folder=self.images_a, result_path=sym_bad, extra_args=["--overwrite"])
                self.assertEqual(_FakeGatewayVLM.instances, [])
        self.assertEqual(utils_file.read_bytes(), utils_bytes)
        self.assertFalse((fake_scorer_dir / "new_helper.py").exists())
        outputs_slot.unlink()

        # 2. Exact notebook layout under unigenbench/outputs/unigenbench_result/unigenbench_result.json succeeds & reuses cache.
        nb_result_root = outputs_slot / "unigenbench_result"
        nb_images = nb_result_root / "image" / "all_images"
        nb_images.mkdir(parents=True, exist_ok=True)
        (nb_images / "orig0_0.png").write_bytes(b"PNG-ORIG-NB")
        (nb_images / "phi0_0.png").write_bytes(b"PNG-PHI-NB")
        nb_score = nb_result_root / "unigenbench_result.json"

        _FakeGatewayVLM.reset(verdict=True)
        invoke_fake_main(image_folder=nb_images, result_path=nb_score)
        self.assertEqual(len(_FakeGatewayVLM.instances), 1)
        self.assertTrue(nb_score.is_file())

        invoke_fake_main(image_folder=nb_images, result_path=nb_score)
        self.assertEqual(len(_FakeGatewayVLM.instances), 1)

        # 3. Protected scorer files, assets, tests, escape symlinks inside outputs/, hardlinks inside/outside outputs/, and dangling parent symlinks fail.
        utils_hardlink_ext = self.root / "utils_hardlink.json"
        utils_hardlink_in_outputs = outputs_slot / "utils_hardlink_in_outputs.json"
        os.link(utils_file, utils_hardlink_ext)
        os.link(utils_file, utils_hardlink_in_outputs)
        escape_in_outputs = outputs_slot / "escape"
        escape_in_outputs.symlink_to(fake_scorer_dir)
        dangling_dir = self.root / "dangling_score_dir"
        dangling_dir.symlink_to(self.root / "missing_score_parent")

        for bad_target in (
            fake_scorer_dir,
            outputs_slot,
            fake_scorer_dir / "ugb_scorer.py",
            utils_file,
            fake_scorer_dir / "new_helper.py",
            fake_scorer_dir / "top_level_score.json",
            fake_scorer_dir / "assets" / "unigenbench_scorer_prompt.md",
            fake_scorer_dir / "assets" / "injected.json",
            fake_scorer_dir / "tests" / "ugb_scorer_test.py",
            escape_in_outputs / "utils.py",
            utils_hardlink_ext,
            utils_hardlink_in_outputs,
            dangling_dir / "score.json",
        ):
            with self.subTest(bad_target=str(bad_target)):
                _FakeGatewayVLM.reset(verdict=True)
                with self.assertRaises(ValueError):
                    invoke_fake_main(image_folder=self.images_a, result_path=bad_target, extra_args=["--overwrite"])
                self.assertEqual(_FakeGatewayVLM.instances, [])
        self.assertEqual(utils_file.read_bytes(), utils_bytes)
        self.assertFalse((fake_scorer_dir / "new_helper.py").exists())
        self.assertFalse((fake_scorer_dir / "top_level_score.json").exists())

        # 4. Symlinked utils.py -> external_utils.py and symlinked assets/ -> external_assets protect resolved external targets.
        external_utils = self.root / "external_utils_target.py"
        external_utils.write_bytes(utils_bytes)
        utils_file.unlink()
        utils_file.symlink_to(external_utils)

        external_assets = self.root / "external_ugb_assets"
        external_assets.mkdir()
        shutil.copy2(
            real_scorer_dir / "assets" / "unigenbench_scorer_prompt.md",
            external_assets / "unigenbench_scorer_prompt.md",
        )
        shutil.rmtree(fake_scorer_dir / "assets")
        (fake_scorer_dir / "assets").symlink_to(external_assets)

        for ext_bad in (
            utils_file,
            external_utils,
            fake_scorer_dir / "assets" / "score.json",
            external_assets / "score.json",
        ):
            with self.subTest(external_symlink_target=str(ext_bad)):
                _FakeGatewayVLM.reset(verdict=True)
                with self.assertRaises(ValueError):
                    invoke_fake_main(image_folder=self.images_a, result_path=ext_bad, extra_args=["--overwrite"])
                self.assertEqual(_FakeGatewayVLM.instances, [])
        self.assertEqual(external_utils.read_bytes(), utils_bytes)
        self.assertFalse((external_assets / "score.json").exists())


if __name__ == "__main__":
    unittest.main()
