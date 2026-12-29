# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Run the installed plugin through the same CLI, dispatcher and video client as an agent."""

import asyncio
import json
import os
import re
import shutil
import subprocess
from email import message_from_bytes
from email.policy import default
from importlib.metadata import requires, version
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import cosmos_action
import httpx
import pytest
from click.testing import CliRunner
from cosmos_action import chain, verification
from cosmos_action.trajectory import DOMAINS, ActionLayout
from packaging.requirements import Requirement
from PIL import Image, ImageStat

from cosmos_toolkit import async_video, discovery
from cosmos_toolkit.cli import cli
from cosmos_toolkit.runtime import Runtime

WITH_VIDEO = os.environ.get("COSMOS_TEST_VIDEO") == "1"
video_integration = pytest.mark.skipif(
    not WITH_VIDEO, reason="Set COSMOS_TEST_VIDEO=1 with cosmos-video and FFmpeg"
)
MODEL = "nvidia/Cosmos3-Nano"
ENDPOINT = "https://model.test/v1"
TRAJECTORY = [[i / 100] * 9 + [i % 2] for i in range(16)]
VIDEO = b"\0\0\0\x18ftypisom" + bytes(20)


def run(*args, code=0):
    response = CliRunner().invoke(cli, args)
    assert response.exit_code == code, (response.output, response.exception)
    return json.loads(response.stdout)


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    for name in list(os.environ):
        if name.startswith("COSMOS_"):
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COSMOS_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("COSMOS_GENERATE_MODEL", MODEL)
    monkeypatch.setenv("COSMOS_GENERATE_ENDPOINT", ENDPOINT)
    Image.new("RGB", (224, 224)).save("start.png")
    (tmp_path / "a.json").write_text(json.dumps(TRAJECTORY))

    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected network call")

    monkeypatch.setattr(httpx.AsyncClient, "send", unexpected)


def predict(*args, domain="umi", code=0):
    return run(
        "action",
        "forward-dynamics",
        "--domain",
        domain,
        "--image",
        "start.png",
        "--actions",
        "a.json",
        *args,
        code=code,
    )


@pytest.mark.parametrize("old", ["0.1.0", "0.1.1", "0.1.2"])
def test_plugin_requires_generate_callback(monkeypatch, old):
    dependencies = [Requirement(text) for text in requires("cosmos-action")]
    toolkit = next(req for req in dependencies if req.name == "cosmos-toolkit")
    assert version("cosmos-toolkit") in toolkit.specifier
    assert old not in toolkit.specifier
    # Old toolkit installations must reject Action before checking the model endpoint.
    monkeypatch.setattr(discovery, "__version__", old)
    assert run("action", "--check", code=3)["error"]["code"] == "incompatible"


def test_plugin_discovery_and_schema():
    assert any(t["name"] == "action" for t in run("--describe")["result"]["tools"])
    schema = run("plugin", "schema", "--tool", "action")["result"]
    fields = schema["actions"]["forward-dynamics"]["input_schema"]["properties"]
    assert fields["domain"]["enum"] == list(DOMAINS)
    layouts = fields["actions"]["x-domain-layouts"]
    assert set(layouts) == set(DOMAINS)
    for layout in layouts.values():
        assert len(set(layout["columns"])) == len(layout["columns"]) == layout["action_dim"]
    for domain, rate in [
        ("umi", 20),
        ("bridge_orig_lerobot", 5),
        ("robomind-ur", 10),
        ("fractal", 3),
    ]:
        layout = layouts[domain]
        assert layout["columns"] == [
            "pos_x",
            "pos_y",
            "pos_z",
            "rot_0",
            "rot_1",
            "rot_2",
            "rot_3",
            "rot_4",
            "rot_5",
            "gripper",
        ]
        assert "metres" in layout["translation"] and "rot6d" in layout["rotation"]
        assert "q01" in layout["normalization"] and "q99" in layout["normalization"]
        assert layout["default_fps"] == rate
    assert "next observation" in layouts["umi"]["gripper"]
    assert "current action" in layouts["bridge_orig_lerobot"]["gripper"]


@pytest.mark.parametrize(
    "bad",
    [
        TRAJECTORY[:-1],
        TRAJECTORY + TRAJECTORY[:1],
        [r[:-1] for r in TRAJECTORY],
        TRAJECTORY[:15] + [[0] * 11],
        [1] * 16,
        {},
        None,
        *[[[v] + [0] * 9] + TRAJECTORY[1:] for v in (True, "0", None, float("nan"), float("inf"))],
    ],
)
def test_reject_bad_actions_before_submission(tmp_path, bad):
    (tmp_path / "a.json").write_text(json.dumps(bad))
    reply = predict(code=2)
    assert reply["error"]["code"] == "invalid_input" and "job" not in reply


def test_invalid_value_identifies_the_cell_before_submission(tmp_path):
    rows = [row.copy() for row in TRAJECTORY]
    rows[4][9] = "missing"
    (tmp_path / "a.json").write_text(json.dumps(rows))
    error = predict(code=2)["error"]
    assert error["message"] == "Expected a finite number at actions[4][9]"


@pytest.mark.parametrize(
    "domain,view",
    [("robomind-ur", "ego_view"), ("fractal", "wrist_view"), ("umi", "third_person_view")],
)
def test_incompatible_camera_rejected_before_submission(server, domain, view):
    predict("--view", view, domain=domain, code=2)
    assert not server


@pytest.mark.parametrize("args", [(), ("--domain", "unknown")])
def test_invalid_domain_without_prompt(args):
    reply = run(
        "action", "forward-dynamics", "--image", "start.png", "--actions", "a.json", *args, code=2
    )
    assert reply["error"]["code"] == "invalid_input" and "job" not in reply


def test_bad_actions_file(tmp_path):
    assert predict("--output", "a.json", code=2)["error"]["code"] == "invalid_input"
    path = tmp_path / "a.json"
    assert json.loads(path.read_text()) == TRAJECTORY
    path.write_text("{")
    assert predict(code=2)["error"]["code"] == "invalid_input"
    path.unlink()
    assert predict(code=2)["error"]["code"] == "invalid_input"


def test_reject_unsupported_binding():
    for flag, value in [
        ("--backend", "nim"),
        ("--backend", "openai.video.sync"),
        ("--endpoint", ENDPOINT + "/videos/sync"),
    ]:
        reply = run("action", "forward-dynamics", "--check", flag, value, code=3)
        assert not reply["result"]["ready"]
        assert predict(flag, value, code=3)["error"]["code"] == "configuration"


def test_missing_model_is_still_a_configuration_error(monkeypatch):
    monkeypatch.delenv("COSMOS_GENERATE_MODEL")
    assert not run("action", "--check", code=3)["result"]["ready"]
    assert predict(code=3)["error"]["code"] == "configuration"


@pytest.fixture
def server(monkeypatch, tmp_path):
    class Calls(list):
        action_report = {"action": {"data": TRAJECTORY}}
        model = MODEL

    calls = Calls()
    calls.videos = []

    async def send(client, request, **kwargs):
        await request.aread()
        calls.append(request)
        if request.url.host == "image.test":
            assert "authorization" not in request.headers
            return httpx.Response(
                200,
                content=(tmp_path / "start.png").read_bytes(),
                headers={"content-type": "image/png"},
                request=request,
            )
        assert request.headers["authorization"] == "Bearer fixture-secret"
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": calls.model}]}, request=request)
        if request.method == "POST":
            if calls.videos:
                index = sum(r.method == "POST" for r in calls) - 1
                rows = json.loads(form_fields(request)["extra_params"])["action"]
                return httpx.Response(
                    200,
                    json={
                        "id": f"job{index}",
                        "status": "completed",
                        "num_frames": 17,
                        "action": {"data": rows},
                        "model": MODEL,
                    },
                    request=request,
                )
            return httpx.Response(202, json={"id": "v", "status": "queued"}, request=request)
        if request.url.path == "/v1/videos/v":
            return httpx.Response(
                200,
                json={
                    "id": "v",
                    "status": "completed",
                    "num_frames": 17,
                    **calls.action_report,
                },
                request=request,
            )
        if calls.videos:
            index = int(request.url.path.split("/")[-2].removeprefix("job"))
            return httpx.Response(
                200,
                content=calls.videos[index],
                headers={"content-type": "video/mp4"},
                request=request,
            )
        assert request.url.path == "/v1/videos/v/content"
        return httpx.Response(
            200, content=VIDEO, headers={"content-type": "video/mp4"}, request=request
        )

    async def fast(_):
        pass

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    monkeypatch.setattr(async_video, "sleep", fast)
    monkeypatch.setenv("COSMOS_GENERATE_API_KEY", "fixture-secret")
    return calls


def test_camera_pose_horizon_and_columns(tmp_path, server):
    layout = DOMAINS["camera_pose"].describe()
    assert "gripper" not in layout and "OpenCV" in layout["translation"]
    rows = [[i / 100, 0, 0, 1, 0, 0, 0, 1, 0] for i in range(60)]
    for bad in [rows[:-1], rows + rows[:1], [row + [0] for row in rows]]:
        (tmp_path / "a.json").write_text(json.dumps(bad))
        predict(domain="camera_pose", code=2)
    assert not server
    (tmp_path / "a.json").write_text(json.dumps(rows))
    server.action_report = {"action": {"data": rows}, "num_frames": 61}
    result = predict("--prompt", "Zoom in", domain="camera_pose")["result"]
    fields = form_fields(server[0])
    assert (fields["num_frames"], fields["fps"]) == (b"61", b"30")
    params = json.loads(fields["extra_params"])
    assert params["domain_name"] == "camera_pose" and params["action_chunk_size"] == 60
    assert params["action"] == result["reported_actions"] == rows


def test_hand_includes_camera_and_fingertips(tmp_path, server):
    layout = DOMAINS["hand_pose"].describe()
    assert "gripper" not in layout
    assert [layout["columns"][i] for i in (0, 9, 18, 33, 42, 56)] == [
        "camera_pos_x",
        "right_wrist_pos_x",
        "right_thumb_x",
        "left_wrist_pos_x",
        "left_thumb_x",
        "left_little_z",
    ]
    rows = [[(i + j) / 100 for j in range(57)] for i in range(16)]
    (tmp_path / "a.json").write_text(json.dumps([row[9:] for row in rows]))
    predict(domain="hand_pose", code=2)
    (tmp_path / "a.json").write_text(json.dumps(rows))
    predict("--view", "wrist_view", domain="hand_pose", code=2)
    assert not server
    server.action_report = {"action": {"data": rows}}
    result = predict("--prompt", "Unscrew nut", domain="hand_pose")["result"]
    fields = form_fields(server[0])
    assert (fields["num_frames"], fields["fps"]) == (b"17", b"15")
    params = json.loads(fields["extra_params"])
    assert params["action"] == result["reported_actions"] == rows
    assert params["domain_name"] == "hand_pose" and params["image_size"] == 480


@pytest.mark.parametrize("domain,subject", [("camera_pose", "camera"), ("hand_pose", "hands")])
def test_domain_default_prompt(tmp_path, server, domain, subject):
    layout = DOMAINS[domain].layout
    rows = [[0] * layout.action_dim] * layout.steps
    (tmp_path / "a.json").write_text(json.dumps(rows))
    server.action_report = {"action": {"data": rows}, "num_frames": layout.steps + 1}
    predict(domain=domain)
    prompt = json.loads(form_fields(server[0])["prompt"])["actions"][0]["description"].lower()
    assert subject in prompt and "robot" not in prompt


@pytest.mark.parametrize("domain", ["umi", "bridge_orig_lerobot"])
def test_default_view_retry(server, domain):
    args = ("--idempotency-key", "same-view")
    first = predict(*args, domain=domain)["job"]
    assert first["input"]["inputs"]["view"] == "ego_view"
    retry = predict(*args, "--view", "ego_view", domain=domain)["job"]
    assert retry["job_id"] == first["job_id"]
    predict(*args, "--view", "wrist_view", domain=domain, code=2)
    assert sum(request.method == "POST" for request in server) == 1


def test_check_does_not_submit(server):
    state = run("action", "--check")["result"]
    assert state["ready"]
    assert "domains" not in state["capabilities"]
    assert state["capabilities"]["server_domains"] is None
    schema = run("plugin", "schema", "--tool", "action")["result"]["actions"]["forward-dynamics"]
    assert (
        state["capabilities"]["local_layouts"]
        == schema["input_schema"]["properties"]["actions"]["x-domain-layouts"]
    )
    assert state["capabilities"]["forward-dynamics"] is None
    assert {
        "steps": 16,
        "action_dim": 10,
        "default_fps": 20,
        "image_size": 256,
    }.items() <= state["capabilities"]["local_layouts"]["umi"].items()
    assert [str(c.url) for c in server] == [ENDPOINT + "/models"]


def form_fields(req):
    parts = message_from_bytes(
        b"Content-Type: " + req.headers["content-type"].encode() + b"\r\n\r\n" + req.content,
        policy=default,
    )
    return {
        part.get_param("name", header="content-disposition"): part.get_payload(decode=True)
        for part in parts.iter_parts()
    }


@pytest.mark.parametrize("model", ["nvidia/Cosmos3-Edge", "my-cosmos-model"])
def test_served_model_id_passes_through_unchanged(server, model):
    server.model = model
    status = run("action", "forward-dynamics", "--check", "--model", model)["result"]
    assert status["ready"] and status["model"] == model
    assert set(status["capabilities"]["local_layouts"]) == set(DOMAINS)
    assert status["capabilities"]["server_domains"] is None
    assert status["capabilities"]["forward-dynamics"] is None
    predict("--model", model)
    assert server[1].url.path == "/v1/videos"
    assert form_fields(server[1])["model"].decode() == model


def test_per_action_check_preserves_unknown_support(tmp_path, server):
    server.model = "my-cosmos-model"
    actions = {"forward-dynamics": {"model": server.model}}
    config = tmp_path / "home" / "config.yaml"
    config.parent.mkdir(exist_ok=True)
    config.write_text(json.dumps({"settings": {"action": {"actions": actions}}}))

    direct = run("action", "forward-dynamics", "--check")["result"]
    combined = run("action", "--check")["result"]
    assert direct["model"] == combined["functions"]["forward-dynamics"]["model"] == server.model
    for status in (direct, combined):
        assert status["ready"] and not status["blockers"]
        assert status["capabilities"]["forward-dynamics"] is None
    assert [request.url.path for request in server] == ["/v1/models", "/v1/models"]


def test_check_rejects_a_model_missing_from_the_server(server):
    status = run("action", "forward-dynamics", "--check", "--model", "not-served", code=3)["result"]
    assert not status["ready"] and status["server"]["served"] is False
    assert [c.url.path for c in server] == ["/v1/models"]


@pytest.mark.parametrize(
    "domain,override,fps,tier,duration",
    [
        ("umi", None, 20, 256, "0.85s"),
        ("bridge_orig_lerobot", None, 5, 480, "3.40s"),
        ("robomind-ur", None, 10, 480, "1.70s"),
        ("fractal", None, 3, 480, "5.67s"),
        ("umi", 10, 10, 256, "1.70s"),
        ("umi", 60, 60, 256, "0.28s"),
    ],
)
def test_request_and_echo(tmp_path, server, domain, override, fps, tier, duration):
    reply = predict(
        "--prompt",
        "Move the cup",
        "--output",
        "new.mp4",
        "--seed",
        "0",
        "--num-inference-steps",
        "35",
        *(["--fps", str(override)] if override else []),
        domain=domain,
    )
    assert "fixture-secret" not in json.dumps(reply)
    assert [(r.method, r.url.path) for r in server] == [
        ("POST", "/v1/videos"),
        ("GET", "/v1/videos/v"),
        ("GET", "/v1/videos/v/content"),
    ]
    fields = form_fields(server[0])
    assert fields.pop("input_reference") == (tmp_path / "start.png").read_bytes()
    assert json.loads(fields.pop("extra_params")) == {
        "domain_name": domain,
        "action_mode": "forward_dynamics",
        "action_chunk_size": 16,
        "action": TRAJECTORY,
        "image_size": tier,
    }
    prompt = json.loads(fields.pop("prompt"))
    assert prompt["actions"][0]["description"] == "Move the cup."
    framing = prompt["cinematography"]["framing"]
    assert ("overhead" if domain == "robomind-ur" else "first-person") in framing
    assert prompt["duration"] == duration
    assert prompt["actions"][0]["time"] == f"0.00-{duration}"
    assert prompt["fps"] == fps and prompt["resolution"] == {"W": 224, "H": 224}
    assert {k: v.decode() for k, v in fields.items()} == {
        "model": MODEL,
        "fps": str(fps),
        "size": "224x224",
        "num_frames": "17",
        "guidance_scale": "1.0",
        "flow_shift": "10.0",
        "num_inference_steps": "35",
        "seed": "0",
    }
    result = reply["result"]
    assert (tmp_path / "new.mp4").read_bytes() == VIDEO
    assert result["submitted_actions"] == result["reported_actions"] == TRAJECTORY
    assert reply["job"]["input"]["inputs"]["actions"] == TRAJECTORY
    assert result["effective"]["frames"] == 17 and result["effective"]["seed"] is None


@pytest.mark.parametrize(
    "domain,width,angle",
    [
        ("robomind-franka", 10, "single-arm Franka robot from above"),
        ("robomind-franka-dual", 20, "dual-arm Franka robot from the front"),
    ],
)
def test_franka_views_and_order(tmp_path, server, domain, width, angle):
    rows = [[float(i + j / 100) for j in range(width)] for i in range(16)]
    (tmp_path / "a.json").write_text(json.dumps(rows))
    server.action_report = {"action": {"data": rows}}
    result = predict(domain=domain)["result"]
    assert result["submitted_actions"] == result["reported_actions"] == rows
    fields = form_fields(server[0])
    assert json.loads(fields["extra_params"]) == {
        "action": rows,
        "action_mode": "forward_dynamics",
        "domain_name": domain,
        "action_view_point": "concat_view",
        "image_size": 480,
        "action_chunk_size": 16,
    }
    prompt = json.loads(fields["prompt"])
    title = prompt["cinematography"]["framing"]
    assert angle in title and "bottom-left" in title and "bottom-right" in title
    assert prompt["fps"] == 10 and prompt["duration"] == "1.70s"
    layout = DOMAINS[domain].describe()
    assert layout["default_view"] == "concat_view"
    assert len(layout["columns"]) == layout["action_dim"] == width
    if width == 20:
        assert layout["columns"] == [
            f"{arm}_{name}"
            for arm in ("left", "right")
            for name in DOMAINS["robomind-franka"].describe()["columns"]
        ]


@pytest.mark.parametrize("width", [10, 19, 21, 59])
def test_dual_franka_requires_base_model_arm_pair(tmp_path, server, width):
    (tmp_path / "a.json").write_text(json.dumps([[0] * width] * 16))
    error = predict(domain="robomind-franka-dual", code=2)["error"]
    assert "Expected 20 values" in error["message"]
    assert not server


@pytest.mark.parametrize("echo", [None, [[1]], [[0] * 10] * 16])
def test_never_copy_requested_actions_into_backend_report(server, echo):
    server.action_report = {"action": {"data": echo}}
    result = predict()["result"]
    assert result["submitted_actions"] == TRAJECTORY
    assert result["reported_actions"] == (echo if echo and len(echo) == 16 else None)


def test_configured_generate_endpoint(tmp_path, monkeypatch, server):
    for key in ("ENDPOINT", "MODEL", "API_KEY"):
        monkeypatch.delenv("COSMOS_GENERATE_" + key)
    monkeypatch.setenv("TEST_API_KEY", "fixture-secret")
    server.model = "robotics-production"
    configured = {
        "model": server.model,
        "endpoint": ENDPOINT,
        "backend": "openai.video.sync",
        "api_key": {"env": "TEST_API_KEY"},
    }
    config = tmp_path / "home" / "config.yaml"
    config.parent.mkdir(exist_ok=True)
    original = json.dumps({"settings": {"generate": {"actions": {"image2video": configured}}}})
    config.write_text(original)
    assert run("action", "--check")["result"]["backend"] == "openai.video.async"
    reply = predict("--fps", "60", "--view", "wrist_view")
    assert "fixture-secret" not in json.dumps(reply)
    assert config.read_text() == original
    settings = reply["job"]["input"]["settings"]
    assert settings["backend"] == "openai.video.async"
    assert settings["api_key"]["$cosmos_secret"]["reference"] == {"env": "TEST_API_KEY"}
    config.write_text("{}")
    restored = cosmos_action.ActionTool().restore_settings(Runtime(), settings)
    assert (
        restored.model == server.model and restored.api_key.get_secret_value() == "fixture-secret"
    )
    config.write_text(original)
    assert server[1].url.path == "/v1/videos"
    assert form_fields(server[1])["model"].decode() == server.model
    assert b"wrist-mounted" in server[1].content
    assert b"0.28s" in server[1].content
    # Generate's configured key must stay on the original server.
    before = len(server)
    assert (
        predict("--endpoint", "https://other.test/v1", code=3)["error"]["code"] == "configuration"
    )
    assert len(server) == before


def test_json_input_and_file_snapshot(tmp_path, server):
    inputs = {"image": "start.png", "domain": "umi", "actions": TRAJECTORY}
    inline = run("action", "forward-dynamics", "--json", json.dumps(inputs))
    assert inline["result"]["submitted_actions"] == TRAJECTORY
    reply = predict()
    (tmp_path / "a.json").write_text("[]")
    job = run("jobs", "get", reply["job"]["job_id"])["result"]
    assert job["input"]["inputs"]["actions"] == TRAJECTORY


def test_invalid_image_or_output_never_sent(tmp_path):
    assert predict("--output", "start.png", code=2)["error"]["code"] == "invalid_input"
    (tmp_path / "start.png").write_bytes(b"no image")
    assert predict(code=2)["error"]["code"] == "invalid_input"


def test_image_fetched_once_without_model_key(tmp_path, server):
    inputs = {"domain": "umi", "image": "https://image.test/input.png", "actions": "a.json"}
    run("action", "forward-dynamics", "--json", json.dumps(inputs))
    assert [r.url.host for r in server] == ["image.test", "model.test", "model.test", "model.test"]
    assert (tmp_path / "start.png").read_bytes() in server[1].content


def test_actions_flag_treats_filename_literally(tmp_path, server):
    (tmp_path / "a.json").rename("null")
    result = run(
        "action", "forward-dynamics", "--domain", "umi", "--image", "start.png", "--actions", "null"
    )
    assert result["result"]["submitted_actions"] == TRAJECTORY


def test_selected_domain_controls_validation_and_request(monkeypatch, tmp_path, server):
    # Vary the step count as well as width to catch global constants.
    monkeypatch.setitem(
        DOMAINS,
        "umi",
        DOMAINS["umi"]._replace(layout=ActionLayout(steps=3, action_dim=2), default_fps=10),
    )
    assert predict(code=2)["error"]["message"] == "Expected 3 action rows"
    path = tmp_path / "a.json"
    path.write_text(json.dumps([[0, 1, 2]] * 3))
    assert "Expected 2 values" in predict(code=2)["error"]["message"]
    rows = [[0, 1]] * 3
    path.write_text(json.dumps(rows))
    predict(domain="bridge_orig_lerobot", code=2)
    assert not server
    # A normal 16x10 echo belongs to the wrong layout for this request.
    result = predict()["result"]
    assert result["submitted_actions"] == rows
    assert result["reported_actions"] is None
    assert b'"action_chunk_size": 3' in server[0].content
    assert b'name="num_frames"\r\n\r\n4\r\n' in server[0].content


@pytest.mark.parametrize(
    ("length", "expected"),
    [(17, [0, 1]), (28, [0, 12]), (32, [0, 16]), (33, [0, 16, 17]), (416, list(range(0, 416, 16)))],
)
def test_chunk_plan(length, expected):
    assert chain.starts(length, 16) == expected


def test_generated_only_needs_video_before_submission(server, monkeypatch):
    monkeypatch.setattr(cosmos_action, "frame_io", lambda ctx: None)
    predict("--generated-only", code=3)
    assert not server


def test_chain_preflight(tmp_path, server, monkeypatch):
    file = tmp_path / "a.json"
    monkeypatch.setenv("PATH", "")
    for bad in [
        TRAJECTORY[:-1],
        TRAJECTORY + [TRAJECTORY[0][:-1]],
        TRAJECTORY + [[float("nan")] * 10],
    ]:
        file.write_text(json.dumps(bad))
        assert predict("--chain", code=2)["error"]["code"] == "invalid_input"
    file.write_text(json.dumps(TRAJECTORY * 2))
    predict(code=2)
    predict("--chain", "--output", "start.png", code=2)
    predict("--chain", "--generated-only", code=3)
    predict("--chain", code=3)
    assert not server


@pytest.mark.parametrize("length", [28, 32])
def test_chain_cli(tmp_path, server, monkeypatch, length):
    # Each clip deliberately reconstructs its input incorrectly. The join must
    # retain the previous prediction, including when the tail overlaps by four.
    rows = [[i] * 10 for i in range(length)]
    (tmp_path / "a.json").write_text(json.dumps(rows))
    server.videos = [VIDEO, VIDEO]
    last = length - 16

    class Sequence:
        def __init__(self):
            self.values = []

        async def append(self, path, *, expected, start, stop):
            assert expected == 17
            second = bool(self.values)
            clip = list(range(last, last + 17)) if second else list(range(17))
            if second:
                clip[0] = 255
            self.values.extend(clip[start:stop])
            png = path.parent / "handoff.png"
            Image.new("RGB", (2, 2), (self.values[-1], 0, 0)).save(png)
            return png

        async def encode(self, target):
            assert self.values == list(range(length + 1))
            target.write_bytes(VIDEO)

    async def prepare(folder, fps):
        assert fps == 5
        return Sequence()

    monkeypatch.setattr(cosmos_action, "frame_io", lambda ctx: SimpleNamespace(prepare=prepare))
    result = predict("--chain", domain="bridge_orig_lerobot")["result"]
    assert len(server) == 4
    with Image.open(BytesIO(form_fields(server[2])["input_reference"])) as handoff:
        assert handoff.getpixel((0, 0))[0] == last
    assert result["submitted_actions"] == result["reported_actions"] == rows
    assert result["request_id"] is None and result["effective"]["frames"] is None
    for i, start in enumerate([0, last]):
        chunk = result["chunks"][i]
        assert chunk["request_id"] == f"job{i}" and chunk["effective"]["frames"] == 17
        assert chunk["start"] == start and chunk["reported_actions"] == rows[start : start + 16]


@pytest.mark.parametrize("length", [16, 28, 64])
def test_generated_only_handoffs(tmp_path, server, monkeypatch, length):
    layout = DOMAINS["agibotworld"].describe()
    assert [layout["columns"][i] for i in (0, 9, 18, 19, 28)] == [
        "head_pos_x",
        "right_pos_x",
        "right_gripper",
        "left_pos_x",
        "left_gripper",
    ]
    rows = [[i] * 29 for i in range(length)]
    (tmp_path / "a.json").write_text(json.dumps(rows))
    offsets = {16: [0], 28: [0, 12], 64: [0, 16, 32, 48]}[length]
    server.videos = [VIDEO] * len(offsets)

    class Sequence:
        def __init__(self):
            self.frames = []

        async def append(self, path, *, expected, start, stop):
            assert expected == 17 and start == 1
            offset = len(self.frames)
            self.frames.extend(range(offset + start, offset + stop))
            image = path.parent / "next.png"
            Image.new("RGB", (2, 2), (self.frames[-1], 0, 0)).save(image)
            return image

        async def encode(self, path):
            assert self.frames == list(range(1, length + 1))
            path.write_bytes(VIDEO)

    async def prepare(folder, fps):
        assert fps == 10
        return Sequence()

    monkeypatch.setattr(cosmos_action, "frame_io", lambda ctx: SimpleNamespace(prepare=prepare))
    flags = ["--chain"] if length > 16 else []
    result = predict(*flags, "--generated-only", domain="agibotworld")["result"]
    assert result["reported_actions"] == rows
    assert [chunk["start"] for chunk in result["chunks"]] == offsets
    requests = [form_fields(req) for req in server if req.method == "POST"]
    for offset, fields in zip(offsets, requests, strict=True):
        params = json.loads(fields["extra_params"])
        assert (
            params["domain_name"] == "agibotworld" and params["action_view_point"] == "concat_view"
        )
        assert params["action"] == rows[offset : offset + 16]
        assert "wrist" in json.loads(fields["prompt"])["cinematography"]["framing"]
        if offset:
            with Image.open(BytesIO(fields["input_reference"])) as image:
                assert image.getpixel((0, 0))[0] == offset


def test_uncertain_overlap():
    def chunk(start, rows):
        return chain.Chunk(
            start=start, reported_actions=rows, model=MODEL, request_id="id", effective={}
        )

    first = chunk(0, TRAJECTORY)
    assert chain.combine_reports([first, chunk(12, None)]) is None
    assert chain.combine_reports([first, chunk(12, TRAJECTORY)]) is None


@video_integration
def test_chained_frames_preserve_brightness(tmp_path):
    # Reuse a static scene so any drift comes from the codec and frame conversion.
    frame = Image.new("RGB", (64, 64))
    for i in range(16):
        x, y = i % 4 * 16, i // 4 * 16
        frame.paste((32 + i * 12, 64 + i * 7, 208 - i * 10), (x, y, x + 16, y + 16))
    source = tmp_path / "0.png"
    frame.save(source)

    async def round_trip():
        from cosmos_video import Video

        for i in range(6):
            seq = await Video.frame_io.prepare(tmp_path / f"frames-{i}", 5)
            clip = tmp_path / f"clip-{i}.mp4"
            # Seed with one PNG to exercise six rounds of the same conversion.
            source.replace(seq.folder / "0.png")
            await seq.encode(clip)
            decoded = await Video.frame_io.prepare(tmp_path / f"decoded-{i}", 5)
            png = await decoded.append(clip, expected=1, start=0, stop=1)
            png.replace(source)

    asyncio.run(round_trip())
    expected = ImageStat.Stat(frame.convert("L")).mean[0]
    with Image.open(source) as result:
        assert ImageStat.Stat(result.convert("L")).mean[0] == pytest.approx(expected, abs=2)


@video_integration
@pytest.mark.parametrize("chunks", [1, 4])
def test_real_generated_only_frame_order(tmp_path, server, chunks):
    # Each reconstructed input is white. Predictions have a unique increasing
    # brightness across the whole sequence, including all three joins.
    expected = [16 + 3 * i for i in range(16 * chunks)]
    for chunk in range(chunks):
        levels = [255, *expected[16 * chunk : 16 * (chunk + 1)]]
        path = tmp_path / f"clip-{chunk}.mp4"
        for i, level in enumerate(levels):
            Image.new("L", (64, 64), level).save(tmp_path / f"{i}.png")
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-framerate",
                "10",
                "-i",
                "%d.png",
                "-c:v",
                "mpeg4",
                str(path),
            ],
            check=True,
        )
        server.videos.append(path.read_bytes())
    (tmp_path / "a.json").write_text(json.dumps([[0] * 29] * len(expected)))
    flags = ["--chain"] if chunks > 1 else []
    result = predict(*flags, "--generated-only", domain="agibotworld")["result"]
    assert result["observed"] == {"frames": len(expected), "fps": 10, "resolution": "64x64"}
    assert not any("Measured frames" in w and "requested" in w for w in result["warnings"])
    subprocess.run(["ffmpeg", "-v", "error", "-i", result["path"], "joined-%d.png"], check=True)
    for i, level in enumerate(expected, start=1):
        with Image.open(f"joined-{i}.png") as frame:
            assert frame.convert("L").getpixel((32, 32)) == pytest.approx(level, abs=2)


@video_integration
def test_real_chain_and_short_output(tmp_path, server, monkeypatch):
    caps = run("action", "--check")["result"]["capabilities"]
    assert caps["video_validation"] and caps["chain"]
    server.clear()
    for i in range(17):
        Image.new("RGB", (64, 64), (10 * i, 30, 0)).save(tmp_path / f"{i}.png")

    def clip(n):
        name = f"clip-{n}.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-framerate",
                "5",
                "-i",
                "%d.png",
                "-frames:v",
                str(n),
                "-c:v",
                "mpeg4",
                name,
            ],
            check=True,
        )
        return Path(name).read_bytes()

    good = clip(17)
    server.videos = [clip(16)]
    (tmp_path / "a.json").write_text(json.dumps((TRAJECTORY * 2)[:28]))
    target = tmp_path / "out.mp4"
    target.write_bytes(b"previous")
    predict("--chain", "--output", str(target), code=6)
    assert len(server) == 2 and target.read_bytes() == b"previous"
    server.clear()
    server.videos = [good, good]
    result = predict("--chain", "--output", str(target), domain="bridge_orig_lerobot")["result"]
    assert result["observed"] == {"frames": 29, "fps": 5, "resolution": "64x64"}
    assert [c["observed"]["frames"] for c in result["chunks"]] == [17, 17]
    assert any("requested 224x224" in w for w in result["chunks"][0]["warnings"])
    assert not result["chunks"][1]["warnings"]
    second = form_fields([r for r in server if r.method == "POST"][1])
    assert Image.open(BytesIO(second["input_reference"])).size == (64, 64)
    assert second["size"] == b"64x64"
    assert json.loads(second["prompt"])["resolution"] == {"H": 64, "W": 64}
    stream = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-show_entries",
                "stream=nb_read_frames,avg_frame_rate",
                "-of",
                "json",
                target,
            ]
        )
    )["streams"][0]
    assert stream["nb_read_frames"] == "29" and stream["avg_frame_rate"] == "5/1"

    server.clear()
    original = httpx.AsyncClient.send

    async def reject_second(client, request, **kwargs):
        if request.method == "POST" and any(r.method == "POST" for r in server):
            return httpx.Response(422, request=request, json={"detail": "declined"})
        return await original(client, request, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "send", reject_second)
    reply = predict("--chain", domain="bridge_orig_lerobot", code=6)
    assert "backend_request_id" not in reply["error"]
    history = reply["job"]["observations"]
    assert [
        r["data"]["backend_request_id"] for r in history if r["record_type"] == "backend_request"
    ] == ["job0"]
    assert len([r for r in history if r["record_type"] == "dispatch"]) == 2


def test_no_probe_keeps_backend_report(server, monkeypatch):
    monkeypatch.setattr(cosmos_action, "frame_io", lambda ctx: None)
    assert not run("action", "--check")["result"]["capabilities"]["video_validation"]
    result = predict()["result"]
    assert result["observed"] is None and result["warnings"] == []
    assert result["effective"]["frames"] == 17
    assert "resolution" in result["effective"]["not_reported"]


def test_mismatched_output_is_retained(server, monkeypatch):
    async def measure(path):
        assert path.read_bytes() == VIDEO
        return SimpleNamespace(frames=16, fps=5, width=224, height=208)

    monkeypatch.setattr(cosmos_action, "frame_io", lambda ctx: SimpleNamespace(inspect=measure))
    result = predict("--output", "movie.mp4")["result"]
    assert result["effective"]["frames"] == 17 and result["effective"]["resolution"] is None
    assert result["observed"] == {"frames": 16, "fps": 5, "resolution": "224x208"}
    assert any("reported 17" in w for w in result["warnings"])
    assert any("requested 20" in w for w in result["warnings"])
    assert any("requested 224x224" in w for w in result["warnings"])
    assert Path("movie.mp4").read_bytes() == VIDEO


def test_optional_probe_failure_never_retries(server, monkeypatch):
    async def fail(*args):
        raise RuntimeError("fixture-secret")

    monkeypatch.setattr(cosmos_action, "frame_io", lambda ctx: SimpleNamespace(inspect=fail))
    result = predict()["result"]
    assert result["observed"] is None and result["warnings"]
    assert Path(result["path"]).read_bytes() == VIDEO
    assert "fixture-secret" not in json.dumps(result)
    assert sum(r.method == "POST" for r in server) == 1


def test_video_plugin_disabled_or_unrelated(server, monkeypatch):

    original = discovery.discover

    def with_video():
        snapshot = original()
        snapshot.plugins = [p for p in snapshot.plugins if p.name != "video"]
        snapshot.plugins.append(
            discovery.Plugin(
                name="video",
                distribution="cosmos-video",
                tools={"video": "cosmos_video:Video"},
                manifest=discovery.Manifest(
                    name="video",
                    summary="Video",
                    distribution="cosmos-video",
                    tools={"video": "cosmos_video:Video"},
                ),
            )
        )
        return snapshot

    monkeypatch.setattr(discovery, "discover", with_video)
    runtime = SimpleNamespace(
        config=lambda: SimpleNamespace(plugins={"video": SimpleNamespace(disabled=True)})
    )
    assert verification.frame_io(SimpleNamespace(runtime=runtime)) is None
    other = with_video()
    other.owners("video")[0].manifest.distribution = "unrelated"
    monkeypatch.setattr(discovery, "discover", lambda: other)
    assert verification.frame_io(SimpleNamespace(runtime=runtime)) is None


def test_effective_model_is_part_of_idempotency_key(server, monkeypatch):
    first = predict("--idempotency-key", "same-key")
    frozen = first["job"]["input"]["settings"]
    assert frozen["model"] == MODEL and frozen["endpoint"] == ENDPOINT
    assert frozen["backend"] == "openai.video.async"
    assert frozen["api_key"]["$cosmos_secret"] == {"source": "env", "field": "api_key"}
    monkeypatch.setenv("COSMOS_GENERATE_MODEL", "nvidia/Cosmos3-Edge")
    reply = predict("--idempotency-key", "same-key", code=2)
    assert "different input/settings" in reply["error"]["message"]
    monkeypatch.setenv("COSMOS_GENERATE_ENDPOINT", "https://other.test/v1")
    server_settings = cosmos_action.ActionTool().restore_settings(Runtime(), frozen)
    assert server_settings.model == MODEL and str(server_settings.endpoint) == ENDPOINT
    assert sum(request.method == "POST" for request in server) == 1


def test_model_without_image2video(server, monkeypatch):
    server.model = "nvidia/Cosmos3-Super-Text2Image"
    monkeypatch.setenv("COSMOS_GENERATE_MODEL", server.model)
    status = run("action", "--check", code=3)["result"]
    assert not status["ready"] and status["capabilities"]["forward-dynamics"] is False
    assert status["capabilities"]["server_domains"] == []
    assert "job" not in predict(code=3)
    assert [request.method for request in server] == ["GET"]


def test_trtllm_refused_before_submission(monkeypatch):
    # Same visual routes and owner as TRTLLM_VISUAL in tests/test_configure.py.
    routes = ["images/generations", "images/edits", "videos", "videos/sync", "videos/generations"]
    metadata = {
        "/v1/models": {"data": [{"id": "Cosmos3-Nano", "owned_by": "tensorrt_llm"}]},
        "/version": {"version": "1.3.0rc27"},
        "/openapi.json": {
            "openapi": "3.1.0",
            "info": {"title": "FastAPI"},
            "paths": {"/v1/" + r: {"post": {}} for r in routes} | {"/v1/models": {"get": {}}},
        },
    }

    async def send(client, request, **kwargs):
        assert request.method == "GET"
        path = request.url.path
        return httpx.Response(
            200 if path in metadata else 404, json=metadata.get(path, {}), request=request
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    monkeypatch.delenv("COSMOS_GENERATE_MODEL")
    monkeypatch.delenv("COSMOS_GENERATE_ENDPOINT")
    status = run("configure", "--endpoint", ENDPOINT)["result"]
    assert status["server"]["name"] == "trtllm"
    check = run("action", "--check", code=3)["result"]
    assert not check["ready"] and "flow_shift" in check["blockers"][0]["message"]
    assert "job" not in predict(code=3)


def test_setup_probes_without_job_record(server, monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    server.videos = [VIDEO]  # Echo the actions actually submitted by the probe.
    setup = run("setup", "--no-install", "--host", "codex")["result"]
    assert setup["ready"], setup["tools"]
    tools = {t["tool"]: t for t in setup["tools"]}
    assert tools["action"]["probe"]["bytes"] == len(VIDEO)
    assert tools["action"]["probe"]["reported_actions"] is True
    if WITH_VIDEO:
        assert tools["video"]["ready"]
    assert sum(r.method == "POST" for r in server) == 1
    assert not (tmp_path / "home/jobs.sqlite3").exists()
    assert not list(tmp_path.rglob("*.mp4"))


def test_probe_refuses_incorrect_echo(server, tmp_path):
    server.action_report = {"action": {"data": [[0.0] * 10 for _ in range(16)]}}
    state = run("action", "--probe", code=3)["result"]
    assert not state["ready"]
    assert "different actions" in state["blockers"][0]["message"]
    assert sum(r.method == "POST" for r in server) == 1
    assert not (tmp_path / "home/jobs.sqlite3").exists()


def test_probe_distinguishes_missing_report_from_verified_actions(server):
    server.action_report = {}
    state = run("action", "--probe")["result"]
    assert state["ready"] and state["probe"]["reported_actions"] is False
    assert any("Could not verify" in message for message in state["probe"]["warnings"])


def test_broken_video_tools_allow_single_prediction(tmp_path, monkeypatch, server):
    for name in ("ffprobe", "ffmpeg"):
        tool = tmp_path / name
        tool.write_text("#!/bin/sh\nexit 1\n")
        tool.chmod(0o700)
    monkeypatch.setenv("PATH", str(tmp_path))
    caps = run("action", "--check")["result"]["capabilities"]
    assert not caps["chain"] and not caps["video_validation"]
    assert caps["chain_reason"] and caps["video_validation_reason"]
    assert predict()["result"]["observed"] is None
    Path("a.json").write_text(json.dumps(TRAJECTORY * 2))
    predict("--chain", code=3)
    assert sum(r.method == "POST" for r in server) == 1


@pytest.mark.parametrize(
    "report", [{}, {"action": None}, {"action": "bad"}, {"action": []}, {"action": {"data": "bad"}}]
)
def test_completed_video_survives_bad_report(server, report):
    server.action_report = report
    result = predict()["result"]
    assert Path(result["path"]).read_bytes() == VIDEO
    assert result["reported_actions"] is None and result["submitted_actions"] == TRAJECTORY


def test_truncated_pixels_and_blank_prompt_never_sent(server):
    assert predict("--prompt", "  ", code=2)["error"]["code"] == "invalid_input"
    image = Path("start.png")
    image.write_bytes(image.read_bytes()[:64])
    with Image.open(image) as frame:
        assert frame.size == (224, 224)
    assert predict(code=2)["error"]["code"] == "invalid_input"
    assert not server


def test_image_host_failure_is_stored(monkeypatch):
    async def fail(client, request, **kwargs):
        assert request.url.host == "image.test"
        raise httpx.ConnectError("offline", request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", fail)
    inputs = {"domain": "umi", "image": "https://image.test/input.png", "actions": "a.json"}
    reply = run("action", "forward-dynamics", "--json", json.dumps(inputs), code=4)
    assert reply["error"]["code"] == "unreachable"
    job = run("jobs", "get", reply["job"]["job_id"])["result"]
    assert job["error"]["code"] == "unreachable" and job["error"]["exit_code"] == 4


@pytest.mark.skipif(not shutil.which("jq"), reason="The documented submission uses jq")
def test_skill_saves_failed_job_id_on_retry(server, monkeypatch, tmp_path):
    async def reject(client, request, **kwargs):
        server.append(request)
        return httpx.Response(422, request=request, json={"detail": "declined"})

    monkeypatch.setattr(httpx.AsyncClient, "send", reject)
    key = f"forward-{tmp_path}"
    first = predict("--idempotency-key", key, code=6)
    failed = predict("--idempotency-key", key, "--async", code=6)
    assert len(server) == 1
    assert failed["job"]["job_id"] == first["job"]["job_id"]

    root = Path(__file__).resolve().parents[4]
    recipe = root / "skills/cosmos3-inference-action-forward-dynamics/SKILL.md"
    blocks = re.findall(r"```bash\n(.*?)\n```", recipe.read_text(), re.S)
    submit = next(block for block in blocks if "--idempotency-key" in block)
    (tmp_path / "request.json").write_text("{}")
    (tmp_path / "response.json").write_text(json.dumps(failed))
    replay = 'cosmos() { cat "$run/response.json"; return 6; }\n'
    result = subprocess.run(
        ["bash", "-ec", replay + submit], env={**os.environ, "run": str(tmp_path)}
    )
    assert result.returncode == 6
    assert (tmp_path / "job_id").read_text().strip() == first["job"]["job_id"]


def test_job_keeps_signed_image_but_protects_gateway_token(tmp_path, server, monkeypatch):
    endpoint = ENDPOINT + "?token=private-gateway"
    image = "https://image.test/input.png?sig=private-image&expires=9"
    monkeypatch.delenv("COSMOS_GENERATE_ENDPOINT")
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    config = {"settings": {"generate": {"endpoint": endpoint}}}
    (home / "config.yaml").write_text(json.dumps(config))
    inputs = {"domain": "umi", "image": image, "actions": "a.json"}

    def submit(code=0):
        return run(
            "action",
            "forward-dynamics",
            "--idempotency-key",
            "signed",
            "--json",
            json.dumps(inputs),
            code=code,
        )

    server.videos.append(VIDEO)
    reply = submit()
    job_id = reply["job"]["job_id"]
    assert reply["job"]["status"] == "completed"
    assert submit()["job"]["job_id"] == job_id
    inputs["image"] += "&changed=1"
    assert submit(code=2)["error"]["code"] == "invalid_input"
    assert str(server[0].url) == image
    assert [str(r.url) for r in server if r.method == "POST"] == [
        ENDPOINT + "/videos?token=private-gateway"
    ]
    for report in (reply, run("jobs", "list"), run("jobs", "get", job_id)):
        assert image in json.dumps(report)
        assert "private-gateway" not in json.dumps(report)
    for file in home.glob("jobs.sqlite3*"):
        assert b"private-gateway" not in file.read_bytes()
    trace = (home / "traces" / f"{job_id}.jsonl").read_text()
    assert "private-image" not in trace and "private-gateway" not in trace


@pytest.mark.parametrize(
    "target",
    [
        "https://model.test/v1?tenant=a&token=private%2fgateway",
        "/v1/videos?tenant=a&token=private%2fgateway",
        "`/v1/videos?tenant=a&token=private%2fgateway`",
        "**/v1/videos?tenant=a&token=private%2fgateway**",
        "\x1b[31m/v1/videos?tenant=a&token=private%2fgateway\x1b[0m",
    ],
)
def test_gateway_error_does_not_expose_token(monkeypatch, target):
    monkeypatch.setenv("COSMOS_GENERATE_ENDPOINT", ENDPOINT + "?token=private%2Fgateway&v=2")
    media = "https://media.test/clip?token=signed-media"

    async def reject(client, request, **kwargs):
        assert request.url.params["token"] == "private/gateway"
        return httpx.Response(
            400,
            request=request,
            json={"detail": f"Rejected {request.url} for private/gateway at {target} for {media}"},
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", reject)
    report = predict(code=6)
    message = report["error"]["details"]["message"]
    assert "Rejected" in message and media in message
    store = Runtime().jobstore
    assert store.list()[0].error["details"] == report["error"]["details"]
    for value in ("private%2Fgateway", "private/gateway", "private%2fgateway"):
        assert value not in json.dumps(report)
        assert value.encode() not in store.path.read_bytes()
