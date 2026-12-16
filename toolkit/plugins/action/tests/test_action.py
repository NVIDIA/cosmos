# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Run the installed plugin through the same CLI, dispatcher and video client as an agent."""

import asyncio
import json
import os
import shutil
import subprocess
from email import message_from_bytes
from email.policy import default
from importlib.metadata import requires, version
from io import BytesIO
from pathlib import Path

import cosmos_action
import httpx
import pytest
from click.testing import CliRunner
from cosmos_action import chain, verification
from cosmos_action.trajectory import DOMAINS, ActionLayout, DomainConfig
from packaging.requirements import Requirement
from PIL import Image, ImageStat

from cosmos_toolkit import async_video, discovery
from cosmos_toolkit.cli import cli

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


def test_plugin_requires_generate_callback(monkeypatch):
    dependencies = [Requirement(text) for text in requires("cosmos-action")]
    toolkit = next(req for req in dependencies if req.name == "cosmos-toolkit")
    assert version("cosmos-toolkit") in toolkit.specifier
    assert "0.1.0" not in toolkit.specifier
    # Old toolkit installations must reject Action before checking the model endpoint.
    monkeypatch.setattr(discovery, "__version__", "0.1.0")
    assert run("action", "--check", code=3)["error"]["code"] == "incompatible"


def test_plugin_discovery_and_schema():
    assert any(t["name"] == "action" for t in run("--describe")["result"]["tools"])
    schema = run("plugin", "schema", "--tool", "action")["result"]
    fields = schema["actions"]["forward-dynamics"]["input_schema"]["properties"]
    assert fields["domain"]["enum"] == list(DOMAINS)
    assert "actions" in fields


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


def test_bad_file_and_domain(tmp_path):
    assert predict(domain="unknown", code=2)["error"]["code"] == "invalid_input"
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
        echo = TRAJECTORY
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
                    "action": {"data": calls.echo},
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


def test_check_does_not_submit(server):
    state = run("action", "--check")["result"]
    assert state["ready"]
    assert state["capabilities"]["domains"] == ["umi", "bridge_orig_lerobot"]
    assert state["capabilities"]["layouts"]["umi"] == {
        "steps": 16,
        "action_dim": 10,
        "default_fps": 20,
        "image_size": 256,
    }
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
    predict("--model", model)
    assert server[1].url.path == "/v1/videos"
    assert form_fields(server[1])["model"].decode() == model


def test_check_rejects_a_model_missing_from_the_server(server):
    status = run("action", "forward-dynamics", "--check", "--model", "not-served", code=3)["result"]
    assert not status["ready"] and status["server"]["served"] is False
    assert [c.url.path for c in server] == ["/v1/models"]


@pytest.mark.parametrize(
    "domain,override,fps,tier,duration",
    [
        ("umi", None, 20, 256, "0.85s"),
        ("bridge_orig_lerobot", None, 5, 480, "3.40s"),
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


@pytest.mark.parametrize("echo", [None, [[1]], [[0] * 10] * 16])
def test_never_copy_requested_actions_into_backend_report(server, echo):
    server.echo = echo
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
    # The two real layouts currently share a shape. Vary one to catch global constants.
    monkeypatch.setitem(
        DOMAINS,
        "umi",
        DomainConfig(ActionLayout(steps=3, action_dim=2), default_fps=10, image_size=256),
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

    async def preflight(base, fps):
        return ()

    async def decode(path, limit, sync):
        assert limit == 18
        second = len(server) == 4
        for i in range(17):
            value = 255 if second and i == 0 else i + (last if second else 0)
            Image.new("RGB", (2, 2), (value, 0, 0)).save(path.parent / f"part-{i}.png")

    async def encode(folder, fps, target):
        assert fps == 5
        assert len(list(folder.glob("*.png"))) == length + 1
        for i in range(length + 1):
            with Image.open(folder / f"{i}.png") as img:
                assert img.getpixel((0, 0))[0] == i
        target.write_bytes(VIDEO)

    monkeypatch.setattr(chain, "can_chain", lambda: True)
    monkeypatch.setattr(chain, "preflight", preflight)
    monkeypatch.setattr(chain, "decode", decode)
    monkeypatch.setattr(chain, "encode", encode)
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


def test_uncertain_overlap():
    def chunk(start, rows):
        return chain.Chunk(
            start=start, reported_actions=rows, model=MODEL, request_id="id", effective={}
        )

    first = chunk(0, TRAJECTORY)
    assert chain.combine_reports([first, chunk(12, None)]) is None
    assert chain.combine_reports([first, chunk(12, TRAJECTORY)]) is None


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="Requires system FFmpeg")
def test_chained_frames_preserve_brightness(tmp_path):
    # Reuse a static scene so any drift comes from the codec and frame conversion.
    frame = Image.new("RGB", (64, 64))
    for i in range(16):
        x, y = i % 4 * 16, i // 4 * 16
        frame.paste((32 + i * 12, 64 + i * 7, 208 - i * 10), (x, y, x + 16, y + 16))
    source = tmp_path / "0.png"
    frame.save(source)

    async def round_trip():
        sync = await chain.preflight(tmp_path, 5)
        for i in range(6):
            clip = tmp_path / f"clip-{i}.mp4"
            await chain.encode(tmp_path, 5, clip)
            await chain.decode(clip, 1, sync)
            (tmp_path / "part-0.png").replace(source)

    asyncio.run(round_trip())
    expected = ImageStat.Stat(frame.convert("L")).mean[0]
    with Image.open(source) as result:
        assert ImageStat.Stat(result.convert("L")).mean[0] == pytest.approx(expected, abs=2)


@pytest.mark.skipif(
    not shutil.which("ffmpeg") or not shutil.which("ffprobe"),
    reason="Requires system FFmpeg and ffprobe",
)
def test_real_chain_and_short_output(tmp_path, server):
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
    if run("action", "--check")["result"]["capabilities"]["video_validation"]:
        assert result["observed"] == {"frames": 29, "fps": 5, "resolution": "64x64"}
        assert [c["observed"]["frames"] for c in result["chunks"]] == [17, 17]
        assert any("requested 224x224" in w for w in result["warnings"])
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


def test_no_probe_keeps_backend_report(server, monkeypatch):
    monkeypatch.setattr(cosmos_action, "video_probe", lambda ctx: None)
    assert not run("action", "--check")["result"]["capabilities"]["video_validation"]
    result = predict()["result"]
    assert result["observed"] is None and result["warnings"] == []
    assert result["effective"]["frames"] == 17
    assert "resolution" in result["effective"]["not_reported"]


def test_mismatched_output_is_retained(server, monkeypatch):
    async def measure(ctx, probe, path):
        assert path.read_bytes() == VIDEO
        return verification.Observed(frames=16, fps=5, resolution="224x208")

    monkeypatch.setattr(cosmos_action, "video_probe", lambda ctx: object())
    monkeypatch.setattr(verification, "measure", measure)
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

    monkeypatch.setattr(cosmos_action, "video_probe", lambda ctx: object())
    monkeypatch.setattr(verification, "measure", fail)
    result = predict()["result"]
    assert result["observed"] is None and result["warnings"]
    assert Path(result["path"]).read_bytes() == VIDEO
    assert "fixture-secret" not in json.dumps(result)
    assert sum(r.method == "POST" for r in server) == 1


def test_video_plugin_disabled_or_unrelated(server, monkeypatch):
    from types import SimpleNamespace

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
    monkeypatch.setattr(verification.shutil, "which", lambda name: name)
    runtime = SimpleNamespace(
        config=lambda: SimpleNamespace(plugins={"video": SimpleNamespace(disabled=True)})
    )
    assert verification.video_probe(SimpleNamespace(runtime=runtime)) is None
    other = with_video()
    other.owners("video")[0].manifest.distribution = "unrelated"
    monkeypatch.setattr(discovery, "discover", lambda: other)
    assert verification.video_probe(SimpleNamespace(runtime=runtime)) is None
