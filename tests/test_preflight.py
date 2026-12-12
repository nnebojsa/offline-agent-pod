from unittest.mock import patch

import pytest

from offline_agent_pod import preflight
from offline_agent_pod.config import parse_config
from offline_agent_pod.preflight import HostPaths, Identity

from conftest import completed


@pytest.fixture
def paths(tmp_path):
    root = tmp_path / "host"
    root.mkdir()
    (root / "meminfo").write_text("MemTotal: 33554432 kB\n")
    (root / "subuid").write_text("alice:100000:65536\n")
    (root / "subgid").write_text("alice:100000:65536\n")
    (root / "dri").mkdir()
    return HostPaths(meminfo=root / "meminfo", selinux=root / "selinux", dri=root / "dri",
                     cgroup=root / "cgroup", subuid=root / "subuid", subgid=root / "subgid")


@pytest.fixture
def ident():
    return Identity(user="alice", uid=1000, euid=1000)


def podman_ok(runner, version="4.9.3", images=True):
    def run(args, **_):
        if args[0] == "version":
            return completed(out=f"{version}\n")
        if args[:2] == ["image", "exists"]:
            return completed(rc=0 if images else 1)
        return completed()
    runner.run.side_effect = run


def levels(checks):
    return [(c.level, c.message) for c in checks]


def test_run_checks_pass(cfg, runner, ident, paths):
    podman_ok(runner)
    checks = preflight.checks_for_run(cfg, runner, ident, cfg.agents["little-coder"], cfg.models["m1"],
                                      "cpu", paths, which=lambda _: "/usr/bin/podman")
    assert not preflight.has_errors(checks)
    assert all(c.level == "ok" for c in checks), levels(checks)


def test_root_is_refused(runner, paths):
    podman_ok(runner)
    checks = preflight.check_podman(runner, Identity("root", 0, 0), paths, which=lambda _: "/x")
    assert checks[0].level == "error" and "root" in checks[0].message


def test_podman_missing_stops_early(cfg, runner, ident, paths):
    checks = preflight.checks_for_run(cfg, runner, ident, cfg.agents["little-coder"], cfg.models["m1"],
                                      "cpu", paths, which=lambda _: None)
    assert levels(checks) == [("error", "podman not found")]
    runner.run.assert_not_called()


def test_podman_too_old(runner, ident, paths):
    podman_ok(runner, version="4.3.1")
    checks = preflight.check_podman(runner, ident, paths, which=lambda _: "/x")
    assert any(c.level == "error" and "4.4 or newer" in c.message for c in checks)


def test_missing_subids(runner, paths):
    podman_ok(runner)
    checks = preflight.check_podman(runner, Identity("bob", 1001, 1001), paths, which=lambda _: "/x")
    assert any(c.level == "error" and "no entry for bob" in c.message for c in checks)


def test_missing_images(runner):
    podman_ok(runner, images=False)
    checks = preflight.check_images(runner, ["a", "b"])
    assert [c.level for c in checks] == ["error", "error"]
    assert checks[0].hints == ["oap build"]


def test_model_file_and_template(cfg, paths, tmp_path):
    model = cfg.models["m1"]
    model.chat_template = tmp_path / "missing.jinja"
    checks = preflight.check_model(model, paths)
    assert [c.level for c in checks] == ["ok", "error"]


def test_model_path_with_colon(cfg, paths, tmp_path):
    model = cfg.models["m1"]
    model.file = tmp_path / "a:b.gguf"
    assert preflight.check_model(model, paths)[0].message.startswith("model file path contains ':'")


def test_ram_warning(cfg, paths):
    model = cfg.models["m1"]
    model.min_ram_gib = 64
    checks = preflight.check_model(model, paths)
    assert checks[-1].level == "warn" and "64 GiB" in checks[-1].message


def test_backend_vulkan(paths):
    assert preflight.check_backend("vulkan", paths)[0].level == "error"
    (paths.dri / "renderD128").touch()
    with patch("offline_agent_pod.preflight.host.device_accessible", return_value=False):
        assert "no access" in preflight.check_backend("vulkan", paths)[0].message
    with patch("offline_agent_pod.preflight.host.device_accessible", return_value=True):
        assert preflight.check_backend("vulkan", paths)[0].level == "ok"
    assert preflight.check_backend("cpu", paths)[0].level == "ok"


def test_limits_need_delegation(ident, paths):
    cfg = parse_config({"container": {"memory": "8g", "cpus": "2"}})
    checks = preflight.check_limits(cfg, ident, paths)
    assert checks[0].level == "warn" and "cpu, memory" in checks[0].message
    ctrl = paths.cgroup / "user.slice" / "user-1000.slice" / "user@1000.service"
    ctrl.mkdir(parents=True)
    (ctrl / "cgroup.controllers").write_text("cpu memory pids")
    assert preflight.check_limits(cfg, ident, paths)[0].level == "ok"
    assert preflight.check_limits(parse_config({}), ident, paths) == []


def test_selinux(paths):
    assert preflight.check_selinux(parse_config({}), paths) == []
    paths.selinux.mkdir()
    (paths.selinux / "enforce").write_text("1")
    assert preflight.check_selinux(parse_config({}), paths)[0].level == "info"
    never = parse_config({"general": {"selinux_relabel": "never"}})
    assert preflight.check_selinux(never, paths)[0].level == "warn"


def test_shell_checks_use_base_image(cfg, runner, ident, paths):
    podman_ok(runner)
    checks = preflight.checks_for_shell(cfg, runner, ident, paths, which=lambda _: "/x")
    assert ("ok", f"image {cfg.container.base_image}") in levels(checks)
    assert not preflight.has_errors(checks)
