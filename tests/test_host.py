import pytest

from offline_agent_pod import host


def test_selinux_and_relabel(tmp_path):
    assert host.selinux_enabled(tmp_path) is False
    assert host.relabel_mounts("auto", tmp_path) is False
    (tmp_path / "enforce").write_text("1")
    assert host.selinux_enabled(tmp_path) is True
    assert host.relabel_mounts("auto", tmp_path) is True
    assert host.relabel_mounts("never", tmp_path) is False
    assert host.relabel_mounts("always", tmp_path / "missing") is True


def test_mem_total_gib(tmp_path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemFree: 1 kB\nMemTotal:       16777216 kB\n")
    assert host.mem_total_gib(meminfo) == pytest.approx(16.0)
    assert host.mem_total_gib(tmp_path / "missing") == 0.0
    meminfo.write_text("nothing\n")
    assert host.mem_total_gib(meminfo) == 0.0


def test_has_subid(tmp_path):
    subuid = tmp_path / "subuid"
    subuid.write_text("alice:100000:65536\n1001:200000:65536\n")
    assert host.has_subid("alice", 1000, subuid)
    assert host.has_subid("bob", 1001, subuid)
    assert not host.has_subid("carol", 1002, subuid)
    assert not host.has_subid("alice", 1000, tmp_path / "missing")


def test_render_devices(tmp_path):
    assert host.render_devices(tmp_path / "none") == []
    (tmp_path / "card0").touch()
    (tmp_path / "renderD128").touch()
    assert host.render_devices(tmp_path) == [tmp_path / "renderD128"]


def test_device_accessible(tmp_path):
    dev = tmp_path / "renderD128"
    dev.touch()
    assert host.device_accessible(dev)
    assert not host.device_accessible(tmp_path / "missing")


def test_delegated_controllers(tmp_path):
    path = tmp_path / "user.slice" / "user-1000.slice" / "user@1000.service"
    path.mkdir(parents=True)
    (path / "cgroup.controllers").write_text("cpu memory pids\n")
    assert host.delegated_controllers(1000, tmp_path) == {"cpu", "memory", "pids"}
    assert host.delegated_controllers(1001, tmp_path) == set()


@pytest.mark.parametrize("text, expected", [
    ("4.9.3", (4, 9)), ("5.4.0-dev", (5, 4)), ("", (0, 0)), ("podman version 4.4.1", (4, 4)),
])
def test_parse_version(text, expected):
    assert host.parse_version(text) == expected
