import json

import pytest

from fakes import SMI, FakeDocker, FakeHost
from rka_cli import host as hw
from rka_cli.host import GB, Result


def test_plain_linux():
    h = FakeHost()
    assert hw.os_info(h)["name"] == "Ubuntu 24.04 LTS" and hw.os_info(h)["wsl"] is None
    assert hw.cpu_features(h) == {"avx2": True, "fma": True, "avx512f": True}
    assert hw.cpus(h)["usable"] == 8
    assert hw.memory(h) == {"total": 32 * GB, "usable": 24 * GB, "limits": {}}


@pytest.mark.parametrize("version,expected", [
    ("Linux version 6.6.87.2-microsoft-standard-WSL2 (gcc)", 2),
    ("Linux version 4.4.0-19041-Microsoft (Microsoft@Microsoft.com)", 1),
    ("Linux version 6.8.0-generic", None)])
def test_wsl(version, expected):
    assert hw.os_info(FakeHost(files={"/proc/version": version}))["wsl"] == expected


def test_cgroup_v2_limit_of_a_parent_counts():
    h = FakeHost(files={
        "/proc/self/cgroup": "0::/user.slice/job.scope\n",
        "/sys/fs/cgroup/user.slice/job.scope/cpu.max": "max 100000\n",
        "/sys/fs/cgroup/user.slice/cpu.max": "350000 100000\n",
        "/sys/fs/cgroup/user.slice/job.scope/memory.max": "max\n",
        "/sys/fs/cgroup/user.slice/memory.max": str(8 * GB),
        "/sys/fs/cgroup/user.slice/memory.current": str(3 * GB),
        "/sys/fs/cgroup/user.slice/memory.stat": f"anon 5\ninactive_file {GB}\n"})
    assert hw.cpus(h)["usable"] == 3
    m = hw.memory(h)
    assert m["limits"] == {"cgroup": 8 * GB} and m["usable"] == 6 * GB      # 1 of the 3 GB is droppable cache


def test_cgroup_v1():
    h = FakeHost(files={
        "/proc/self/cgroup": "5:cpu,cpuacct:/docker/abc\n3:memory:/docker/abc\n0::/\n",
        "/sys/fs/cgroup/cpu/cpu.cfs_quota_us": "200000", "/sys/fs/cgroup/cpu/cpu.cfs_period_us": "100000",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes": str(4 * GB),
        "/sys/fs/cgroup/memory/memory.usage_in_bytes": str(GB)})
    assert hw.cpus(h)["usable"] == 2
    assert hw.memory(h)["usable"] == 3 * GB


def test_cgroup_v1_without_limit():
    h = FakeHost(files={"/proc/self/cgroup": "3:memory:/\n5:cpu:/\n", "/sys/fs/cgroup/cpu/cpu.cfs_quota_us": "-1",
                        "/sys/fs/cgroup/cpu/cpu.cfs_period_us": "100000",
                        "/sys/fs/cgroup/memory/memory.limit_in_bytes": "9223372036854771712"})
    assert hw.cpus(h)["usable"] == 8 and hw.memory(h)["limits"] == {}


def test_slurm_limits():
    h = FakeHost(env={"SLURM_JOB_ID": "7", "SLURM_CPUS_ON_NODE": "4", "SLURM_MEM_PER_CPU": "2048"})
    assert hw.cpus(h)["usable"] == 4
    assert hw.memory(h)["usable"] == 8 * GB
    assert hw.cpus(FakeHost(env={"SLURM_CPUS_ON_NODE": "4"}))["usable"] == 8       # a left-over variable, no job


def test_windows():
    h = FakeHost("Windows", "AMD64", mem=(16 * GB, 9 * GB))
    assert hw.cpu_features(h)["avx2"] is True
    assert hw.memory(h) == {"total": 16 * GB, "usable": 9 * GB, "limits": {}}
    assert hw.cpus(h)["usable"] == 8


def test_mac():
    vm = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:   100000.\nPages active:  5.\n" \
         "Pages inactive:   200000.\n"

    def sysctl(cmd):
        return Result(0, str(32 * GB)) if "hw.memsize" in cmd else Result(0, "FPU AVX1.0 FMA\nBMI1 AVX2\n")
    h = FakeHost("Darwin", "x86_64", programs={"sysctl": sysctl, "vm_stat": Result(0, vm),
                                               "sw_vers": Result(0, "15.2\n")})
    assert hw.os_info(h)["name"] == "macOS 15.2"
    assert hw.cpu_features(h) == {"avx2": True, "fma": True, "avx512f": False}
    assert hw.memory(h) == {"total": 32 * GB, "usable": 300000 * 16384, "limits": {}}
    assert hw.other_gpus(FakeHost("Darwin", "arm64")) == ["apple"]
    assert hw.cpu_features(FakeHost("Darwin", "arm64"))["avx2"] is False


def test_nvidia():
    h = FakeHost(programs={"nvidia-smi": Result(0, SMI + "1, NVIDIA GH200, [N/A], [N/A], 580.95.05, 9.0\n")})
    n = hw.nvidia(h)
    assert n["driver"] == "580.95.05" and len(n["gpus"]) == 2
    assert n["gpus"][0]["memory_total_mb"] == 24564 and n["gpus"][0]["compute_capability"] == 8.9
    assert n["gpus"][1]["memory_total_mb"] is None
    broken = hw.nvidia(FakeHost(programs={"nvidia-smi": Result(9, "", "couldn't communicate with the NVIDIA driver")}))
    assert broken["gpus"] == [] and "driver" in broken["error"]


def test_nvidia_smi_outside_the_path():
    wsl = FakeHost(files={"/usr/lib/wsl/lib/nvidia-smi": ""})
    assert hw.nvidia_smi(wsl) == "/usr/lib/wsl/lib/nvidia-smi"


def test_other_cards():
    assert hw.other_gpus(FakeHost(files={"/sys/class/drm/card0/device/vendor": "0x1002\n"})) == ["amd"]
    assert hw.other_gpus(FakeHost(files={"/sys/class/drm/card0-DP-1/device/vendor": "0x1002\n"})) == []
    win = FakeHost("Windows", "AMD64", programs={"powershell": Result(0, "AMD Radeon RX 7900 XT\r\nIntel(R) UHD\r\n")})
    assert hw.other_gpus(win) == ["amd", "intel"]


@pytest.mark.parametrize("fake,state", [
    (FakeDocker(), "ok"),
    (FakeDocker(error="Cannot connect to the Docker daemon"), "stopped"),
    (FakeDocker(error="permission denied while trying to connect"), "denied"),
    (FakeDocker({"OSType": "windows"}), "windows")])
def test_docker_states(fake, state):
    assert hw.docker(FakeHost(programs={"docker": fake})).state == state
    assert hw.docker(FakeHost()).state == "missing"


def test_docker_that_does_not_answer():
    d = hw.docker(FakeHost(programs={"docker": Result(None, timed_out=True)}))
    assert d.state == "stopped" and "zaman" in d.detail


def test_docker_gpu_ways():
    def gpu(system="Linux", **info):
        return hw.docker(FakeHost(system, programs={"docker": FakeDocker(info)})).gpu
    assert gpu() is None
    assert gpu(Runtimes={"nvidia": {}, "runc": {}}) == "gpus"
    assert gpu(DiscoveredDevices=[{"Source": "cdi", "ID": "nvidia.com/gpu=all"}]) == "cdi"
    assert gpu("Windows", OperatingSystem="Docker Desktop") == "gpus"
    assert gpu("Darwin", OperatingSystem="Docker Desktop") is None


def test_utf16_output_of_wsl_exe():
    assert hw._decode("Ubuntu 2\r\n".encode("utf-16-le")) == "Ubuntu 2\r\n"
    assert hw._decode("çözücü".encode()) == "çözücü" and hw._decode(None) == ""


def test_missing_program_is_not_an_error():
    r = hw.Host().run(["rka-no-such-program"])
    assert r.code is None and not r.ok
    assert json.dumps(hw.cpus(hw.Host()))
