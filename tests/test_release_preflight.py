"""The login-node preflight, the node-topology probe and the install files it guards."""

from __future__ import annotations

import json
import os
import platform
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from experiments.release import check_env, preprocess, sweep

SLURM = Path(__file__).parents[1] / "experiments" / "release" / "slurm"
GIB = 2**30


@pytest.fixture
def release(tmp_path, monkeypatch):
    """A complete offline release tree with plenty of free disk, outside $HOME."""
    root, venv = tmp_path / "root", tmp_path / "venv"
    (root / "source").mkdir(parents=True)
    venv.mkdir()
    for name in ("sources.json", preprocess.TOKENIZER, preprocess.REFERENCE):
        (root / "source" / name).write_text("x")
    manifest = preprocess.encode_documents(
        [("0", "payload")], lambda text: list(text.encode()), root / "data",
        tokenizer="bytes", vocab=256, eos=256, shard_tokens=20,
    )
    (root / "data" / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RELEASE_ROOT", str(root))
    monkeypatch.setenv("RELEASE_VENV", str(venv))
    monkeypatch.setenv("EBROOTPYTORCH", str(Path(torch.__file__).parents[1]))    # the module route, torch provided by "the module"
    monkeypatch.delenv("RELEASE_CONTAINER", raising=False)
    monkeypatch.setattr(check_env, "QUOTA_TOOLS", ())
    monkeypatch.setattr(check_env.shutil, "disk_usage", lambda path: SimpleNamespace(free=10**15))
    scontrol = tmp_path / "slurm-bin" / "scontrol"    # Slurm's config at the MaxArraySize the arrays assume
    scontrol.parent.mkdir()
    scontrol.write_text(
        '#!/bin/bash\n[[ $* == "show config" ]] || exit 1\n'
        'printf "MaxArrayLength          = 9\\nMaxArraySize            = %s\\nMaxJobCount             = 10000\\n" "$STUB_MAX_ARRAY_SIZE"\n'
    )
    scontrol.chmod(0o755)
    monkeypatch.setenv("PATH", f"{scontrol.parent}:{os.environ['PATH']}")
    monkeypatch.setenv("STUB_MAX_ARRAY_SIZE", str(sweep.MAX_ARRAY_SIZE))
    return root


def _fails():
    return check_env.release_preflight("small")[1]


def _env_fails(gpu):
    return check_env.env_preflight(gpu=gpu)[1]


def test_preflight_passes_on_a_complete_tree(release):
    info, problems = check_env.release_preflight("small")
    assert problems == []
    assert info[0] == f"machine {platform.machine()}"
    assert any(line.startswith(f"torch {torch.__version__.split('+')[0]}") for line in info)


def test_preflight_flags_binaries_built_for_another_machine(release, monkeypatch):
    other = "aarch64" if platform.machine() == "x86_64" else "x86_64"
    monkeypatch.setattr(check_env.platform, "machine", lambda: other)
    problems = _fails()
    for name in ("torch", "numpy", "scipy", "highspy", "pyarrow", "tokenizers", "safetensors", "matplotlib"):
        assert any(p.startswith(f"{name}: ") and f"this host is {other}" in p for p in problems), name


def test_preflight_rejects_an_unknown_machine(release, monkeypatch):
    monkeypatch.setattr(check_env.platform, "machine", lambda: "riscv64")
    assert _fails() == ["unsupported machine riscv64"]


def test_preflight_flags_a_pip_torch_shadowing_the_module(release, monkeypatch):
    site_packages = Path(torch.__file__).parents[1]
    monkeypatch.setenv("RELEASE_VENV", str(site_packages))
    problems = _fails()
    assert any(p.startswith("torch is a pip copy inside RELEASE_VENV") for p in problems)
    assert any(p.startswith("numpy is a pip copy inside RELEASE_VENV") for p in problems)


def test_torch_must_come_from_the_provider_of_the_route(release, monkeypatch, tmp_path):
    torch_root = Path(torch.__file__).parents[1]
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    # module route: under $EBROOTPYTORCH passes (the fixture); anywhere else, or no module loaded, fails
    monkeypatch.setenv("EBROOTPYTORCH", str(elsewhere))
    assert any(p.startswith("torch comes from") and "EBROOTPYTORCH" in p for p in _fails())
    monkeypatch.delenv("EBROOTPYTORCH")
    assert any(p.startswith("EBROOTPYTORCH is not set") for p in _fails())
    # container route: under the container's prefix passes, a host or user-site copy fails
    monkeypatch.setenv("RELEASE_CONTAINER", "/containers/release.sif")
    monkeypatch.setattr(sys, "base_prefix", str(torch_root))
    assert _fails() == []
    monkeypatch.setattr(sys, "base_prefix", str(elsewhere))
    assert any(p.startswith("torch comes from") and "sys.base_prefix" in p for p in _fails())


def test_a_user_site_or_venv_torch_fails_whichever_route(release, monkeypatch, tmp_path):
    user_site = tmp_path / "home" / ".local" / "lib" / "python3" / "site-packages"
    venv = tmp_path / "venv"
    for copy in (user_site, venv / "lib" / "site-packages"):
        assert check_env._torch_origin_problem(copy / "torch" / "__init__.py") is not None    # module route: EBROOTPYTORCH is elsewhere
    monkeypatch.setenv("RELEASE_CONTAINER", "/containers/release.sif")
    monkeypatch.setattr(sys, "base_prefix", "/usr")
    for copy in (user_site, venv / "lib" / "site-packages"):
        assert check_env._torch_origin_problem(copy / "torch" / "__init__.py") is not None
    assert check_env._torch_origin_problem("/usr/local/lib/python3/dist-packages/torch/__init__.py") is None


def test_every_pinned_requirement_is_probed(release, monkeypatch, tmp_path):
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("scipy==1.0\npytest==8.0\n")    # pure Python: probed and versioned, but it ships no .so to check
    monkeypatch.setattr(check_env, "REQUIREMENTS", requirements)
    info, problems = check_env.release_preflight("small")
    assert problems == []
    assert [line.split()[0] for line in info[1:-1]] == ["torch", "numpy", "scipy", "pytest"]
    assert check_env._required_packages()[:2] == ("torch", "numpy")


def test_the_shipped_requirements_are_all_probed():
    pinned = {line.split("==")[0].replace("-", "_") for line in check_env.REQUIREMENTS.read_text().split()}
    assert pinned and pinned <= set(check_env._required_packages())


def test_preflight_requires_cuda_only_in_gpu_mode(release, monkeypatch):
    monkeypatch.setattr(check_env.torch.version, "cuda", None)
    assert _env_fails(gpu=False) == []
    assert any("built without CUDA" in p for p in _env_fails(gpu=True))
    monkeypatch.setattr(check_env.torch.version, "cuda", "12.8")
    monkeypatch.setattr(check_env.torch.cuda, "is_available", lambda: False)
    assert any("sees no GPU" in p for p in _env_fails(gpu=True))


def test_env_preflight_needs_no_release_data_or_disk(release, monkeypatch):
    """The P0.6 bundle runs pack.sbatch with neither the tokenized data nor the GPT-2 source."""
    shutil.rmtree(release / "source")
    shutil.rmtree(release / "data")
    monkeypatch.setattr(check_env.shutil, "disk_usage", lambda path: SimpleNamespace(free=0))
    info, problems = check_env.env_preflight(gpu=False)
    assert problems == [] and not any("GiB" in line for line in info)
    assert any("missing" in p for p in _fails())
    assert check_env.cli(["--preflight", "env"]) == 0


def test_gpu_preflight_reports_the_cores_and_fails_below_the_jobs_request(release, monkeypatch):
    monkeypatch.setattr(check_env.torch.version, "cuda", "12.8")
    monkeypatch.setattr(check_env.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(check_env.os, "sched_getaffinity", lambda pid: set(range(72)), raising=False)
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "72")
    info, problems = check_env.env_preflight(gpu=True)
    assert problems == [] and "72 cores in the affinity mask" in info
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "288")
    assert _env_fails(gpu=True) == ["affinity mask has 72 cores, the job asked for 288 per task"]


def test_the_cli_rejects_gpu_outside_the_env_preflight(capsys):
    with pytest.raises(SystemExit):
        check_env.cli(["--preflight", "release", "--gpu"])
    with pytest.raises(SystemExit):
        check_env.cli(["--gpu"])


def test_preflight_checks_the_release_directories(release, monkeypatch, tmp_path):
    monkeypatch.setenv("RELEASE_ROOT", str(tmp_path / "missing"))
    assert any("RELEASE_ROOT" in p and "not an existing writable directory" in p for p in _fails())
    monkeypatch.setenv("RELEASE_ROOT", "relative/root")
    assert any("RELEASE_ROOT=relative/root is not absolute" in p for p in _fails())
    monkeypatch.delenv("RELEASE_VENV")
    assert "RELEASE_VENV is not set" in _fails()
    home = tmp_path / "home"
    (home / "scratch").mkdir(parents=True)
    monkeypatch.setenv("RELEASE_VENV", str(home / "scratch"))
    assert any("RELEASE_VENV" in p and "is under $HOME" in p for p in _fails())


def test_preflight_fails_when_the_disk_is_too_small(release, monkeypatch):
    monkeypatch.setattr(check_env.shutil, "disk_usage", lambda path: SimpleNamespace(free=10 * GIB))
    problems = _fails()
    assert len(problems) == 1
    assert "10 GiB filesystem free space" in problems[0] and "quota not checked" in problems[0] and "in-flight checkpoints on 8 nodes" in problems[0]
    assert "tokens" not in problems[0]    # the shards already exist


def test_preflight_shows_the_quota_tool_output_next_to_the_estimate(release, monkeypatch, tmp_path):
    tool = tmp_path / "bin" / "jutil"
    tool.parent.mkdir()
    tool.write_text("#!/bin/bash\necho \"quota args: $*\"\n")
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tool.parent}:{os.environ['PATH']}")
    monkeypatch.setattr(check_env, "QUOTA_TOOLS", (("jutil", "user", "dataquota"),))
    info, problems = check_env.release_preflight("small")
    assert problems == []
    assert any("quota: `jutil user dataquota` exit 0:\nquota args: user dataquota" in line for line in info)
    assert not any("quota not checked" in line for line in info)


def test_preflight_fails_below_the_array_size_the_arrays_are_split_to(release, monkeypatch):
    monkeypatch.setenv("STUB_MAX_ARRAY_SIZE", str(sweep.MAX_ARRAY_SIZE - 1))
    assert _fails() == [
        f"Slurm's MaxArraySize {sweep.MAX_ARRAY_SIZE - 1} is below the {sweep.MAX_ARRAY_SIZE} the arrays are split to "
        "(sweep.MAX_ARRAY_SIZE)"
    ]
    monkeypatch.setenv("STUB_MAX_ARRAY_SIZE", str(sweep.MAX_ARRAY_SIZE + 1000))    # a larger limit fits the split arrays
    assert _fails() == []


def test_preflight_fails_when_slurm_names_no_array_size(release, monkeypatch):
    monkeypatch.setenv("STUB_MAX_ARRAY_SIZE", "")
    assert _fails() == ["cannot read Slurm's MaxArraySize: `scontrol show config` exit 0 names none"]
    monkeypatch.setenv("PATH", "/nonexistent")    # no scontrol (nor anything else: only this check's problem is read)
    (problem,) = [p for p in _fails() if "MaxArraySize" in p]
    assert problem.startswith("cannot read Slurm's MaxArraySize: `scontrol show config` failed (FileNotFoundError")


def test_preflight_counts_the_shards_while_the_data_is_missing(release, monkeypatch):
    (release / "data" / "manifest.json").unlink()
    monkeypatch.setattr(check_env.shutil, "disk_usage", lambda path: SimpleNamespace(free=10 * GIB))
    assert any("GiB tokens" in p and p.startswith("not enough disk") for p in _fails())


def test_storage_estimate_counts_only_the_checkpoints_of_runs_in_flight(monkeypatch):
    shapes = {"llama": [(512, 8), (1024, 8)], "deepseek": [(512, 2)]}
    params = {(512, 8): 100, (1024, 8): 300, (512, 2): 50}
    nodes = {(512, 8): 2, (1024, 8): 4, (512, 2): 1}
    monkeypatch.setattr(check_env, "STAGE_SHAPES", ("W",))
    monkeypatch.setattr(check_env, "_shape", lambda stage, arch, variant: shapes[arch])
    monkeypatch.setattr(check_env, "_estimate_params", lambda arch, width, depth: params[(width, depth)])
    monkeypatch.setattr(
        check_env, "base_config",
        lambda variant, stage, arch, arm, width, depth, lr, seed: {"nodes": nodes[(width, depth)], "tokens": width},
    )
    # 12 B per parameter in each of 3 live checkpoints, MAX_NODES // nodes runs at once: 4 x 100, 2 x 300, 8 x 50 parameters
    assert check_env.storage_estimate("small") == (36 * 600, 2 * 1024)


def test_preflight_requires_everything_offline_work_reads(release):
    (release / "source" / preprocess.REFERENCE).unlink()
    (release / "source" / preprocess.TOKENIZER).unlink()
    problems = _fails()
    assert len(problems) == 2
    assert any(p.startswith("missing") and p.split(";")[0].endswith(preprocess.REFERENCE) for p in problems)
    assert any(p.split(";")[0].endswith(preprocess.TOKENIZER) for p in problems)


def test_preflight_verifies_the_data_hashes(release):
    shard = next((release / "data").glob("*.bin"))
    content = bytearray(shard.read_bytes())
    content[-1] ^= 0x80
    shard.write_bytes(content)
    assert any(p.endswith("fails preprocess verify") for p in _fails())


def test_preflight_versions_a_module_build_without_dist_metadata(release, monkeypatch, capsys):
    real = check_env.metadata.version

    def version(name):
        if name in ("scipy", "highspy"):
            raise check_env.metadata.PackageNotFoundError(name)
        return real(name)

    monkeypatch.setattr(check_env.metadata, "version", version)
    import highspy
    import scipy
    monkeypatch.delattr(highspy, "__version__", raising=False)
    info, problems = check_env.release_preflight("small")
    assert any(line.startswith(f"scipy {scipy.__version__} from ") for line in info)
    assert problems == [f"highspy: no distribution metadata and no __version__ in {highspy.__file__}"]
    assert check_env.cli(["--preflight", "release"]) == 1
    assert capsys.readouterr().err.splitlines() == [f"PREFLIGHT FAIL: {problems[0]}"]


def test_preflight_command_exits_non_zero_with_one_line_per_problem(release, monkeypatch, capsys):
    assert check_env.cli(["--preflight", "release"]) == 0
    (release / "source" / preprocess.TOKENIZER).unlink()
    (release / "data" / "manifest.json").unlink()
    assert check_env.cli(["--preflight", "release"]) == 1
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 2 and all(line.startswith("PREFLIGHT FAIL: ") for line in lines)


def test_failed_preflight_stops_the_probe_and_clears_the_previous_artifact(release, monkeypatch):
    (release / "check_env.json").write_text("{}")
    monkeypatch.setattr(check_env, "env_preflight", lambda *, gpu: ([], ["torch is a CPU build"]))
    monkeypatch.setattr(check_env.dist, "init_process_group", lambda *args, **kw: pytest.fail("reached NCCL"))
    with pytest.raises(RuntimeError, match="torch is a CPU build"):
        check_env.main()
    assert not (release / "check_env.json").exists()


@pytest.mark.parametrize(
    ("allocated", "hosts", "ok"),
    [("2", ("a", "b"), True), ("4", ("a", "b", "c", "d"), True), ("2", ("a",), False), ("1", ("a",), False), ("4", ("a", "b"), False)],
)
def test_probe_ranks_cover_the_allocated_nodes(monkeypatch, allocated, hosts, ok):
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", allocated)
    versions = [{"host": host} for host in hosts for _ in range(4)]
    if ok:
        check_env._require_nodes(versions)
    else:
        with pytest.raises(RuntimeError, match="node topology probe failed"):
            check_env._require_nodes(versions)


def test_pip_installs_are_pinned_binary_only_and_cannot_replace_torch():
    pins = (SLURM / "requirements.txt").read_text().split()
    assert pins and all("==" in pin for pin in pins)
    assert not any(pin.startswith(("torch", "numpy")) for pin in pins)    # the module provides them
    setup = (SLURM / "setup_env.sh").read_text()
    assert "--only-binary :all: -c \"$constraints\" -r" in setup and "--no-deps" in setup
    assert setup.count("-m venv --clear --system-site-packages") == 2    # a rerun never mixes two Pythons in one venv
    definition = (SLURM / "release.def").read_text()
    assert "From: nvcr.io/nvidia/pytorch@sha256:" in definition
    assert "-c /tmp/constraints.txt -r /opt/requirements.txt" in definition
    assert "PIP_CONSTRAINT=" not in setup + definition    # would replace a constraint the base image sets
