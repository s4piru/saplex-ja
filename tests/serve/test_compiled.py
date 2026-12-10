"""The compiler's cache of the paper engine (`saplex.serve.engines.compiled`), on the CPU: torch compiles a small
step, and the authors' loader reads the profiles of the repository. Run with `pytest -m upstream`."""

import re
import shutil
from pathlib import Path

import pytest

from saplex.serve.engines import compiled

ROOT = Path(__file__).resolve().parents[2]
NAME = "0123456789abcdef"
pytestmark = pytest.mark.upstream


@pytest.fixture
def torch(monkeypatch):
    monkeypatch.syspath_prepend(ROOT / "third_party" / "awaken" / "src")
    pytest.importorskip("yaml")  # the authors' loader of a profile
    return pytest.importorskip("torch")


@pytest.fixture
def process(torch, monkeypatch, tmp_path):
    """`process(name)` is a new process for the compiler: nothing compiled, nothing to save, an empty folder.
    It returns `graphs()`: how many graphs were compiled since, and how many were found in the cache."""
    from torch._dynamo.utils import counters
    from torch.compiler._cache import CacheArtifactManager

    def process(name):
        torch._dynamo.reset()
        counters.clear()
        CacheArtifactManager.clear()
        monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / name))
        return lambda: (counters["inductor"]["fxgraph_cache_miss"], counters["inductor"]["fxgraph_cache_hit"])

    yield process
    process("behind")


def test_the_key_names_the_environment_the_gpu_the_code_and_the_profile(torch, monkeypatch, tmp_path):
    live, measured = (ROOT / "configs" / "serve" / name for name in ("profile_ja_live.yaml", "profile_ja.yaml"))
    names = [compiled.key(live), compiled.key(measured)]
    assert re.fullmatch("[0-9a-f]{16}", names[0]) and compiled.key(str(live)) == names[0]
    ours = shutil.copytree(Path(compiled.__file__).parent, tmp_path / "engines")
    with (ours / "head.py").open("a") as file:
        file.write("WARM = 25\n")
    changes = [
        (compiled.metadata, "distributions", lambda: []),  # other packages
        (torch.version, "cuda", "99.9"),
        (torch.cuda, "is_available", lambda: True),  # a GPU, where the test has none
        (compiled, "__file__", str(ours / "compiled.py")),  # a step of ours that is compiled is another
    ]
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "NVIDIA H200")
    for owner, name, other in changes:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(owner, name, other)
            names.append(compiled.key(live))
    assert len(set(names)) == len(names)


def test_what_one_process_compiled_is_found_by_the_next_which_computes_the_same(torch, monkeypatch, tmp_path, process):
    monkeypatch.setattr(compiled, "key", lambda profile: NAME)
    layer = torch.nn.Linear(8, 8)

    def step(vector):
        return torch.tanh(layer(vector)) * 2

    graphs = process("first")
    assert compiled.load("profile", tmp_path) == (False, f"no compiler's cache {NAME}: the steps are compiled here")
    with pytest.raises(RuntimeError, match="compiled nothing"):
        compiled.save("profile", tmp_path)
    first = torch.compile(step)(torch.ones(1, 8))
    assert graphs() == (1, 0)
    assert compiled.save("profile", tmp_path / "root") == tmp_path / "root" / f"{NAME}.bin"
    assert [file.name for file in (tmp_path / "root").iterdir()] == [f"{NAME}.bin"]  # whole, and nothing beside it

    graphs = process("second")
    assert compiled.load("profile", tmp_path / "root") == (True, f"the compiler's cache {NAME} is loaded")
    second = torch.compile(step)(torch.ones(1, 8))
    assert graphs() == (0, 1)
    assert torch.equal(first, second)

    graphs = process("third")  # a file that torch cannot read is no cache: the step is compiled as before
    (tmp_path / "root" / f"{NAME}.bin").write_bytes(b"not a cache")
    missing = f"no compiler's cache {NAME}: the steps are compiled here"
    assert compiled.load("profile", tmp_path / "root") == (False, missing)
    assert torch.equal(torch.compile(step)(torch.ones(1, 8)), first) and graphs() == (1, 0)
