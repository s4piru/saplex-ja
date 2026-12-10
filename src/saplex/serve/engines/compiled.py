"""The compiler's cache of the paper engine, built offline (task M7-C7; docs/spec/07-serving.md, "Operating mode").

What `torch.compile` makes of the steps of the engine is the same at every cold start: the mouth's step, the
head's and the positions of text, and moshi's kernels. `save` writes what one process compiled as the portable
artifacts of torch (`torch.compiler.save_cache_artifacts`: the graphs of inductor with their Triton kernels), one
file under the name of its `key`. `load`, before an engine opens, gives torch the file of the engine's own key:
torch then finds its graphs in its cache, which is the folder of the process (`TORCHINDUCTOR_CACHE_DIR`), and
compiles none of them. Torch looks every graph up by its own key (the graph, its inputs, its sources, the device),
so a graph that the file has not is compiled as before.

Only the offline job calls `save` (`scripts/precompile.py`, which publishes the file when an engine that loaded it
says what the one that compiled said). A worker reads the file and never writes it.
"""

import hashlib
import json
import sys
from importlib import metadata
from pathlib import Path

ROOT = "/runs/compiled"  # on the volume of the runs: `<key>.bin`


def key(profile) -> str:
    """The name of the cache that an engine of the profile `profile` may load in this process: a hash of the
    Python and every package of the environment with its version, the CUDA of torch, the GPU, the sources of the
    authors' package and of this one (the steps that are compiled), and the settings and files of the profile
    (the authors' `realized_md5`: the pack, by the MD5 of its files). Anything else is another cache."""
    import duplexaudio
    import torch
    from duplexaudio.serving.realtime.profile import load_profile, realized_md5

    packages = sorted(f"{package.metadata['Name']}=={package.version}" for package in metadata.distributions())
    code = hashlib.sha256()
    for root in (Path(duplexaudio.__file__).parent, Path(__file__).parent):
        for file in sorted(root.rglob("*.py")):
            code.update(file.relative_to(root).as_posix().encode() + file.read_bytes())
    parts = {
        "python": sys.version,
        "packages": packages,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "code": code.hexdigest(),
        "profile": realized_md5(load_profile(Path(profile))),
    }
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


def load(profile, root=ROOT) -> tuple[bool, str]:
    """Give torch the cache of this process's key below `root`, before anything is compiled. Returns whether it
    did, and what happened, for the log of the cold start: without a file of that key, or with one that torch
    cannot read, the steps are compiled here as they were before there was a cache."""
    import torch

    name = key(profile)
    file = Path(root, f"{name}.bin")
    if file.exists() and torch.compiler.load_cache_artifacts(file.read_bytes()) is not None:
        return True, f"the compiler's cache {name} is loaded"
    return False, f"no compiler's cache {name}: the steps are compiled here"


def save(profile, root) -> Path:
    """Write what this process compiled as the cache of its key below `root`; returns the file. For the offline
    job, behind `open`. The file is whole or not there. RuntimeError if the process compiled nothing."""
    import torch

    file = Path(root, f"{key(profile)}.bin")
    made = torch.compiler.save_cache_artifacts()
    if made is None:
        raise RuntimeError("this process compiled nothing: there is no cache to write")
    file.parent.mkdir(parents=True, exist_ok=True)
    part = file.with_suffix(".part")
    part.write_bytes(made[0])
    part.replace(file)
    return file
