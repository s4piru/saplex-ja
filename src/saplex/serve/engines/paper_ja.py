"""The paper engine: our thinker and talker run by the authors' runtime (docs/spec/07-serving.md, "Engine interface").

`open` needs the authors' package `duplexaudio` (third_party/awaken, in its own environment), a GPU and the files
that the profile names. Their package, torch and moshi are imported inside the functions, so that the serving stack
imports without them. Their code is not changed: `open` puts two things of ours in the place of theirs.

- The talker: our candidate with the trained parts of the profile's `talker.ckpt`, in the place of their loader.
  Their `StreamingTalker` steps it behind the voice prompt of the profile, the prefix it was trained behind.
- The state machine of the thinker: theirs under the content mask (`Mask`, design-plan 4.4), for as long as the
  engine is open. Their runner and their thinker engine run as they are: the thinker is full-duplex (stage 3a or
  later), reads the user's frame and its own token at every frame and takes the floor by itself.
"""

import gc
import hashlib
import shutil
from pathlib import Path

import numpy as np

from saplex.serve.engines.base import StepOut
from saplex.text import mask

NAME = "saplex-ja"  # of the engine and of every conversation: the authors' seeds come from it and the seed of `start`
DRY = 25  # frames of the conversation that `open` runs before the engine is ready
KINDS = {"pad": "none"}  # the kind of the authors' session that the engine interface names otherwise
MOSHI = "llm-jp/llm-jp-moshi-v1"
QWEN = ("Qwen/Qwen3-Omni-30B-A3B-Instruct", "model-00001-of-00015.safetensors")  # the shard with the embedding table
# What `report` keeps of the authors' notes of a conversation; `floor` is the room tone under the user's channel.
REPORT = ("frames", "cap_frames", "component_ms", "arm", "floor", "validate_violations", "talker_input_gate")
REPORT += ("gate_error",)


class Mask:
    """The content mask of one conversation over the rows of the logits: `banned()` are the rows that may not be
    sampled next, and `push` tells it the word piece that was.

    `tokens` are the bytes of the ordinary tokens. A token is allowed if it fits the open character of the reply
    (`saplex.text.mask.fits`). The row `end`, which ends the turn, and the rows `pauses` are allowed between two
    characters, or when no token fits. Every other one of the `rows` is banned. The rows are worked out here, once
    for each open character, and kept on `device`.
    """

    def __init__(self, tokens, end, pauses, rows, device):
        import torch

        continuing = {token: data for token, data in tokens.items() if data and 0x80 <= data[0] <= 0xBF}
        self._tokens, self._rows = tokens, {}
        for tail in mask.OPEN:  # inside a character only a token that starts with a continuation byte can fit
            ids = mask.allowed_ids(continuing if tail else tokens, tail, end)
            banned = torch.ones(rows, dtype=torch.bool)
            banned[ids + (list(pauses) if end in ids else [])] = False
            self._rows[tail] = banned.to(device)
        self.reset()

    def reset(self):
        self._tail = b""

    def banned(self):
        return self._rows[self._tail]

    def push(self, token):
        self._tail = mask.split(self._tail + self._tokens[token])[1]


def masked(apply, content):
    """The authors' `apply_state_machine` under the content mask `content`, for one conversation: where the agent
    speaks and samples, the banned rows cannot be sampled, and a word piece that is sampled moves the mask on."""

    def under(*, content_logits, feeds, **rest):
        (feed,) = feeds
        if feed.sampling_now() and not feed.silent:
            content_logits = content_logits.masked_fill(content.banned(), float("-inf"))
        fed, kinds, sampled = apply(content_logits=content_logits, feeds=feeds, **rest)
        if kinds[0] == "content":
            content.push(sampled[0])
        return fed, kinds, sampled

    return under


def duplex(base, tokens):
    """The authors' `ThinkerRunner` (`base`) with their state machine under the content mask, as a class. `tokens`
    are the bytes of the vocabulary. From `load` on, the function `apply_state_machine` that their thinker engine
    calls is ours; `unmasked` is theirs, which `PaperJaEngine.close` puts back.
    """
    from duplexaudio.inference.thinker import engine

    class Duplex(base):
        def load(self, ckpt):
            loaded = super().load(ckpt)
            spec = loaded.spec
            self._mask = Mask(tokens, spec.sil_start_id, spec.pause_ids, spec.vocab, self.dev)
            self.unmasked = engine.apply_state_machine
            engine.apply_state_machine = masked(self.unmasked, self._mask)
            return loaded

        def begin(self, name, seed):
            self._mask.reset()
            return super().begin(name, seed)

    return Duplex


class PaperJaEngine:
    """Our full-duplex thinker and our talker in the authors' session.

    `profile` is a profile of the authors' engine that names the files of `pack`: `configs/serve/profile_ja.yaml`
    for the offline evaluations, `profile_ja_live.yaml`, with the room tone that their front end lays under the
    user's channel, for the worker.
    `base` has the files that our talker is built from: "moshi", the checkpoint of LLM-jp-Moshi-v1, and "qwen", the
    shard of Qwen3-Omni with the embedding table. `tokens` are the bytes of the thinker's ordinary tokens by id.
    Nothing of a conversation is written anywhere.
    """

    name = NAME
    frame_samples = 1920

    def __init__(self, profile, base, tokens, device="cuda"):
        self.profile, self.base, self.tokens, self._device = Path(profile), base, tokens, device
        self._session = None

    def open(self) -> None:
        from duplexaudio.inference.talker import load
        from duplexaudio.serving.realtime import engine, thinker
        from duplexaudio.serving.realtime.profile import load_profile

        profile = load_profile(self.profile)
        self._engine = engine.RealtimeEngine(profile, device=self._device)
        theirs = (load.load_talker, engine.TALKER_TEXT_EMB, thinker.ThinkerRunner)
        # Their loader asks for the file of its text table; our talker reads the table from the shard of Qwen.
        load.load_talker, engine.TALKER_TEXT_EMB = self._talker, profile.talker.ckpt
        thinker.ThinkerRunner = duplex(thinker.ThinkerRunner, self.tokens)
        try:
            self._engine.run(self._engine.load)
        finally:
            load.load_talker, engine.TALKER_TEXT_EMB, thinker.ThinkerRunner = theirs
        self.start(0)  # one conversation before the engine is ready: no first step is left (decision 0020)
        for _ in range(DRY):
            self.step(np.zeros(self.frame_samples, np.float32))
        self._finish("open")

    def _talker(self, ckpt, config, **_):
        """Our talker in the place of the authors' loader: the candidate that `config` names, built from the files
        of `base`, with the trained parts of `ckpt`, and its LoRA merged as it is served (spec 05)."""
        import torch
        import yaml
        from moshi.modules.lora import replace_lora_with_linear
        from safetensors.torch import load_file

        from saplex.model.talker_build import build_talker

        spec, device = self._engine.spec, str(self._engine.device)
        candidate = yaml.safe_load(Path(config).read_text(encoding="utf-8"))["candidate"]
        cfg = self.base | {"lm": {}, "control": range(spec.pad_id, spec.sil_end_id + 1), "device": device}
        lm, _ = build_talker(candidate, cfg)
        if unexpected := lm.load_state_dict(load_file(ckpt, device=device), strict=False).unexpected_keys:
            raise RuntimeError(f"{ckpt} has parameters that candidate {candidate} lacks: {unexpected[:5]}")
        if candidate == "D":
            with torch.no_grad():
                replace_lora_with_linear(lm.transformer)
        return lm.eval()

    def _finish(self, reason):
        """End the conversation, if there is one; returns what the authors' session noted of it."""
        session, self._session = self._session, None
        return self._engine.run(session.finalize, reason) if session else None

    def start(self, seed: int) -> None:
        """A new conversation: the authors' engine prefills the prompt again and resets both models and the codec."""
        self._finish("start")
        self._session = self._engine.run(self._engine.new_session, NAME, seed, record=False)
        self._open = b""

    def step(self, pcm: np.ndarray) -> StepOut:
        n = self.frame_samples
        if pcm.shape != (n,):
            raise ValueError(f"expected a frame of {n} samples, got an array of shape {pcm.shape}")
        out = self._engine.run(self._session.tick, pcm)
        token = out.fed if out.kind == "content" else None
        return StepOut(pcm=out.pcm.astype(np.float32) / 32768, token=token, kind=KINDS.get(out.kind, out.kind))

    def token_text(self, token: int) -> str:
        """The characters that a token of `step` completes, for display. A token may end inside a character, whose
        bytes then wait for the next token: call this for every token of a conversation, in their order."""
        text, self._open = mask.split(self._open + self.tokens[token])
        return text

    def report(self) -> dict:
        """Ends the conversation. Returns what the authors' session measured of it (the times of the parts of a
        step, the memory around the prefill, its checks of the fed stream) and the peaks of the allocator in bytes."""
        import torch

        meta = self._finish("report")
        peaks = {"allocated": torch.cuda.max_memory_allocated(), "reserved": torch.cuda.max_memory_reserved()}
        return {key: meta[key] for key in REPORT if key in meta} | peaks

    def close(self) -> None:
        import torch
        from duplexaudio.inference.thinker import engine

        self._finish("close")
        engine.apply_state_machine = self._engine.thinker.unmasked
        self._engine.gpu.shutdown()
        del self._engine
        gc.collect()
        torch.cuda.empty_cache()


def served(profile):
    """The engine of `profile` on the pinned models of the model volume, not yet open."""
    from saplex.cloud import japanese, volume

    base = {"moshi": volume.snapshot(MOSHI) / "model.safetensors", "qwen": volume.snapshot(QWEN[0]) / QWEN[1]}
    return PaperJaEngine(profile, base, japanese.vocabulary())


def pack(folder, thinker, talker, prefix, prompt, config, canon) -> dict:
    """Write the files that a profile of the engine names below `folder`; returns the MD5 of each by its path there.

    `thinker` is the checkpoint of the thinker and `talker` are the checkpoints of the trainer for the talker, in
    the order of its phases: their trained parts become one file. `prefix` is the prefix of the agent's voice that
    the talker was trained behind (`saplex.train.talker_data`): its codes and its stream are the voice prompt.
    `prompt` is what the thinker reads before the first frame, the system turn with the persona as it was trained
    (`saplex.train.thinker_data.PERSONA`), `config` the file with the settings of the talker and `canon` the table
    of its canonicalizer (`data/talker_canon_ja.json`, `saplex.text.canon`).
    """
    import torch
    from safetensors.torch import save_file

    folder = Path(folder)
    for part in ("checkpoints/thinker", "checkpoints/talker", "data"):
        (folder / part).mkdir(parents=True)
    shutil.copyfile(thinker, folder / "checkpoints/thinker/model.pt")
    (folder / "checkpoints/thinker/persona_ja.txt").write_text(prompt, encoding="utf-8")
    named = {}
    for phase in talker:
        named |= torch.load(phase, weights_only=True, map_location="cpu")["named"]
    save_file(named, folder / "checkpoints/talker/model.safetensors")
    shutil.copyfile(config, folder / "data/talker_ja.yaml")
    np.save(folder / "data/vp_codes_ja.npy", np.asarray(prefix["codes"], np.int64))
    np.save(folder / "data/vp_text_ja.npy", np.asarray(prefix["fed"], np.int64))
    shutil.copyfile(canon, folder / "data/talker_canon_ja.json")
    files = sorted(path for path in folder.rglob("*") if path.is_file())
    return {str(path.relative_to(folder)): hashlib.md5(path.read_bytes()).hexdigest() for path in files}
