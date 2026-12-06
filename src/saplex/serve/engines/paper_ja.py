"""The paper engine: our thinker and talker run by the authors' runtime (docs/spec/07-serving.md, "Engine interface").

`open` needs the authors' package `duplexaudio` (third_party/awaken, in its own environment), a GPU and the files
that the profile names. Their package, torch and moshi are imported inside the functions, so that the serving stack
imports without them. Their code is not changed: while their engine loads, `open` puts two things of ours in the
place of theirs.

- The talker: our candidate with the trained parts of the profile's `talker.ckpt`, in the place of their loader.
  Their `StreamingTalker` steps it behind the voice prompt of the profile, the prefix it was trained behind.
- The thinker runner: `half_duplex`, which samples under the content mask (`Mask`, design-plan 4.4).

Half-duplex. The thinker of stage 2 reads one stream: the system turn, the user's audio, the end of the user's turn,
then its own answer (docs/spec/04-thinker-training.md, "Layouts of one stream"). Their session gives the thinker a
frame of the user and takes a fed token every 80 ms. The runner reads the frames alone while the user speaks, the
tokens `TAIL` when the question has ended, and from then on its own fed tokens alone, until it writes the end of its
turn. A conversation is one question and one answer; after the answer the runner reads the frames again and says
nothing, so that every frame costs what a frame of the full-duplex engine costs. The question has ended when GAP
frames in a row are quiet after a frame with speech: the engine decides that on the level of the frames, the model
does not, and a pause of that length inside a question ends it too early.
"""

import gc
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from saplex.serve.engines.base import StepOut
from saplex.serve.relay import SPEECH_PEAK
from saplex.text import mask
from saplex.train.thinker_data import HEAD, TAIL

NAME = "saplex-ja"  # of the engine and of every conversation: the authors' seeds come from it and the seed of `start`
GAP = 12  # quiet frames that end the question: the longest wait before an answer in the training data (spec 03)
END = "<|im_end|>"  # what the thinker of stage 2 writes where the stream has SS
DRY = (2, GAP + 8)  # the conversation that `open` runs before the engine is ready: loud frames, then quiet ones
KINDS = {"pad": "none"}  # the kind of the authors' session that the engine interface names otherwise
CANON = {"c1": {}, "space": {}, "punct": []}  # no token is mapped: talker v0 reads the fed stream as it is (spec 05)
REPORT = ("frames", "cap_frames", "component_ms", "arm", "validate_violations", "talker_input_gate", "gate_error")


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


def half_duplex(base, tokens):
    """The thinker runner for a thinker of stage 2 (the module docstring), as a class on `base`, the authors'
    `ThinkerRunner`: that one loads the checkpoint and prefills the prompt. `tokens` are the bytes of the vocabulary.
    """
    import torch
    from duplexaudio.inference.thinker.state_machine import EventFeed, apply_state_machine

    class HalfDuplex(base):
        def load(self, ckpt):
            engine = super().load(ckpt)
            spec = engine.spec
            self._tail, (self._end,) = (engine.tok.encode(text, add_special_tokens=False) for text in (TAIL, END))
            self._mask = Mask(tokens, spec.sil_start_id, spec.pause_ids, spec.vocab, self.dev)
            self._apply = masked(apply_state_machine, self._mask)
            return engine

        def begin(self, name, seed):
            spec = self.spec
            steps = {token: count for count, token in enumerate(spec.pause_ids)}
            self._feed = EventFeed(
                spec.pad_id, spec.epad_id, steps, spec.sil_start_id, spec.sil_end_id, events_in_input=True
            )
            self._feed.silent = True  # the user speaks first
            self._hist, self._logits, self._asked = [], None, False
            self._mask.reset()
            return super().begin(name, seed)

        def answer(self):
            """The question has ended: the next step reads `TAIL`, and the answer starts with it."""
            self._asked = True

        def _read(self, token):
            """The thinker reads one token; returns the logits of what follows it."""
            model, row = self.eng.model, token - self.spec.pad_id
            if 0 <= row < len(model._pin):  # a control token has its trained row
                read = model._pin[row].to(model._dt).view(1, 1, -1)
            else:
                read = model.embed_tokens(torch.tensor([[token]], device=self.dev))
            return model.agent_head(self.eng._ct.step(read)).float()

        @torch.no_grad()
        def step(self, codes8):
            """One frame, as the authors' runner: the fed token, its kind and what was sampled."""
            spec, feed = self.spec, self._feed
            self.frames += 1
            if self._logits is None and self._asked:  # the question has ended: SE, where the thinker reads `TAIL`
                for token in self._tail:
                    self._logits = self._read(token)
                fed, kind = feed.commit(spec.sil_end_id)
                return fed, kind, fed
            if feed.silent:  # before the question has ended, and after the answer: the frame of the user alone
                frame = torch.as_tensor(codes8, dtype=torch.long, device=self.dev).view(1, 8)
                self.eng._ct.step(self.eng.model.codes_to_uemb(frame).view(1, 1, -1))
                fed, kind = (spec.sil_start_id, "ss") if self.frames == 1 else (spec.pad_id, "pad")
                return fed, kind, fed
            logits = self._logits.clone()
            logits[:, spec.sil_start_id] = logits[:, self._end]
            (fed,), (kind,), (sampled,) = self._apply(
                content_logits=logits,
                feeds=[feed],
                hist=[self._hist],
                spec=spec,
                generators=[self._g],
                **self.step_kwargs(False),
            )
            if not feed.silent:
                self._logits = self._read(fed)
            return fed, kind, sampled

    return HalfDuplex


class PaperJaEngine:
    """Our thinker of stage 2 and our talker, one question and its answer a conversation.

    `profile` is a profile of the authors' engine (`configs/serve/profile_ja.yaml`) that names the files of `pack`.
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
        thinker.ThinkerRunner = half_duplex(thinker.ThinkerRunner, self.tokens)
        try:
            self._engine.run(self._engine.load)
        finally:
            load.load_talker, engine.TALKER_TEXT_EMB, thinker.ThinkerRunner = theirs
        self.start(0)  # one conversation with every kind of step, before the engine is ready (decision 0020)
        for loud in [True] * DRY[0] + [False] * DRY[1]:
            self.step(np.full(self.frame_samples, 2 * SPEECH_PEAK * loud, np.float32))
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
        self._heard, self._quiet, self._open = False, 0, b""

    def step(self, pcm: np.ndarray) -> StepOut:
        n = self.frame_samples
        if pcm.shape != (n,):
            raise ValueError(f"expected a frame of {n} samples, got an array of shape {pcm.shape}")
        loud = bool(np.abs(pcm).max() > SPEECH_PEAK)
        self._heard, self._quiet = self._heard or loud, 0 if loud else self._quiet + 1
        if self._heard and self._quiet == GAP:
            self._engine.thinker.answer()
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

        self._finish("close")
        self._engine.gpu.shutdown()
        del self._engine
        gc.collect()
        torch.cuda.empty_cache()


def pack(folder, thinker, talker, prefix, persona, config) -> dict:
    """Write the files that a profile of the engine names below `folder`; returns the MD5 of each by its path there.

    `thinker` is the checkpoint of the thinker and `talker` are the checkpoints of the trainer for the talker, in
    the order of its phases: their trained parts become one file. `prefix` is the prefix of the agent's voice that
    the talker was trained behind (`saplex.train.talker_data`): its codes and its stream are the voice prompt.
    `persona` is the text of the system turn, and `config` the file with the settings of the talker.
    """
    import torch
    from safetensors.torch import save_file

    folder = Path(folder)
    for part in ("checkpoints/thinker", "checkpoints/talker", "data"):
        (folder / part).mkdir(parents=True)
    shutil.copyfile(thinker, folder / "checkpoints/thinker/model.pt")
    (folder / "checkpoints/thinker/persona_ja.txt").write_text(HEAD.format(persona), encoding="utf-8")
    named = {}
    for phase in talker:
        named |= torch.load(phase, weights_only=True, map_location="cpu")["named"]
    save_file(named, folder / "checkpoints/talker/model.safetensors")
    shutil.copyfile(config, folder / "data/talker_ja.yaml")
    np.save(folder / "data/vp_codes_ja.npy", np.asarray(prefix["codes"], np.int64))
    np.save(folder / "data/vp_text_ja.npy", np.asarray(prefix["fed"], np.int64))
    (folder / "data/talker_canon_ja.json").write_text(json.dumps(CANON), encoding="utf-8")
    files = sorted(path for path in folder.rglob("*") if path.is_file())
    return {str(path.relative_to(folder)): hashlib.md5(path.read_bytes()).hexdigest() for path in files}
