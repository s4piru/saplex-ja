"""The paper engine: our thinker and talker run by the authors' runtime (docs/spec/07-serving.md, "Engine interface").

`open` needs the authors' package `duplexaudio` (third_party/awaken, in its own environment), a GPU and the files
that the profile names. Their package, torch and moshi are imported inside the functions, so that the serving stack
imports without them. Their code is not changed: `open` puts things of ours in the place of theirs.

- The talker: our candidate with the trained parts of the profile's `talker.ckpt`, in the place of their loader.
  Their `StreamingTalker` steps it behind the voice prompt of the profile, the prefix it was trained behind.
- The state machine of the thinker: theirs under the content mask (`Mask`, design-plan 4.4), for as long as the
  engine is open. The thinker is full-duplex (stage 3a or later): it reads the user's frame and its own token at
  every frame and takes the floor by itself.
- The step: the tick of their session, the step of their runner and the state machine are ours, with the same
  outputs for less work of the host (`saplex.serve.engines.paper_step`); their codec and their talker step as
  they are.
- The head, if the engine is given one: the thinker without its LoRA beside the mouth, which writes the answers
  that the mouth delegates (`saplex.serve.engines.head`). Without one, nothing here is different. `head_pack`
  writes the file of the thinker with a head LoRA (spec 04, "The head LoRA") that the engine's `head_pack` names.
- The ear, if the thinker of the profile has the streaming ear (`ear.*` in its file, which `pack` writes): the
  student in the place of their encoder of the user's audio (`paper_step.Hearing`). A thinker with the audio
  adapter hears through their Mimi encoder, as before.
"""

import copy
import gc
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np

from saplex.serve import recordings
from saplex.serve.engines import head as heads
from saplex.serve.engines import paper_step, script, weights
from saplex.serve.engines.base import StepOut
from saplex.serve.relay import MIC_PEAK
from saplex.text import mask

NAME = "saplex-ja"  # of the engine and of every conversation: the authors' seeds come from it and the seed of `start`
DRY = 25  # frames of the conversation that `open` runs before the engine is ready
PARTS = ("tick", "machine", "step")  # of a step, those of `saplex.serve.engines.paper_step`: ours unless `tune` says
BARE = "bare"  # for `start`: the trained parts of the profile's thinker without their LoRA
DENSE = ("pin", "pout", "proj.weight")  # what a head LoRA leaves as its pack has it, whatever the ear (`head_pack`)
KINDS = {"pad": "none"}  # the kind of the authors' session that the engine interface names otherwise
MOSHI = "llm-jp/llm-jp-moshi-v1"
QWEN = ("Qwen/Qwen3-Omni-30B-A3B-Instruct", "model-00001-of-00015.safetensors")  # the shard with the embedding table
# What `report` keeps of the authors' notes of a conversation; `floor` is the room tone under the user's channel.
REPORT = ("frames", "cap_frames", "component_ms", "arm", "floor", "validate_violations", "talker_input_gate")
REPORT += ("gate_error",)
EAR = "ear."  # before the name of a weight of the streaming ear in the file of a thinker
# What `PaperJaEngine.frames` has of a frame: the kind and the sampled token of the authors' session, whether the
# agent was silent before the frame, and the logits of SS, SE and PAD and the best pause token with its logit, as
# the thinker gave them. The first frame of a conversation, a forced SS, has no logits. `ended` is 1 where the ear
# heard a turn of the user end (`Ear.due`): where the nudge acts, or would act if its bias were not 0.
FRAME = ("kind", "token", "silent", "ss", "se", "pad", "pause", "pause_logit", "ended")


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
        self._end, self._asking, self._only = end, {}, {}
        self.reset()

    on = True  # off for a comparison (`PaperJaEngine.tune`): then nothing is banned
    asks = False  # the mouth may delegate now: with a head, the first word piece of a turn (`PaperJaEngine.step`)
    must = False  # and may sample nothing else where it may: the safety net (`script.must`)
    row = None  # the row of `delegate`
    lean = 0.0  # what the logit of that row gains where the mouth may delegate (`PaperJaEngine.tune`)

    def reset(self):
        self._tail = b""

    def delegate(self, row) -> None:
        """The row `row`, a token without bytes with which the mouth asks its head for the answer, is allowed
        where the turn may end, while the mouth `asks` alone. For the engine once its head is built: until
        then it is the engine without a head to the last tensor (one more on the device before the thinker is
        compiled, and the mouth sampled other tokens: runs M7-D1/20261209T162705Z and 20261209T165915Z)."""
        self.row = row
        for tail, banned in self._rows.items():
            if not banned[self._end]:
                self._asking[tail] = banned.clone()
                self._asking[tail][row] = False
                self._only[tail] = ~banned.new_zeros(banned.shape)
                self._only[tail][row] = False

    def banned(self):
        if self.asks and self._tail in self._asking:
            return (self._only if self.must else self._asking)[self._tail]
        return self._rows[self._tail]

    def leans(self) -> bool:
        """Whether the row of `delegate` gains `lean` now."""
        return bool(self.asks and self.lean and self._tail in self._asking)

    def push(self, token):
        self._tail = mask.split(self._tail + self._tokens.get(token, b""))[1]


class Ear:
    """Whether the user has just ended a turn, by the level of the microphone alone: `loud` is set for every frame
    of the user (`PaperJaEngine.step`), and `ended` is asked once a frame. A turn is HEARD loud frames or more
    while the agent is silent; it has just ended from AFTER to UNTIL quiet frames behind its last loud one. What
    the microphone hears while the agent speaks is no turn: it may be the agent's own voice. `due` is what `ended`
    said in the frame that is stepped (`nudged`), whatever the bias."""

    HEARD, AFTER, UNTIL = 6, 8, 25  # frames: about 0.5 s of speech, then 0.64 s to 2 s of quiet
    # What the logit of SE gains then; 0 is off, as served since decision 0160 (4.0 was decision 0072's nudge).
    bias = 0.0
    loud = due = False

    def reset(self):
        self._spoken = self._quiet = 0

    def ended(self, silent) -> bool:
        if not silent:
            self._spoken = self._quiet = 0
        elif self.loud:
            self._spoken, self._quiet = self._spoken + 1, 0
        else:
            self._quiet += 1
            if self._quiet > self.UNTIL:
                self._spoken = 0
        return self._spoken >= self.HEARD and self.AFTER <= self._quiet <= self.UNTIL


def nudged(apply, ear):
    """The state machine `apply` with the bias of `ear` on SE in the frames in which the user has just ended a
    turn and the agent is silent: the thinker then needs less to take the floor (docs/reports/M6-06-turns.md)."""

    def under(*, feeds, se_bias=None, **rest):
        ear.due = ear.ended(feeds[0].silent)
        if ear.due and ear.bias:
            se_bias = [(se_bias[0] if se_bias else 0.0) + ear.bias]
        return apply(feeds=feeds, se_bias=se_bias, **rest)

    return under


def masked(apply, content):
    """The authors' `apply_state_machine` under the content mask `content`, for one conversation: where the agent
    speaks and samples, the banned rows cannot be sampled, and a word piece that is sampled moves the mask on.
    Where the mouth may delegate, the row of that token gains the mask's `lean`; the token is no word piece of
    what the mouth says, so it does not stay in the history that the repetition rules read."""

    def under(*, content_logits, feeds, hist, **rest):
        (feed,) = feeds
        if content.on and feed.sampling_now() and not feed.silent:
            content_logits = content_logits.masked_fill(content.banned(), float("-inf"))
            if content.leans():
                content_logits[0, content.row] += content.lean
        fed, kinds, sampled = apply(content_logits=content_logits, feeds=feeds, hist=hist, **rest)
        if content.on and kinds[0] == "content":
            content.push(sampled[0])
            if sampled[0] == content.row:
                hist[0].pop()
        return fed, kinds, sampled

    return under


def watched(apply, seen, rows):
    """The state machine `apply` with a note of every frame in the list `seen`, which holds the last frame alone:
    whether the agent was silent before it, then the logits of SS, SE and PAD, the best pause token and its logit,
    before any mask or bias. `rows` are SS, SE, PAD and the pause tokens, as a tensor beside the logits."""

    def under(*, content_logits, feeds, **rest):
        ss, se, pad, *pauses = content_logits[0, rows].tolist()
        best = max(range(len(pauses)), key=pauses.__getitem__)
        seen[:] = [feeds[0].silent, ss, se, pad, int(rows[3 + best]), pauses[best]]
        return apply(content_logits=content_logits, feeds=feeds, **rest)

    return under


def duplex(base, tokens, seen=None):
    """The authors' `ThinkerRunner` (`base`) with the state machine under the content mask, as a class. `tokens`
    are the bytes of the vocabulary. From `load` on, the function `apply_state_machine` that their thinker engine
    calls is ours; `unmasked` is theirs, which `PaperJaEngine.close` puts back, and `content` is the mask. With a
    list `seen` every frame is noted there (`watched`). `ours` are the parts of PARTS that are ours: without
    "machine" the state machine is theirs under `masked` and `nudged`, without "step" the step is theirs.
    """
    from duplexaudio.inference.thinker import engine

    class Duplex(base):
        ours = PARTS

        def load(self, ckpt):
            import torch

            with weights.straight(self.dev):  # the thinker of Qwen3-Omni is read to the device
                loaded = super().load(ckpt)
            spec = loaded.spec
            self.content = Mask(tokens, spec.sil_start_id, spec.pause_ids, spec.vocab, self.dev)
            self.unmasked, self.ear = engine.apply_state_machine, Ear()
            machines = [nudged(masked(self.unmasked, self.content), self.ear)]
            machines.append(paper_step.machine(self.content, self.ear, spec, self.dev))
            if seen is not None:
                rows = torch.tensor([spec.sil_start_id, spec.sil_end_id, spec.pad_id, *spec.pause_ids], device=self.dev)
                machines = [watched(apply, seen, rows) for apply in machines]
            engine.apply_state_machine = lambda **given: machines["machine" in self.ours](**given)
            return loaded

        def step(self, codes):
            return paper_step.think(self, codes) if "step" in self.ours and self.eng._ct else super().step(codes)

        def begin(self, name, seed):
            self.content.reset()
            self.ear.reset()
            return super().begin(name, seed)

    return Duplex


class PaperJaEngine:
    """Our full-duplex thinker and our talker in the authors' session.

    `profile` is a profile of the authors' engine that names the files of `pack`: `configs/serve/profile_ja.yaml`
    for the offline evaluations, `profile_ja_live.yaml`, with the room tone that their front end lays under the
    user's channel, for the worker.
    `base` has the files that our talker is built from: "moshi", the checkpoint of LLM-jp-Moshi-v1, and "qwen", the
    shard of Qwen3-Omni with the embedding table. `tokens` are the bytes of the thinker's ordinary tokens by id.
    With `watch`, `frames` has a row of FRAME for every step of the conversation.
    Nothing of a conversation is written anywhere, unless `record` names a folder: then every conversation behind
    `open` leaves a folder there (`saplex.serve.recordings.folder`) with what the authors' session records, of
    which `stereo.wav` has the user's channel as the encoder heard it, room tone included, on the left and the
    agent on the right, and with `frames.json`, the frame log (`watch`). Only a worker whose deployment is closed
    is given one (`saplex.serve.paper_worker`).
    With `head`, the system message of the head, `beside` is the head beside the mouth
    (`saplex.serve.engines.head.Beside`) once it is built (`open`, `build`; None until then): the mouth may
    delegate (`script.DELEGATE`, which is no token of `step`) with the first word piece of a turn of its own, once
    in a turn of the user, the head hears every frame of the user, and `rest` gives it the time between two steps.
    `fed` has every position of text that the mouth was fed in the conversation, with the number of the frame it
    stands before.
    `hearing` is the streaming ear of a thinker that has one (`paper_step.Hearing`), else None. What it keeps of
    the user's audio is emptied when a conversation ends and when one starts.
    """

    name = NAME
    frame_samples = 1920
    # The trained parts of the thinker with the head LoRA (`start`), set by the worker that offers the visitor the
    # head (`saplex.serve.paper_worker`); `open` reads it and refuses one that `start` would, or that differs
    # from the profile's thinker in more than its LoRA. None: the engine offers no choice.
    head_pack = None
    # Whether their loader hashes the files of the profile in `open` (their MD5 pass). The worker leaves it to the
    # offline job that built the compiler's cache of its key, whose start hashed the same files (decision 0137).
    verify = True

    def __init__(self, profile, base, tokens, device="cuda", watch=False, record=None, head=None):
        self.profile, self.base, self.tokens, self._device = Path(profile), base, tokens, device
        self.record = None  # set behind the conversation of `open`, which is not kept
        self._record = record
        self._persona, self.beside, self._headed = head, None, False  # `_headed`: this conversation has the head
        self._build = self._merge = None  # what is left to build of the head (`build`); what renews its positions
        self.net = False  # the safety net is on (`tune`)
        self.hearing = None
        self._session, self._seen = None, [] if watch else None
        self._deltas, self._sets = None, {}  # the trained parts of the thinker that are in place; those read so far

    def open(self, later=False) -> None:
        """Load and warm the engine. With a head, its pack is read and checked here, and the head is built
        here too, unless `later`: then `open` ends once the head and its positions of text are built, and
        `build` does the rest, its turns of noise, a piece at a time. A conversation before the last piece runs
        with the head off, whatever `start` is asked."""
        from duplexaudio.inference.talker import load
        from duplexaudio.serving.realtime import codec, engine, thinker
        from duplexaudio.serving.realtime.profile import load_profile

        profile = self._loaded = load_profile(self.profile)
        self._engine = engine.RealtimeEngine(profile, device=self._device, verify_md5=self.verify)
        theirs = (load.load_talker, engine.TALKER_TEXT_EMB, thinker.ThinkerRunner, codec.StreamingEncoder)
        # Their loader asks for the file of its text table; our talker reads the table from the shard of Qwen.
        load.load_talker, engine.TALKER_TEXT_EMB = self._talker, profile.talker.ckpt
        thinker.ThinkerRunner = duplex(thinker.ThinkerRunner, self.tokens, self._seen)
        codec.StreamingEncoder = lambda device, **settings: self._encoder(theirs[3](device, **settings))
        try:
            self._engine.run(self._engine.load)
        finally:
            load.load_talker, engine.TALKER_TEXT_EMB, thinker.ThinkerRunner, codec.StreamingEncoder = theirs
        self.start(0)  # one conversation before the engine is ready: no first step is left (decision 0020)
        for _ in range(DRY):
            self.step(np.zeros(self.frame_samples, np.float32))
        self._finish("open")
        if self._persona is not None:
            self._build = self._head()
            self._engine.run(next, self._build)  # the head and its positions of text
            if self.head_pack is not None:  # read and checked here, not in a visitor's conversation
                import torch

                self._engine.run(self._swap, self.head_pack)
                self._engine.run(self._swap, None)  # the start pack is in place again
                parts, ours = self._sets[self.head_pack], self._sets[None]
                if any(not torch.equal(part, ours[key]) for key, part in parts.items() if not key.startswith("lora.")):
                    raise ValueError(f"{self.head_pack}: not a head LoRA of the profile's thinker")
            while not later and self.build():
                pass
        self.record = self._record

    def _head(self):
        """The head beside the open mouth, a piece at a time on the thread of the GPU (`head.beside`), as a
        generator: from the first piece on its positions of text are renewed with every swap, and behind the
        last it is `beside` and the mouth may delegate. The talker reads PAD for the token that delegates: the
        table of a pack that was written before the token has no row for it (`data/talker_canon_ja.json`), and
        gets it here."""
        pieces = heads.beside(self, self._persona)
        self._merge = next(pieces)
        yield
        self.beside = yield from pieces
        self._engine.thinker.content.delegate(script.DELEGATE)
        self._engine.canon_table["c1"].setdefault(script.DELEGATE, ("PAD", self._engine.spec.pad_id))

    def build(self) -> bool:
        """The next piece of the head that `open(later=True)` left, on the thread of the GPU: a turn of its noise,
        at most 0.5 s on the H200; behind the last one the head is beside the mouth from the next conversation
        on. Returns whether a piece is left. Call it between two conversations, never during one."""
        if self.beside is None and self._build is not None:
            self._engine.run(next, self._build, None)
        return self.beside is None and self._build is not None

    def _encoder(self, theirs):
        """What hears the user in the place of the authors' encoder `theirs`, once the thinker is loaded: `theirs`
        for a thinker with the audio adapter. For one with the streaming ear, `hearing`: a copy of the thinker's
        own audio encoder with the weights `ear.*` of the profile's file, beside the encoder itself, which stays
        as it is (the head hears through it)."""
        import torch

        file = torch.load(self._loaded.thinker.ckpt, map_location="cpu", mmap=True)
        weights = {key[len(EAR) :]: part for key, part in file.items() if key.startswith(EAR)}
        if not weights:
            return theirs
        from transformers import WhisperFeatureExtractor

        from saplex.cloud import japanese, volume

        extractor = WhisperFeatureExtractor.from_pretrained(japanese.REPO, revision=volume.MODELS[japanese.REPO])
        student = copy.deepcopy(self._engine.thinker.eng.model._lm.audio_tower)
        student.load_state_dict(weights)
        filters = torch.from_numpy(extractor.mel_filters).float().to(self._engine.device)
        self.hearing = paper_step.Hearing(student, filters, theirs.mimi)
        return self.hearing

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
        """End the conversation, if there is one; returns what the authors' session noted of it. A session that
        records writes its files here, and the frame log goes beside them."""
        gc.enable()
        session, self._session = self._session, None
        if self._headed:
            self._engine.run(self.beside.start, 0)  # no frame of the user waits for the head behind a conversation
            self._headed = False
        if session is None:
            return None
        if self.hearing is not None:
            self._engine.run(self.hearing.reset)  # the ear keeps nothing of the user's audio behind a conversation
        meta = self._engine.run(session.finalize, reason)
        if session.rec_dir is not None:
            log = {"columns": FRAME, "frames": self.frames}
            Path(session.rec_dir, "frames.json").write_text(json.dumps(log), encoding="utf-8")
        return meta

    def end(self) -> dict:
        """The conversation is over (`saplex.serve.relay`): a recording is written now, not at the next `start`.
        Returns `floor` for the log, the level of the room tone of the conversation in dBFS (None: none is laid),
        and in a conversation with the head how often the mouth delegated and how many scripts it was fed, of
        which how many were confirmed."""
        floor = self._session.floor.level_db if self._session else None
        fed = [token for _, token in self.fed]
        head = {"delegated": self.delegated, "scripts": fed.count(script.SCRIPT)} if self._headed else {}
        head |= {"confirmed": fed.count(script.CONFIRMED)} if head else {}
        self._finish("end")
        return {"floor": floor} | head

    def tune(
        self, floor=True, mask=True, nudge=Ear.bias, after=Ear.AFTER, ours=PARTS, delegate=0.0, net=False, **decode
    ) -> None:
        """For a comparison, from the next conversation on: the profile as it was loaded, without its room tone
        (`floor` False), without the content mask (`mask` False), with another bias `nudge` on SE where the user
        has just ended a turn, or `after` other quiet frames behind it (`Ear`), with the authors' code for the
        parts of the step that `ours` leaves out (PARTS), with other values of its decoding (`se_bias=2.0`). The
        authors' engine reads these for every conversation, so one open engine measures them all. ValueError for
        the authors' tick or step with the streaming ear: they read Mimi's codes.

        For a conversation with the head: `delegate` is what the logit of the token that delegates gains where
        the mouth may delegate, and with `net` the safety net is on: the mouth may sample nothing else there
        while the head's script of the turn has a number, a time or a name (`script.must`)."""
        from duplexaudio.serving.realtime.profile import with_overrides

        if self.hearing is not None and not {"tick", "step"} <= set(ours):
            raise ValueError(f"the streaming ear needs our tick and our step, not {ours}")
        changes = {"thinker.decode": self._loaded.thinker.decode | decode}
        changes |= {} if floor else {"frontend.floor_bands": []}
        self._engine.prof = with_overrides(self._loaded, **changes)
        self._engine.thinker.p, self._engine.thinker.content.on = self._engine.prof.thinker, mask
        self._engine.thinker.ear.bias, self._engine.thinker.ear.AFTER = nudge, after
        self._engine.thinker.ours = ours
        self._engine.thinker.content.lean, self.net = delegate, net

    def _swap(self, deltas):
        """Copy the trained parts `deltas` of a thinker over those in place (`start`), on the thread of the GPU.
        A set is read once and stays on the device; the one of the profile is read with the first other one.
        With the streaming ear a set has the weights `ear.*` of the whole ear (`folded`), copied in place too.
        ValueError, and nothing is copied or kept, for a set of the other ear or of another one."""
        import torch

        for name in (None, deltas):
            if name not in self._sets and name != BARE:
                file = self._loaded.thinker.ckpt if name is None else name
                self._sets[name] = torch.load(file, map_location=self._engine.device)
        if deltas == BARE and BARE not in self._sets:
            parts = self._sets[None].items()
            self._sets[BARE] = {key: torch.zeros_like(part) if key.startswith("lora.") else part for key, part in parts}
        ears = {key[len(EAR) :]: part for key, part in self._sets[deltas].items() if key.startswith(EAR)}
        own = self.hearing.encoder.state_dict() if self.hearing else {}
        try:
            if {key: part.shape for key, part in ears.items()} != {key: part.shape for key, part in own.items()}:
                raise ValueError(f"{deltas or 'the profile'}: not the trained parts of a thinker with this ear")
            self._engine.thinker.eng.swap_deltas(self._sets[deltas])
        except ValueError:
            del self._sets[deltas]  # a refused set does not stay on the device
            raise
        if ears:
            self.hearing.encoder.load_state_dict(ears)
        self._deltas = deltas
        if self._merge is not None:
            self._merge()  # the positions of text of the head have the LoRA in their weights

    def start(self, seed: int, deltas=None, head=True) -> None:
        """A new conversation: the authors' engine prefills the prompt again and resets both models and the codec.
        An engine with a head holds it with the head unless `head` is False: then the mouth cannot delegate and
        is fed nothing, as in an engine without one. With the head and a `head_pack`, `deltas` None is the head pack:
        the visitor's head on; head off is the profile's thinker, the start pack, alone. With the head, the mouth
        may delegate with the first word piece of a turn of its own, in a turn of the user that it has not
        delegated yet, and while the head has not failed. Before the head is built (`build`) there is no head: the
        head on is the head off.

        `deltas` are the trained parts of the thinker that it runs on: None, those of the profile; BARE, those
        without their LoRA, the attention of the base model; or the file of another checkpoint of the trainer, with
        a LoRA of the same modules and of no higher rank, and with the same ear: for the streaming ear the file
        of a thinker as `pack` writes it. Others than those of the conversation before are copied
        in place first (the authors' `swap_deltas`): the base weights and the compiled graph stay as they are.
        The garbage collector rests until the conversation ends."""
        self._finish("start")
        if head and deltas is None and self.beside is not None:
            deltas = self.head_pack
        if deltas != self._deltas:
            try:
                self._engine.run(self._swap, deltas)
            except Exception:
                self._deltas = object()  # no set: one may be copied in part, so the next start copies its own whole
                raise
        kept = Path(self.record, recordings.folder(time.time(), seed)) if self.record else None
        new = self._engine.new_session
        self._session = self._engine.run(new, NAME, seed, record=kept is not None, rec_dir=kept)
        self._open, self.frames, self.delegated = b"", [], 0
        if self.beside is not None:
            thinker = self._engine.thinker
            self._headed = thinker.content.asks = bool(head)
            thinker.content.must = False
            # The cache of the thinker has room for the prompt, the frames of the conversation and two spare.
            room = thinker.p.max_cache_len - thinker.prompt_len - 2 - self._session.cap_frames
            self._engine.run(self.beside.start, room)
        if self._seen is not None:
            del self._seen[:]
        gc.disable()

    def step(self, pcm: np.ndarray) -> StepOut:
        n = self.frame_samples
        if pcm.shape != (n,):
            raise ValueError(f"expected a frame of {n} samples, got an array of shape {pcm.shape}")
        session, thinker = self._session, self._engine.thinker
        ear = thinker.ear
        ear.loud, ear.due = bool(np.abs(pcm).max() > MIC_PEAK), False
        if self._headed:
            self.beside.hear(pcm, ear.loud)
            alive = not self.beside.dead  # a head that failed writes no script: no delegation, no net
            thinker.content.asks = thinker.content.asks and alive
            thinker.content.must = alive and self.net and script.must(self.beside.turn, self._written())
        out = self._engine.run(*(paper_step.tick, session) if "tick" in thinker.ours else (session.tick,), pcm)
        if self._seen is not None:
            seen = self._seen or [True, None, None, None, None, None]
            self.frames.append([out.kind, out.sampled, *seen, int(ear.due)])
        token = out.fed if out.kind == "content" else None
        if self._headed and out.kind == "se":  # a new turn of the mouth: it may delegate, once in a turn of the user
            thinker.content.asks = alive and not script.delegated(self.beside.turn)
        if self._headed and token is not None:  # with the first word piece of its turn, or not in that turn
            thinker.content.asks = False
        if self._headed and token == script.DELEGATE:
            self.beside.asked, token = True, None
            self.delegated += 1
        return StepOut(pcm=out.pcm.astype(np.float32) / 32768, token=token, kind=KINDS.get(out.kind, out.kind))

    def _written(self) -> str:
        """What the head has written of its script so far, as text."""
        return b"".join(self.tokens.get(token, b"") for token in self.beside.head.written).decode(errors="ignore")

    @property
    def fed(self) -> list:
        """Every position of text of the conversation, (the frame it stands before, the token); none without
        the head."""
        return list(self.beside.fed) if self._headed else []

    def rest(self, seconds: float) -> None:
        """The next step is due in `seconds`: until then the head works, on the thread of the GPU."""
        if self._headed and (self.beside.jobs or self.beside.turn.asked):
            self._engine.run(self.beside.work, time.perf_counter() + seconds)

    def token_text(self, token: int) -> str:
        """The characters that a token of `step` completes, for display. A token may end inside a character, whose
        bytes then wait for the next token: call this for every token of a conversation, in their order."""
        text, self._open = mask.split(self._open + self.tokens[token])
        return text

    def report(self) -> dict:
        """Ends the conversation. Returns what the authors' session measured of it (the times of the parts of a
        step, the memory around the prefill, its checks of the fed stream), the peaks of the allocator in bytes
        and `ear`, what heard the user: "student", the streaming ear, or "mimi"."""
        import torch

        meta = self._finish("report")
        peaks = {"allocated": torch.cuda.max_memory_allocated(), "reserved": torch.cuda.max_memory_reserved()}
        return (
            {key: meta[key] for key in REPORT if key in meta} | peaks | {"ear": "student" if self.hearing else "mimi"}
        )

    def close(self) -> None:
        import torch
        from duplexaudio.inference.thinker import engine

        self._finish("close")
        engine.apply_state_machine = self._engine.thinker.unmasked
        self._engine.gpu.shutdown()
        del self._engine
        gc.collect()
        torch.cuda.empty_cache()


def head_pack(profile, run) -> Path:
    """The file that an engine's `head_pack` names for the head LoRA of the run in the folder `run`
    (`scripts/train_thinker.py::train --stage head`), `pack.pt` there: the trained parts of the thinker of the
    profile `profile`, the pack that the LoRA started from, with the LoRA of the run in the place of theirs. The
    stage trains nothing else, so this is the whole of it for either ear. Written once. ValueError, at every
    call, unless the run, or the pack that was written of it, has the rows and `proj` of the profile (DENSE): then
    it is a LoRA of another pack."""
    import torch
    from duplexaudio.serving.realtime.profile import load_profile

    file = Path(run, "pack.pt")
    parts = torch.load(load_profile(Path(profile)).thinker.ckpt, map_location="cpu")
    trained = torch.load(file if file.exists() else Path(run, "model.pt"), map_location="cpu")
    if not all(torch.equal(trained[key], parts[key]) for key in DENSE):
        raise ValueError(f"{run}: not a head LoRA of the thinker of {profile}")
    if not file.exists():
        whole = file.with_name("pack.part")  # under another name first: no pack that is written in part
        torch.save(parts | {key: part for key, part in trained.items() if key.startswith("lora.")}, whole)
        whole.replace(file)
    return file


def released(head_pack, environ) -> None:
    """ValueError for an open deployment (`SAPLEX_OPEN=1` in `environ`) with the head pack `head_pack` of a head
    LoRA that is provisional: one trained on a provisional mouth, for testing alone. A pack is provisional
    unless the `result.json` beside it says `"provisional": false` (`train --stage head --final`)."""
    if head_pack and environ.get("SAPLEX_OPEN", "0") == "1":
        result = Path(head_pack).with_name("result.json")
        if not result.exists() or json.loads(result.read_text(encoding="utf-8")).get("provisional", True):
            raise ValueError(f"{head_pack}: a provisional head LoRA is never served by an open deployment")


def served(profile, watch=False, record=None, head=None):
    """The engine of `profile` on the pinned models of the model volume, not yet open, with its frame log if
    `watch`, with the folder `record` for its conversations, and with a head of the system message `head`."""
    from saplex.cloud import japanese, volume

    base = {"moshi": volume.snapshot(MOSHI) / "model.safetensors", "qwen": volume.snapshot(QWEN[0]) / QWEN[1]}
    return PaperJaEngine(profile, base, japanese.vocabulary(), watch=watch, record=record, head=head)


def folded(parts, encoder) -> dict:
    """The trained parts `parts` of a thinker with the streaming ear as the engine loads them. `encoder` is the
    thinker's audio encoder made the ear that the thinker started from (`ear_train.adopt`), and is changed: it
    gets the parts `ear.*`, every LoRA goes into the weights of its layer (`lora.merge`), and the whole of it
    stands under `ear.*` in bf16, as the engine runs it. The three keys of the audio adapter, which the authors'
    loader asks of every file, are zeros of one byte. ValueError unless `ear.*` are what the stages train of it."""
    import torch
    from duplexaudio.models.thinker import frontend

    from saplex.model import lora
    from saplex.train import ear_train

    named = dict(encoder.named_parameters())
    trained = {key[len(EAR) :]: part for key, part in parts.items() if key.startswith(EAR)}
    if {key: part.shape for key, part in trained.items()} != {
        key: named[key].shape for key in ear_train.trained(encoder)
    }:
        raise ValueError(f"{len(trained)} parts of `ear.*` are not the trained parts of this ear")
    with torch.no_grad():
        for key, part in trained.items():
            named[key].copy_(part)
    lora.merge(encoder)
    served = {key: part for key, part in parts.items() if not key.startswith(EAR)}
    served |= {EAR + key: part.to(torch.bfloat16) for key, part in encoder.state_dict().items()}
    hidden, width = parts["proj.weight"].shape[0], frontend.TBL_DIM
    adapter = {"user_codebook_emb.weight": (frontend.N_CB * frontend.CARD, width)}
    adapter |= {"user_in_proj.weight": (hidden, width), "user_in_proj.bias": (hidden,)}
    return served | {key: torch.zeros(shape, dtype=torch.uint8) for key, shape in adapter.items()}


def pack(folder, thinker, talker, prefix, prompt, config, canon, ear=None) -> dict:
    """Write the files that a profile of the engine names below `folder`; returns the MD5 of each by its path there.

    `thinker` is the checkpoint of the thinker and `talker` are the checkpoints of the trainer for the talker, in
    the order of its phases: their trained parts become one file. A thinker with the streaming ear (`ear.*` in its
    checkpoint) is written as `folded` gives it, with the encoder that `ear()` gives. `prefix` is the prefix of the
    agent's voice that the talker was trained behind (`saplex.train.talker_data`): its codes and its stream are the
    voice prompt.
    `prompt` is what the thinker reads before the first frame, the system turn with the persona as it was trained
    (`saplex.train.thinker_data.PERSONA`), `config` the file with the settings of the talker and `canon` the table
    of its canonicalizer (`data/talker_canon_ja.json`, `saplex.text.canon`).
    """
    import torch
    from safetensors.torch import save_file

    folder = Path(folder)
    for part in ("checkpoints/thinker", "checkpoints/talker", "data"):
        (folder / part).mkdir(parents=True)
    parts = torch.load(thinker, weights_only=True, map_location="cpu", mmap=True)
    if any(key.startswith(EAR) for key in parts):
        torch.save(folded(parts, ear()), folder / "checkpoints/thinker/model.pt")
    else:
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
