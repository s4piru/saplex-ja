"""The head beside the mouth, on one GPU (docs/spec/07-serving.md, "The head").

The head is the thinker as it was before training: the weights of the mouth without their LoRA, behind the
thinker's own ear, answering a user's turn in text (plan v2, stage D). It has no weights of its own. `twin` is the
tree of the mouth's thinker again with the frozen layers in the place of the wrapped ones, so the compiled graph
of the mouth never sees it; `Head` keeps a cache of its own on that tree.

The mouth steps every 80 ms on the one thread of the GPU, and the head works there between two steps, a slice at
a time: `fill` starts a slice only if it ends before the next step is due, by what a slice of its kind costs. The
work of the head is a generator (`Head.listen`, `Head.answer`) that names the kind of every slice before it does
it, so an answer is stopped by closing it, at any slice.

`Beside` holds the head of one conversation: it follows the user's turn (`saplex.serve.engines.script`), lets the
head hear the turn in whole windows of its ear while the user speaks, starts and drops its answers, and feeds the
mouth the script (`position`). `beside` builds it on the paper engine.

`Head` reads private parts of transformers 5.12.1, the version of the authors' environment; `position` and
`beside` read private state of the authors' classes, at the commit of the submodule `third_party/awaken`.
"""

import copy
import logging
import math
import time
from collections import deque
from functools import partial

import numpy as np

from saplex.cloud import japanese
from saplex.serve.engines import script
from saplex.serve.protocol import SAMPLE_RATE

KINDS = ("mel", "hear", "read", "step", "part")  # the slices of the head, as its jobs name them
TIMED = (*KINDS, "feed")  # what `Beside` times: they, and a position of text for the mouth
SLOTS = 2048  # tokens that the cache of the head holds
ROOM = 512  # of them that a turn may take: CAP frames of audio (13 tokens a second), the script, the text around
WINDOW = 100  # frames of the mouth in a window of the head's ear: 8 s
MOST = 40  # tokens of a script
DRY = (50, 8)  # turns of noise that are timed before the first conversation, and the tokens of their scripts
USER = "<|im_start|>user\n<|audio_start|>"  # before the audio of a turn
ASK = "<|audio_end|><|im_end|>\n<|im_start|>assistant\n"  # behind it: the head writes next
OVER = "<|im_end|>\n"  # behind what it wrote
CHUNK = 256  # tokens of a prompt that go through the layers together: the most that the mouth's experts take whole
LAYERS = 12  # layers of the thinker in one slice `read` or `part`: two such slices fit between two steps
WARM = 24  # steps of the graph before it is used, as the authors warm theirs
MARGIN = 1.25  # of a budget over what a slice of its kind was measured to take

log = logging.getLogger(__name__)


def fill(job, kind, due, costs, clock=time.perf_counter, seen=None):
    """Give the head its slices until the next step of the mouth is due at `due`, on the clock `clock`.

    `job` is the work of the head, a generator that yields the kind of its next slice and does it when it is
    resumed; `kind` is the one it waits with (`next(job)` for a new job). `costs` has the seconds that a slice of
    each kind may take (`budgets`). Returns the kind that waits now: None once the job has ended. A slice that
    raises ends the job: the error is logged and stays with the head, the thread is the mouth's. With `seen`,
    the seconds of every slice are added there, by its kind."""
    while kind is not None and (began := clock()) + costs[kind] <= due:
        try:
            after = next(job, None)
        except Exception:
            log.exception("the head failed in a slice %s", kind)
            return None
        if seen is not None:
            seen[kind].append(clock() - began)
        kind = after
    return kind


def budgets(seen) -> dict:
    """What `fill` allows for a slice of each kind: MARGIN times the seconds that 99 of 100 of the slices `seen`
    of that kind stayed within. One slow slice among many does not keep the kind from ever starting again."""
    return {kind: MARGIN * sorted(seconds)[(99 * len(seconds) - 1) // 100] for kind, seconds in seen.items()}


def twin(root, replace):
    """The tree of modules below `root` again, with `replace(module)` in the place of every module for which that
    is not None. A module above a replaced one is a copy that shares its parameters, its buffers and its other
    children with the one of `root`, which stays as it is."""
    children = {}
    for name, child in root.named_children():
        other = replace(child)
        other = twin(child, replace) if other is None else other
        if other is not child:
            children[name] = other
    if not children:
        return root
    again = copy.copy(root)
    again._modules = root._modules | children
    return again


def few(experts, hidden, index, weights):
    """The experts of a layer for the head. One token goes to its own experts alone: the mouth's kernel computes
    all of them, and reads every weight for it. More tokens (at most CHUNK) go the way of the mouth."""
    from transformers.integrations.moe import batched_mm_experts_forward

    if hidden.shape[0] == 1:
        return batched_mm_experts_forward(experts, hidden, index, weights)
    return type(experts).forward(experts, hidden, index, weights)


def routed(module):
    """For `twin`: the experts of a layer with `few`."""
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeThinkerTextExperts

    if isinstance(module, Qwen3OmniMoeThinkerTextExperts):
        other = copy.copy(module)
        other.forward = partial(few, other)
        return other
    return None


def frozen(module):
    """For `twin`: the frozen layer of a wrapped projection, and the experts of a layer with `few`."""
    if hasattr(module, "base") and hasattr(module, "A") and hasattr(module, "B"):  # a LoRA wrapper
        return module.base
    return routed(module)


class Head:
    """The frozen thinker on the weights of the mouth: `thinker` is the model of the mouth with its LoRA wrappers
    (`Qwen3OmniMoeThinkerForConditionalGeneration`), `tok` and `extractor` are its tokenizer and its feature
    extractor (`japanese.tokenizer`, `WhisperFeatureExtractor`), `persona` is the system message of every answer.

    The cache holds a conversation as the chat template writes it: the persona, then every turn of the user as
    audio with what the head wrote in answer (as `saplex.eval.native` holds one). `listen` reads a whole window
    of the turn that goes on, `answer` reads the rest of it and writes, `turn` begins the next one, `forget`
    leaves the persona alone. A turn is heard a window of the ear at a time, each with features of its own: what
    is read of a window never changes with what the user says later.

    Call `open` and the slices on the thread that the mouth steps on. `written` has the ids of the answer so far,
    and `done` says whether it is whole.
    """

    def __init__(self, thinker, tok, extractor, persona):
        self.lm = twin(thinker, frozen)
        self.tok, self.extractor, self.persona = tok, extractor, persona
        self.layers, self.written, self.done, self.graph = LAYERS, [], False, None

    def open(self, graph=True) -> None:
        """Read the persona into the cache, once: every conversation starts behind it. With `graph`, the step of
        one token is compiled and warmed as the mouth's is (a CUDA graph on a GPU)."""
        import torch
        from transformers.cache_utils import StaticCache

        text = self.lm.model
        self.device, self.cuda = text.embed_tokens.weight.device, text.embed_tokens.weight.is_cuda
        self.cache = StaticCache(config=text.config, max_cache_len=SLOTS)
        system = japanese.chat_prompt(self.persona, "").partition("<|im_start|>user")[0]
        ids = torch.tensor([self.tok(system)["input_ids"]], device=self.device)
        self.prefix = ids.shape[1]
        with torch.no_grad():
            for _ in self._through(text.embed_tokens(ids), "read"):
                pass
            if graph:
                self.graph = torch.compile(text, mode="reduce-overhead", dynamic=False)
                for token in (torch.arange(WARM, device=self.device) * 6151 % japanese.IDS).view(WARM, 1, 1).unbind():
                    self.graph(inputs_embeds=text.embed_tokens(token), past_key_values=self.cache, use_cache=True)
        self._wait()
        self.forget()

    def forget(self) -> None:
        """Every turn so far is forgotten: the next one is read behind the persona."""
        # `kept`: the slots of the persona, of the turns before and of the whole windows of the turn that goes on;
        # `ahead`: the text before the audio that is read next; `said`: the slots with an answer behind them.
        self.kept, self.ahead, self.said = self.prefix, USER, 0

    def clear(self) -> None:
        """A conversation is over: nothing of it stays. The answer is dropped and the slots behind the persona
        are zeroed in place, as the cache of the mouth is: the compiled step keeps its tensors."""
        import torch

        self.forget()
        del self.written[:]
        self.done = False
        with torch.no_grad():
            for layer in self.cache.layers:
                layer.keys[:, :, self.prefix :].zero_()
                layer.values[:, :, self.prefix :].zero_()
        self._wait()

    def turn(self):
        """The user speaks again after a turn that has ended, as a job without a slice: what the head wrote in
        answer stays in the cache as the turn before (an answer that was stopped, as far as it was written; a
        turn without one, its whole windows). When the SLOTS may not hold another turn, all are forgotten."""
        if self.said:
            self.kept, self.ahead = self.said, OVER + USER
        elif not self.ahead:
            self.ahead = "<|audio_end|>" + OVER + USER
        if self.kept + ROOM > SLOTS:
            self.forget()
        self.said = 0
        yield from ()

    def _wait(self):
        """A slice ends when the GPU has done its work: the next step of the mouth finds it free."""
        if self.cuda:
            import torch

            torch.cuda.synchronize(self.device)

    def _through(self, vectors, kind):
        """The vectors `vectors` [1, T, H] behind what the cache holds, CHUNK at a time, in slices `kind` of
        `layers` layers: the forward of the text model of the library, cut. Returns what the last layer has for
        the last vector, normed."""
        import torch
        from transformers.masking_utils import create_causal_mask

        text = self.lm.model
        for hidden in vectors.split(CHUNK, 1):
            for first in range(0, len(text.layers), self.layers):
                yield kind
                with torch.no_grad():
                    if first == 0:
                        seen = self.cache.get_seq_length()
                        at = torch.arange(hidden.shape[1], device=self.device) + seen
                        at = at.view(1, 1, -1).expand(4, 1, -1)  # the text model reads the first of four
                        mask = create_causal_mask(text.config, hidden, None, self.cache, at[0])
                        turned = text.rotary_emb(hidden, at[1:])
                    for layer in text.layers[first : first + self.layers]:
                        hidden = layer(
                            hidden,
                            attention_mask=mask,
                            position_ids=at[0],
                            past_key_values=self.cache,
                            position_embeddings=turned,
                        )
                self._wait()
        return text.norm(hidden[:, -1])

    def _heard(self, wave, rate, behind=""):
        """The vectors of the text `ahead`, of the audio `wave` (mono, float, at `rate`) and of the text `behind`,
        [1, T, H]: the features of the audio on the host (a slice `mel`), then the thinker's ear in slices `hear`
        of one window of its attention each: a window hears nothing of the others. What a stopped answer left in
        the cache behind `kept` is never read again."""
        import torch

        yield "mel"
        if rate != 16000:  # every frequency below 8 kHz as it is, none above
            count = len(wave) * 16000 // rate
            wave = np.fft.irfft(np.fft.rfft(wave)[: count // 2 + 1], count) * (count / len(wave))
        take, tower, text = self.extractor, self.lm.audio_tower, self.lm.model.embed_tokens
        found = take(wave, sampling_rate=16000, padding=True, truncation=False, return_attention_mask=True)
        mel = torch.from_numpy(found["input_features"][0][:, : int(found["attention_mask"][0].sum())])
        heard = []
        for part in mel.to(self.device, text.weight.dtype).split(tower.n_window_infer, 1):
            yield "hear"
            with torch.no_grad():
                frames = torch.tensor([part.shape[1]], device=self.device)
                heard.append(tower(part, feature_lens=frames).last_hidden_state)
            self._wait()
        with torch.no_grad():
            for layer in self.cache.layers:
                layer.cumulative_length.fill_(self.kept)
            self.said = 0
            around = [torch.tensor(self.tok(one)["input_ids"], dtype=torch.long) for one in (self.ahead, behind)]
            parts = [text(around[0].to(self.device)), *heard, text(around[1].to(self.device))]
            return torch.cat([part.to(text.weight.dtype) for part in parts])[None]

    def listen(self, wave, rate=16000):
        """A whole window of the turn that goes on (`wave`: 8 s, mono, float, at `rate`) into the cache, as slices
        for `fill`: the head hears a turn while it is spoken."""
        vectors = yield from self._heard(wave, rate)
        yield from self._through(vectors, "read")
        self.kept, self.ahead = self.kept + vectors.shape[1], ""

    def answer(self, wave, most=MOST, rate=16000):
        """The answer to the user's turn as slices for `fill`: `wave` is what no `listen` has read of it (mono,
        float, at `rate`). Its features on the host (`mel`), the ear (`hear`), the turn into the cache (`read`),
        then a token a slice (`step`; without the graph, a token is slices `part`), the most likely one each
        time, until the model ends its turn or for `most` tokens. The ids are in `written` as they come, and
        `done` is set behind the last. Closing the generator ends the answer where it is. The answer is cut to
        what the SLOTS of the cache hold behind the turn; a turn that does not fit gets none.

        No slice leaves the thread without gradients: each switches them off for its own work alone."""
        import torch

        text, cache = self.lm.model, self.cache
        del self.written[:]
        self.done = False
        vectors = yield from self._heard(wave, rate, ASK)
        most = min(most, SLOTS - self.kept - vectors.shape[1])
        if most < 1:
            return
        token = self._token((yield from self._through(vectors, "read")))
        self.said = self.kept + vectors.shape[1]
        # A word piece: the end of the turn and every other special token end the script. The last token is read
        # too: the cache holds the answer as it is written, for the next turn.
        while token < japanese.PAD and len(self.written) < most:
            self.written.append(token)
            with torch.no_grad():
                vector = text.embed_tokens(torch.tensor([[token]], device=self.device))
            if self.graph:
                yield "step"
                with torch.no_grad():
                    out = self.graph(inputs_embeds=vector, past_key_values=cache, use_cache=True)
                # Read in this slice and not kept: what a graph returns is gone when another graph has run.
                token = self._token(out.last_hidden_state[:, -1])
                del out
            else:
                token = self._token((yield from self._through(vector, "part")))
            self.said += 1
        self.done = True

    def _token(self, hidden) -> int:
        """The most likely token behind the last vector `hidden` of the thinker."""
        import torch

        with torch.no_grad():
            return int(self.lm.lm_head(hidden).argmax(-1))


def position(mouth, graph=True):
    """What feeds the mouth a position of text, and what renews it: `feed(token)` puts the token behind the last
    frame in the cache of `mouth`, the authors' thinker engine, as its prompt was read: the token's own
    embedding, no frame of the user, nothing sampled. It is a step of the mouth's tree in which the token goes
    to its own experts alone (`routed`) and every wrapped projection is one layer, the frozen weight and its
    LoRA in one: the mouth's graph computes all the experts and each LoRA beside its layer, and no position
    would fit between two steps. `merge()` makes those weights again, after the LoRA has changed in place. With
    `graph`, the step is compiled and warmed on the cache as it is, so before a conversation."""
    import torch

    model, pairs = mouth.model, []

    def merged(module):
        if hasattr(module, "base") and hasattr(module, "A") and hasattr(module, "B"):  # a LoRA wrapper
            one = copy.copy(module.base)
            weight = torch.nn.Parameter(torch.empty_like(module.base.weight), requires_grad=False)
            one._parameters = module.base._parameters | {"weight": weight}
            pairs.append((module, one))
            return one
        return routed(module)

    def merge():
        with torch.no_grad():
            for lora, one in pairs:  # summed in float32, then rounded as the frozen weight is
                more = lora.scale * lora.B.weight.float() @ lora.A.weight.float()
                one.weight.copy_(lora.base.weight.float() + more)

    step = text = twin(model.backbone, merged)
    merge()
    if graph:
        step = torch.compile(text, mode="reduce-overhead", dynamic=False)

    def feed(token):
        ct = mouth._ct
        with torch.no_grad():
            vector = model.embed_tokens(torch.tensor([[token]], device=ct.dev))
            step(inputs_embeds=vector, attention_mask=ct.full_mask, past_key_values=ct.cache, use_cache=True)
        if ct.dev.type == "cuda":
            torch.cuda.synchronize(ct.dev)

    if graph:
        for token in (torch.arange(WARM) * 6151 % japanese.IDS).tolist():
            feed(token)
    return feed, merge


class Beside:
    """The head beside the mouth, for one conversation at a time. `head` is a `Head`, `feed(token)` puts a position
    of text into the stream of the mouth (`position`), `rate` is the sample rate of the user's frames.

    `hear` gets every frame of the user before the mouth steps on it, on the host alone; `work` runs between two
    steps on the thread of the mouth. `asked` is set when the mouth delegates. `fed` has every position that the
    mouth was fed, with the number of the frame behind which it was. Without `prefill`, the head hears nothing
    of a turn before it starts to write (for a comparison).
    """

    def __init__(self, head, feed, rate, prefill=True):
        self.head, self.feed, self.rate, self.prefill = head, feed, rate, prefill
        self.seen = {kind: deque(maxlen=1000) for kind in TIMED}  # the seconds of the last slices, by kind
        self.costs = dict.fromkeys(TIMED, 0.0)  # what a slice of each kind may take: `warm` measures it
        self.jobs = []
        self.start(0)

    def start(self, room) -> None:
        """A new conversation: the head keeps nothing of the last one (`Head.clear`, on the thread of the mouth).
        `room` is how many positions the cache of the mouth holds beside its frames."""
        self._stop()
        self.head.clear()
        self.turn, self.asked, self.dead, self.room = script.Turn(), False, False, room
        self.heard, self.fed, self.frame = [], [], 0

    def warm(self, wave):
        """Before the first conversation, on the window `wave` of noise, a turn at a time: a generator that yields
        behind every turn, where a conversation of the mouth may run (`saplex.serve.engines.paper_ja`). The rest
        of a turn is heard and read once in every length that it can have, not timed (a length that is new is
        slow once); then the window is heard, answered and fed as a turn, DRY times, and a slice of each kind
        may take what these took (`budgets`). The costs stay as they are here: a slice that is slow in a
        conversation delays a step, and does not keep its kind from ever starting again."""
        turns, most = DRY
        for frames in range(1, WINDOW + 1):
            self.head.forget()
            for _ in self._job(self.head.answer(wave[: frames * len(wave) // WINDOW], 1, self.rate)):
                pass
            yield
        for _ in range(turns):
            self.head.forget()
            del self.head.written[:]
            self.head.done = False
            self.room, self.turn = math.inf, script.Turn(frames=1, quiet=script.END, asked=True, script=True)
            self.jobs = [
                [self._job(job), None]
                for job in (self.head.listen(wave, self.rate), self.head.answer(wave, most, self.rate))
            ]
            while self.turn.asked and (self.jobs or self.head.done) and not self.dead:
                self.work(math.inf)
            yield
        costs = budgets({kind: seconds for kind, seconds in self.seen.items() if seconds})
        self.costs = dict.fromkeys(TIMED, max(costs.values(), default=0.0)) | costs  # a kind not seen: the dearest
        self.start(0)

    def _stop(self):
        for job, _ in self.jobs:
            job.close()
        self.jobs, self.script = [], None

    def _job(self, slices):
        """The slices `slices` of the head as a job of `work`. If one raises, the head is off until the
        conversation ends: what it has read of the turn is no longer known."""
        try:
            yield from slices
        except Exception:
            log.exception("the head failed: it is off until the conversation ends")
            self.dead = True

    def _windows(self, least):
        """The head gets the whole windows of the frames that wait, while more than `least` wait."""
        while len(self.heard) > least:
            self.jobs.append([self._job(self.head.listen(np.concatenate(self.heard[:WINDOW]), self.rate)), None])
            del self.heard[:WINDOW]

    def hear(self, pcm, loud) -> None:
        """The frame `pcm` of the user, and whether it is speech (`loud`): the turn moves on
        (`script.advance`), and the head is given what it does next. The frames of a turn wait here until the
        head has heard them, at most CAP of them, and nowhere else."""
        self.frame += 1
        if self.dead:
            return
        self.turn, act = script.advance(self.turn, loud, self.asked)
        self.asked = False
        if act in ("open", "drop"):  # the script is of a part of what the user says: it is not written on
            if self.script is not None:
                self.script.close()
            self.jobs, self.script = [pair for pair in self.jobs if pair[0] is not self.script], None
        if act == "open":
            self.jobs.append([self._job(self.head.turn()), None])
            self.heard = []
        if 0 < self.turn.frames <= script.CAP and self.turn.quiet < script.END:
            self.heard.append(pcm)
        if act == "write":
            self._windows(WINDOW)
            del self.head.written[:]  # now, not in its first slice: nothing of the script before is fed for it
            self.head.done = False
            self.script = self._job(self.head.answer(np.concatenate(self.heard), MOST, self.rate))
            self.jobs.append([self.script, None])
        elif self.prefill and not self.turn.script:
            self._windows(WINDOW - 1)

    def work(self, due, clock=time.perf_counter) -> None:
        """Until the next step of the mouth is due at `due`: the positions of the script that the mouth may be
        fed (`script.feed`), then the slices of the head (`fill`). Each starts only if what its kind costs ends
        before `due`. A script is begun only if the cache of the mouth has room for a whole one."""
        try:
            while not self.dead:
                turn, token = script.feed(self.turn, self.head.written, self.head.done)
                if token is None or (began := clock()) + self.costs["feed"] > due:
                    break
                if token == script.SCRIPT and self.room < MOST + 2:
                    raise RuntimeError("the cache of the mouth has no room for a script")
                self.feed(token)
                self.seen["feed"].append(clock() - began)
                self.turn, self.room = turn, self.room - 1
                self.fed.append((self.frame, token))
        except Exception:
            log.exception("the head failed: it is off until the conversation ends")
            self.dead = True
        while self.jobs and not self.dead:
            job, kind = self.jobs[0]
            kind = fill(job, next(job, None) if kind is None else kind, due, self.costs, clock, self.seen)
            if kind is not None:
                self.jobs[0][1] = kind
                break
            del self.jobs[0]


def beside(engine, persona, graph=True, prefill=True):
    """The head beside the open paper engine `engine` (`saplex.serve.engines.paper_ja.PaperJaEngine`), built a
    piece at a time on the thread of its GPU: a generator. The first piece is the head on its thinker with the
    system message `persona` and the positions of text for its mouth, and yields what renews those positions
    when the LoRA of the mouth has changed (`position`). Every later piece is a turn of noise that is heard,
    answered and fed, so that every kind of slice has its cost before the first conversation (`Beside.warm`);
    behind the last one the generator returns the head. The cache of the mouth is read again when a
    conversation starts, so one may run between two pieces."""
    from transformers import WhisperFeatureExtractor

    from saplex.cloud import volume

    mouth = engine._engine.thinker.eng
    extractor = WhisperFeatureExtractor.from_pretrained(japanese.REPO, revision=volume.MODELS[japanese.REPO])
    head = Head(mouth.model._lm, japanese.tokenizer(), extractor, persona)
    head.open(graph)
    feed, merge = position(mouth, graph)
    one = Beside(head, feed, SAMPLE_RATE, prefill)
    yield merge
    noise = np.random.default_rng(0).standard_normal(WINDOW * engine.frame_samples).astype(np.float32) / 8
    yield from one.warm(noise)
    return one
