"""The head beside the mouth, on one GPU (docs/spec/07-serving.md, "The head").

The head is the thinker as it was before training: the weights of the mouth without their LoRA, behind the
thinker's own ear, answering a user's turn in text (plan v2, stage D). It has no weights of its own. `twin` is the
tree of the mouth's thinker again with the frozen layers in the place of the wrapped ones, so the compiled graph
of the mouth never sees it; `Head` keeps a cache of its own on that tree.

The mouth steps every 80 ms on the one thread of the GPU, and the head works there between two steps, a slice at
a time: `fill` starts a slice only if it ends before the next step is due, by what a slice of its kind costs. The
work of the head is a generator (`Head.answer`) that names the kind of every slice before it does it, so a turn
is stopped by closing it, at any slice.

`Head` reads private parts of transformers 5.12.1, the version of the authors' environment.
"""

import copy
import logging
import time
from functools import partial

from saplex.cloud import japanese

KINDS = ("mel", "hear", "read", "step", "part")  # the slices of an answer, as `Head.answer` names them
SLOTS = 2048  # tokens that the cache of the head holds
CHUNK = 256  # tokens of a prompt that go through the layers together: the most that the mouth's experts take whole
LAYERS = 12  # layers of the thinker in one slice `read` or `part`: two such slices fit between two steps
WARM = 24  # steps of the graph before it is used, as the authors warm theirs
MARGIN = 1.25  # of a budget over what a slice of its kind was measured to take

log = logging.getLogger(__name__)


def fill(job, kind, due, costs, clock=time.perf_counter):
    """Give the head its slices until the next step of the mouth is due at `due`, on the clock `clock`.

    `job` is the work of the head, a generator that yields the kind of its next slice and does it when it is
    resumed; `kind` is the one it waits with (`next(job)` for a new job). `costs` has the seconds that a slice of
    each kind may take (`budgets`). Returns the kind that waits now: None once the job has ended. A slice that
    raises ends the job: the error is logged and stays with the head, the thread is the mouth's."""
    while kind is not None and clock() + costs[kind] <= due:
        try:
            kind = next(job, None)
        except Exception:
            log.exception("the head failed in a slice %s", kind)
            return None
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


def frozen(module):
    """For `twin`: the frozen layer of a wrapped projection, and the experts of a layer with `few`."""
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeThinkerTextExperts

    if hasattr(module, "base") and hasattr(module, "A") and hasattr(module, "B"):  # a LoRA wrapper
        return module.base
    if isinstance(module, Qwen3OmniMoeThinkerTextExperts):
        other = copy.copy(module)
        other.forward = partial(few, other)
        return other
    return None


class Head:
    """The frozen thinker on the weights of the mouth: `thinker` is the model of the mouth with its LoRA wrappers
    (`Qwen3OmniMoeThinkerForConditionalGeneration`), `tok` and `extractor` are its tokenizer and its feature
    extractor (`japanese.tokenizer`, `WhisperFeatureExtractor`), `persona` is the system message of every answer.

    Call `open` and `answer` on the thread that the mouth steps on. `written` has the ids of the answer so far.
    """

    def __init__(self, thinker, tok, extractor, persona):
        self.lm = twin(thinker, frozen)
        self.tok, self.extractor, self.persona = tok, extractor, persona
        self.layers, self.written, self.graph = LAYERS, [], None

    def open(self, graph=True) -> None:
        """Read the persona into the cache, once: every answer starts behind it. With `graph`, the step of one
        token is compiled and warmed as the mouth's is (a CUDA graph on a GPU)."""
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

    def _heard(self, mel):
        """The vectors of the thinker's ear for the features `mel` [bins, frames], in slices `hear` of one window
        of the ear's attention each: a window hears nothing of the others."""
        import torch

        tower, parts = self.lm.audio_tower, []
        for part in mel.split(tower.n_window_infer, 1):
            yield "hear"
            with torch.no_grad():
                frames = torch.tensor([part.shape[1]], device=self.device)
                parts.append(tower(part, feature_lens=frames).last_hidden_state)
            self._wait()
        return torch.cat(parts)

    def answer(self, wave, most=japanese.NEW_TOKENS):
        """The answer to the user's turn `wave` (mono, 16 kHz, float) as slices for `fill`: its features on the
        host (`mel`), the ear (`hear`), the turn into the cache (`read`), then a token a slice (`step`; without
        the graph, a token is slices `part`), the most likely one each time, until the end of the turn or for
        `most` tokens. The ids are in `written` as they come. Closing the generator ends the answer where it is.
        The answer is cut to what the SLOTS of the cache hold behind the turn; a turn that does not fit gets none.

        No slice leaves the thread without gradients: each switches them off for its own work alone."""
        import torch

        text, cache, take = self.lm.model, self.cache, self.extractor
        del self.written[:]
        for layer in cache.layers:  # behind the persona again: what a later slot holds is never read
            layer.cumulative_length.fill_(self.prefix)
        yield "mel"
        found = take(wave, sampling_rate=16000, padding=True, truncation=False, return_attention_mask=True)
        mel = torch.from_numpy(found["input_features"][0][:, : int(found["attention_mask"][0].sum())])
        heard = yield from self._heard(mel.to(self.device, text.embed_tokens.weight.dtype))
        audio = "<|audio_start|>" + "<|audio_pad|>" * len(heard) + "<|audio_end|>"
        turn = japanese.chat_prompt("", audio).partition("<|im_end|>\n")[2]
        ids = torch.tensor([self.tok(turn)["input_ids"]], device=self.device)
        most = min(most, SLOTS - self.prefix - ids.shape[1])
        if most < 1:
            return
        with torch.no_grad():
            vectors = text.embed_tokens(ids)
            vectors[ids == japanese.AUDIO] = heard.to(vectors.dtype)  # raises unless the counts agree
        token = self._token((yield from self._through(vectors, "read")))
        while token != japanese.END:
            self.written.append(token)
            if len(self.written) == most:
                break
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

    def _token(self, hidden) -> int:
        """The most likely token behind the last vector `hidden` of the thinker."""
        import torch

        with torch.no_grad():
            return int(self.lm.lm_head(hidden).argmax(-1))
