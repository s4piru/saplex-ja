"""The baseline engine: LLM-jp-Moshi-v1 run by the `moshi` package (docs/spec/07-serving.md, "Engine interface").

`torch`, `moshi` and `sentencepiece` come with the extra `moshi` and are imported inside the methods, so that the
serving stack imports without them. `moshi.server` is never imported: it starts a server when it is imported.
"""

import gc
from pathlib import Path

import numpy as np

from saplex.serve.engines.base import StepOut

NOT_TEXT = (0, 3)  # `<unk>` and `[PAD]` of the text tokenizer: the model writes no text in that frame
WARM_UP = 4  # frames that `open` runs, as the server of the package does: the CUDA graphs are captured in them


class LlmJpMoshiEngine:
    """LLM-jp-Moshi-v1: one frame of user audio in, one frame of agent audio and at most one text token out.

    `root` is the directory with the three files of the model repository that `open` loads. One conversation at a
    time (batch size 1), with the sampling settings of the package: temperature 0.8 and top-k 250 for audio, 0.7
    and 25 for text.

    The first frame. In its first step of a conversation the model reads only its start tokens: whatever audio
    it is given then is never read, and the package returns nothing for that step. `start` runs that step. So
    every `step` returns a frame, as the fake engine does, and the model hears the user from the first frame on.
    `moshi.run_inference` gets the same by giving the first frame twice; here no step costs two.
    """

    name = "llm-jp-moshi-v1"
    frame_samples = 1920

    def __init__(self, root, device="cuda"):
        self.root, self._device = Path(root), device

    def open(self) -> None:
        import sentencepiece
        from moshi.models import LMGen, loaders

        self._mimi = loaders.get_mimi(self.root / loaders.MIMI_NAME, device=self._device)
        self._gen = LMGen(loaders.get_moshi_lm(self.root / loaders.MOSHI_NAME, device=self._device))
        self._pieces = sentencepiece.SentencePieceProcessor(str(self.root / loaders.TEXT_TOKENIZER_NAME))
        self._mimi.streaming_forever(1)
        self._gen.streaming_forever(1)
        self.start(0)
        for _ in range(WARM_UP):
            self.step(np.zeros(self.frame_samples, np.float32))

    def start(self, seed: int) -> None:
        """Reset the codec and the model and seed torch, whose default generator draws every sample."""
        import torch

        torch.manual_seed(seed)
        self._mimi.reset_streaming()
        self._gen.reset_streaming()
        self._gen.step(torch.zeros(1, self._mimi.num_codebooks, 1, dtype=torch.long, device=self._device))

    def step(self, pcm: np.ndarray) -> StepOut:
        n = self.frame_samples
        if pcm.shape != (n,):
            raise ValueError(f"expected a frame of {n} samples, got an array of shape {pcm.shape}")
        import torch

        with torch.no_grad():
            codes = self._mimi.encode(torch.from_numpy(pcm).to(self._device)[None, None])
            tokens = self._gen.step(codes)  # [1, 9, 1]: the text token, then the eight audio codes
            audio = self._mimi.decode(tokens[:, 1:])
        text = int(tokens[0, 0, 0])
        if text in NOT_TEXT:
            text = None
        return StepOut(pcm=audio[0, 0].cpu().numpy(), token=text, kind="none" if text is None else "content")

    def token_text(self, token: int) -> str:
        """The text of a token of `step`, for display. The tokenizer marks the start of a word; it becomes a space."""
        return self._pieces.id_to_piece(token).replace("▁", " ")

    def close(self) -> None:
        import torch

        del self._mimi, self._gen, self._pieces
        gc.collect()  # the streaming state of the package holds the models in reference cycles
        torch.cuda.empty_cache()
