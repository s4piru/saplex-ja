"""Speech from text with Qwen3-TTS: a voice made from a description (the VoiceDesign checkpoint) and that voice for
any text (the Base checkpoint, which clones a reference clip). `docs/reports/M1-03-tts.md` says why every call
has the arguments below.

`torch` and `qwen_tts` (the extra `tts`) are imported inside `load`, `seed` and `environment` only: the other
functions take the models as arguments, so their tests run with stand-ins.
"""

RATE = 24000  # Hz of every clip that the package returns
FRAME = 1920  # samples of one codec frame: 80 ms, the frame of this project
LANGUAGE = "Japanese"  # compared with the language names of the checkpoint; "ja" raises


def frame_limit(morae) -> int:
    """The codec frames that a text of `morae` may take: speech as slow as 4 morae a second, and two seconds.

    Every call passes it as `max_new_tokens`: the checkpoints set 8,192 frames (655 s), and a call that never
    writes the end of speech runs to that limit and holds its whole batch."""
    return int(12.5 * (morae / 4 + 2))


def capped(wav, frames) -> bool:
    """Whether a clip ran into the limit `frames` (or ended in its last frame): it is to be made again."""
    return len(wav) >= (frames - 1) * FRAME


def load(folder):
    """The checkpoint in `folder`: on the GPU in bf16 if there is one, else on the CPU in float32. The loader of
    the package takes a folder as it is and asks the hub for nothing."""
    import torch
    from qwen_tts import Qwen3TTSModel

    where = {"device_map": "cuda:0", "dtype": torch.bfloat16} if torch.cuda.is_available() else {}
    # sdpa: the package's examples use flash attention, with which users report NaN logits on the Base checkpoint.
    return Qwen3TTSModel.from_pretrained(str(folder), attn_implementation="sdpa", **where)


def seed(number):
    """Seed the sampling of the next call. The package has no seed argument and ignores `seed=` without an error;
    a clip is the same again only with the same seed, the same texts in its batch and the same environment."""
    import torch

    torch.manual_seed(number)


def environment() -> dict:
    """Where a synthesis ran: the GPU (`cpu` without one), the most bytes that torch held on it and that the
    process held on the host, and the versions of the packages."""
    import resource
    from importlib.metadata import version

    import torch

    cuda = torch.cuda.is_available()
    return {
        "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
        "peak_bytes": torch.cuda.max_memory_allocated() if cuda else 0,
        "host_bytes": 1024 * resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,  # Linux counts in KiB
        "versions": {name: version(name) for name in ("qwen-tts", "transformers", "torch", "torchaudio")},
    }


def _clips(wavs, rate):
    if rate != RATE:
        raise RuntimeError(f"the package returned audio at {rate} Hz, not at {RATE} Hz")
    return wavs


def design(model, text, description, frames):
    """One clip of `text` in a new voice that fits `description`, by the VoiceDesign checkpoint `model`. Every
    call draws another voice, so a voice is designed once, as its reference clip, and cloned from then on."""
    made = model.generate_voice_design(text=text, instruct=description, language=LANGUAGE, max_new_tokens=frames)
    return _clips(*made)[0]


def prompt(base, reference, text, icl):
    """What `clone` needs of a voice, from its reference clip and the text of that clip. With `icl` the model
    continues the reference (its codec frames and its text come first); without it only the speaker embedding of
    the reference is used."""
    return base.create_voice_clone_prompt(
        ref_audio=(reference, RATE), ref_text=text if icl else None, x_vector_only_mode=not icl
    )


def clone(base, voice, texts, frames):
    """One clip for each of `texts` in the voice of `voice` (what `prompt` returned), as one batch."""
    made = base.generate_voice_clone(
        text=texts,
        language=LANGUAGE,
        voice_clone_prompt=voice,
        non_streaming_mode=True,  # the default of this method is False, with which the speaking rate climbs
        max_new_tokens=frames,
    )
    return _clips(*made)


def embedding(base, wav):
    """The speaker embedding of a clip by the encoder inside the Base checkpoint, as a float32 vector. It is the
    model's own encoder: it shows a voice that drifts between clips, not quality."""
    return base.model.extract_speaker_embedding(audio=wav, sr=RATE).float().cpu().numpy()
