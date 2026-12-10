"""Train and check the stages of the thinker (docs/spec/04-thinker-training.md, "Trainer").

    modal run --detach scripts/train_thinker.py::check                    every step below on a stand-in, on a CPU
    modal run --detach scripts/train_thinker.py::windows                  the windows of stage 1a from Common Voice
    modal run --detach scripts/train_thinker.py::turns --data M2-04/<audio run id>=M2-04/<text run id>,...
    modal run --detach scripts/train_thinker.py::train --stage 1a --data <windows run id> --overfit 32 --steps 200
    modal run --detach scripts/train_thinker.py::train --stage 1b --data M1-10/<run id>,... --start M2-05/<run id>
    modal run --detach scripts/train_thinker.py::train --stage 1b --data M7-B4/<run id>/train-000,... --dev
        M7-B4/<run id>/dev-000 --heard jchat:<parts>,read:<corpus> --against <task>/<run id>/hear/<pack>/clip ...
    modal run --detach scripts/train_thinker.py::facts --start <task>/<run id> --against <task>/<run id>/dev/<step>.json
    modal run --detach scripts/train_thinker.py::facts --start <1b>,<2>,<3a> --probe M3-03/<run id>
    modal run --detach scripts/train_thinker.py::train --stage 2 --data M1-10/<run id>,... --start M2-05/<run id>
    modal run --detach scripts/train_thinker.py::train --stage 3a --data M1-10/<run id>,... --start M2-06/<run id>
    modal run --detach scripts/train_thinker.py::train --stage 3b --data M2-04/<run id>,... --start M3-02/<run id>
    modal run --detach scripts/train_thinker.py::train --stage 3b --data configs/data/user_side_mix.json:3b --v2
        --fraction 0.25 --start <3a> --anchor <1b> --asked M7-B4/<run id>/train-000,... --dev M7-B4/<run id>/dev-000
        --heard <windows>
    modal run --detach scripts/train_thinker.py::train --stage head --data <head build>,<4b data> --start <4b file>
    modal run --detach scripts/train_thinker.py::train ... --run <run id>                 go on from a checkpoint
    modal run --detach scripts/train_thinker.py::hear --start M2-05/<run id> --data <windows run id>
    modal run --detach scripts/train_thinker.py::answer --start M2-05/<run id> --data M1-10/<run id>,...
    modal run --detach scripts/train_thinker.py::pauses --start M2-06/<run id> --data M1-10/<run id>,...
    modal run scripts/train_thinker.py::student                           the first pack of the streaming ear

`reazonspeech` reads `--count` archives of ReazonSpeech from the archive `--first` on (the subset `medium`,
`saplex.cloud.reazon`: a copy on Hugging Face, read with the owner's token) and keeps, below `<task>/<run id>/`
on the volume of the runs, the Mimi codes and the sentences of their clips of at most 12 s as windows of stage 1a
(`train --stage 1a --data ...,<task>/<run id>`). The audio stays in the container.

`windows` downloads the archive of Common Voice once more and keeps, below `windows/<run id>/` on the private data
volume, the Mimi codes and the sentences of clips heard one after the other (`saplex.cloud.commonvoice.windows`),
and those of the clips of the probe as the test set; `--skip N` leaves out the first N windows of the seed, which
an earlier run took. The archive and the clips stay in the container. A start
that the provider takes away is started again by the provider, three times at most: each start spends a
download and goes on from the codes that the one before kept.

`turns` keeps, below `M2-05/<run id>/` on the volume of the runs, the turns of the user in the records of the
split `train` of audio runs in the format of the windows: the codes of the frames of each turn and its line of the
script. `train --stage 1a --data <task>/<run id>` trains on them.

`train` trains a stage with the settings of `configs/stages/<stage>.toml`: 1a on the windows of the folders of
`--data` (those of `windows`, and those of `turns` with their task), 1b, 2 and 3a on the
records of the split `train` with one turn of the agent in the shards of the folders of `--data` on the volume of
the runs (1b needs their audio). Stage 3a reads them as two channels, and its reference model is the model of
`--start`, which reads them as one stream. The stages 3b, 4a and 4b take all records of the split
`train`, dialogues too, cut behind `frames` frames of their settings; their reference, the model of `--start`, reads
the same. A folder named several times in `--data` is read as often: its records are drawn so much more often. It writes
below `M2-05/<run id>/` (SAPLEX_TASK names another task) the
`checkpoint.pt` and `log.jsonl` of the loop, `result.json` and, when the last step is reached, `model.pt`: the
trained parts in the authors' format. `--start` names the run whose `model.pt` the stage starts from. It ends at
its deadline, `--minutes` after the command started, with a checkpoint; the same command with `--run` goes on.
`keep --run <run id>` writes the `model.pt` of a run of a constant learning rate that is left at its checkpoint.
With `--overfit N` only the first N examples are used (for the stages from 2 on, `result.json` has the numbers of
`pauses` on them): the first run of a stage, before its pilot (`--steps`) and its production run. `--scale`
multiplies the learning rates of the stage, and `--longest` keeps the windows of stage 1a of at most so many
frames. `--quiet` gives the two channels of stage 3a digital silence outside the question, in `train` and in
`pauses`.

`--v2` reads the table `[v2]` of the stage file over its settings (stage C of plan v2; spec 04, "Stage C of plan
v2"): the updates of M4-03; with `ear`, that share of the updates is of stage 1b (`beside`: the fresh questions of
`--asked`, each with a read-out window of `--heard`, in the micro-batches of `1b.toml`, as many as the stage
accumulates; the read-out leaves out the windows with a recording of a dev question of `--dev`, which a pack of
the streaming ear needs), whose answers `hold` times a KL holds to the pack of 1b, `--anchor` (`held`); with
`gaps`, some gaps of the user are made longer (`duplex_data.long_gaps`); and `--basis <folders>` adds the real
conversations of M7-A9 at the share `basis` of what is drawn. Such a run puts the longest micro-batch of every
kind through the backward pass first (`fits`), checks that a model loaded from the pack of `--anchor` is that pack
(`strayed`), keeps its arguments (`call.json`: taken up with others, it stops) and counts in `result.json` the
updates of each kind with their seconds (`drawn`). `--unheld` leaves out the updates of stage 1b and the KL (the
diagnosis of M7-C1: a stage without the pull to 1b), and `--pauses <run>:<share>` puts a pause of 0.4 to 1.5 s,
which the agent holds through, into that share of the user's turns with a place between two words (the run of
`scripts/user_side.py::places`; stages 3b, 4a, 4b). `--fraction` runs that part of the updates of a stage, with the
checkpoints as much closer (and a pack `model-<step>.pt` at each); the warm-up and the cosine are shares of the run.

The stage `head` trains the head LoRA (plan v2, stage D; spec 04, "The head LoRA") on the records of `--data`,
head records (`saplex.datagen.head`: their positions of text are read where they stand) and the records of stage
4b, cut as those of 4b: the LoRA alone, from the pack of `--start` (a run, or the trainer's file of a thinker:
`<pack>/checkpoints/thinker/model.pt` for a pack of the audio adapter), which is its reference too. Its longest
micro-batch goes through the backward pass first, on either ear. `result.json` has `provisional`: true unless
`--final` is given, for the run on the mouth that is released; the worker serves a provisional LoRA to no open
deployment (`saplex.serve.engines.paper_ja.released`). `paper_ja.head_pack` makes the file that is served of it.

A pack with keys `ear.*` is one of the streaming ear (decision 0099), and every job builds the thinker that the
pack of `--start` is of. `student` writes the first such pack below `<task>/<run id>/`: the student of
`ear_train.BASE`, nothing else trained. Stage 1a and 1b on it read the audio of their windows (`audio.flac` of a
folder, 16 kHz; a folder without it ends the job), 1a with the prompt of the model card around it, and 1a first
puts its longest micro-batch through the backward pass: a run that the memory of the GPU does not hold ends there.
With `streams` in their table `[student]` (seconds), every second micro-batch of an update of 1a, and of the
read-out of 1b, is a stream batch: each window with room tone of the live level before it and the windows that
follow it behind more of that tone (`chain`), the sentences joined; 1a tries the longest of them too. An update
that the memory fails later, in any stage but 1b, is made of micro-batches of one example each, and left out and
counted (`skipped` in `result.json`) if that fails too, or at once in 1b. `train --stage 1a --against
<task>/<run id>/clip` then hears, in the same container, every pack `model-<step>.pt` of the run on the sets DEV,
paired with these rows of step 0, names the pack that 1b starts from (`pick`) and hears the streams of `hear
--rows` with it; the rows are kept below `hear/<pack>/` of the run and `--run` makes only the missing ones.
Stage 1b on it reads the fresh questions (docs/spec/04-thinker-training.md, "Guards of stage 1b"): the leak
checks of its folders, the weights of the details, the longest micro-batches tried with their read-out, and with
`--dev` the dev measure of the start pack and of every pack (`dev/<step>.json` of the run, made once), the early
stopping and what the kept pack hears; `facts` measures dev fact test v2 through a pack of either ear, and with
`--probe` the fact probe; of several packs (`--start a,b,c`) in turn, each paired with the first.
`hear --sets` on it writes every clip of the sets through the trainer's path in the batches of the native runner
and keeps each set as `<task>/<run id>/clip/<set>.json` when it is done; `--rows <sets>` also hears each clip of
these sets through `ear.down` (the row `down`) and at the end of the streams of STREAMS (the ear hears the stream,
the decoder reads the frames of the clip alone), `--against <task>/<run id>/<row>` pairs the clips alone with the
rows of another run, and `--run <run id>` goes on with what a run did not keep.

`hear` writes the test clips through the new ear and through the thinker's own, in the same batches, and `answer`
answers the questions of the split `dev` (`--split` names another) through both ears and through the new ear with the
audio of another question; the thinker itself says whether two answers say the same. `pauses` measures a model of
stage 2, or with `--stage 3a` one of two channels, on the single turns of the split `dev`, with the turn of the record
fed: the pause tokens it gives exactly and within one step, its word pieces, the error rate of their text, and for two
channels PAD, SE and SS with the F1 of SE and SS within two frames. With `--stage 3b` it reads every record of the
split `dev`, whole dialogues too, and writes `dialogues.json`. Each writes a JSON file beside `model.pt`.
"""

import bisect
import hashlib
import io
import itertools
import json
import os
import tempfile
import time
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal
import tomllib

from saplex.cloud import commonvoice, japanese, jchat, read_windows, reazon, volume
from saplex.cloud.ear import MARGIN, clip, gap, pairs
from saplex.datagen import encode, fresh, heldout
from saplex.datagen.shards import read_shard
from saplex.datagen.user_side import label, refuse, stage_data
from saplex.eval import sets as eval_sets
from saplex.serve.engines.script import DELEGATE
from saplex.stream import IGNORE, Spec
from saplex.text.cer import cer
from saplex.train import guards

ROOT = Path(__file__).resolve().parents[1]
HELD = ROOT / "configs" / "eval" / "heldout.json"  # the rules of the leak check, where the package looks for them
V2 = ROOT / "configs" / "eval" / "facts_v2.json"  # fact test v2: what no question of stage 1b may share (`checked`)
PROBE = ROOT / "configs" / "eval" / "facts.json"  # the fact probe, whose answers `probed` scores
TASK = os.environ.get("SAPLEX_TASK", "M2-05")
SPEC = Spec.from_first_id()
EAR = ("Transcribe the speech to text.\nSpeech:", "\nText:")  # around the audio of stage 1a
ASR = japanese.asr_prompt(1).split("<|audio_pad|>")  # the same for the streaming ear: the prompt of the model card
FRESH = f"{commonvoice.MOUNT}/fresh"  # `<task>/<run>/<folder>/audio.flac`: the audio of the fresh questions of 1b
LIVE = (-78.0, -63.0)  # dBFS of the room tone that the live profile lays under the user (`floor_bands`)
GAP = 10  # seconds of room tone between the other clip of a stream and its last one
QUIET = 125  # frames (10 s): the most room tone before a stream of a stream batch and between two of its windows
ROW = 5  # updates in a row that the memory of the GPU fails: the last of them ends the run (`spared`)
EVERY = 250  # steps between two checkpoints of a whole run (`saplex.train.loop.EVERY`): `--fraction` scales them
STRAY = 1e-4  # the most that a model may differ from the pack of 1b it was loaded from, in nats an id (`strayed`)
DEV = ["cer-common-voice-dev", "cer-jchat-dev"]  # the sets that every pack of stage 1a of the streaming ear hears
FACTS = ["facts-dev-voices", "facts-common-voice-dev"]  # dev fact test v2, in designed and in recorded voices
REAL = ("common-voice", "reazonspeech", "jchat")  # the groups of the stored sets of real speech
WATCH = 16  # conversations, and twice as many single prompts, in one batch of the dev measure of stage 1b
# The streams of `hear`: seconds, and whether another clip of the set is in it.
STREAMS = {"tone-20": (20, False), "tone-120": (120, False), "talk-20": (20, True), "talk-120": (120, True)}
SAME = "Do these two replies to one question say the same thing? Answer yes or no.\nFirst: {}\nSecond: {}"
CORES, GIB = 8, 96  # the 59 GiB of the thinker's weights pass through the memory of the host
DIALOGUES = ("3b", "4a", "4b", "head")  # the stages that train on whole dialogues in two channels
PAUSE_S = (0.4, 1.5)  # seconds of a pause put into a turn of the user with `--pauses` (the owner, 2026-12-10)
# The kinds of a target in `parts.jsonl` of the stage `head`: the classes of `cls`, and `duplex_loss.READ`.
PARTS = {1: "pad", 2: "piece", 3: "pause", 4: "ss", 5: "se", 6: "delegate", 7: "read"}
WHOLE = {"frames": 10**9, "weights": None, "beta": None}  # of stage 3b where nothing is trained: no dialogue is cut
BATCH = 16  # windows in one call of the codec, and clips in one batch of `hear`
TEACH = 48  # the longest answer, in tokens, that the teacher of `teach` writes to an utterance
# Characters of a sentence per frame of its window (19 a second) beyond which training leaves the window out: nobody
# speaks so fast, the sentence is not what the clip says. Common Voice has clips of 10 s with a page as reference.
DENSE = 1.5
# Of a pause target and what the model gives for it (-1: no pause token): any, the same, at most one step away.
CHECKS = (lambda gold, got: True, lambda gold, got: got == gold, lambda gold, got: got >= 0 and abs(got - gold) <= 1)
SETS = ("/runs/M7-A1/sets", f"{commonvoice.MOUNT}/sets")  # where a stored set is, on the volumes that the jobs mount
PART, TRIES = 50, 3  # calls of the codec between two saves of `windows`, and the starts that a run of it may have

models = modal.Volume.from_name(volume.NAME).with_mount_options(read_only=True)
runs = modal.Volume.from_name(volume.RUNS, create_if_missing=True)
data = modal.Volume.from_name(commonvoice.NAME)
base = modal.Image.debian_slim(python_version="3.12")
env = {"HF_HOME": volume.HF_HOME, "HF_HUB_OFFLINE": "1", "SAPLEX_TASK": TASK}  # no job asks the hub for anything
image = (
    base.uv_pip_install("torch==2.8.0", "transformers==5.12.1", "huggingface_hub==1.14.0", "tokenizers==0.22.2")
    .uv_pip_install("safetensors==0.7.0", "soundfile==0.14.0", "soxr==1.2.0")
    .uv_pip_install("fugashi==1.5.2", "unidic-lite==1.0.8")  # what `saplex.text` imports, through the stored sets
    .env(env)
    .add_local_python_source("saplex")
    .add_local_file(ROOT / "locks" / "models.json", "/root/locks/models.json")
    .add_local_file(HELD, "/configs/eval/heldout.json")
    .add_local_file(V2, "/configs/eval/facts_v2.json")
    .add_local_file(PROBE, "/configs/eval/facts.json")
)
codec = (
    base.uv_pip_install("torch==2.8.0", "moshi==0.2.13", "soundfile==0.14.0", "soxr==1.2.0")
    .uv_pip_install("fugashi==1.5.2", "unidic-lite==1.0.8")
    .env(env)
    .add_local_python_source("saplex")
    .add_local_file(ROOT / "locks" / "models.json", "/root/locks/models.json")
    .add_local_file(HELD, "/configs/eval/heldout.json")
)
app = modal.App("saplex-train-thinker", image=image, tags={"task": TASK})
HOST = {
    "cpu": CORES,
    "memory": 1024 * GIB,
    "retries": 0,
    "timeout": 600,
    "volumes": {
        volume.MOUNT: models,
        volume.RUNS_MOUNT: runs,
        commonvoice.MOUNT: data.with_mount_options(read_only=True),
    },
}


def turn_parts(tok, persona) -> tuple[list[int], list[int]]:
    """The tokens before and behind the user's audio in the single stream of the stages 1b and 2
    (`thinker_data.HEAD` with the persona, and `thinker_data.TAIL`)."""
    from saplex.train import thinker_data

    return tok(thinker_data.HEAD.format(persona)).input_ids, tok(thinker_data.TAIL).input_ids


def ear(folders, name, tok, longest=0, dense=0.0, filled=False):
    """The windows `name` of the folders `folders`, one after the other, as examples of stage 1a: their sentences,
    and a function from the number of a window to its example; without `written`, to the prompt that its
    transcript follows. With `longest`, only the windows of at most so many frames; with `dense`, only those whose
    sentence has at most so many characters per frame; with `filled`, only those that have a sentence."""
    from saplex.train import thinker_data

    texts, codes, starts, ends = stored(folders, name, wanted(longest, dense, filled))
    head, tail = tok(EAR[0]).input_ids, tok(EAR[1]).input_ids

    def example(index, written=True):
        ids = tok(texts[index]).input_ids if written else []
        return thinker_data.spoken(head, codes[starts[index] : ends[index]], tail, [*ids, japanese.END])

    return texts, example


def wanted(longest=0, dense=0.0, filled=False):
    """Whether a window with the sentence `text` and `size` frames is kept (see `ear`)."""
    return lambda text, size: (
        (not longest or size <= longest) and (not dense or len(text) <= dense * size) and (text.strip() or not filled)
    )


def audible(folders, name, keep=None, without=()) -> tuple[list[str], list[tuple[str, int, int]]]:
    """The windows `name` of the folders `folders`, one after the other, for the streaming ear: their sentences,
    and of each the file of its audio, its first sample in it and the one behind its last (`saplex.cloud.ear.clip`
    reads it). The audio of a folder is mono at 16 kHz with the windows one after the other, STEP samples a frame:
    `audio.flac` in the folder, or for the fresh questions of stage 1b in the folder of the same name below
    FRESH. A folder without it, or whose audio is not as long as its windows, raises. With `keep(sentence,
    frames)`, only the windows for which it is true; never one of `without`, the folder (as text) and the number of
    a window in it."""
    import numpy as np
    import soundfile

    from saplex.train.thinker_data import STEP

    texts, clips = [], []
    for folder in folders:
        files = [Path(folder, "audio.flac"), Path(FRESH, *Path(folder).parts[-3:], "audio.flac")]
        file = next((str(one) for one in files if one.exists()), None)
        words = json.loads(Path(folder, f"{name}.json").read_text("utf-8"))
        ends = (STEP * np.load(Path(folder, f"{name}.npz"))["ends"]).tolist()
        if file is None or soundfile.info(file).frames != ([0] + ends)[-1]:
            raise ValueError(f"the windows {folder} have no audio of their length for the streaming ear")
        for at, (text, first, last) in enumerate(zip(words, [0, *ends], ends, strict=False)):  # maybe no window
            if (str(folder), at) not in without and (keep is None or keep(text, (last - first) // STEP)):
                texts.append(text)
                clips.append((file, first, last))
    return texts, clips


def chain(frames, index, most) -> list[tuple[int, int]]:
    """The stream of a stream batch that starts with window `index` of windows of `frames` frames, drawn with
    `index`: of each of its windows the frames of room tone before it (at most QUIET) and its number. One to six
    windows that follow each other (two to six are drawn): the first one always, with less tone before it if `most`
    asks for that, and each next one only while `most` frames hold it behind its tone."""
    import numpy as np

    rng = np.random.default_rng(index)
    found, used = [], 0
    for k, quiet in enumerate(rng.integers(0, QUIET + 1, size=rng.integers(2, 7)).tolist()):
        at = (index + k) % len(frames)
        if not k:
            quiet = max(0, min(quiet, most - frames[at]))
        elif used + quiet + frames[at] > most:
            break
        found.append((quiet, at))
        used += quiet + frames[at]
    return found


def joined(texts, clips, chosen, seed) -> tuple:
    """The stream of the windows `chosen` (`chain`) of `clips` (`audible`): each behind its frames of one room tone
    (`tone`, drawn with `seed`), and their sentences `texts` joined."""
    import numpy as np

    from saplex.train.thinker_data import STEP

    quiet, pieces, used = tone(STEP * sum(frames for frames, _ in chosen), np.random.default_rng(seed)), [], 0
    for frames, at in chosen:
        pieces += [quiet[used : used + STEP * frames], clip(clips[at])]
        used += STEP * frames
    return np.concatenate(pieces), "".join(texts[at] for _, at in chosen)


def listened(texts, clips, tok, most=0):
    """The windows `clips` of `audible` with the sentences `texts` as examples of stage 1a for the streaming ear:
    the function from the number of a window to its example, the audio of the window between the two parts of the
    prompt of the model card (ASR), then its sentence; without `written`, the prompt that its transcript follows.
    With `stream` the example is of a stream batch: the stream of at most `most` frames that starts with the
    window (`chain`, `joined`) in the place of the window, and the sentences of its windows as one."""
    from saplex.train import thinker_data

    head, tail = (tok(part).input_ids for part in ASR)
    frames = [(last - first) // thinker_data.STEP for _, first, last in clips]

    def example(index, written=True, stream=False):
        if stream:
            wave, text = joined(texts, clips, chain(frames, index, most), index)
        else:
            wave, text = clip(clips[index]), texts[index]
        ids = tok(text).input_ids if written else []
        return thinker_data.heard(head, wave, tail, [*ids, japanese.END])

    return example


def stored(folders, name, keep=None) -> tuple:
    """The windows `name` of the folders `folders`, one after the other: their sentences, their codes [T, 8] in
    one array, and the frames in it at which each window starts and ends. With `keep(sentence, frames)`, only the
    windows for which it is true; one folder at a time is in memory beside what is kept."""
    import numpy as np

    texts, pieces, sizes = [], [], []
    for folder in folders:
        found = np.load(Path(folder, f"{name}.npz"))
        words, codes, ends = json.loads(Path(folder, f"{name}.json").read_text("utf-8")), found["codes"], found["ends"]
        window = list(zip([0, *ends.tolist()], ends.tolist(), strict=False))  # a part may have no window
        chosen = [at for at, (a, b) in enumerate(window) if keep is None or keep(words[at], b - a)]
        texts += [words[at] for at in chosen]
        pieces += [codes[window[at][0] : window[at][1]] for at in chosen]
        sizes += [window[at][1] - window[at][0] for at in chosen]
    ends = np.cumsum(sizes).tolist()
    return texts, np.concatenate(pieces or [np.zeros((0, 8), np.int16)]), [0, *ends[:-1]], ends


def spans(folders, name, keep=None) -> list[int]:
    """The frames of each window that `stored` keeps of the folders `folders`, without their codes."""
    import numpy as np

    sizes = []
    for folder in folders:
        ends = np.load(Path(folder, f"{name}.npz"))["ends"].tolist()
        words = json.loads(Path(folder, f"{name}.json").read_text("utf-8"))
        sizes += [
            b - a for text, a, b in zip(words, [0, *ends], ends, strict=False) if keep is None or keep(text, b - a)
        ]
    return sizes


def uttered(folders, tok, head, tail, persona, student=False, heavy=0.0, tokens=None):
    """The utterances of the folders `folders` of `teach` as examples of stage 1b: their sentences, a function
    from the number of an utterance to its example, and the size of each in a micro-batch (its frames and the ids
    of its answer). An example: `head`, its frames, `tail`, then the answer that the teacher wrote to its sentence;
    `prompt` is what the teacher reads before that answer, the sentence as text. With `student` the example is for
    the streaming ear: the audio of the utterance (`audible`) in the place of its codes. With `heavy`, the folders
    are of fresh questions and an example has `weights`, one for each id of its answer: `heavy` for an id that
    copies a detail of the question (`fresh.copied` over the texts of the ids, `tokens` their bytes), 1 else."""
    from saplex.train import thinker_data

    if student:
        texts, clips = audible(folders, "train")
        frames = [(last - first) // thinker_data.STEP for _, first, last in clips]
    else:
        texts, codes, starts, ends = stored(folders, "train")
        frames = [last - first for first, last in zip(starts, ends, strict=True)]
    answers = [ids for folder in folders for ids in json.loads(Path(folder, "answers.json").read_text("utf-8"))]
    rows = metas(folders) if heavy else []

    def example(index):
        if student:
            made = thinker_data.heard(head, clip(clips[index]), tail, answers[index])
        else:
            made = thinker_data.spoken(head, codes[starts[index] : ends[index]], tail, answers[index])
        if heavy:
            marked = fresh.copied(pieces(tokens, answers[index]), rows[index]["details"])
            made["weights"] = [heavy if one else 1.0 for one in marked]
        return made | {"prompt": tok(japanese.chat_prompt(persona, texts[index])).input_ids}

    return texts, example, [size + len(ids) for size, ids in zip(frames, answers, strict=True)]


def metas(folders) -> list[dict]:
    """The meta of every utterance of the folders `folders` of fresh questions (`fresh.meta_of`), in their order."""
    return [row for folder in folders for row in json.loads(Path(folder, "meta.json").read_text("utf-8"))]


def pieces(tokens, ids) -> list[str]:
    """The text that each of `ids` adds to what the ids before it spell (`tokens`: the bytes of an id; a control
    token has none): a character whose bytes two ids share is of the second."""
    told = [tokens.get(one, b"") for one in ids]
    spelled = [b"".join(told[:count]).decode(errors="ignore") for count in range(len(ids) + 1)]
    return [after[len(before) :] for before, after in zip(spelled, spelled[1:], strict=False)]


def checked(folders) -> list[dict]:
    """The leak checks of the folders `folders` of fresh questions that stage 1b trains on, before its first
    update, and their meta. ValueError for an utterance of another split than `train`, for a designed voice that
    is held out (`heldout.check`), and for a text that shares a name, a number set or a template with fact test v2
    or a sentence with a stored set of real speech (`fresh.guard`, as the build checked it); and if no stored set
    of real speech is found: the check could not be complete."""
    rows = metas(folders)
    if strange := sum(row["split"] != "train" for row in rows):
        raise ValueError(f"{strange} utterances of the training folders are not of the split train")
    heldout.check(row["voice"] for row in rows if row["kind"] != "real")
    facts = json.loads(V2.read_text(encoding="utf-8"))
    found = [json.loads(file.read_text(encoding="utf-8")) for file in sorted(Path(SETS[1]).glob("*/index.json"))]
    real = [index for index in found if index["group"] in REAL]
    if not real:
        raise ValueError(f"no stored set of real speech below {SETS[1]}: the overlap check would be incomplete")
    fresh.guard([row["text"] for row in rows], fresh.marks(facts, real, fresh.question_texts(facts)))
    return rows


def recordings(folders) -> dict[tuple[str, int], set[str]]:
    """The recordings in the windows of the folders `folders`, by the folder (as text) and the number of each
    window: its clips, each by the label that a recorded turn of the fresh questions has for it (`label`, of
    ReazonSpeech; `meta.json` of `read_windows.part` names the clips of a window, a part of J-CHAT names none)."""
    found = {}
    for folder in folders:
        file = Path(folder, "meta.json")
        clips = json.loads(file.read_text("utf-8")).get("clips", []) if file.exists() else []
        found |= {(str(folder), at): {label(name) for name in names} for at, names in enumerate(clips)}
    return found


def apart(rows, seen, read=()) -> None:
    """The leak checks of the dev questions with the meta `rows`, against the training questions with the meta
    `seen`: ValueError for one of another split than `dev`, and for one that shares its text, its minimal pair or
    its recording (the voice of a recorded turn names the clip) with a training question; and for one whose
    recording is among `read`, the recordings in the windows that the read-out trains on (`recordings`)."""
    if strange := sum(row["split"] != "dev" for row in rows):
        raise ValueError(f"{strange} utterances of the dev folders are not of the split dev")

    def marks(found):
        texts = {("text", row["text"]) for row in found}
        pairs = {("pair", row["pair"]["id"]) for row in found if row["pair"]}
        return texts | pairs | {("clip", row["voice"]) for row in found if row["kind"] == "real"}

    if shared := len(marks(rows) & marks(seen)):
        raise ValueError(f"{shared} texts, pairs or recordings of the dev folders are in the training folders")
    if heard := len({row["voice"] for row in rows if row["kind"] == "real"}.intersection(read)):
        raise ValueError(f"{heard} recordings of the dev folders are in the windows of the read-out")


def recalled(out, call) -> None:
    """ValueError unless `call`, the arguments of the job that the run in `out` and its kept dev measures depend
    on, are those of the first start of the run, which keeps them as `call.json`: the key of a checkpoint
    (`loop.train`) has the questions, the shares and the streams alone, and it is read after the measures of a
    start (`run`); a kept dev measure (`watched`) has no key. A run with a checkpoint and no `call.json` was
    started as a plain run, which keeps none: it is not taken up with a `call` either."""
    file = Path(out, "call.json")
    if not (file.exists() or Path(out, "checkpoint.pt").exists()):
        Path(out).mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(call), encoding="utf-8")
        runs.commit()
    first = json.loads(file.read_text(encoding="utf-8")) if file.exists() else "a plain run"
    if first != call:
        raise ValueError(f"the run in {out} was started as {first}, not as {call}")


def window_groups(named, recorded=None) -> dict[str, list[Path]]:
    """The folders of windows named `named`, by the name that each source has in it. A name with a `/` is a folder
    on the volume of the runs; `jchat` is every finished part of J-CHAT, `jchat:<part>+<part>` the named parts
    (never a held-out one: `saplex.cloud.jchat.parts`; nor one with the sentences of the old rule:
    `jchat.check_sentences`); `read:<corpus>` is every finished part of the window audio
    of read speech of that corpus (`saplex.cloud.read_windows`, for the streaming ear; a held-out clip in a window
    raises: `heldout.check_clips`); any other is a folder of `windows` of Common Voice. With `recorded` (the parts
    of a run, by name as in `named`), `jchat` and `read:<corpus>` are exactly the parts recorded, not those found."""
    groups = {}
    for one in filter(None, named.split(",")):
        if one.partition(":")[0] == "read":
            root = Path(read_windows.ROOT, one.partition(":")[2])
            heldout.check_clips(root)
            names = (recorded or {}).get(one) or sorted(meta.parent.name for meta in root.glob("*/meta.json"))
            found = [root / name for name in names]
        elif one.partition(":")[0] == "jchat":
            names = (recorded or {}).get(one) or (one.partition(":")[2].split("+") if ":" in one else None)
            found = jchat.parts(jchat.ROOT, names)
            jchat.check_sentences(found)
        else:
            found = [Path(volume.RUNS_MOUNT if "/" in one else commonvoice.WINDOWS, one)]
        groups[one] = groups.get(one, []) + found
    return groups


def recorded_parts(out, named) -> dict[str, list[str]]:
    """The names of the parts of J-CHAT and of read speech that the run in `out` reads, by the name in `named`:
    those that the run recorded in `parts.json` at its start, else the parts that are finished now (recorded
    then), so that a resume reads the same parts even when a build has added some."""
    file = Path(out, "parts.json")
    if not file.exists():
        found = window_groups(named)
        made = {
            one: [folder.name for folder in folders]
            for one, folders in found.items()
            if one.startswith(("jchat", "read:"))
        }
        Path(out).mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(made), encoding="utf-8")
        runs.commit()
    return json.loads(file.read_text(encoding="utf-8"))


def window_folders(named) -> list[Path]:
    """The folders of the windows named `named` (see `window_groups`), one after the other."""
    return [folder for found in window_groups(named).values() for folder in found]


def dialogues(folders, split) -> list:
    """The records of the split `split` in the shards of `folders` on the volume of the runs. Records of `train`
    in a held-out voice raise (`saplex.datagen.heldout`)."""
    shards = [shard for folder in folders for shard in sorted(Path(volume.RUNS_MOUNT, folder, "shards").glob("*.tar"))]
    found = [one for shard in shards for one in read_shard(shard) if one["meta"].split == split]
    if split == "train":
        heldout.check(one["meta"].user_voice for one in found)
    return found


def user_turns(pairs) -> tuple[list[str], list]:
    """The turns of the user in the records of the split `train` as clips of stage 1a: the sentence and the codes
    of each. `pairs` are, on the volume of the runs, the folder of an audio run and that of the text run whose
    scripts it spoke: `records.json` names the lines that a record kept, the answers of the agent, and the user
    says the line before each."""
    texts, codes = [], []
    for audio, text in pairs:
        kept = json.loads(Path(volume.RUNS_MOUNT, audio, "records.json").read_text(encoding="utf-8"))["kept"]
        for record in dialogues([audio], "train"):
            number = record["meta"].id[-4:]
            script = Path(volume.RUNS_MOUNT, text, "scripts", f"{Path(text).name}-{number}.jsonl")
            lines = [json.loads(line)["display"] for line in script.read_text(encoding="utf-8").splitlines()]
            said = [lines[int(name[5:]) - 1] for name in kept if name[:4] == number]
            turns = [event for event in record["meta"].events if event["type"] == "user_turn"]
            for event, line in zip(turns, said, strict=True):
                texts.append(line)
                codes.append(record["user_codes"][event["start_f"] : event["end_f"] + 1])
    return texts, codes


def single_turns(folders, split) -> list:
    """The records of `dialogues` with one turn of the agent."""
    return [one for one in dialogues(folders, split) if one["fed"].tolist().count(SPEC.se) == 1]


def question(record, head, tail, answer=True, student=False) -> dict:
    """The example of stage 1b for a record with one turn: `head`, the frames of the user before the SE, `tail`,
    then the answer of the record and the end of a turn; without `answer`, the prompt that an answer follows.
    `wave` is the same audio for the thinker's own ear: mono, 16 kHz. With `student` the example is for the
    streaming ear: the wave is that of `duplex_data.user_wave` up to the SE, which both ears hear."""
    from saplex.train import duplex_data, thinker_data

    fed = record["fed"].tolist()
    se = fed.index(SPEC.se)
    stop = record["label"].tolist().index(SPEC.ss, se)
    written = [token for token in fed[se + 1 : stop] if token < SPEC.pad] if answer else []
    if student:
        wave = duplex_data.user_wave(record)[: thinker_data.STEP * se]
        return thinker_data.heard(head, wave, tail, [*written, japanese.END])
    import soundfile
    import soxr

    both, rate = soundfile.read(io.BytesIO(record["audio"]), dtype="float32", always_2d=True)
    wave = soxr.resample(both[: se * encode.SAMPLES * rate // encode.RATE, 0], rate, 16000)
    return thinker_data.spoken(head, record["user_codes"][:se], tail, [*written, japanese.END]) | {"wave": wave}


def cast(model):
    """The context of a forward pass of the thinker: bf16 on a GPU, where its trained parts are float32."""
    import torch

    kind = model.pin.device.type
    return torch.autocast(kind, torch.bfloat16, enabled=kind == "cuda")


def tutored(model, batch, base) -> tuple:
    """The logits of the thinker that hears the utterances of a micro-batch of `uttered` through the new ear, at
    the ids of their answers, and those of its teacher, without a gradient: the thinker that reads the sentences
    of the utterances, with the trained parts `base` (no LoRA)."""
    import torch

    from saplex.train import duplex_loss, thinker_loss

    written = [row[row != IGNORE].tolist() for row in batch["targets"]]
    with duplex_loss.as_reference(model, base), cast(model), torch.no_grad():
        teacher = japanese.written_logits(model.lm, batch["prompt"], written)
    with cast(model):
        return thinker_loss.target_logits(model, batch)[0], teacher


def bare(state) -> dict:
    """The trained parts `state` as the teacher of stage 1b reads with them: the LoRA of the thinker with B at
    zero; the ear's own LoRA stays."""
    return {key: value * (key[:5] != "lora." or ".B." not in key) for key, value in state.items()}


def distilled(model, batch, base):
    """The summed loss of stage 1b for a micro-batch of `uttered` with windows of stage 1a as `heard`, in two
    parts, the second made when the first is back-propagated (`thinker_loss.window`), so that the memory holds
    one graph at a time. First the distillation of the answers (`tutored`), an id with the `weights` of its example
    counted so many times; then the read-out loss of the windows, the mean of one to the mean of the other, so
    the ear goes on hearing what 1a taught it."""
    import torch

    from saplex.train import thinker_data, thinker_loss

    student, teacher = tutored(model, batch, base)
    weights = None
    if "weights" in batch:
        weights = torch.tensor([one for row in batch["weights"] for one in row], device=student.device)
    yield thinker_loss.distill(student, teacher, weights=weights)
    with cast(model):
        logits, targets = thinker_loss.target_logits(model, thinker_data.batch(batch["heard"], japanese.PAD))
        read = thinker_loss.nll(logits, targets) * len(teacher) / len(targets)
    yield read


def drift(model, batch, state):
    """The KL from the model with the trained parts `state` (the pack of stage 1b) to `model`, summed over the ids
    of the answers of a micro-batch of `uttered`, which both hear through their own ear: over the vocabulary
    without the control tokens, as in Eq. 9 (`duplex_loss.reference_logp`). The reference reads first: its pass
    puts its parts into the model for a while."""
    import numpy as np
    import torch

    from saplex.train import duplex_loss, thinker_loss

    keep, index = duplex_loss.kept(model), np.argwhere(np.asarray(batch["targets"]) != IGNORE)
    wanted = duplex_loss.reference_logp(model, state, batch, index, thinker_loss.inputs, keep)
    with cast(model):
        logits, _ = thinker_loss.target_logits(model, batch)
    given = torch.log_softmax(logits[:, keep].float(), -1)
    return (wanted.exp() * (wanted - given)).sum()


def held(model, batch, base, state, weight):
    """The loss of an update of stage 1b inside a later stage (plan v2): the parts of `distilled`, then `weight`
    times `drift`, which holds the answers to those of the pack of 1b, `state`. One graph at a time."""
    yield from distilled(model, batch, base)
    yield weight * drift(model, batch, state)


def strayed(model, made, worst, state) -> float:
    """`drift` an id of an answer on the examples `worst` of `made` (stage 1b, `staged`), without dropout and
    without a gradient: zero for a model that is the pack `state`."""
    import torch

    from saplex.train import thinker_data

    batch = thinker_data.batch([made[1](index) for index in worst], japanese.PAD)
    training = model.training
    model.eval()
    with torch.no_grad():
        value = drift(model, batch, state).item() / int((batch["targets"] != IGNORE).sum())
    model.train(training)
    return value


def beside(made, ears, share, settings, seed) -> tuple:
    """A stage with updates of stage 1b among its own (plan v2): `made` (`staged`) with an update that takes
    the windows of both kinds and, as a fourth part, the `aside` of `thinker_train.run`: of every 1,000 updates
    of a run with the seed `seed`, `share` are of the examples `ears` (those of stage 1b), in passes over them,
    with the settings `settings` of stage 1b (its `batch`; with `streams`, every second micro-batch is a stream
    batch, in turn from one such update to the next). Also returns, by kind (`stage`, `ear`), the updates made
    and their seconds, which grow with the run: those of this start, as a run that is taken up counts anew."""
    from saplex.train import thinker_train

    (lines, example, update), (asked, both, taught) = made, ears
    count = {"stage": [0, 0.0], "ear": [0, 0.0]}

    def aside(step):
        at = thinker_train.turn(seed, share, step)
        if at is not None:
            return thinker_train.drawn(len(asked), both, settings, seed, japanese.PAD, at, at)

    def either(model, window):
        kind, began = "ear" if "prompt" in window[0] else "stage", time.time()
        value = (taught if kind == "ear" else update)(model, window)
        count[kind] = [count[kind][0] + 1, count[kind][1] + time.time() - began]
        return value

    return (lines, example, either, aside), count


def sized(texts, clips, most) -> tuple[list[int], list[int]]:
    """Of each window of `audible` its size in a micro-batch, its frames and the characters of its sentence, which
    stand in for its tokens; and with `most` that of the stream of a stream batch that starts with it (`chain`)."""
    from saplex.train.thinker_data import STEP

    frames = [(last - first) // STEP for _, first, last in clips]
    alone = [size + len(text) for size, text in zip(frames, texts, strict=True)]
    streams = [
        sum(quiet + alone[at] for quiet, at in chain(frames, index, most))
        for index in range(len(frames) if most else 0)
    ]
    return alone, streams


def largest(sizes, count) -> list[int]:
    """The numbers of the `count` largest of `sizes`, the largest first."""
    return sorted(range(len(sizes)), key=lambda at: -sizes[at])[:count]


def staged(stage, records, windows, tok, persona, settings=None, state=None, taught=None, student=False, unheard=()):
    """The examples of stage `stage`: a line for each (the manifest), the function that makes one, and the update
    of an accumulation window (`thinker_train.run`). `records` are single turns, `windows` the folders of the
    windows (for stage 1a also a dict of the folders of each source, to which the `shares` of `settings` apply and
    for which `settings` gets `pools`), of which stage 1a takes those of at most `longest` frames of `settings` if
    that is not 0 and that have a sentence. Stage 1b
    takes the utterances of the folders `taught` (`teach`), each with one of the windows for the read-out, of which
    those of `unheard` are left out (`audible`: the windows that hold a recording of a dev question). The stages
    3a and 3b take their class weights and their beta from `settings`; `state` are the trained parts of their
    reference model. With `quiet` in `settings` the two channels of 3a have digital silence outside the question
    (`duplex_data.quiet_outside`); its reference reads the record as it is, as one stream. For 3b `records` are
    dialogues, cut behind `frames` frames of `settings`, and its reference reads the same two channels. For the
    stage `head` a head record has its positions of text where they stand (`duplex_data.scripted`), an example is
    cut behind `frames` positions and has `kl` (`duplex_data.calm`), where the KL from the reference is taken.

    With `student` the examples of 1a and 1b are for the streaming ear (`audible`, `listened`), and `settings`
    gets `worst`: the examples of the longest micro-batch (`fits`), for 1a the windows with the most frames and
    characters of the sentence (`sized`), for 1b the longest utterances (`uttered`), each with one of these
    windows as its read-out (an example of 1b is also made for such a pair: more than any micro-batch of the run
    holds). With `streams` in `settings`, the seconds of the longest stream, the windows of 1a and of the read-out
    of 1b also give the examples of stream batches (`listened`), and `settings` gets `worst_stream`: the same with
    the windows that start the longest streams. With `details` in `settings`, the answers of 1b have the weights
    of `uttered`. With `hold` in `settings`, stage 1b is read inside a later stage and its loss is `held`: `state`
    is then the pack of 1b, and for the audio adapter `settings` gets the `worst` of 1b too (`spans`). With `gaps`, the
    dialogues of 3b have some gaps of `gap_s` seconds (`duplex_data.long_gaps`, drawn with the id of the record). From
    stage 2 on a record has with `student` its `wave` (`duplex_data.user_wave`), cut and made quiet as its codes
    are; a record without the audio of its frames (`duplex_data.audio_checked`) raises before any example is made."""

    from saplex.train import duplex_data, duplex_loss, thinker_data, thinker_loss, thinker_train

    settings = settings or {}
    most = 16000 * settings.get("streams", 0) // thinker_data.STEP  # frames of the longest stream of a stream batch
    if stage == "1a":
        groups = windows if isinstance(windows, dict) else {"": windows}
        if student:
            kept = wanted(settings.get("longest", 0), DENSE, True)
            read = [audible(folders, "train", kept) for folders in groups.values()]
            made = [(texts, listened(texts, clips, tok, most)) for texts, clips in read]
            sizes = [sized(texts, clips, most) for texts, clips in read]
            for name, found in zip(("worst", "worst_stream"), zip(*sizes, strict=True), strict=True):
                if found := [size for one in found for size in one]:
                    settings[name] = largest(found, settings["batch"])
        else:
            made = [ear(folders, "train", tok, settings.get("longest", 0), DENSE, True) for folders in groups.values()]
        counts = [len(texts) for texts, _ in made]
        bounds = list(itertools.accumulate(counts))
        if shares := settings.get("shares"):
            settings["pools"] = thinker_train.pools(list(groups), counts, shares)

        def example(index, *how, **named):
            at = bisect.bisect_right(bounds, index)
            return made[at][1](index - sum(counts[:at]), *how, **named)

        return [text for texts, _ in made for text in texts], example, thinker_train.one_stream()
    head, tail = turn_parts(tok, persona)
    lines = [f"{one['meta'].id} {one['meta'].frames}" for one in records]
    if student:
        for one in records:
            duplex_data.audio_checked(one)

    def user(i):  # record i, with the user's wave for the streaming ear
        return records[i] | {"wave": duplex_data.user_wave(records[i])} if student else records[i]

    if stage == "1b":
        base = bare(state or {})
        heavy = settings.get("details", 0.0)
        tokens = japanese.vocabulary() if heavy else None
        lines, ask, sizes = uttered(taught, tok, head, tail, persona, student, heavy, tokens)
        count = settings.get("batch", 0)
        if student:
            texts, clips = audible(windows, "train", wanted(dense=DENSE), unheard)
            heard = listened(texts, clips, tok, most)
            for name, found in zip(("worst", "worst_stream"), sized(texts, clips, most), strict=True):
                if found:
                    settings[name] = list(zip(largest(sizes, count), largest(found, count), strict=False))
        else:
            texts, heard = ear(windows, "train", tok, dense=DENSE)
            if "hold" in settings:  # the key: a hold of 0.0 has the checks of plan v2 too (`strayed`)
                frames = spans(windows, "train", wanted(dense=DENSE))
                found = [size + len(text) for size, text in zip(frames, texts, strict=True)]
                settings["worst"] = list(zip(largest(sizes, count), largest(found, count), strict=False))

        def both(i, **how):  # utterance i goes with a window, spread over all; `fits` names the window too
            i, window = i if isinstance(i, tuple) else (i, i * len(texts) // len(lines))
            return ask(i) | {"heard": heard(window, **how)}

        loss = lambda m, b: distilled(m, b, base)  # noqa: E731
        if hold := settings.get("hold"):  # inside a later stage: the answers are held to the pack of 1b, `state`
            loss = lambda m, b: held(m, b, base, state, hold)  # noqa: E731
        return lines, both, thinker_train.one_stream(loss)
    if stage == "2":
        example = lambda i: thinker_data.single_turn(user(i), head, tail, SPEC, japanese.END)  # noqa: E731
        return lines, example, thinker_train.one_stream()
    if stage == "3a":
        alone = tok(thinker_data.PERSONA.format(persona)).input_ids

        def both(i):
            record = user(i)
            reference = duplex_data.one_stream(record, head, tail, SPEC, japanese.END)
            heard = duplex_data.quiet_outside(record) if settings.get("quiet") else {}
            return duplex_data.two_channel(record | heard, alone, SPEC) | {"reference": reference}

        weights, beta = settings.get("weights"), settings.get("beta")
        return lines, both, thinker_train.two_channels(state, weights, beta, japanese.PAD, thinker_loss.inputs)
    if stage in DIALOGUES:
        alone = tok(thinker_data.PERSONA.format(persona)).input_ids

        def cut(i):
            record = user(i)
            if settings.get("gaps") or settings.get("pauses"):
                record = gapped(record, settings)
            whole = duplex_data.two_channel(record, alone, SPEC)
            if stage == "head":
                whole = duplex_data.scripted(whole, records[i].get("script", ()), len(alone))
            example = duplex_data.cropped(whole, len(alone) + settings["frames"])
            return example | ({"kl": duplex_data.calm(example)} if stage == "head" else {"reference": example})

        weights, beta, read = settings["weights"], settings["beta"], duplex_loss.inputs
        parts = [] if stage == "head" else None
        return lines, cut, thinker_train.two_channels(state, weights, beta, japanese.PAD, read, parts)
    raise ValueError(f"this script has no examples for stage {stage}")


def reader(stage):
    """How a model of stage `stage` reads a batch of its examples."""
    from saplex.train import duplex_loss, thinker_loss

    return thinker_loss.inputs if stage in ("1a", "1b", "2") else duplex_loss.inputs


def spared(update, out, split=True):
    """The update `update` of an accumulation window (`staged`) that the memory of the GPU may fail: such a window
    is tried again as micro-batches of one example each (`thinker_data.split`: the same update in less memory),
    and if that fails too it makes no update, and a line of `out`/skipped.txt counts it. Without `split`, and
    for a window of stage 1b among those of a later stage (`beside`), it is not tried again: the read-out of stage
    1b is weighted by the micro-batch (`distilled`), so that single examples would make another update. The ROW-th
    window in a row that is left out is raised, so that a run does not go on without training. A window that fails
    again after a restart is counted again: the lines are at least the updates that were left out."""
    import torch

    from saplex.train import thinker_data

    row = 0

    def tried(model, window):
        nonlocal row
        ear = any("prompt" in batch for batch in window)  # of stage 1b, among those of a later stage
        for whole in (True, False) if split and not ear else (True,):
            try:
                batches = window if whole else [one for batch in window for one in thinker_data.split(batch)]
                made, row = update(model, batches), 0
                return made
            except torch.OutOfMemoryError:
                pass
            model.zero_grad(set_to_none=True)  # outside the handler, which holds the tensors of the failed window
            torch.cuda.empty_cache()
        with (Path(out) / "skipped.txt").open("a", encoding="utf-8") as noted:
            noted.write("out of memory\n")
        row += 1
        if row == ROW:
            raise torch.OutOfMemoryError(f"{ROW} updates in a row did not fit the memory of the GPU")
        return None

    return tried


def parted(update, out):
    """The update `update` of the head LoRA (`thinker_train.two_channels`) with a line of `out`/parts.jsonl for
    every update made: its `loss`, and by PARTS the mean cross-entropy (without weights) of the targets of that
    kind in its window and their number: `piece` a word piece where the pack is the reference, `read` one behind
    a delegation (a filler or a reading); and `kl`, the mean KL and the number of its positions. And `write()`,
    which appends the lines of the updates since the last one: called where a checkpoint is, so that a run that
    is taken up from one finds the lines of its updates and makes none of them twice."""
    lines = []

    def tried(model, window):
        del update.parts[:]  # a window that the memory failed is counted from its second try alone
        value = update(model, window)
        if value is not None:
            kl, calm = (sum(one[name] for one in update.parts) for name in ("kl", "calm"))
            nll, targets = (
                [sum(one[name][kind] for one in update.parts) for kind in range(max(PARTS) + 1)]
                for name in ("nll", "targets")
            )
            line = {"loss": value, "kl": [kl / calm if calm else None, calm]}
            line |= {name: [nll[k] / targets[k] if targets[k] else None, targets[k]] for k, name in PARTS.items()}
            lines.append(json.dumps(line) + "\n")
        return value

    def write():
        with (Path(out) / "parts.jsonl").open("a", encoding="utf-8") as noted:
            noted.write("".join(lines))
        del lines[:]

    return tried, write


def run(out, model, stage, settings, made, overfit, seed, deadline, commit, watch=None) -> dict:
    """Train `model` in stage `stage` on the examples `made` (see `staged`), the first `overfit` of them if that
    is not 0, in the folder `out`; `commit` is called at every checkpoint, and with `every` in `settings` the trained
    parts are also saved as `model-<step>.pt` (six digits) in `out`, so that each can be evaluated. `watch()` is
    called before the first step and after every checkpoint, and the run ends where it returns True (the early
    stopping of stage 1b: `watched`); a run that is taken up there trains no more. The stage `head` writes the
    parts of the loss of every update (`parted`) with its checkpoints. Returns the
    step that was reached, the number of examples, the last line of the log, the lines of `spared` (the updates
    that the memory of the GPU failed, or more) and, for an overfit of the stages from 2 on, the numbers of `timed`."""
    from saplex.model.thinker import save_trainable
    from saplex.train import thinker_train

    lines, example, update, *aside = made  # with the `aside` of `beside`, for a stage of plan v2
    update, parts = parted(update, out) if stage == "head" else (update, lambda: None)

    def snapshot(step):
        parts()
        if settings.get("every"):
            save_trainable(model, Path(out) / f"model-{step:06d}.pt")
        commit()
        return watch() if watch else False

    count = min(overfit or len(lines), len(lines))
    pooled = f"\n{settings['pools']}" if settings.get("pools") else ""  # a run with other shares is another run
    pooled += f"\nstreams {settings['streams']}" if settings.get("streams") else ""  # and one with other streams
    manifest = hashlib.sha256(("\n".join(lines[:count]) + pooled).encode()).hexdigest()
    asked = (count, example, japanese.PAD, seed, manifest, deadline, spared(update, out, stage != "1b"), snapshot)
    reached = None if watch and watch() else thinker_train.run(out, model, stage, settings, *asked, *aside)
    parts()  # those of a checkpoint at the deadline
    log = (
        (Path(out) / "log.jsonl").read_text(encoding="utf-8").splitlines() if (Path(out) / "log.jsonl").exists() else []
    )
    if reached is None:  # the run had stopped: its last checkpoint is where it stopped
        reached = json.loads(log[-1])["step"] if log else 0
    skipped = Path(out) / "skipped.txt"
    result = {"reached": reached, "examples": count, "log": json.loads(log[-1]) if log else None}
    result["skipped"] = len(skipped.read_text(encoding="utf-8").splitlines()) if skipped.exists() else 0
    if overfit and stage not in ("1a", "1b"):
        result |= timed(model, example, count, settings["batch"], read=reader(stage))
    return result


def timed(model, example, count, size, tokens=None, read=None) -> dict:
    """The numbers of a model on the first `count` examples of `example`, in batches of `size`: the pause tokens
    that the model gives exactly and within one step, its word pieces, its PAD, SE and SS, which two channels
    have, and the F1 of SE and of SS within two frames (`thinker_train.f1`); `delegate`, where a target
    delegates: these targets, those that the model gives, and the other word pieces at which it delegates; with
    `tokens`, the bytes of the vocabulary, also the error rate of the text of these word pieces against the text
    of the examples. `read` is how the model reads a batch (`reader`), one stream if not given."""
    from saplex.train import thinker_data, thinker_train

    batches = (
        thinker_data.batch([example(i) for i in range(k, min(k + size, count))], japanese.PAD)
        for k in range(0, count, size)
    )
    found = thinker_train.accuracies(model, batches, SPEC, *([read] if read else []))
    result = {name: found[name] for name in ("pause", "piece", "pad", "se", "ss")}
    result["f1"] = {name: thinker_train.f1([one[name] for one in found["events"]]) for name in ("se", "ss")}
    values = sorted({gold for gold, _ in found["steps"]})  # by the steps of the target: how many, exact, within one
    result["by_steps"] = {
        value: [sum(1 for gold, got in found["steps"] if gold == value and check(gold, got)) for check in CHECKS]
        for value in values
    }
    result["given"] = Counter(got for _, got in found["steps"]).most_common()  # the steps given, most frequent first
    pieces = [pair for wanted, given in found["written"] for pair in zip(wanted, given, strict=True)]
    asked = [(gold == DELEGATE, got == DELEGATE) for gold, got in pieces]
    if any(gold for gold, _ in asked):  # head records: the targets that delegate, those given, and others given so
        result["delegate"] = {"count": sum(gold for gold, _ in asked), "exact": sum(map(all, asked))}
        result["delegate"]["false"] = sum(got and not gold for gold, got in asked)
    if tokens:
        result["text"] = cer(
            [(japanese.text(tokens, gold), japanese.text(tokens, got)) for gold, got in found["written"]]
        )
    return result


def gapped(record, settings) -> dict:
    """`record` with the long gaps of the `gaps` and `gap_s` of `settings` (`duplex_data.gap_cuts`) and, with
    `pauses` (the share, and the run of the places), the pauses of `pause_s` inside the user's turns at the
    `places` of the record (`duplex_data.pause_cuts`), drawn with the id of the record: the same whenever it is
    read."""
    import numpy as np

    from saplex.train import duplex_data

    rng, cuts = np.random.default_rng(zlib.crc32(record["meta"].id.encode())), []
    if settings.get("gaps"):
        cuts += duplex_data.gap_cuts(record, settings["gaps"], settings["gap_s"], rng)
    if settings.get("pauses"):
        cuts += duplex_data.pause_cuts(record, settings["pauses"][0], settings["pause_s"], rng)
    return record | duplex_data.spliced(record, SPEC, cuts)


def placed(folders, run) -> list:
    """The training records of the dialogues in `folders`, each with its `places`: the frames between two words of
    a turn of the user that the run `run` of `scripts/user_side.py::places` found (`places.json`: by folder, by
    the id of the record). A folder or a record that the run did not read raises."""
    places = json.loads(Path(volume.RUNS_MOUNT, run, "places.json").read_text(encoding="utf-8"))
    return [
        one | {"places": places[folder][one["meta"].id]} for folder in folders for one in dialogues([folder], "train")
    ]


def frames_of(stage, one, settings) -> int:
    """The frames of the example of stage `stage` of the record `one`: in stage 2, whose example ends at the SS
    of the turn, the frame of that SS; else its frames, with `gaps` or `pauses` in `settings` those with its long
    gaps and its pauses (`gapped`), at most the `frames` at which the stage cuts, if it cuts."""
    if stage == "2":
        return list(one["label"]).index(SPEC.ss, list(one["fed"]).index(SPEC.se))
    spliced = settings.get("gaps") or settings.get("pauses")
    frames = len(gapped(one, settings)["fed"]) if spliced else one["meta"].frames
    return min(frames, settings.get("frames", frames))


def longest(stage, records, cut=0, settings=None) -> list:
    """The indices of `records` by the length of their example of stage `stage`, the longest first (`frames_of`,
    with the `settings` of the stage). For the stage `head`, whose examples are cut behind `cut` positions, by
    their positions and then the fewest positions of text first: the most frames, each with its target and most
    with the KL."""

    def size(one):
        if stage == "head":
            texts = len(one.get("script", ()))
            return min(one["meta"].frames + texts, cut), -texts
        return (frames_of(stage, one, settings or {}),)

    return sorted(range(len(records)), key=lambda at: [-part for part in size(records[at])])


def fits(model, stage, made, worst, stream=False) -> int:
    """The bytes of the memory of the GPU that the longest micro-batch of a run needs: the examples `worst` of
    `made` (see `staged`; with `stream`, as those of a stream batch) with the backward pass of stage `stage`, and
    the state of AdamW over what the stage trains. RuntimeError, before any update, if that is more than MARGIN of
    the memory; the peak of the memory is counted anew from here."""
    import torch

    from saplex.model.thinker import set_stage
    from saplex.train import thinker_data

    _, example, update = made
    named = set_stage(model, stage)
    how = {"stream": True} if stream else {}
    update(model, [thinker_data.batch([example(index, **how) for index in worst], japanese.PAD)])
    model.zero_grad(set_to_none=True)
    needed = torch.cuda.max_memory_allocated() + 2 * sum(4 * parameter.numel() for parameter in named.values())
    total = torch.cuda.mem_get_info()[1]
    if needed > MARGIN * total:
        raise RuntimeError(f"the longest micro-batch needs {needed / 2**30:.1f} GiB of {total / 2**30:.1f}")
    torch.cuda.reset_peak_memory_stats()
    return needed


def tone(samples, rng):
    """`samples` samples (mono, 16 kHz) of a room tone at the level of the live profile (LIVE), drawn with `rng`."""
    import soxr

    from saplex.datagen import timeline

    return soxr.resample(timeline.room_tone(3 * samples // 2 + 3, rng, *LIVE)[0], timeline.RATE, 16000)[:samples]


def stream(wave, seconds, seed, other=None) -> tuple:
    """A stream (mono, 16 kHz) of `seconds` seconds or more that ends with the clip `wave`, and its frames before
    the clip, which starts with a frame: room tone at the level of the live profile (LIVE, drawn with `seed`) and,
    with `other`, that clip in it, GAP seconds of the tone before `wave`."""
    import numpy as np

    from saplex.train.thinker_data import STEP

    talk = np.zeros(0, np.float32) if other is None else other
    lead = -(-max(16000 * seconds - len(wave), len(talk) + 16000 * GAP * (other is not None)) // STEP)
    quiet = tone(STEP * lead - len(talk), np.random.default_rng(seed))
    first = len(quiet) - 16000 * GAP * (other is not None)
    return np.concatenate([quiet[:first], talk, quiet[first:], wave]).astype(np.float32), lead


def last(model, batch):
    """What the decoder reads of a batch of one example whose wave is a stream (`stream`): the ear hears all of
    it, the decoder none of its first `lead` frames of audio."""
    import torch

    from saplex.train import thinker_loss

    audio = torch.as_tensor(batch["audio"][0])
    return thinker_loss.inputs(model, batch)[:, ~audio | (audio.cumsum(0) > batch["lead"][0])]


def listen(model, tok, tokens, clips) -> list[str]:
    """What a thinker with the streaming ear writes for `clips`, one batch, through the trainer's path
    (`thinker_train.write`) with the prompt of the model card: of each clip its wave (mono, 16 kHz) and the
    frames at its start that the ear hears and the decoder does not read (`last`; 0 for a clip alone)."""
    from saplex.train import thinker_data, thinker_train

    head, tail = (tok(part).input_ids for part in ASR)
    prompts = [thinker_data.heard(head, wave, tail, [japanese.END]) | {"lead": lead} for wave, lead in clips]
    written = thinker_train.write(model, prompts, japanese.NEW_TOKENS, japanese.END, japanese.PAD, last)
    return [japanese.text(tokens, ids) for ids in written]


def scored(file, index) -> tuple[list[dict], float]:
    """The rows that `heard_sets` kept in `file`, and their character error rate against the set as its index
    `index` has it now (`saplex.cloud.ear.pairs`: the references of the index, what was heard of an `unscored`
    clip left out). ValueError unless the other rows are those of its items in their order: the clip of an id is
    taken to be the one that was heard, so a set that is built again must keep the id of every clip."""
    rows = json.loads(Path(file).read_text(encoding="utf-8"))["rows"]
    wrong = f"the rows kept in {file} are not of the items of the set as it is now, in their order"
    return rows, cer(pairs(index, [row["id"] for row in rows], [row["heard"] for row in rows], wrong))["cer"]


def heard_sets(model, tok, tokens, names, out, deadline, more=(), against="") -> dict:
    """What a thinker with the streaming ear writes (`listen`) for the clips of the stored sets `names` (kind cer,
    one clip an item), in the batches of the native runner (`native.heard`): by set and row, the numbers of the
    row. The row `clip` is each clip alone, taken to 16 kHz by soxr. A set of `more` also has the row `down`, the
    clip through `ear.down` in the place of soxr, as the engine takes it to 16 kHz, and a row for each of STREAMS,
    the clip at the end of that stream (`stream`, with the next clip of the set as the other one); each of them
    has `shift`, its error rate less that of the clips alone (`saplex.cloud.ear.gap`: the clips of a dialogue drawn
    together, and `capped` in it). With `against`, a folder of rows on the volume of the runs, `clip` has its
    `shift` from the rows of the same set there (other clips or another order raise). Each row of a set is kept as
    `out`/<row>/<set>.json when it is done and not made again: its transcripts are scored again against the set as
    it is now (`scored`), so the rows of a set whose texts were written again need no ear. One that fails on the
    GPU is noted as `error` and the others go on."""
    import numpy as np
    import soxr
    import torch

    from saplex.eval import native
    from saplex.model.ear import KEEP, down

    def hear(clips):
        volume.check_deadline(deadline)
        return listen(model, tok, tokens, clips)

    def causal(pcm):
        samples = torch.as_tensor(np.pad(pcm, (0, -len(pcm) % 3)))[None]
        return down(samples, samples.new_zeros(1, KEEP))[0].numpy()

    found = {}
    for name in names:
        index = eval_sets.load(set_folder(name))
        items = index["items"]
        if index["kind"] != "cer" or any(len(item["clips"]) != 1 for item in items):
            raise ValueError(f"the set {name} is not of the kind cer with one clip an item")
        waves = [soxr.resample(item["clips"][0]["pcm"], eval_sets.RATE, 16000) for item in items]
        rows = {"clip": lambda at, waves=waves: (waves[at], 0)}
        if name in more:
            rows["down"] = lambda at, items=items: (causal(items[at]["clips"][0]["pcm"]), 0)
            for row, (seconds, talk) in STREAMS.items():
                rows[row] = lambda at, seconds=seconds, talk=talk, waves=waves: stream(
                    waves[at], seconds, at, waves[(at + 1) % len(waves)] if talk else None
                )
        kept, found[name] = {}, {}
        for row, make in rows.items():
            file, error = out / row / f"{name}.json", None
            if not file.exists():
                try:
                    made = native.heard(hear, items, [(make(at),) for at in range(len(items))])
                except RuntimeError as failed:
                    error = str(failed).splitlines()[0]
                if error:  # outside the handler, which holds the tensors of the failed call
                    torch.cuda.empty_cache()
                    found[name][row] = {"error": error}
                    continue
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(json.dumps(made, ensure_ascii=False, indent=1), encoding="utf-8")
                runs.commit()
            kept[row], rate = scored(file, index)
            found[name][row] = {"cer": rate}
            if row != "clip" and "clip" in kept:
                found[name][row]["shift"] = gap(index, kept[row], kept["clip"])
        if against and "clip" in kept:
            theirs = json.loads(Path(volume.RUNS_MOUNT, against, f"{name}.json").read_text(encoding="utf-8"))
            found[name]["clip"]["shift"] = gap(index, kept["clip"], theirs["rows"])
    return found


def pick(found, first, second) -> str | None:
    """The pack that stage 1b starts from, of the packs `found` (by name, the numbers of `heard_sets` against step
    0): the one with the lowest error rate on the set `first` among those that are not worse than step 0 on the
    set `second`, if that rate is lower than that of step 0; else None, which is step 0. A pack is worse only if
    the paired interval of its shift and that of its capped shift both lie above 0: text written on and on beyond
    a reference is no worse hearing. A pack with a row that failed (`error`) is not one of them."""

    def worse(shift):
        return shift["low"] > 0 and shift["capped"]["low"] > 0

    whole = [name for name, sets in found.items() if all("shift" in sets[one]["clip"] for one in (first, second))]
    fine = [name for name in whole if not worse(found[name][second]["clip"]["shift"])]
    best = min(fine, key=lambda name: found[name][first]["clip"]["cer"], default=None)
    return best if best and found[best][first]["clip"]["shift"]["diff"] < 0 else None


def heard_packs(out, model, tok, deadline, against) -> dict:
    """What every pack `model-<step>.pt` of the run in `out` hears of the sets DEV (`heard_sets`: the rows are kept
    below `out`/hear/<pack> and not made again), paired with the rows of step 0 in `against`; the pack that `pick`
    names; and for that pack the rows of `hear --rows` on the first set, its streams."""
    from saplex.model.thinker import load_trainable

    tokens, found = japanese.vocabulary(), {}
    for file in sorted(Path(out).glob("model-*.pt")):
        load_trainable(model, file)
        found[file.stem] = heard_sets(model, tok, tokens, DEV, Path(out, "hear", file.stem), deadline, (), against)
    best = pick(found, *DEV)
    if best:
        load_trainable(model, Path(out, f"{best}.pt"))
        found[best] = heard_sets(model, tok, tokens, DEV, Path(out, "hear", best), deadline, DEV[:1], against)
    return {"heard": found, "kept": best}


def heard_rows(model, tok, extractor, tokens, example, clips) -> list[dict]:
    """What both ears write for the clips `clips` (number of the test window, mono wave at 16 kHz), which are one
    batch: the thinker's own ear with the prompt of the model card, the new ear with the prompt of stage 1a (the
    streaming ear: the wave, with the prompt of the model card, `listen`)."""
    from saplex.model import lora
    from saplex.train import thinker_train

    with cast(model), lora.without(model.lm):
        own = japanese.transcribe(model.lm, tok, extractor, [wave for _, wave in clips])
    if model.ear is None:
        prompts = [example(index, written=False) for index, _ in clips]
        written = thinker_train.write(model, prompts, japanese.NEW_TOKENS, japanese.END, japanese.PAD)
        new = [japanese.text(tokens, ids) for ids in written]
    else:
        new = listen(model, tok, tokens, [(wave, 0) for _, wave in clips])
    return [{"own": japanese.text(tokens, a), "new": b} for a, b in zip(own, new, strict=True)]


def answered_rows(model, tok, extractor, tokens, questions, others) -> list[dict]:
    """The answers to the prompts `questions` (see `question`), which are one batch: through the thinker's own
    ear, through the new ear, and through the new ear with the audio of `others`, the prompts of other questions.
    `same_new` and `same_other`: whether the thinker says that the answer says what the first one says."""
    from saplex.model import lora
    from saplex.train import thinker_train

    with cast(model), lora.without(model.lm):
        counts, audio = japanese.features(model.lm, extractor, [one["wave"] for one in questions])
        own = japanese.generate(model.lm, tok, own_prompts(questions, counts), audio)
    limits = (japanese.NEW_TOKENS, japanese.END, japanese.PAD)
    new, other = (thinker_train.write(model, prompts, *limits) for prompts in (questions, others))
    texts = [[japanese.text(tokens, ids) for ids in rows] for rows in (own, new, other)]
    asked = [
        f"<|im_start|>user\n{SAME.format(first, second)}<|im_end|>\n<|im_start|>assistant\n"
        for answers in texts[1:]
        for first, second in zip(texts[0], answers, strict=True)
    ]
    with cast(model), lora.without(model.lm):
        said = [japanese.text(tokens, ids) for ids in japanese.generate(model.lm, tok, asked, max_new_tokens=4)]
    yes = [text.strip().lower().startswith("yes") for text in said]
    return [
        {"own": a, "new": b, "other": c, "same_new": yes[at], "same_other": yes[len(questions) + at]}
        for at, (a, b, c) in enumerate(zip(*texts, strict=True))
    ]


def own_prompts(questions, counts) -> list[list[int]]:
    """For each prompt of `question` the ids that the thinker's own ear reads in its place: the frames of the new
    ear replaced by the placeholders of the clip, `counts` of them."""
    made = []
    for one, count in zip(questions, counts, strict=True):
        ids, first = one["ids"].tolist(), int(one["audio"].argmax())
        made.append([*ids[:first], *[japanese.AUDIO] * count, *ids[first + int(one["audio"].sum()) :]])
    return made


def whole(model, batch):
    """What the decoder reads of a batch of one prompt of `conversed`: the turns before its last one, then that
    one, each as `thinker_loss.inputs` gives it, so the streaming ear hears every clip from an empty state."""
    import torch

    from saplex.train import thinker_data, thinker_loss

    turns = [thinker_data.batch([turn], japanese.PAD) for turn in batch["before"][0]] + [batch]
    return torch.cat([thinker_loss.inputs(model, turn) for turn in turns], 1)


def conversed(model, tok, tokens, persona, talks) -> list[str]:
    """What the thinker writes next in each of `talks`, one batch, through the trainer's path (`thinker_train.write`
    over `whole`): the clips of a conversation so far, its replies so far, one fewer (`native.converse`). The
    conversation is the layout of stage 1b turn after turn: the persona, the user's clip, the reply, `NEXT`, the
    next clip. A clip is its wave (mono, 16 kHz) for the streaming ear, its codes [T, 8] for the audio adapter."""
    from saplex.train import thinker_data, thinker_train

    head, tail = turn_parts(tok, persona)
    make = thinker_data.spoken if model.ear is None else thinker_data.heard
    prompts = []
    for clips, said in talks:
        heads = [head] + [tok(text + thinker_data.NEXT).input_ids for text in said]
        turns = [make(lead, one, tail, [japanese.END]) for lead, one in zip(heads, clips, strict=True)]
        prompts.append(turns[-1] | {"before": turns[:-1]})
    written = thinker_train.write(model, prompts, japanese.NEW_TOKENS, japanese.END, japanese.PAD, whole)
    return [japanese.text(tokens, ids) for ids in written]


def facts_of(model, tok, tokens, persona, name, deadline) -> dict:
    """The facts of the stored set `name` (kind facts, not sealed) through the thinker with the trained parts it
    has, either ear, in conversations of `conversed`: the numbers and rows of `native.facts`. The audio adapter
    reads the codes that `set_codes_job` kept of the clips; kept of a set as it was before, they raise."""
    import soxr

    from saplex.eval import native

    index = eval_sets.load(set_folder(name))
    if index["kind"] != "facts":
        raise ValueError(f"the set {name} is of the kind {index['kind']}, not facts")
    clips = [clip for item in index["items"] for clip in item["clips"]]
    if model.ear is None:
        texts, codes, starts, ends = stored([set_codes(name)], "test")
        if texts != [clip["text"] for clip in clips]:
            raise ValueError(f"the codes kept of the set {name} are not of its clips and texts as they are now")
        sounds = iter([codes[first:last] for first, last in zip(starts, ends, strict=True)])
    else:
        sounds = iter([soxr.resample(clip["pcm"], eval_sets.RATE, 16000) for clip in clips])
    talks = [[next(sounds) for _ in item["clips"]][: item["checks"][0]["turn"] + 1] for item in index["items"]]

    def reply(talks):
        volume.check_deadline(deadline)
        return conversed(model, tok, tokens, persona, talks)

    return native.facts(reply, index["items"], talks, WATCH)


def probed(model, tok, tokens, persona, records, deadline) -> dict:
    """The fact probe (spec 04, "Checks") through the thinker with the trained parts it has, either ear: its answer
    to the turn of each of `records`, the records of the probe, written turn by turn as `answer` asks the new ear
    (`question`). The right ones (`scoring.facts`: the answer writes the fact) and a row for each record."""
    from saplex.eval import scoring, tasks
    from saplex.train import duplex_data, thinker_train

    head, tail = turn_parts(tok, persona)
    student, traces = model.ear is not None, []
    for at in range(0, len(records), 8):
        volume.check_deadline(deadline)
        part = records[at : at + 8]
        if student:
            for one in part:
                duplex_data.audio_checked(one)
        asked = [question(one, head, tail, False, student) for one in part]
        written = thinker_train.write(model, asked, japanese.NEW_TOKENS, japanese.END, japanese.PAD)
        traces += [
            {"id": one["meta"].id, "text": japanese.text(tokens, ids)} for one, ids in zip(part, written, strict=True)
        ]
    right = scoring.facts(traces, json.loads(PROBE.read_text(encoding="utf-8")), tasks.FACT)["ids"]
    rows = [{"id": one["id"], "right": one["id"] in right, "reply": one["text"]} for one in traces]
    return {"right": len(right), "rows": rows}


def losses(model, example, chosen, base, deadline) -> list[float]:
    """The loss of the answers of stage 1b (`tutored`, `thinker_loss.distill`, no weights) per id of the answer,
    for each of the examples `chosen` of `example` (`uttered`), without dropout and without a gradient."""
    import torch

    from saplex.train import thinker_data, thinker_loss

    training, found = model.training, []
    model.eval()
    for at in range(0, len(chosen), 2 * WATCH):
        volume.check_deadline(deadline)
        batch = thinker_data.batch([example(index) for index in chosen[at : at + 2 * WATCH]], japanese.PAD)
        with torch.no_grad():
            student, teacher = tutored(model, batch, base)
            sizes = (batch["targets"] != IGNORE).sum(1).tolist()
            pairs = zip(student.split(sizes), teacher.split(sizes), strict=True)
            found += [thinker_loss.distill(mine, theirs).item() / len(mine) for mine, theirs in pairs]
    model.train(training)
    return found


def measured(model, tok, tokens, persona, dev, train, out, deadline, against) -> dict:
    """The dev measure of stage 1b for the pack that `model` holds (`saplex.train.guards`): `facts`, dev fact test
    v2 on the sets FACTS (`facts_of`); `dev`, its `replies` to the fresh questions of the folders `dev` (what they
    show is read from them: `guards.answered`); `loss`, the loss of the answers on these
    questions and on as many of the folders `train`, spread over them (`losses`); and `hear`, the first set of DEV
    with the LoRA of the thinker off, paired with the rows in `against` (`heard_sets`, kept below `out`/off):
    RuntimeError if that hearing failed, so that the measure is made again and not kept without it."""
    from saplex.model import lora
    from saplex.model.thinker import trainable_state
    from saplex.train import thinker_data, thinker_train

    head, tail = turn_parts(tok, persona)
    found = {"facts": {name: facts_of(model, tok, tokens, persona, name, deadline) for name in FACTS}}
    _, clips = audible(dev, "train")
    prompts, replies = [thinker_data.heard(head, clip(one), tail, [japanese.END]) for one in clips], []
    for at in range(0, len(prompts), 2 * WATCH):
        volume.check_deadline(deadline)
        written = thinker_train.write(model, prompts[at : at + 2 * WATCH], TEACH, japanese.END, japanese.PAD)
        replies += [japanese.text(tokens, ids) for ids in written]
    found["dev"] = {"replies": replies}
    base = bare(trainable_state(model))  # the teacher of `staged`
    found["loss"] = {}
    for name, folders in (("dev", dev), ("train", train)):
        lines, example, _ = uttered(folders, tok, head, tail, persona, True)
        chosen = japanese.spread(range(len(lines)), len(prompts))
        found["loss"][name] = losses(model, example, chosen, base, deadline)
    with lora.without(model.lm):
        found["hear"] = heard_sets(model, tok, tokens, DEV[:1], Path(out, "off"), deadline, (), against)
    if "shift" not in (row := found["hear"][DEV[0]]["clip"]):  # it failed on the GPU: no measure to keep (`watched`)
        raise RuntimeError(f"no hearing of {DEV[0]} against the rows of {against}: {row}")
    return found


def watched(out, model, start, measure) -> dict[int, dict]:
    """The dev measure of every pack of the run in `out`, by its step: of `start`, the pack that the run starts
    from, as step 0, and of every `model-<step>.pt`. Each is kept as `out`/dev/<step>.json when it is done and made
    (`measure(folder)`, with the pack loaded and the folder `out`/hear/model-<step> for its rows) only where that
    file is missing: a job that dies loses the measure it was in, and a run that is taken up makes what it lacks.
    After the checkpoint of a step the model holds that step again: its pack is the last one."""
    from saplex.model.thinker import load_trainable

    packs = {0: start} | {int(file.stem[6:]): file for file in sorted(Path(out).glob("model-*.pt"))}
    found = {}
    for step, file in packs.items():
        kept = Path(out, "dev", f"{step:06d}.json")
        if not kept.exists():
            load_trainable(model, file)
            made = measure(Path(out, "hear", f"model-{step:06d}"))
            kept.parent.mkdir(parents=True, exist_ok=True)
            kept.write_text(json.dumps(made, ensure_ascii=False), encoding="utf-8")
            runs.commit()
        found[step] = json.loads(kept.read_text(encoding="utf-8"))
    return found


def parts(folder, name) -> dict:
    """The codes that earlier starts of a run of `windows` kept for the windows `name`, by the number of the
    window."""
    import numpy as np

    codes = {}
    for file in sorted(Path(folder).glob(f"{name}-part-*.npz")):
        part = np.load(file)
        ends = part["ends"].tolist()
        codes |= {int(i): part["codes"][a:b] for i, a, b in zip(part["index"], [0, *ends[:-1]], ends, strict=True)}
    return codes


def keep_part(folder, name, tag, made):
    """Keep the codes `made` (by the number of the window) as the part `tag` of the windows `name`."""
    import numpy as np

    index, codes = list(made), list(made.values())
    ends = np.cumsum([len(one) for one in codes])
    np.savez(Path(folder, f"{name}-part-{tag}.npz"), index=index, codes=np.concatenate(codes), ends=ends)


def result_file(start, name):
    """Where the result `name` (`hear.json`) of a model `start` goes: in its run folder; for a file `model-<step>.pt`
    of the run under a name with the step (`hear-000020.json`), so that no result overwrites another."""
    one = Path(volume.RUNS_MOUNT, start)
    if one.suffix != ".pt":
        return one / name
    return one.parent / f"{Path(name).stem}{one.stem.removeprefix('model')}.json"


def pack_file(start) -> Path:
    """The file of the trained parts that `start` names: a run's `model.pt`, or a file of it that is named
    (`model-<step>.pt`, or the trainer's file of a pack)."""
    file = Path(volume.RUNS_MOUNT, start)
    return file if file.suffix == ".pt" else file / "model.pt"


def loaded(stand_in, start="", student=False):
    """The thinker with its trained parts (those of the run `start`, or of the file of a run that `start` names, if
    one is named), its tokenizer and its feature extractor. The keys of the pack say which ear the thinker has:
    with `ear.*` the streaming ear, a copy of the thinker's audio encoder made the student of `ear_train.BASE`
    (a new student for a stand-in), and so has a new thinker with `student`; else the audio adapter."""
    import copy

    import torch

    from saplex.model.thinker import Thinker, load_trainable
    from saplex.train import ear_train

    file = pack_file(start)
    if start:
        student = any(key.startswith("ear.") for key in torch.load(file, map_location="cpu", weights_only=True))
    japanese.verify("/root/locks/models.json", weights=not stand_in)
    lm, tok, extractor = japanese.load(stand_in)
    own = []
    if student:
        heard = copy.deepcopy(lm.audio_tower)
        ear_train.adopt(heard, None if stand_in else Path(volume.RUNS_MOUNT, ear_train.BASE))
        own = [heard, torch.from_numpy(extractor.mel_filters).float()]
    model = Thinker(lm, range(SPEC.pad, SPEC.se + 1), *own)
    if start:
        load_trainable(model, file)
    return model, tok, extractor


@app.function(gpu="H200", **HOST)
def student_job(run_id: str) -> dict:
    import torch

    from saplex.model.thinker import save_trainable, trainable_state

    torch.manual_seed(0)  # the LoRA of a new model
    model, _, _ = loaded(False, student=True)
    out = Path(volume.RUNS_MOUNT, TASK, run_id)
    out.mkdir(parents=True)
    save_trainable(model, out / "model.pt")
    runs.commit()
    sizes = {key: value.numel() for key, value in trainable_state(model).items()}
    return {"run": run_id, "keys": len(sizes), "ear": sum(size for key, size in sizes.items() if key[:4] == "ear.")}


@app.function(gpu="H200", **HOST)
def train_job(
    run_id: str,
    deadline: float,
    stage: str,
    settings: dict,
    where: str,
    start: str,
    persona: str,
    overfit: int,
    seed: int,
    heard: str,
    against: str = "",
    dev: str = "",
) -> dict:
    import torch

    from saplex.model import lora
    from saplex.model.thinker import load_trainable, save_trainable, trainable_state
    from saplex.train import thinker_train

    began = time.time()
    out = Path(volume.RUNS_MOUNT, TASK, run_id)
    model, tok, _ = loaded(False, start)
    student, own = model.ear is not None, settings.pop("student", {})
    if against and not (student and stage == ("1b" if dev else "1a")) or dev and not against:
        raise ValueError("--against is for stage 1a of a pack of the streaming ear, and with --dev for its stage 1b")
    settings |= own if student else {}  # the table of the stage file for a pack of the streaming ear
    if student and settings.get("ear") and not settings["unseen"]:
        raise ValueError("--v2 of a pack of the streaming ear needs --dev: no dev recording is read out")
    if dev:
        call = {"start": start, "data": where, "dev": dev, "against": against, "heard": heard}
        recalled(out, call | {"details": settings.get("details")})
    elif settings.get("v2") or (out / "call.json").exists():
        # A run of plan v2 is taken up with the arguments and the settings of its first start, and a run that kept
        # these is not taken up as a plain one: the key of its checkpoint may be the same (3a, 4a).
        recalled(out, {"start": start, "data": where, "heard": heard, "settings": settings})
    plain = stage in ("1a", "1b")  # their data are folders: windows, or the utterances of `teach`
    records = [] if plain else (dialogues if stage in DIALOGUES else single_turns)(where.split(","), "train")
    if settings.get("pauses"):  # with the places between two words, where the user may pause
        records = placed(where.split(","), settings["pauses"][1])
    state = {key: value.detach().clone() for key, value in trainable_state(model).items()}  # the reference of 3a, 3b
    named = where if stage == "1a" else heard  # the windows of 1a, and of the 1b read-out
    parts = recorded_parts(out, named) if plain or settings.get("ear") else {}
    windows = window_groups(named, parts)
    if not (stage == "1a" and settings.get("shares")):
        windows = [folder for found in windows.values() for folder in found]
    taught = window_folders(where) if stage == "1b" else None
    fresh_ones = stage == "1b" and (dev or settings.get("details"))  # the fresh questions: the leak checks
    asked = checked(taught) if fresh_ones else []
    unheard = set()
    if dev:
        unseen = window_folders(dev)
        rows = metas(unseen)
        read, mine = recordings(windows), {row["voice"] for row in rows if row["kind"] == "real"}
        unheard = {window for window, clips in read.items() if clips & mine}  # dev audio is not read out
        apart(rows, asked, set().union(*(clips for window, clips in read.items() if window not in unheard)))
    if "basis" in settings:  # the real conversations of M7-A9, when there are any: their share of what is drawn
        share, named = settings["basis"]
        real = dialogues(named.split(","), "train")
        settings["pools"] = thinker_train.pools(["", "basis"], [len(records), len(real)], {"basis": share})
        records += real
    if records and (student or settings.get("v2") or stage == "head"):  # the longest micro-batch first (`fits`)
        settings["worst"] = longest(stage, records, settings.get("frames", 0), settings)[: settings["batch"]]
    made = staged(stage, records, windows, tok, persona, settings, state, taught, student, unheard)
    worst = {
        name: fits(model, stage, made, settings[name], name == "worst_stream")
        for name in ("worst", "worst_stream")
        if settings.get(name)
    }
    if settings.get("v2") and records:
        worst["frames"] = frames_of(stage, records[settings["worst"][0]], settings)  # of the longest example
    drawn = {}
    if settings.get("ear"):  # plan v2: updates of stage 1b on the fresh questions among those of the stage
        own = settings.pop("ears")  # the settings of stage 1b, with its table for the ear of the pack
        heard_through = own.pop("student", {})
        own |= (heard_through if student else {}) | {
            "accumulate": settings["accumulate"],
            "hold": settings.get("hold", 0.0),
        }
        folders = window_folders(settings["asked"])
        rows = metas(window_folders(settings["unseen"])) if settings["unseen"] else []
        read, mine = recordings(windows), {row["voice"] for row in rows if row["kind"] == "real"}
        # As stage 1b leaves them out: of audio alone, so windows of codes with such a recording raise (`apart`).
        unheard = {window for window, clips in read.items() if student and clips & mine}
        apart(rows, checked(folders), set().union(*(clips for window, clips in read.items() if window not in unheard)))
        first = torch.load(pack_file(settings["anchor"]), map_location=model.pin.device, weights_only=True)
        if set(first) != set(state):
            raise ValueError(f"the pack {settings['anchor']} of --anchor is not of the ear of {start}")
        ears = staged("1b", [], windows, tok, persona, own, first, folders, student, unheard)
        for name in ("worst", "worst_stream"):
            if own.get(name):
                worst[f"ear_{name}"] = fits(model, stage, ears, own[name], name == "worst_stream")
        worst |= {"strayed": strayed(model, ears, own["worst"], first), "unheard": len(unheard)}
        if settings["anchor"] == start and worst["strayed"] > STRAY:
            raise RuntimeError(f"the model differs from the pack it was loaded from: {worst['strayed']} nats an id")
        made, drawn = beside(made, ears, round(1000 * settings["ear"]), own, seed)
    loaded_at, watch, spent = time.time(), None, []
    if dev:  # stage 1b: the dev measure of every pack, and the early stopping
        tokens, first = japanese.vocabulary(), Path(volume.RUNS_MOUNT, start)
        first = first if first.suffix == ".pt" else first / "model.pt"

        def measures():
            now = time.time()
            found = watched(
                out,
                model,
                first,
                lambda folder: measured(model, tok, tokens, persona, unseen, taught, folder, deadline, against),
            )
            for one in found.values():  # read each time: a kept measure has the replies, not how they were read
                one["dev"] |= guards.answered(one["dev"]["replies"], rows, asked)
            spent.append(time.time() - now)
            return found

        def watch():
            return guards.stalled([guards.score(one) for one in measures().values()])

    result = run(out, model, stage, settings, made, overfit, seed, deadline, runs.commit, watch) | worst
    if result["reached"] == settings["steps"]:
        if dev:  # a run that is taken up after it stopped at its last step holds another pack (`run`)
            load_trainable(model, out / f"model-{settings['steps']:06d}.pt")
        save_trainable(model, out / "model.pt")
    result |= {"run": run_id, "stage": stage, "steps": settings["steps"], "start": start, "data": where}
    if asked:
        kinds = Counter(row["kind"] for row in asked)
        result["questions"] = dict(kinds) | {"paired": sum(row["pair"] is not None for row in asked)}
    if dev:
        result["unheard"] = len(unheard)  # windows of the read-out left out: they hold a recording of a dev question
    result |= {key: settings[key] for key in ("shares", "every", "pools", "streams", "provisional") if key in settings}
    result |= {"drawn": drawn} if drawn else {}
    if parts:
        names = sorted(name for found in parts.values() for name in found)
        result["parts"] = {"count": len(names), "sha256": hashlib.sha256("\n".join(names).encode()).hexdigest()}
        result["parts"]["sentences_rule"] = 2  # of every J-CHAT part: `window_groups` raises for another
    watching = {"dev": sum(spent)} if dev else {}  # the dev measures so far, which `run` made: not of `train`
    result |= {"seconds": {"load": loaded_at - began, "train": time.time() - loaded_at - sum(spent)} | watching}
    result |= {"gpu": torch.cuda.get_device_name(), "allocated": torch.cuda.max_memory_allocated()}
    (out / "result.json").write_text(json.dumps(result), encoding="utf-8")
    runs.commit()
    if dev:
        found = measures()
        kept = list(found)[guards.best([guards.score(one) for one in found.values()])]
        result["dev"] = {
            step: guards.numbers(one) | {"worse": guards.worse(found[0], one, DEV[0])} for step, one in found.items()
        }
        result["kept"] = kept
        if watch() or result["reached"] == settings["steps"]:  # the run has ended: what the kept pack hears
            load_trainable(model, out / f"model-{kept:06d}.pt" if kept else first)
            rows = Path(out, "hear", f"model-{kept:06d}")
            result["heard"] = {"on": heard_sets(model, tok, tokens, DEV, rows, deadline, DEV[:1], against)}
            with lora.without(model.lm):
                result["heard"]["off"] = heard_sets(model, tok, tokens, DEV, rows / "off", deadline, (), against)
            result["seconds"]["hear"] = time.time() - began - sum(result["seconds"].values())
        (out / "result.json").write_text(json.dumps(result), encoding="utf-8")
        runs.commit()
    elif against and result["reached"] == settings["steps"]:  # in this container: the load is paid once
        result |= heard_packs(out, model, tok, deadline, against)
        result["seconds"]["hear"] = time.time() - loaded_at - result["seconds"]["train"]
        (out / "result.json").write_text(json.dumps(result), encoding="utf-8")
        runs.commit()
    return result


@app.function(
    image=codec,
    gpu="L4",
    cpu=4,
    memory=1024 * 24,
    retries=0,
    timeout=600,
    volumes={volume.MOUNT: models, volume.RUNS_MOUNT: runs},
    secrets=[modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])],
)
def reazon_job(run_id: str, deadline: float, first: int, count: int) -> dict:
    import numpy as np
    import soundfile
    import soxr
    from moshi.models import loaders

    began = time.time()
    out = Path(volume.RUNS_MOUNT, TASK, run_id)
    out.mkdir(parents=True, exist_ok=True)
    file = volume.snapshot(encode.REPO) / encode.FILE
    volume.verify("/root/locks/models.json", {"of the codec": {str(file.relative_to(volume.MOUNT))}.__contains__})
    mimi = loaders.get_mimi(str(file), device="cuda")
    mimi.set_num_codebooks(encode.CODEBOOKS)
    pool, folder = ThreadPoolExecutor(4), Path(tempfile.mkdtemp())
    reazon.fetch(reazon.TABLE, folder / "table.tsv", os.environ["HF_TOKEN"])
    with (folder / "table.tsv").open(encoding="utf-8") as lines:
        texts = reazon.sentences(lines, first, count)
    (folder / "table.tsv").unlink()

    def wave(blob):
        """The clip `blob` at the rate of the codec, filled up to whole frames; nothing of a clip that does not
        decode (the corpus has some), which is then left out."""
        try:
            samples, rate = soundfile.read(io.BytesIO(blob), dtype="float32", always_2d=True)
        except soundfile.LibsndfileError:
            return np.zeros(0, np.float32)
        heard = soxr.resample(samples.mean(axis=1), rate, encode.RATE)
        return np.pad(heard, (0, -len(heard) % encode.SAMPLES))

    longest = commonvoice.CLIP_MS * encode.RATE // 1000
    for number in range(first, first + count):
        part = out / f"part-{number:03x}.npz"
        if part.exists():  # of a start that the provider took away
            continue
        volume.check_deadline(deadline)
        reazon.fetch(reazon.shard(number), folder / "shard.tar", os.environ["HF_TOKEN"])
        # The longest go first into the codec, so the clips of one call are of one length.
        found = sorted(reazon.clips(folder / "shard.tar", texts), key=lambda clip: -len(clip[1]))
        names, codes = [], []
        for at in range(0, len(found), 4 * BATCH):
            rows = found[at : at + 4 * BATCH]
            waves = list(pool.map(wave, [blob for _, blob in rows]))
            short = [row for row, heard in enumerate(waves) if 0 < len(heard) <= longest]
            if short:
                codes += encode.encode_many(mimi, [waves[row] for row in short], "cuda")
                names += [rows[row][0] for row in short]
        part.with_suffix(".json").write_text(json.dumps([texts[name] for name in names], ensure_ascii=False), "utf-8")
        np.savez(part, codes=np.concatenate(codes), ends=np.cumsum([len(one) for one in codes]))
        runs.commit()
        print(f"archive {number:03x}: {len(names)} of {len(found)} clips after {time.time() - began:.0f} s")
    kept = sorted(out.glob("part-*.npz"))
    stored = [np.load(part) for part in kept]
    ends = np.cumsum(np.concatenate([np.diff(one["ends"], prepend=0) for one in stored]))
    np.savez(out / "train.npz", codes=np.concatenate([one["codes"] for one in stored]), ends=ends)
    said = [text for part in kept for text in json.loads(part.with_suffix(".json").read_text(encoding="utf-8"))]
    (out / "train.json").write_text(json.dumps(said, ensure_ascii=False), encoding="utf-8")
    for part in kept:
        part.unlink()
        part.with_suffix(".json").unlink()
    runs.commit()
    return {
        "run": run_id,
        "archives": [first, first + count],
        "clips": len(said),
        "hours": int(ends[-1]) * 0.08 / 3600,
        "seconds": time.time() - began,
    }


@app.function(gpu="H200", **HOST)
def hear_job(run_id: str, deadline: float, start: str, where: str, excluded: list) -> dict:
    began = time.time()
    model, tok, extractor = loaded(False, start)
    folder, tokens = Path(commonvoice.WINDOWS, where), japanese.vocabulary()
    names = json.loads((folder / "names.json").read_text(encoding="utf-8"))
    texts, example = ear([folder], "test", tok)
    kept, rows = [index for index, name in enumerate(names) if name not in excluded], []
    for at in range(0, len(kept), BATCH):
        volume.check_deadline(deadline)
        part = kept[at : at + BATCH]
        waves = [japanese.decode(Path(commonvoice.ROOT, "clips", names[index]).read_bytes())[0] for index in part]
        found = heard_rows(model, tok, extractor, tokens, example, list(zip(part, waves, strict=True)))
        rows += [
            {"clip": names[index], "reference": texts[index]} | one for index, one in zip(part, found, strict=True)
        ]
    result = {"run": run_id, "start": start, "clips": len(rows), "seconds": time.time() - began}
    result |= {ear: cer([(row["reference"], row[ear]) for row in rows]) for ear in ("own", "new")}
    result_file(start, "hear.json").write_text(
        json.dumps(result | {"rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    runs.commit()
    return result


def set_folder(name) -> Path:
    """The folder of the stored set `name` on a volume that a job mounts (`SETS`), or an error."""
    found = [Path(home, name) for home in SETS if Path(home, name, "index.json").exists()]
    if not found:
        raise FileNotFoundError(f"no set {name!r} below {' or '.join(SETS)}")
    return found[0]


def set_codes(name) -> Path:
    """The folder of the Mimi codes of the clips of the stored set `name` that `set_codes_job` made, in the format
    of the windows `test` of `hear`."""
    return Path(volume.RUNS_MOUNT, TASK, "set-codes", name)


@app.function(
    image=codec,
    gpu="L4",
    cpu=4,
    memory=1024 * 24,
    retries=0,
    timeout=900,
    volumes={
        volume.MOUNT: models,
        volume.RUNS_MOUNT: runs,
        commonvoice.MOUNT: data.with_mount_options(read_only=True),
    },
)
def set_codes_job(names: list) -> dict:
    """Mimi codes of every clip of the stored sets `names` (kind cer or facts) as windows `test`, for
    `hear_sets_job` and `facts_job`: the thinker's image has no codec."""
    import numpy as np
    from moshi.models import loaders

    file = volume.snapshot(encode.REPO) / encode.FILE
    volume.verify("/root/locks/models.json", {"of the codec": {str(file.relative_to(volume.MOUNT))}.__contains__})
    mimi = loaders.get_mimi(str(file), device="cuda")
    mimi.set_num_codebooks(encode.CODEBOOKS)
    found = {}
    for name in names:
        index = eval_sets.load(set_folder(name))
        if index["kind"] not in ("cer", "facts"):
            raise ValueError(f"the set {name} is of the kind {index['kind']}, not cer or facts")
        clips = [clip for item in index["items"] for clip in item["clips"]]
        waves = [np.pad(clip["pcm"], (0, -len(clip["pcm"]) % encode.SAMPLES)) for clip in clips]
        order = sorted(range(len(waves)), key=lambda at: -len(waves[at]))  # one length in a call
        coded = {}
        for at in range(0, len(order), BATCH):
            rows = order[at : at + BATCH]
            coded |= dict(zip(rows, encode.encode_many(mimi, [waves[row] for row in rows], "cuda"), strict=True))
        out = set_codes(name)
        out.mkdir(parents=True, exist_ok=True)
        codes = [coded[at] for at in range(len(waves))]
        np.savez(out / "test.npz", codes=np.concatenate(codes), ends=np.cumsum([len(one) for one in codes]))
        (out / "test.json").write_text(json.dumps([clip["text"] for clip in clips], ensure_ascii=False), "utf-8")
        found[name] = len(clips)
    runs.commit()
    return found


@app.function(gpu="H200", **HOST)
def hear_sets_job(run_id: str, deadline: float, start: str, names: list, more: list, against: str) -> dict:
    """The character error rate of both ears on every clip of the stored sets `names` (kind cer; the codes are
    those of `set_codes_job`), with the trained parts of `start` (a run, or a file `model-<step>.pt` of one). For a
    pack of the streaming ear, `heard_sets` with `more` and `against`: its kept rows are those of one pack, and
    a run that has them for another `start` raises before anything is loaded."""
    import soxr

    began = time.time()
    out = Path(volume.RUNS_MOUNT, TASK, run_id)
    out.mkdir(parents=True, exist_ok=True)
    mark = out / "start"
    if mark.exists() and mark.read_text(encoding="utf-8") != start:
        raise ValueError(f"the run {run_id} has the rows of {mark.read_text(encoding='utf-8')}, not of {start}")
    model, tok, extractor = loaded(False, start)
    tokens, found, every = japanese.vocabulary(), {}, {}
    if model.ear is None and (more or against):
        raise ValueError("--rows and --against are for a pack of the streaming ear")
    if model.ear is not None:
        mark.write_text(start, encoding="utf-8")
        found = heard_sets(model, tok, tokens, names, out, deadline, more, against)
        result = {"run": run_id, "start": start, "against": against, "sets": found, "seconds": time.time() - began}
        (out / "hear.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        runs.commit()
        return result
    for name in names:
        index = eval_sets.load(set_folder(name))
        clips = [(item["id"], clip["pcm"]) for item in index["items"] for clip in item["clips"]]
        waves = [soxr.resample(pcm, eval_sets.RATE, 16000) for _, pcm in clips]
        texts, example = ear([set_codes(name)], "test", tok)
        rows = []
        for at in range(0, len(waves), BATCH):
            volume.check_deadline(deadline)
            part = list(range(at, min(at + BATCH, len(waves))))
            heard = heard_rows(model, tok, extractor, tokens, example, [(one, waves[one]) for one in part])
            rows += [
                {"clip": clips[one][0], "reference": texts[one]} | row for one, row in zip(part, heard, strict=True)
            ]
        every[name] = rows
        found[name] = {"clips": len(rows)} | {
            who: cer([(row["reference"], row[who]) for row in rows])["cer"] for who in ("own", "new")
        }
    result = {"run": run_id, "start": start, "sets": found, "seconds": time.time() - began}
    (out / "hear.json").write_text(json.dumps(result | {"rows": every}, ensure_ascii=False, indent=1), "utf-8")
    runs.commit()
    return result


@app.function(gpu="H200", **HOST)
def facts_job(run_id: str, deadline: float, start: str, persona: str, against: str, probe: str = "") -> dict:
    """Dev fact test v2 (FACTS, `facts_of`) through the thinker with the trained parts of `start`, of either ear,
    kept as `<task>/<run id>/facts.json`. With `against`, the dev measure of a pack of stage 1b on the volume of the
    runs (`<task>/<run>/dev/<step>.json`): the facts of that pack less these, paired item by item
    (`paired.table`), for each set and under `all` for both. With `probe`, the records of the fact probe, the pack
    also answers it, as one more set `probe` (`probed`). `start` may name several packs of one ear, with commas:
    the thinker is loaded once and takes them in turn; `facts` are those of the first, and `later` has for each
    other pack its facts and, paired the same way, these less those of the first. The file is kept after each."""
    from saplex.eval import paired
    from saplex.model.thinker import load_trainable

    began = time.time()
    first, *others = start.split(",")
    model, tok, _ = loaded(False, first)
    tokens = japanese.vocabulary()
    records = single_turns([probe], "dev") if probe else []
    out = Path(volume.RUNS_MOUNT, TASK, run_id)
    out.mkdir(parents=True, exist_ok=True)

    def measured() -> dict:
        found = {name: facts_of(model, tok, tokens, persona, name, deadline) for name in FACTS}
        return found | ({"probe": probed(model, tok, tokens, persona, records, deadline)} if probe else {})

    def less(new, old) -> dict:
        mine, theirs = (
            {name: [row | {"id": f"{name}/{row['id']}"} for row in facts[name]["rows"]] for name in old if name in new}
            for facts in (old, new)
        )
        tables = {name: paired.table(mine[name], theirs[name]) for name in mine}
        return tables | {"all": paired.table(sum(mine.values(), []), sum(theirs.values(), []))}

    def kept() -> None:
        result["seconds"] = time.time() - began
        (out / "facts.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        runs.commit()

    result = {"run": run_id, "start": start, "against": against, "facts": measured()}
    if against:
        theirs = json.loads(Path(volume.RUNS_MOUNT, against).read_text(encoding="utf-8"))["facts"]
        result["paired"] = less(theirs, result["facts"])
    kept()
    for pack in others:
        load_trainable(model, pack_file(pack))  # ValueError for a pack of the other ear
        found = measured()
        result.setdefault("later", {})[pack] = {"facts": found, "paired": less(found, result["facts"])}
        kept()
    return result


@app.function(gpu="H200", **HOST)
def answer_job(run_id: str, deadline: float, start: str, where: str, persona: str, size: int, split: str) -> dict:
    from saplex.train import duplex_data

    began = time.time()
    model, tok, extractor = loaded(False, start)
    tokens, records = japanese.vocabulary(), single_turns(where.split(","), split)
    head, tail = turn_parts(tok, persona)
    student, rows = model.ear is not None, []
    if student:  # before the first batch, as `staged` does
        for one in records:
            duplex_data.audio_checked(one)
    for at in range(0, len(records), size):
        volume.check_deadline(deadline)
        part = range(at, min(at + size, len(records)))
        questions = [question(records[index], head, tail, False, student) for index in part]
        others = [question(records[(index + 1) % len(records)], head, tail, False, student) for index in part]
        found = answered_rows(model, tok, extractor, tokens, questions, others)
        rows += [{"id": records[index]["meta"].id} | one for index, one in zip(part, found, strict=True)]
    result = {"run": run_id, "start": start, "questions": len(rows), "seconds": time.time() - began}
    result |= {name: sum(row[name] for row in rows) for name in ("same_new", "same_other")}
    result |= {"equal_new": sum(row["own"] == row["new"] for row in rows)}
    result_file(start, "answer.json").write_text(
        json.dumps(result | {"rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    runs.commit()
    return result


@app.function(gpu="H200", **HOST)
def teach_job(run_id: str, deadline: float, where: str, persona: str, count: int) -> dict:
    import numpy as np

    began = time.time()
    out = Path(volume.RUNS_MOUNT, TASK, run_id)
    model, tok, _ = loaded(False)
    chosen = []
    for folder in window_folders(where):
        texts, codes, starts, ends = stored([folder], "train")
        chosen += [(texts[at], codes[starts[at] : ends[at]]) for at in japanese.spread(range(len(texts)), count)]

    def write(prompts):
        with cast(model):
            return japanese.generate(model.lm, tok, prompts, max_new_tokens=TEACH)

    prompts = [japanese.chat_prompt(persona, text) for text, _ in chosen]
    answers, numbers = japanese.batched(prompts, write, deadline, most=8 * japanese.MOST)
    answers = [row[: row.index(japanese.END) + 1] if japanese.END in row else row for row in answers]
    out.mkdir(parents=True, exist_ok=True)
    ends = np.cumsum([len(codes) for _, codes in chosen])
    np.savez(out / "train.npz", codes=np.concatenate([codes for _, codes in chosen]), ends=ends)
    (out / "train.json").write_text(json.dumps([text for text, _ in chosen], ensure_ascii=False), encoding="utf-8")
    (out / "answers.json").write_text(json.dumps(answers), encoding="utf-8")
    runs.commit()
    result = {"run": run_id, "data": where, "utterances": len(chosen), "seconds": time.time() - began}
    return result | {name: numbers[name] for name in ("tokens", "cut", "batch")}


@app.function(gpu="H200", **HOST)
def pauses_job(
    run_id: str, deadline: float, start: str, where: str, persona: str, size: int, stage: str, quiet: bool
) -> dict:
    began = time.time()
    model, tok, _ = loaded(False, start)
    records = (dialogues if stage in DIALOGUES else single_turns)(where.split(","), "dev")
    _, example, _ = staged(stage, records, None, tok, persona, {"quiet": quiet} | WHOLE, student=model.ear is not None)
    result = {"run": run_id, "start": start, "stage": stage, "quiet": quiet, "turns": len(records)}
    # No text of a dialogue: `japanese.text` ends at the first END, which would drop the later turns.
    tokens = None if stage in DIALOGUES else japanese.vocabulary()
    result |= timed(model, example, len(records), size, tokens, reader(stage))
    result |= {"seconds": time.time() - began}
    # A model has both files: the model of 3a reads the dialogues too.
    name = "dialogues.json" if stage in DIALOGUES else "pauses.json"
    result_file(start, name).write_text(json.dumps(result), encoding="utf-8")
    runs.commit()
    return result


@app.function(
    image=codec,
    gpu="L4",
    cpu=4,
    memory=1024 * 24,
    retries=0,
    timeout=600,
    volumes={volume.MOUNT: models, commonvoice.MOUNT: data},
    secrets=[modal.Secret.from_name("mdc", required_keys=["MDC_API_KEY"])],
)
def windows_job(run_id: str, deadline: float, count: int, most: int, seed: int, skip: int) -> dict:
    import numpy as np
    import soundfile
    import soxr
    from moshi.models import loaders

    began = time.time()
    out = Path(commonvoice.WINDOWS, run_id)
    start = len(list(out.glob("attempt-*")))  # a start that the provider took away goes on from the parts it kept
    if start >= TRIES:
        raise RuntimeError(f"{out} was started {start} times and is not started again")
    volume.claim(out / f"attempt-{start}", data.commit)  # before the request that spends a download
    file = volume.snapshot(encode.REPO) / encode.FILE
    volume.verify("/root/locks/models.json", {"of the codec": {str(file.relative_to(volume.MOUNT))}.__contains__})
    archive = Path(tempfile.mkdtemp(), "archive.tar.gz")
    commonvoice.fetch_archive(os.environ["MDC_API_KEY"], archive)
    volume.check_deadline(deadline)
    names = {"validated.tsv", "test.tsv", "dev.tsv", "clip_durations.tsv"}
    tables = {name: commonvoice.rows(blob) for name, blob in commonvoice.read_members(archive, names).items()}
    durations = {row["clip"]: int(row["duration[ms]"]) for row in tables["clip_durations.tsv"]}
    held = tables["test.tsv"] + tables["dev.tsv"]
    # The windows behind the first `skip` of the same seed: the clips that an earlier run did not take.
    chosen = commonvoice.windows(tables["validated.tsv"], held, durations, skip + count, most, f"M2-05:{seed}")[skip:]
    print(f"{len(tables['validated.tsv'])} validated rows, {len(chosen)} windows after {time.time() - began:.0f} s")
    clips = commonvoice.read_members(archive, {clip["path"] for window in chosen for clip in window})
    archive.unlink()
    whole = [all(clip["path"] in clips for clip in window) for window in chosen]  # the same choice at every start
    fetched = time.time()
    print(f"{len(clips)} clips, {sum(whole)} whole windows after {fetched - began:.0f} s")
    mimi = loaders.get_mimi(str(file), device="cuda")
    mimi.set_num_codebooks(encode.CODEBOOKS)
    pool = ThreadPoolExecutor(4)

    def wave(blobs):
        """The clips `blobs` one after the other at the rate of the codec, filled up to whole frames."""
        heard = []
        for blob in blobs:
            samples, rate = soundfile.read(io.BytesIO(blob), dtype="float32", always_2d=True)
            heard.append(soxr.resample(samples.mean(axis=1), rate, encode.RATE))
        joined = np.concatenate(heard)
        return np.pad(joined, (0, -len(joined) % encode.SAMPLES))

    def keep(name, sets, texts):
        """Write the codes of the windows `sets` (the clips of each; None for a window that is left out) and
        their sentences. The longest go first into the codec, so the windows of one call are of one length;
        every PART calls what was made is kept, and a later start does not make it again."""
        codes = parts(out, name)
        todo = [index for index, blobs in enumerate(sets) if blobs and index not in codes]
        todo.sort(key=lambda index: -sum(len(blob) for blob in sets[index]))
        for at in range(0, len(todo), PART * BATCH):
            made = {}
            for first in range(at, min(at + PART * BATCH, len(todo)), BATCH):
                volume.check_deadline(deadline)
                rows = todo[first : first + BATCH]
                waves = list(pool.map(wave, [sets[index] for index in rows]))
                made |= dict(zip(rows, encode.encode_many(mimi, waves, "cuda"), strict=True))
            keep_part(out, name, f"{start}-{at:06d}", made)
            data.commit()
            codes |= made
            print(f"{name}: {len(codes)} windows after {time.time() - began:.0f} s")
        order = sorted(codes)
        ends = np.cumsum([len(codes[index]) for index in order])
        np.savez(out / f"{name}.npz", codes=np.concatenate([codes[index] for index in order]), ends=ends)
        (out / f"{name}.json").write_text(json.dumps([texts[i] for i in order], ensure_ascii=False), encoding="utf-8")
        for kept in out.glob(f"{name}-part-*.npz"):
            kept.unlink()
        return int(ends[-1])

    probe = json.loads(Path(commonvoice.ROOT, "references.json").read_text(encoding="utf-8"))
    tested = sorted(probe)
    frames = {
        "test": keep(
            "test",
            [[Path(commonvoice.ROOT, "clips", name).read_bytes()] for name in tested],
            [probe[n] for n in tested],
        )
    }
    (out / "names.json").write_text(json.dumps(tested), encoding="utf-8")
    sets = [
        [clips[clip["path"]] for clip in window] if kept else None for window, kept in zip(chosen, whole, strict=True)
    ]
    frames["train"] = keep("train", sets, ["".join(clip["sentence"] for clip in window) for window in chosen])
    data.commit()
    return {
        "run": run_id,
        "starts": start + 1,
        "windows": sum(whole),
        "clips": sum(len(window) for window, kept in zip(chosen, whole, strict=True) if kept),
        "validated": len(tables["validated.tsv"]),
        "hours": {name: count * 0.08 / 3600 for name, count in frames.items()},
        "seconds": {"fetch": fetched - began, "encode": time.time() - fetched},
    }


@app.function(**HOST | {"cpu": 4, "memory": 1024 * 16})
def turns_job(run_id: str, pairs: list) -> dict:
    import numpy as np

    out = Path(volume.RUNS_MOUNT, TASK, run_id)
    texts, codes = user_turns(pairs)
    out.mkdir(parents=True)
    np.savez(out / "train.npz", codes=np.concatenate(codes), ends=np.cumsum([len(one) for one in codes]))
    (out / "train.json").write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
    runs.commit()
    return {"run": run_id, "turns": len(texts), "frames": sum(len(one) for one in codes)}


@app.function(**HOST | {"cpu": 4, "memory": 1024 * 16})
def check_job() -> dict:
    """Every step of the other jobs on the stand-in for the thinker, with made-up windows and records."""
    import numpy as np
    import soundfile
    import torch

    from saplex.datagen.schema import DialogueMeta
    from saplex.model.thinker import STUDENT, load_trainable, save_trainable, trainable_state

    model, tok, extractor = loaded(True)
    rng, folder, tokens = np.random.default_rng(0), Path(tempfile.mkdtemp()), japanese.vocabulary()
    lengths, sentence = [30, 45, 60, 20], "これは試験のための文です。"
    for name in ("train", "test"):
        np.savez(folder / f"{name}.npz", codes=rng.integers(2048, size=(sum(lengths), 8)), ends=np.cumsum(lengths))
        (folder / f"{name}.json").write_text(
            json.dumps([sentence] * len(lengths), ensure_ascii=False), encoding="utf-8"
        )
    answer = tok("はい、そうです。").input_ids + [japanese.END]
    (folder / "answers.json").write_text(json.dumps([answer] * len(lengths)), encoding="utf-8")  # as `teach` writes
    detail = {"type": "name", "surface": "はい", "forms": ["はい"]}  # of a fresh question: weighted in the answer
    (folder / "meta.json").write_text(json.dumps([{"details": [detail]}] * len(lengths)), encoding="utf-8")

    def record(index):
        answer, quiet = tok("はい、そうです。").input_ids, 25 + index
        pause = [SPEC.pause[1], IGNORE]
        fed = [SPEC.ss] + [SPEC.pad] * (quiet - 1) + [SPEC.se, SPEC.epad]
        label = [IGNORE] + [SPEC.pad] * (quiet - 1) + [SPEC.se, IGNORE]  # the forced frames are no targets
        for token in answer:
            fed, label = fed + [token, SPEC.pad, SPEC.epad], label + [token, *pause]
        fed, label = np.array(fed + [SPEC.ss, SPEC.pad]), np.array(label + [SPEC.ss, SPEC.pad])
        blob = io.BytesIO()
        soundfile.write(blob, 0.1 * rng.standard_normal((len(fed) * encode.SAMPLES, 2)), encode.RATE, format="FLAC")
        meta = DialogueMeta.from_json(json.dumps(META | {"id": f"check-{index}", "frames": len(fed)}))
        codes = rng.integers(2048, size=(len(fed), 8))
        return {"meta": meta, "fed": fed, "label": label, "user_codes": codes, "audio": blob.getvalue()}

    records = [record(index) for index in range(4)]
    settings = {"steps": 2, "batch": 2, "accumulate": 2, "weights": [0.0, 0.3, 1.5, 1.0, 1.5, 1.5], "beta": 0.8}
    settings |= {"frames": 30}
    rates = {"1a": {"adapter": 1e-4, "lora": 1e-4}, "1b": {"adapter": 1e-4, "lora": 1e-4}}
    rates["2"] = {"lora": 1e-4, "rows": 1e-3}
    rates["3a"], rates["3b"] = rates["2"], rates["2"] | {"proj": 1e-4, "adapter": 1e-4}
    rates["4a"] = rates["4b"] = rates["3b"]
    rates["head"] = {"lora": 1e-4}
    result = {}
    for stage in rates:
        state = {key: value.detach().clone() for key, value in trainable_state(model).items()}
        made = staged(stage, records, [folder], tok, "persona", settings, state, [folder])
        out = folder / stage
        result[stage] = run(
            out, model, stage, settings | {"rates": rates[stage]}, made, 4, 0, time.time() + 600, lambda: None
        )
        save_trainable(model, out / "model.pt")
        before = {key: value.detach().clone() for key, value in trainable_state(model).items()}
        load_trainable(model, out / "model.pt")
        result[stage]["kept"] = all(torch.equal(value, before[key]) for key, value in trainable_state(model).items())
    _, example = ear([folder], "test", tok)
    waves = [0.1 * rng.standard_normal(16000 * (2 + index)).astype(np.float32) for index in range(2)]
    result["hear"] = heard_rows(model, tok, extractor, tokens, example, list(enumerate(waves)))
    # The same folder with its audio, for a thinker with the streaming ear: 1a, the pack, 1b from the pack.
    noise = 0.1 * rng.standard_normal(sum(lengths) * 1280).astype(np.float32)
    soundfile.write(folder / "audio.flac", noise, 16000, format="FLAC")
    heard, start = loaded(True, student=True)[0], ""
    for stage, groups in (("1a", ("adapter",)), ("1b", ("adapter", "lora"))):
        out = folder / f"student-{stage}"
        heard = loaded(True, start)[0] if start else heard
        state = {key: value.detach().clone() for key, value in trainable_state(heard).items()}
        own = settings | {"rates": dict.fromkeys(groups, 1e-4), "details": 2.5, "streams": 4}
        made = staged(stage, records, [folder], tok, "persona", own, state, [folder], student=True)
        result[out.name] = run(out, heard, stage, own, made, 4, 0, time.time() + 600, lambda: None)
        result[out.name]["weights"] = made[1](0).get("weights")
        save_trainable(heard, out / "model.pt")
        start = str(out / "model.pt")  # a path from the root: `loaded` reads it as it is
    for stage in ("2", "3a", "3b"):  # the records with their audio through `ear.down`, from the pack of 1b
        state = {key: value.detach().clone() for key, value in trainable_state(heard).items()}
        own = settings | {"rates": dict.fromkeys(STUDENT[stage], 1e-4)}
        made = staged(stage, records, [folder], tok, "persona", own, state, student=True)
        result[f"student-{stage}"] = run(
            folder / f"student-{stage}", heard, stage, own, made, 4, 0, time.time() + 600, lambda: None
        )
    streams = [(waves[0], 0), stream(waves[1], 4, 0), stream(waves[0], 4, 1, waves[1])]
    result["student-hear"] = listen(heard, tok, tokens, streams)
    talks = [(waves, ["はい。"]), (waves[:1], [])]  # a conversation in its second turn and one in its first
    result["student-converse"] = conversed(heard, tok, tokens, "persona", talks)
    head, tail = turn_parts(tok, "persona")
    questions = [question(one, head, tail, answer=False) for one in records[:2]]
    others = [question(one, head, tail, answer=False) for one in records[2:]]
    result["answer"] = answered_rows(model, tok, extractor, tokens, questions, others)
    asked = [[question(one, head, tail, False, True) for one in part] for part in (records[:2], records[2:])]
    result["student-answer"] = answered_rows(heard, tok, extractor, tokens, *asked)
    result["student-hear-rows"] = heard_rows(heard, tok, extractor, tokens, None, list(enumerate(waves)))
    result["parameters"] = {key: list(value.shape) for key, value in list(trainable_state(model).items())[:8]}
    return result


META = {
    "split": "train",
    "stage": ["1b", "2", "3a", "3b"],
    "seed": 0,
    "persona": "",
    "agent_voice": "a000",
    "user_voice": "u000",
    "noise_dbfs": -96.0,
    "events": [],
    "heard_tokens": {},
    "gen": {},
    "rights_id": "check",
}


def usd(gpu, cores=CORES, gib=GIB) -> float:
    """The list price of a second of a job of this app on the GPU `gpu`."""
    return japanese.price(json.loads((ROOT / "locks" / "prices.json").read_text(encoding="utf-8")), cores, gib, gpu)


def persona() -> str:
    return (ROOT / "configs" / "persona_ja.txt").read_text(encoding="utf-8").strip()


@app.local_entrypoint()
def check():
    print(json.dumps(check_job.with_options(timeout=1800).spawn().get(), ensure_ascii=False, indent=1))


@app.local_entrypoint()
def student():
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    print(student_job.with_options(timeout=1200).spawn(run_id).get())


@app.local_entrypoint()
def windows(count: int = 16000, most: int = 12, seed: int = 0, minutes: int = 180, skip: int = 0):
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    print(f"run {run_id} on L4: at most ${60 * minutes * usd('L4', 4, 24):.2f} at list price")
    job = windows_job.with_options(timeout=60 * minutes)
    result = job.spawn(run_id, time.time() + 60 * minutes, count, most, seed, skip).get()
    print(f"{result}, ${sum(result['seconds'].values()) * usd('L4', 4, 24):.2f}")


@app.local_entrypoint()
def turns(data: str, minutes: int = 60):
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    job = turns_job.with_options(timeout=60 * minutes)
    print(job.spawn(run_id, [pair.split("=") for pair in data.split(",")]).get())


@app.local_entrypoint()
def train(
    stage: str,
    data: str,
    start: str = "",
    overfit: int = 0,
    steps: int = 0,
    seed: int = 0,
    gpu: str = "H200",
    minutes: int = 60,
    run: str = "",
    scale: float = 1.0,
    longest: int = 0,
    quiet: bool = False,
    heard: str = "",
    shares: str = "",
    every: int = 0,
    against: str = "",
    dev: str = "",
    v2: bool = False,
    fraction: float = 1.0,
    anchor: str = "",
    asked: str = "",
    basis: str = "",
    final: bool = False,
    unheld: bool = False,
    pauses: str = "",
):
    run_id = run or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    data = stage_data(data)  # `<manifest>.json:<stage>`: the folders of the stage in a manifest of the user side
    stages = ROOT / "configs" / "stages"
    settings = tomllib.loads((stages / f"{stage}.toml").read_text(encoding="utf-8"))
    table = settings.pop("v2", {})  # the settings of stage C of plan v2: read with `--v2` alone
    if v2:
        settings |= table | {"v2": True}
        if unheld:  # the stage without what pulls it to stage 1b: no updates of 1b, no KL to its pack
            settings = {key: value for key, value in settings.items() if key not in ("ear", "hold")}
        if pauses:  # `<run of the places>:<share>`: the user pauses inside that share of the turns with a place
            if stage not in DIALOGUES:
                raise ValueError(f"--pauses is for the stages of dialogues, not {stage}")
            folder, _, share = pauses.rpartition(":")
            settings |= {"pauses": [float(share), folder], "pause_s": list(PAUSE_S)}
        if settings.get("ear"):
            if not (anchor and asked and heard):
                raise ValueError(f"--v2 of stage {stage} needs --anchor, --asked and --heard")
            settings |= {"anchor": anchor, "asked": asked, "unseen": dev}  # the dev questions: not read out
            dev = ""  # not a run of stage 1b: no dev measure
            settings["ears"] = tomllib.loads((stages / "1b.toml").read_text(encoding="utf-8"))
        if basis:
            settings["basis"] = [settings["basis"], basis]
        else:
            settings.pop("basis", None)
    elif anchor or asked or basis or unheld or pauses:
        raise ValueError("--anchor, --asked, --basis, --unheld and --pauses are for --v2")
    if final and stage != "head":
        raise ValueError(f"--final is for the stage head only, not {stage}")
    if stage == "head":
        settings["provisional"] = not final  # a head LoRA is for testing only unless the run says otherwise
    # The first: over the second for the streaming ear; before it, so that what it lacks is scaled once.
    for one in (settings.get("student", {}), settings):
        one["steps"] = steps or round(fraction * one.get("steps", settings["steps"]))
        one["rates"] = {group: scale * rate for group, rate in one.get("rates", settings["rates"]).items()}
        if every or fraction != 1.0:
            one["every"] = every or max(1, round(fraction * EVERY))
    if longest:
        settings["longest"] = longest
    if quiet:
        settings["quiet"] = True
    if shares and stage != "1a":
        raise ValueError(f"--shares is for stage 1a only, not {stage}")
    if shares and overfit:
        raise ValueError("--overfit cannot be used with --shares: the pools are drawn over all the windows")
    if shares:
        settings["shares"] = {
            name: float(share) for name, _, share in map(lambda one: one.partition("="), shares.split(","))
        }
    print(f"run {run_id} on {gpu}: at most ${60 * minutes * usd(gpu):.2f} at list price")
    job = train_job.with_options(gpu=gpu, timeout=60 * minutes + 300)  # the deadline ends the job, not the timeout
    asked = (stage, settings, data, start, persona(), overfit, seed, heard)
    asked += (against, dev) if dev else (against,) if against else ()  # of stages 1a and 1b of the streaming ear
    result = job.spawn(run_id, time.time() + 60 * minutes, *asked).get()
    seconds = sum(result["seconds"].values())
    print(f"{result['reached']} of {result['steps']} steps in {seconds:.0f} s, ${seconds * usd(gpu):.2f}")
    print(f"last line of the log: {result['log']}; {result['allocated'] / 2**30:.1f} GiB of the GPU")
    if "pause" in result:
        print(f"on the {result['examples']} examples: pauses {result['pause']}, word pieces {result['piece']}")
    if "dev" in result:
        print(f"{result['unheard']} windows of the read-out hold a recording of a dev question and were left out")
        print(f"the dev measure of each pack: {json.dumps(result['dev'])}")
    if "heard" in result:
        print(f"kept: {result['kept'] or 'step 0'}; {json.dumps(result['heard'])}")


@app.function(**HOST)
def keep_job(run_id: str) -> dict:
    import torch

    from saplex.model.thinker import kept

    out = Path(volume.RUNS_MOUNT, TASK, run_id)
    result = json.loads((out / "result.json").read_text(encoding="utf-8"))
    saved = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=True)
    start = torch.load(pack_file(result["start"]), map_location="cpu", weights_only=True)
    torch.save(kept(start, saved["named"]), out / "model.pt")
    runs.commit()
    return {"step": saved["step"], "steps": saved["run"]["steps"], "start": result["start"]}


@app.local_entrypoint()
def keep(run: str):
    print(keep_job.remote(run))


@app.local_entrypoint()
def teach(data: str, count: int = 8000, minutes: int = 60):
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    print(f"run {run_id} on H200: at most ${60 * minutes * usd('H200'):.2f} at list price")
    job = teach_job.with_options(timeout=60 * minutes)
    result = job.spawn(run_id, time.time() + 60 * minutes, data, persona(), count).get()
    print(f"{result}, ${result['seconds'] * usd('H200'):.2f}")


@app.local_entrypoint()
def reazonspeech(first: int = 0, count: int = 29, minutes: int = 180):
    refuse(range(first, first + count), reazon.HELD, "archives")
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    print(f"run {run_id} on L4: at most ${60 * minutes * usd('L4', 4, 24):.2f} at list price")
    job = reazon_job.with_options(timeout=60 * minutes)
    result = job.spawn(run_id, time.time() + 60 * minutes, first, count).get()
    print(f"{result}, ${result['seconds'] * usd('L4', 4, 24):.2f}")


@app.local_entrypoint()
def hear(
    start: str, data: str = "", minutes: int = 30, sets: str = "", rows: str = "", against: str = "", run: str = ""
):
    """The character error rate of both ears: on the clips of the windows `data` of Common Voice, and on each stored
    set of kind cer in `sets` (`a,b`). `start` is a run, or one of its files `<task>/<run>/model-<step>.pt`. For a
    pack of the streaming ear: `sets` alone, with `rows`, `against` and `run` (`heard_sets`); the codes of the
    sets are made all the same and not read."""
    run_id = run or time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    if data:
        excluded = json.loads((ROOT / "docs" / "reports" / "M0-12-clips.json").read_text(encoding="utf-8"))["excluded"][
            "clips"
        ]
        job = hear_job.with_options(timeout=60 * minutes)
        result = job.spawn(run_id, time.time() + 60 * minutes, start, data, excluded).get()
        print(f"{result}, ${result['seconds'] * usd('H200'):.2f}")
    if sets:
        names = sets.split(",")
        set_codes_job.with_options(timeout=60 * minutes).spawn(names).get()
        job = hear_sets_job.with_options(timeout=60 * minutes)
        asked = (start, names, list(filter(None, rows.split(","))), against)
        result = job.spawn(run_id, time.time() + 60 * minutes, *asked).get()
        print(f"{start}: {result['seconds']:.0f} s, ${result['seconds'] * usd('H200'):.2f}; CER of the sets, %")
        if "against" in result:  # a pack of the streaming ear: its rows
            print(json.dumps(result["sets"]))
            return
        print("set                          clips    own    new")
        for name, one in result["sets"].items():
            print(f"{name:28} {one['clips']:5} {100 * one['own']:6.1f} {100 * one['new']:6.1f}")


@app.local_entrypoint()
def facts(start: str, against: str = "", minutes: int = 30, probe: str = ""):
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    set_codes_job.with_options(timeout=60 * minutes).spawn(FACTS).get()  # what the audio adapter reads of the clips
    job = facts_job.with_options(timeout=60 * minutes)
    asked = (start, persona(), against, *([probe] if probe else []))
    result = job.spawn(run_id, time.time() + 60 * minutes, *asked).get()
    print(f"run {run_id}, {start}: {result['seconds']:.0f} s, ${result['seconds'] * usd('H200'):.2f}; facts right")
    first, *others = start.split(",")
    for pack, found in [(first, result), *((pack, result["later"][pack]) for pack in others)]:
        for name, one in found["facts"].items():
            print(f"{pack} {name:28} {one['right']:4} of {len(one['rows'])}; {json.dumps(one.get('distance'))}")
        for row in found.get("paired", {}).get("all", []):
            print(json.dumps(row, ensure_ascii=False))


@app.local_entrypoint()
def answer(start: str, data: str, size: int = 8, minutes: int = 30, split: str = "dev"):
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    job = answer_job.with_options(timeout=60 * minutes)
    result = job.spawn(run_id, time.time() + 60 * minutes, start, data, persona(), size, split).get()
    print(f"{result}, ${result['seconds'] * usd('H200'):.2f}")


@app.local_entrypoint()
def pauses(start: str, data: str, size: int = 8, minutes: int = 20, stage: str = "2", quiet: bool = False):
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    job = pauses_job.with_options(timeout=60 * minutes)
    result = job.spawn(run_id, time.time() + 60 * minutes, start, data, persona(), size, stage, quiet).get()
    print(f"{result}, ${result['seconds'] * usd('H200'):.2f}")
