"""J-CHAT on Modal: windows of real dialogues for the ear (docs/spec/03-data-pipeline.md, "J-CHAT windows")."""

import json
import os
import tempfile
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

import modal

from saplex.cloud import commonvoice, japanese, volume
from saplex.datagen import encode

TASK = os.environ.get("SAPLEX_TASK", "M7-B1")
ROOT = Path(__file__).resolve().parents[1]
CORES, GIB = 4, 24
secret = modal.Secret.from_name("huggingface", required_keys=["HF_TOKEN"])
models = modal.Volume.from_name(volume.NAME).with_mount_options(read_only=True)
data = modal.Volume.from_name(commonvoice.NAME)  # private; the windows and their audio are kept on it
base = modal.Image.debian_slim(python_version="3.12")
env = {"HF_HOME": volume.HF_HOME, "HF_HUB_OFFLINE": "1", "SAPLEX_TASK": TASK}
image = (
    base.uv_pip_install("torch==2.8.0", "moshi==0.2.13", "soundfile==0.14.0", "soxr==1.2.0")
    .env(env)
    .add_local_python_source("saplex")
    .add_local_file(ROOT / "locks" / "models.json", "/root/locks/models.json")
)
app = modal.App("saplex-jchat", image=image, tags={"task": TASK})


@app.function(secrets=[secret], timeout=120, retries=0)
def probe_job(url: str, size: int) -> str:
    """The answer of Hugging Face to a request of `url` with the token (nothing of the token is printed)."""
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {os.environ['HF_TOKEN']}"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return f"HTTP {response.status}: {response.read(size).decode('utf-8', 'replace')}"
    except urllib.error.HTTPError as error:
        return f"HTTP {error.code}: {error.read(400).decode('utf-8', 'replace')}"


@app.function(
    gpu="L4",
    cpu=CORES,
    memory=1024 * GIB,
    retries=2,
    timeout=3600,
    max_containers=3,
    volumes={volume.MOUNT: models, commonvoice.MOUNT: data},
    secrets=[secret],
)
def archive_job(deadline: float, subset: str, number: int, hours: float) -> dict:
    """Cut the archive `number` of the training split of `subset` into windows and keep them on the data volume
    (a start that the provider took away continues after the archives it finished). The archive is streamed from
    the authors' storage, with no token, and left after `hours` of audio."""
    import io

    import soundfile
    import soxr
    from moshi.models import loaders

    from saplex.cloud import jchat

    began = time.time()
    file = volume.snapshot(encode.REPO) / encode.FILE
    volume.verify("/root/locks/models.json", {"of the codec": {str(file.relative_to(volume.MOUNT))}.__contains__})
    mimi = loaders.get_mimi(str(file), device="cuda")
    mimi.set_num_codebooks(encode.CODEBOOKS)
    folder = Path(tempfile.mkdtemp())
    jchat.fetch(jchat.BASE + jchat.listing(subset), folder / "fields.json", os.environ["HF_TOKEN"])
    cuts, audio = jchat.shards(json.loads((folder / "fields.json").read_text(encoding="utf-8")))[number]
    name = f"{subset}-{number:05d}"
    done = (Path(jchat.ROOT, "windows", name) / "meta.json").exists()
    if not done:
        jchat.fetch(cuts, folder / "cuts.jsonl.gz", os.environ["HF_TOKEN"])

    def found():
        heard = 0.0
        with urllib.request.urlopen(audio, timeout=120) as stream:  # the host gets no token
            for cut, blob in jchat.dialogues(folder / "cuts.jsonl.gz", stream):
                volume.check_deadline(deadline)
                try:
                    samples, rate = soundfile.read(io.BytesIO(blob), dtype="float32", always_2d=True)
                except soundfile.LibsndfileError:
                    continue  # a file that does not decode is left out
                mono = samples.mean(axis=1)
                yield (
                    jchat.show(cut),
                    cut["id"],
                    soxr.resample(mono, rate, jchat.RATE),
                    soxr.resample(mono, rate, encode.RATE),  # the codes are made from the corpus, not from 16 kHz
                    jchat.words(cut),
                )
                heard += cut["duration"]
                if heard >= 3600 * hours:
                    return

    def encode_windows(waves):
        return encode.encode_many(mimi, waves, "cuda")

    def sink(path):
        return soundfile.SoundFile(path, "w", jchat.RATE, 1, format="FLAC")

    stats = jchat.part(jchat.ROOT, name, found, encode_windows, sink)
    data.commit()
    return {"archive": name, **stats, "took": time.time() - began}


@app.function(secrets=[secret], timeout=600, retries=0)
def pick_job(subset: str) -> dict:
    """The numbers of the archives of `subset` whose shard of origin is held out, and a check that an archive
    names the shard of the same place in the list of shards (read as a stream; the host gets no token)."""
    import gzip

    from saplex.cloud import jchat

    token, folder = os.environ["HF_TOKEN"], Path(tempfile.mkdtemp())
    jchat.fetch(jchat.BASE + jchat.listing(subset), folder / "fields.json", token)
    jchat.fetch(jchat.BASE + f"filelists/{subset}_train.txt", folder / "urls.txt", token)
    cuts = [cuts for cuts, _ in jchat.shards(json.loads((folder / "fields.json").read_text(encoding="utf-8")))]
    urls = (folder / "urls.txt").read_text(encoding="utf-8").split()

    def origin(url):
        jchat.fetch(url, folder / "one.gz", None)
        with gzip.open(folder / "one.gz", "rt", encoding="utf-8") as lines:
            return json.loads(next(lines))["custom"]["shard_origin"]

    place = lambda url: int(url.split("/")[-2].split("-of-")[0])  # noqa: E731
    held = {split: [n for n, url in enumerate(cuts) if jchat.held(urls[place(url)]) == split] for split in jchat.SPLITS}
    checks = [(place(cuts[n]), origin(cuts[n]) == urls[place(cuts[n])]) for n in (0, 1000, len(cuts) - 1)]
    return {"archives": len(cuts), "shards": len(urls), "held": held, "mapping": checks}


@app.local_entrypoint()
def pick(subset: str = "podcast"):
    print(json.dumps(pick_job.remote(subset)))


@app.local_entrypoint()
def probe(path: str = "README.md", size: int = 600):
    from saplex.cloud import jchat

    print(probe_job.remote(jchat.BASE + path, size))


@app.local_entrypoint()
def main(archives: str, hours: float = 1.0, minutes: int = 60):
    """The archives `subset:number,...`, `hours` of audio of each, three at a time, at list price."""
    prices = json.loads((ROOT / "locks" / "prices.json").read_text(encoding="utf-8"))
    rate = japanese.price(prices, CORES, GIB, "L4")
    calls = [
        (time.time() + 60 * minutes, kind, int(number), hours)
        for kind, number in map(lambda a: a.split(":"), archives.split(","))
    ]
    print(f"{len(calls)} archives on L4: at most ${len(calls) * 60 * minutes * rate:.2f} at list price")
    total, spent = Counter(), 0.0
    for result in archive_job.starmap(calls):
        spent += result["took"] * rate
        for kind in ("windows", "seconds", "chars"):
            total.update({f"{kind}:{what}": value for what, value in result.get(kind, {}).items()})
        print(f"{result['archive']}: {result['took']:.0f} s, ${result['took'] * rate:.2f}")
    print(json.dumps(dict(sorted(total.items()))), f"${spent:.2f}")


@app.function(secrets=[secret], timeout=120, retries=0)
def status_job(urls: list[str]) -> list[int]:
    """The status of a HEAD request of each of `urls` with the token."""
    codes = []
    for url in urls:
        request = urllib.request.Request(
            url, method="HEAD", headers={"Authorization": f"Bearer {os.environ['HF_TOKEN']}"}
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                codes.append(response.status)
        except urllib.error.HTTPError as error:
            codes.append(error.code)
    return codes


@app.local_entrypoint()
def status():
    from saplex.cloud import jchat

    hub = "https://huggingface.co/datasets/"
    print(
        status_job.remote(
            [
                jchat.BASE + "filelists/podcast_train.txt",
                jchat.BASE + "transcribed_jchat/podcast_train.json",
                hub + "basis-ai/basis-conversations-1500/resolve/main/README.md",
                "https://huggingface.co/api/datasets/basis-ai/basis-conversations-1500/tree/main",
            ]
        )
    )


@app.function(secrets=[secret], timeout=300, retries=0)
def lists_job() -> dict:
    """Counts and one sample address of every list of the repository (nothing of the audio is read)."""
    from saplex.cloud import jchat

    token, found = os.environ["HF_TOKEN"], {}
    for subset in jchat.SUBSETS:
        for kind, path in (
            ("fields", f"transcribed_jchat/{subset}_train.json"),
            ("urls", f"filelists/{subset}_train.txt"),
        ):
            request = urllib.request.Request(jchat.BASE + path, headers={"Authorization": f"Bearer {token}"})
            with urllib.request.urlopen(request, timeout=120) as response:
                text = response.read().decode()
            if kind == "fields":
                fields = json.loads(text)
                found[subset + " fields"] = {name: [len(urls), urls[0], urls[-1]] for name, urls in fields.items()}
            else:
                urls = text.split()
                found[subset + " urls"] = [len(urls), urls[0], urls[-1]]
    return found


@app.local_entrypoint()
def lists():
    print(json.dumps(lists_job.remote(), indent=1))


@app.function(secrets=[secret], timeout=600, retries=0)
def inspect_job(subset: str, number: int) -> dict:
    """The sizes of the archive `number` of `subset`, the first lines of its list and the first files of its audio
    (read as a stream; the host gets no token)."""
    import gzip
    import io
    import tarfile

    import soundfile

    from saplex.cloud import jchat

    fields = tempfile.mktemp()
    jchat.fetch(jchat.BASE + jchat.listing(subset), fields, os.environ["HF_TOKEN"])
    names = ("cuts", "features", "recording")
    urls = dict(
        zip(names, (json.loads(Path(fields).read_text(encoding="utf-8"))[name][number] for name in names), strict=True)
    )
    found = {"url": urls["recording"]}
    for name, url in urls.items():
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as head:
            found[name + " bytes"] = head.headers["Content-Length"]
    with (
        urllib.request.urlopen(urls["cuts"], timeout=120) as response,
        gzip.open(response, "rt", encoding="utf-8") as lines,
    ):
        rows = [json.loads(next(lines)) for _ in range(40)]
        found["keys"] = sorted({key for row in rows for key in row})
        found["other"] = {key: row[key] for row in rows[:2] for key in row if key not in ("supervisions", "id")}
        found["kinds"] = sorted({tuple(sorted(sup)) for row in rows for sup in row["supervisions"]})
    with (
        urllib.request.urlopen(urls["recording"], timeout=120) as response,
        tarfile.open(fileobj=response, mode="r|") as tar,
    ):
        found["members"] = []
        for member in tar:
            blob = tar.extractfile(member).read()
            row = [member.name, member.size, blob[:260].decode("utf-8", "replace") if blob[:1] == b"{" else ""]
            if member.name.rpartition(".")[2] not in ("json", "nometa", "nodata"):
                info = soundfile.info(io.BytesIO(blob))
                row += [info.format, info.subtype, info.samplerate, info.channels, round(info.duration, 1)]
            found["members"].append(row)
            if len(found["members"]) == 6:
                break
    return found


@app.local_entrypoint()
def inspect(subset: str = "podcast", number: int = 0):
    print(json.dumps(inspect_job.remote(subset, number), ensure_ascii=False, indent=1))


@app.function(volumes={commonvoice.MOUNT: data.with_mount_options(read_only=True)}, timeout=300)
def summary_job() -> dict:
    """What the data volume holds of J-CHAT: the counts of every part, the shows of the training parts against the
    hold-out rule, and the density of the sentences."""
    import numpy as np

    from saplex.cloud import jchat

    found = {}
    for meta in sorted(Path(jchat.ROOT).glob("*/**/meta.json")):
        part = meta.parent
        info = json.loads(meta.read_text(encoding="utf-8"))
        texts = json.loads((part / "train.json").read_text(encoding="utf-8"))
        ends = np.load(part / "train.npz")["ends"]
        frames = np.diff(ends, prepend=0)
        found[str(part.relative_to(jchat.ROOT))] = {
            "windows": len(texts),
            "hours": round(float(ends[-1]) * 0.08 / 3600, 2) if len(ends) else 0,
            "origins": len(set(info["shows"])),
            "wrong": sum(
                jchat.held(name) != (part.parts[-2] if "heldout" in part.parts else None) for name in info["shows"]
            ),
            "empty": sum(not text for text in texts),
            "chars_per_s": round(sum(map(len, texts)) / max(1, float(frames.sum()) * 0.08), 2),
            "drops": info["stats"]["seconds"],
            "sample": texts[0][:60] if texts else "",
        }
    return found


@app.local_entrypoint()
def summary():
    print(json.dumps(summary_job.remote(), ensure_ascii=False))


@app.function(cpu=CORES, memory=1024 * GIB, timeout=1800, secrets=[secret])
def measure_job(subset: str, number: int, hours: float) -> list:
    """The measures of the filters and the characters per second of the recognizer, of every window of `hours` of
    one archive (a table to set the thresholds by; nothing is kept)."""
    import io

    import soundfile
    import soxr

    from saplex.cloud import jchat

    folder = Path(tempfile.mkdtemp())
    jchat.fetch(jchat.BASE + jchat.listing(subset), folder / "fields.json", os.environ["HF_TOKEN"])
    cuts, audio = jchat.shards(json.loads((folder / "fields.json").read_text(encoding="utf-8")))[number]
    jchat.fetch(cuts, folder / "cuts.jsonl.gz", os.environ["HF_TOKEN"])
    rows, heard = [], 0.0
    with urllib.request.urlopen(audio, timeout=120) as stream:
        for cut, blob in jchat.dialogues(folder / "cuts.jsonl.gz", stream):
            samples, rate = soundfile.read(io.BytesIO(blob), dtype="float32", always_2d=True)
            wave = soxr.resample(samples.mean(axis=1), rate, jchat.RATE)
            spans = jchat.windows(wave)
            texts = jchat.sentences(
                jchat.words(cut), [(start / jchat.RATE, stop / jchat.RATE) for start, stop in spans]
            )
            for (start, stop), text in zip(spans, texts, strict=True):
                rows.append({**jchat.measures(wave[start:stop]), "cps": len(text) * jchat.RATE / (stop - start)})
            heard += cut["duration"]
            if heard >= 3600 * hours:
                break
    return rows


@app.local_entrypoint()
def measure(archives: str, hours: float = 1.0):
    import numpy as np

    rows = []
    for one in archives.split(","):
        subset, number = one.split(":")
        rows += measure_job.remote(subset, int(number), hours)
    cps = np.array([row["cps"] for row in rows])
    print(f"{len(rows)} windows; speech (>= 3 chars/s): {(cps >= 3).sum()}, little (< 1): {(cps < 1).sum()}")
    for kind, mask in (("speech", cps >= 3), ("little", cps < 1)):
        for name, least in (("range", 20.0), ("change", 0.25), ("voiced", 0.3)):
            values = np.array([row[name] for row in rows])[mask]
            q = np.percentile(values, [2, 5, 10, 50, 90])
            print(kind, name, "q2/5/10/50/90", np.round(q, 2).tolist(), f"below {least}: {np.mean(values < least):.2f}")


@app.function(cpu=2, memory=1024 * 8, timeout=600, volumes={commonvoice.MOUNT: data})
def devset_job(count: int) -> dict:
    """Write the stored set `cer-jchat-dev` to `/data/sets` from `count` windows of the held-out dev parts."""
    import shutil

    import soxr

    from saplex.cloud import jchat
    from saplex.eval import sets

    index, clips = jchat.dev_set(jchat.ROOT, count, lambda wave: soxr.resample(wave, jchat.RATE, sets.RATE))
    folder = Path(commonvoice.MOUNT, "sets", index["name"])
    shutil.rmtree(folder, ignore_errors=True)
    folder.parent.mkdir(exist_ok=True)
    sets.write(folder, index, clips)
    data.commit()
    return {
        "set": index["name"],
        "items": len(index["items"]),
        "seconds": sum(len(w) for w in clips.values()) / sets.RATE,
    }


@app.local_entrypoint()
def devset(count: int = 300):
    print(devset_job.remote(count))


@app.function(cpu=1, memory=1024, timeout=300, volumes={commonvoice.MOUNT: data})
def devtexts_job() -> dict:
    """Give the stored set `cer-jchat-dev`, built under the first sentence rule, the texts of the second
    (`jchat.dev_texts`, which refuses a set that has them): `index.json` is written again and the old one is kept
    as `index.v1.json`; no clip is touched. The counts of the set, and how many texts of its items changed."""
    from saplex.cloud import jchat
    from saplex.eval import sets

    file = Path(commonvoice.MOUNT, "sets", "cer-jchat-dev", "index.json")
    texts = {item["id"]: item["clips"][0]["text"] for item in sets.read(file.parent)["items"]}
    index = jchat.dev_texts(jchat.ROOT, json.loads(file.read_text(encoding="utf-8")))
    sets.check(index)
    file.with_name("index.v1.json").write_text(file.read_text(encoding="utf-8"), encoding="utf-8")
    file.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    data.commit()
    return {
        "items": len(index["items"]),
        "unscored": len(index["unscored"]),
        "dialogues": len({item["dialogue"] for item in index["items"]}),
        "changed": sum(texts[item["id"]] != item["clips"][0]["text"] for item in index["items"]),
    }


@app.local_entrypoint()
def devtexts():
    print(devtexts_job.remote())


PUNCT = set("。、?!？！,.")  # what a sentence that begins or ends with a mark is counted by in the summary


@app.function(volumes={commonvoice.MOUNT: data.with_mount_options(read_only=True)}, timeout=300)
def folders_job() -> tuple[list[str], list[str]]:
    """The parts below the J-CHAT root (`windows/<part>` and `heldout/<split>/<part>`): the finished ones, and those
    without `meta.json` (half written)."""
    from saplex.cloud import jchat

    found = sorted(
        str(one.relative_to(jchat.ROOT))
        for one in [*Path(jchat.ROOT).glob("windows/*"), *Path(jchat.ROOT).glob("heldout/*/*")]
    )
    done = [one for one in found if Path(jchat.ROOT, one, "meta.json").exists()]
    return done, sorted(set(found) - set(done))


@app.function(
    cpu=2, memory=1024 * 8, timeout=1800, max_containers=8, volumes={commonvoice.MOUNT: data}, secrets=[secret]
)
def retext_job(names: list[str], dry: bool) -> dict:
    """Give the parts `names` (as `windows/podcast-00001`) the sentences of `jchat.sentences` (`jchat.retext`), from
    the manifests of their archives read again (CPU, no audio); with `dry` nothing is written. The counts of the
    summary."""
    import gzip

    from saplex.cloud import jchat

    folder, listings, found = Path(tempfile.mkdtemp()), {}, Counter()
    for name in names:
        part = Path(jchat.ROOT, name)
        meta = json.loads((part / "meta.json").read_text(encoding="utf-8"))
        cuts = {}
        if meta.get("sentences_rule") != 2 and meta["cuts"]:
            subset, number = part.name.rsplit("-", 1)
            if subset not in listings:
                jchat.fetch(jchat.BASE + jchat.listing(subset), folder / "fields.json", os.environ["HF_TOKEN"])
                listings[subset] = jchat.shards(json.loads((folder / "fields.json").read_text(encoding="utf-8")))
            jchat.fetch(listings[subset][int(number)][0], folder / "cuts.jsonl.gz", os.environ["HF_TOKEN"])
            wanted = set(meta["cuts"])
            with gzip.open(folder / "cuts.jsonl.gz", "rt", encoding="utf-8") as lines:
                for line in lines:
                    cut = json.loads(line)
                    if cut["id"] in wanted:
                        cuts.setdefault(cut["id"], cut)
        changed, texts = jchat.retext(part, cuts, write=not dry)
        found.update(
            parts=1,
            texts=len(texts),
            changed=changed,
            empty=sum(not text for text in texts),
            begin=sum(text[:1] in PUNCT for text in texts),
            end=sum(text[-1:] in PUNCT for text in texts),
        )
    if not dry:
        data.commit()
    return dict(found)


@app.local_entrypoint()
def retext(dry: bool = True):
    """Rewrite the sentences of every stored part by `jchat.sentences` (8 CPU containers, cents); `--no-dry` writes."""
    done, half = folders_job.remote()
    total = Counter()
    for found in retext_job.map([done[at::8] for at in range(8)], kwargs={"dry": dry}):
        total.update(found)
    print(
        f"{'dry, nothing written' if dry else 'written'}: {total['parts']} parts,"
        f" {total['changed']} of {total['texts']} texts changed, {total['empty']} empty,"
        f" {total['begin']} begin and {total['end']} end with a mark;"
        f" skipped (no meta.json): {', '.join(half) or 'none'}"
    )
