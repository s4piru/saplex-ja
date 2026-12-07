"""ReazonSpeech, the subset `medium`, as real speech for stage 1a (docs/spec/08-costs-licenses-risks.md).

CDLA-Sharing-1.0, to be used solely for the purpose of Article 30-4 of the Japanese Copyright Act. The files are
those that the loader script of `reazon-research/reazonspeech` (revision 0df78f9) names for `medium`. A job reads
them in its container and keeps the codes and the sentences of the clips on the private volume of the runs."""

import http.client
import shutil
import tarfile
import urllib.error
import urllib.request

BASE = "https://corpus.reazon-research.org/reazonspeech-v2/"
TABLE = "tsv/medium.tsv"  # a line for every clip of the subset: its name, a tab, its sentence
SHARDS = 116  # the archives `data/000.tar` to `data/073.tar` hold the clips of `medium`, about 1,000 hours
TRIES = 3  # connections for one file


def shard(number) -> str:
    """The file of the archive `number` of the corpus."""
    return f"data/{number:03x}.tar"


def sentences(table) -> dict[str, str]:
    """The sentence of every clip of the text `table`, by the name of the clip."""
    return dict(line.split("\t") for line in table.splitlines())


def clips(archive, wanted):
    """The name and the content of every file of the archive `archive` whose name is in `wanted`, in one pass."""
    with tarfile.open(archive, mode="r|") as tar:  # a stream: nothing is unpacked, no member name becomes a path
        for member in tar:
            name = member.name.removeprefix("./")
            if member.isfile() and name in wanted:
                yield name, tar.extractfile(member).read()
            tar.members.clear()  # Python up to 3.12 keeps a record of every member, also in a stream


def fetch(file, dest):
    """Download the file `file` of the corpus to the path `dest`. A dropped connection is tried again from the
    start, TRIES times at most; an answer of the server (the file is not there, or not for us) is final."""
    for attempt in range(TRIES):
        try:
            with urllib.request.urlopen(BASE + file, timeout=60) as response, open(dest, "wb") as out:
                shutil.copyfileobj(response, out, 1 << 20)
            return
        except (OSError, http.client.HTTPException) as error:
            if isinstance(error, urllib.error.HTTPError) or attempt == TRIES - 1:
                raise
