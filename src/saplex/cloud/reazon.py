"""ReazonSpeech, the subset `medium`, as real speech for stage 1a (docs/spec/08-costs-licenses-risks.md).

CDLA-Sharing-1.0, to be used solely for the purpose of Article 30-4 of the Japanese Copyright Act. The files come
from the copy `litagin/reazon-speech-v2-clone` on Hugging Face, which the owner allowed on 2026-12-07 because the
server of the corpus did not answer; `medium` is what its first SHARDS archives hold, as the loader script of
`reazon-research/reazonspeech` (revision 0df78f9) says. A job reads them in its container with the owner's token
and keeps the codes and the sentences of the clips on the private volume of the runs."""

import http.client
import shutil
import tarfile
import urllib.error
import urllib.parse
import urllib.request

BASE = (
    "https://huggingface.co/datasets/litagin/reazon-speech-v2-clone/resolve/ddff3829fb26a84b2e10c352779e8f013073ece4/"
)
TABLE = "all.tsv"  # a line for every clip of the corpus: its name `<archive>/<clip>.flac`, a tab, its sentence
SHARDS = 116  # the archives `data/000.tar` to `data/073.tar` hold the clips of `medium`, about 1,000 hours
HELD = ()  # archives kept for evaluation; none: training has read all of `medium` (docs/decisions/0075)
TRIES = 6  # connections for one file: the copy cut the table short three times in a row


def shard(number) -> str:
    """The file of the archive `number` of the corpus."""
    return f"data/{number:03x}.tar"


def sentences(lines, first, count) -> dict[str, str]:
    """The sentence of every clip of the archives `first` to `first + count - 1` in the lines `lines` of the table,
    by the name of the clip."""
    wanted = {f"{number:03x}" for number in range(first, first + count)}
    return dict(line.rstrip("\n").split("\t") for line in lines if line[:3] in wanted)


def read(lines, said) -> dict[int, list[int]]:
    """For every archive in the lines `lines` of the table: its clips, and how many of them have a sentence in
    `said`. With the sentences that the runs kept as `said`, an archive that a run has read has all its short clips
    there, and any other archive the few whose sentence is said elsewhere too."""
    found = {}
    for line in lines:
        name, _, sentence = line.rstrip("\n").partition("\t")
        row = found.setdefault(int(name[:3], 16), [0, 0])
        row[0] += 1
        row[1] += sentence in said
    return found


def clips(archive, wanted):
    """The name and the content of every file of the archive `archive` whose name is in `wanted`, in one pass."""
    with tarfile.open(archive, mode="r|") as tar:  # a stream: nothing is unpacked, no member name becomes a path
        for member in tar:
            name = member.name.removeprefix("./")
            if member.isfile() and name in wanted:
                yield name, tar.extractfile(member).read()
            tar.members.clear()  # Python up to 3.12 keeps a record of every member, also in a stream


class Redirect(urllib.request.HTTPRedirectHandler):
    """Follows a redirection, to another host without the token."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).netloc != urllib.parse.urlsplit(req.full_url).netloc:
            new.remove_header("Authorization")
        return new


def fetch(file, dest, token):
    """Download the file `file` of the copy to the path `dest` with the token `token` (see `download`)."""
    download(BASE + file, dest, token)


def download(url, dest, token):
    """Download `url` to the path `dest`, with the token `token` if there is one. A dropped connection, an answer
    that is shorter than its length or a failure of the server (a status from 500) is tried again from the start,
    TRIES times at most; any other answer (the file is not there, or not for this token) is final. No error text
    holds the token."""
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"} if token else {})
    for attempt in range(TRIES):
        try:
            with urllib.request.build_opener(Redirect).open(request, timeout=60) as response, open(dest, "wb") as out:
                shutil.copyfileobj(response, out, 1 << 20)
                if out.tell() != int(response.headers.get("Content-Length", out.tell())):
                    raise http.client.IncompleteRead(b"")  # the answer ended early without an error
            return
        except urllib.error.HTTPError as error:  # its own text goes to the caller: the error holds the open answer
            if error.code < 500 or attempt == TRIES - 1:
                raise RuntimeError(f"{url}: HTTP {error.code}") from None
        except (OSError, http.client.HTTPException):
            if attempt == TRIES - 1:
                raise
