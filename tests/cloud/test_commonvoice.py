"""Tests of the Common Voice module on a synthetic archive and a stand-in for the platform.

Deterministic, CPU only. No socket is opened: the stand-in replaces the transport below urllib, so urllib's own
handling of headers, redirects and errors runs as it does against the real service.
"""

import email.message
import hashlib
import io
import json
import pickle
import random
import tarfile
import tempfile
import time
import urllib.request
import urllib.response

import pytest

from saplex.cloud import commonvoice

KEY = "made-up-key"
URL = "https://storage.example/archive.tar.gz?signature=made-up-signature"
SECRETS = (KEY, "made-up-signature", "made-up-token")
COLUMNS = "client_id path sentence_id sentence sentence_domain up_votes down_votes age gender accents variant locale"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def made_up_rows():
    """The rows of a made-up test.tsv: 230 speakers with one to three clips each, the rows of a speaker together."""
    rows = []
    for speaker in range(230):
        for clip in range(1 + speaker % 3):
            number = 1000 + 10 * speaker + clip
            rows.append(
                {
                    "client_id": hashlib.sha512(f"speaker {speaker}".encode()).hexdigest(),
                    "path": f"common_voice_ja_{number}.mp3",
                    "sentence_id": digest(f"sentence {number}".encode()),
                    # Every seventh sentence starts with a quote that nothing closes: the files are not quoted.
                    "sentence": f'"{number}番と言った' if number % 7 == 0 else f"これは{number}番の文です。",
                }
            )
    return rows


ROWS = made_up_rows()


def audio(name):
    return f"the audio of {name} ".encode() * 20


def tsv(header, rows):
    return "".join(
        "\t".join(line) + "\n" for line in [header, *([row.get(name, "") for name in header] for row in rows)]
    )


def make_archive(path, tables_first, test=ROWS, without=()):
    """A tar.gz with the layout of the release: `<release>/ja/` with the tables and `clips/`."""
    other = [{"client_id": "x" * 128, "path": f"common_voice_ja_{n}.mp3", "sentence": "学習用の文"} for n in range(50)]
    clips = [row["path"] for row in test + other if row["path"] not in without]
    durations = [{"clip": name, "duration[ms]": str(3000 + len(name))} for name in clips]
    tables = {
        "README.md": b"made up",
        "train.tsv": tsv(COLUMNS.split(), other).encode(),
        "test.tsv": tsv(COLUMNS.split(), test).encode(),
        "clip_durations.tsv": tsv(["clip", "duration[ms]"], durations).encode(),
    }
    members = [(name, data) for name, data in tables.items()]
    sounds = [("clips", None)] + [(f"clips/{name}", audio(name)) for name in clips]
    with tarfile.open(path, "w:gz") as tar:
        for name, data in members + sounds if tables_first else sounds + members:
            info = tarfile.TarInfo(f"{commonvoice.RELEASE}/ja/{name}")
            info.type, info.size = (tarfile.DIRTYPE, 0) if data is None else (tarfile.REGTYPE, len(data))
            tar.addfile(info, data and io.BytesIO(data))
    return path


@pytest.fixture(scope="module")
def archives(tmp_path_factory):
    folder = tmp_path_factory.mktemp("archives")
    return [make_archive(folder / f"{first}.tar.gz", first) for first in (True, False)]


def test_tables_are_read_without_quoting():
    table = 'path\tsentence\na.mp3\t"はい、と言った\nb.mp3\tいいえ\n'.encode()
    assert commonvoice.rows(table) == [
        {"path": "a.mp3", "sentence": '"はい、と言った'},
        {"path": "b.mp3", "sentence": "いいえ"},
    ]
    assert [row["sentence"] for row in commonvoice.rows(tsv(COLUMNS.split(), ROWS).encode())] == [
        row["sentence"] for row in ROWS
    ]


def test_table_that_is_not_utf8_does_not_leave_with_the_error():
    table = tsv(COLUMNS.split(), ROWS).encode()
    with pytest.raises(RuntimeError, match=f"a table is not UTF-8 at byte {len(table)}") as error:
        commonvoice.rows(table + b"\xff")
    assert error.value.__cause__ is None and error.value.__suppress_context__  # the first error holds the table
    sent = str(error.value) + repr(error.value) + pickle.dumps(error.value).decode(errors="replace")
    assert not any(row["client_id"] in sent or row["sentence"] in sent for row in ROWS)


def order(row):
    return digest(f"M0-12:{row['path']}".encode())


def test_select_takes_the_first_clip_of_each_speaker_in_the_order_of_the_hash():
    chosen = commonvoice.select(ROWS, 200)
    assert len(chosen) == len({row["client_id"] for row in chosen}) == 200
    assert chosen == sorted(chosen, key=order)
    first = {}  # speaker -> the first of the speaker's rows in the order of the hash
    for row in sorted(ROWS, key=order):
        first.setdefault(row["client_id"], row)
    assert all(first[row["client_id"]] is row for row in chosen)
    left_out = [row for speaker, row in first.items() if row not in chosen]
    assert len(left_out) == 30 and max(map(order, chosen)) < min(map(order, left_out))


def test_select_does_not_depend_on_the_order_of_the_rows():
    shuffled = random.Random(0).sample(ROWS, len(ROWS))
    assert commonvoice.select(shuffled, 200) == commonvoice.select(ROWS, 200)
    assert len(commonvoice.select(ROWS, 500)) == 230  # no more rows than speakers
    assert commonvoice.select(ROWS, 0) == []


def test_store_writes_the_chosen_clips_and_returns_the_manifest(archives, tmp_path, capsys):
    commits = []
    manifest = commonvoice.store(archives[0], tmp_path, lambda: commits.append(sorted(tmp_path.rglob("*.mp3"))))
    chosen = {row["path"]: row for row in commonvoice.select(ROWS, 200)}
    assert list(manifest) == ["dataset", "release", "archive", "test_tsv", "selection", "clips"]
    assert manifest["dataset"] == "cmu5xbhnf00fmnq07z9p3aa70" and manifest["release"] == "cv-corpus-27.0-2026-09-11"
    assert manifest["archive"] == commonvoice.ARCHIVE
    assert manifest["test_tsv"] == {"rows": len(ROWS), "sha256": digest(tsv(COLUMNS.split(), ROWS).encode())}
    assert manifest["selection"] == {"seed": "M0-12", "rule": commonvoice.RULE}
    assert list(manifest["clips"]) == sorted(chosen)
    for name, clip in manifest["clips"].items():
        assert clip == {
            "sentence_id": chosen[name]["sentence_id"],
            "sha256": digest(audio(name)),
            "duration_ms": 3000 + len(name),
        }
        assert (tmp_path / "clips" / name).read_bytes() == audio(name)
    # The volume gets these clips and their sentences, nothing else, and one commit after the last file.
    assert sorted(path.name for path in tmp_path.rglob("*") if path.is_file()) == sorted([*chosen, "references.json"])
    references = json.loads((tmp_path / "references.json").read_text(encoding="utf-8"))
    assert references == {name: row["sentence"] for name, row in chosen.items()}
    assert sum(sentence.startswith('"') for sentence in references.values()) > 10
    assert [len(clips) for clips in commits] == [200]
    # Neither the manifest nor the log holds a speaker or a sentence.
    public = json.dumps(manifest, ensure_ascii=False) + capsys.readouterr().out
    assert not any(row["client_id"] in public or row["sentence"] in public for row in ROWS)
    assert f"test.tsv: {len(ROWS)} rows, 230 speakers" in public and "client_id" in public  # the column names


def test_store_does_not_depend_on_the_order_of_the_members(archives, tmp_path):
    manifests = [commonvoice.store(archive, tmp_path / archive.name, lambda: None) for archive in archives]
    assert manifests[0] == manifests[1]


def test_store_writes_nothing_when_a_chosen_clip_is_not_in_the_archive(tmp_path):
    missing = commonvoice.select(ROWS, 200)[17]["path"]
    archive = make_archive(tmp_path / "archive.tar.gz", True, without=[missing])
    with pytest.raises(RuntimeError, match="200 rows chosen, 199 of their clips are in the archive"):
        commonvoice.store(archive, tmp_path / "root", lambda: pytest.fail("committed"))
    assert not (tmp_path / "root").exists()


@pytest.mark.parametrize("path", ["../" + ROWS[0]["path"], "README.md", ROWS[0]["path"] + ".txt"])
def test_a_path_that_is_not_the_name_of_a_clip_is_not_used(tmp_path, path):
    test = [dict(ROWS[0], path=path), *ROWS[1:]]
    assert test[0] in commonvoice.select(test, 200)
    archive = make_archive(tmp_path / "archive.tar.gz", True, test)
    with pytest.raises(RuntimeError, match="200 rows chosen, 199 of their clips are in the archive"):
        commonvoice.store(archive, tmp_path / "root", lambda: None)
    assert not (tmp_path / "root").exists()


class Dropped(io.BytesIO):
    """A body that ends with a reset connection where the file would end."""

    def read(self, size=-1):
        data = super().read(size)
        if not data:
            raise ConnectionResetError("connection reset")
        return data


class Platform:
    """Stands in for the platform and its storage: it answers the requests that urllib would send over HTTPS."""

    def __init__(self, archive):
        self.archive = archive
        self.requests = []  # (method, URL, headers with lower-case names)
        self.session = {
            "downloadUrl": URL,
            "expiresAt": "2026-12-03T12:00:00.000Z",
            "sizeBytes": str(len(archive)),
            "checksum": digest(archive),
            "filename": "archive.tar.gz",
            "contentType": "application/gzip",
            "accessRecordId": "made-up",
            "downloadToken": "made-up-token",
        }
        self.refusal = None  # (status, headers, body) in place of the session
        self.broken = None  # an error of the client in place of the session
        self.drops = []  # for the next downloads: the bytes sent before the connection is reset
        self.ranges = True  # False: the storage ignores the Range header
        self.storage = {}  # URL -> (status, headers) in place of the archive

    def __call__(self, request):
        headers = {name.lower(): value for name, value in request.header_items()}
        self.requests.append((request.get_method(), request.full_url, headers))
        if request.get_method() == "POST":
            if self.broken:
                raise self.broken
            status, sent, body = self.refusal or (200, {"Content-Type": "application/json"}, json.dumps(self.session))
            return self.answer(request, status, sent, io.BytesIO(body.encode()))
        if request.full_url in self.storage:
            return self.answer(request, *self.storage[request.full_url], io.BytesIO(b"no archive"))
        start = int(headers["range"].removeprefix("bytes=").removesuffix("-")) if "range" in headers else 0
        status, start = (206, start) if self.ranges and start else (200, 0)
        end = start + self.drops.pop(0) if self.drops else None
        body = (Dropped if end is not None else io.BytesIO)(self.archive[start:end])
        return self.answer(request, status, {}, body)

    @staticmethod
    def answer(request, status, headers, body):
        message = email.message.Message()
        for name, value in headers.items():
            message[name] = value
        response = urllib.response.addinfourl(body, message, request.full_url, status)
        response.msg = "stand-in"
        return response


@pytest.fixture
def platform(monkeypatch, tmp_path):
    """The stand-in in place of the HTTPS transport, with a made-up archive as the pinned one."""
    stand_in = Platform(random.Random(0).randbytes(5000))
    monkeypatch.setattr(urllib.request.HTTPSHandler, "https_open", stand_in)
    monkeypatch.setattr(commonvoice, "ARCHIVE", {"size": 5000, "sha256": digest(stand_in.archive)})
    stand_in.sleeps = []
    monkeypatch.setattr(time, "sleep", stand_in.sleeps.append)
    return stand_in


def safe(error, capsys):
    """The text of an error with everything a job prints or sends: none of it may hold the key or the URL."""
    shown = str(error.value) + repr(pickle.dumps(error.value)) + capsys.readouterr().out
    assert type(error.value) is RuntimeError
    assert error.value.__context__ is None or error.value.__suppress_context__  # no first error behind it
    return not any(secret in shown for secret in SECRETS)


def test_fetch_archive_asks_once_and_downloads_without_the_key(platform, tmp_path, capsys):
    commonvoice.fetch_archive(KEY, tmp_path / "archive")
    assert (tmp_path / "archive").read_bytes() == platform.archive
    (post, api, sent), (get, url, headers) = platform.requests
    assert (post, api) == ("POST", "https://mozilladatacollective.com/api/datasets/cmu5xbhnf00fmnq07z9p3aa70/download")
    agent = commonvoice.USER_AGENT
    assert sent == {"authorization": f"Bearer {KEY}", "user-agent": agent, "host": "mozilladatacollective.com"}
    assert (get, url, headers) == ("GET", URL, {"user-agent": agent, "host": "storage.example"})
    assert "urllib" not in commonvoice.USER_AGENT.lower()  # the platform refuses the default name of urllib
    printed = capsys.readouterr().out
    assert "expires at 2026-12-03T12:00:00.000Z" in printed and "5000 bytes, connections: 1" in printed
    assert not any(secret in printed for secret in SECRETS)


def test_dropped_connection_is_resumed_with_the_same_session(platform, tmp_path):
    platform.drops = [1000, 500]
    commonvoice.fetch_archive(KEY, tmp_path / "archive")
    assert (tmp_path / "archive").read_bytes() == platform.archive
    assert [method for method, _, _ in platform.requests] == ["POST", "GET", "GET", "GET"]
    assert [headers.get("range") for _, _, headers in platform.requests[1:]] == [None, "bytes=1000-", "bytes=1500-"]
    assert all("authorization" not in headers for _, _, headers in platform.requests[1:])
    assert platform.sleeps == [0, 2, 4]


def test_download_starts_again_when_the_storage_ignores_the_range(platform, tmp_path):
    platform.drops, platform.ranges = [1000], False
    commonvoice.fetch_archive(KEY, tmp_path / "archive")
    assert (tmp_path / "archive").read_bytes() == platform.archive
    assert len(platform.requests) == 3


def test_download_gives_up_after_five_connections(platform, tmp_path, capsys):
    platform.drops = [100, 0, 0, 0, 0, 0, 0]
    with pytest.raises(RuntimeError, match="has 100 bytes and not the pinned SHA-256") as error:
        commonvoice.fetch_archive(KEY, tmp_path / "archive")
    assert [method for method, _, _ in platform.requests] == ["POST"] + ["GET"] * 5
    assert platform.sleeps == [0, 2, 4, 6, 8] and safe(error, capsys)


def test_refusal_of_the_storage_is_final_and_does_not_show_the_url(platform, tmp_path, capsys):
    platform.storage[URL] = (403, {"Content-Type": "application/xml"})
    with pytest.raises(RuntimeError, match="the download stopped: HTTPError, HTTP 403") as error:
        commonvoice.fetch_archive(KEY, tmp_path / "archive")
    assert len(platform.requests) == 2 and safe(error, capsys)


def test_error_of_the_client_does_not_show_the_url(platform, tmp_path, capsys):
    platform.session["downloadUrl"] = URL.removeprefix("https://")  # urllib names the whole URL in its error
    with pytest.raises(ValueError, match="made-up-signature"):
        urllib.request.Request(platform.session["downloadUrl"])
    with pytest.raises(RuntimeError, match="the download stopped: ValueError, HTTP no answer") as error:
        commonvoice.fetch_archive(KEY, tmp_path / "archive")
    assert len(platform.requests) == 1 and safe(error, capsys)


def test_redirect_of_the_storage_is_followed_without_the_key(platform, tmp_path):
    first = "https://platform.example/download?token=made-up-token"
    platform.session["downloadUrl"], platform.storage[first] = first, (302, {"Location": URL})
    commonvoice.fetch_archive(KEY, tmp_path / "archive")
    assert (tmp_path / "archive").read_bytes() == platform.archive
    assert [(method, url) for method, url, _ in platform.requests[1:]] == [("GET", first), ("GET", URL)]
    assert all("authorization" not in headers for _, _, headers in platform.requests[1:])


@pytest.mark.parametrize("field", ["checksum", "sizeBytes"])
def test_another_archive_than_the_pinned_one_is_not_downloaded(platform, tmp_path, capsys, field):
    platform.session[field] = {"checksum": digest(b"other"), "sizeBytes": "5001"}[field]
    with pytest.raises(RuntimeError, match="the platform offers .* pinned is") as error:
        commonvoice.fetch_archive(KEY, tmp_path / "archive")
    assert len(platform.requests) == 1 and not (tmp_path / "archive").exists() and safe(error, capsys)


def test_archive_with_another_content_is_refused(platform, tmp_path, capsys):
    platform.archive = bytes(5000)
    with pytest.raises(RuntimeError, match="has 5000 bytes and not the pinned SHA-256") as error:
        commonvoice.fetch_archive(KEY, tmp_path / "archive")
    assert safe(error, capsys)


@pytest.mark.parametrize(
    ("refusal", "text"),
    [
        (
            (429, {"Content-Type": "application/json", "Retry-After": "3600"}, '{"error": "Rate limit exceeded"}'),
            "HTTP 429, application/json, error='Rate limit exceeded', Retry-After=3600",
        ),
        (  # the filter in front of the API
            (403, {"Content-Type": "text/plain; charset=UTF-8"}, "error code: 1010"),
            "HTTP 403, text/plain; charset=UTF-8, error=None, Retry-After=None",
        ),
        ((401, {"Content-Type": "application/json"}, "[]"), "HTTP 401, application/json, error=None"),
        # urllib would follow these redirects and send the key to their address.
        ((302, {"Location": "https://other.example/steal"}, ""), "HTTP 302, None, error=None"),
        ((303, {"Location": "https://other.example/steal"}, ""), "HTTP 303, None, error=None"),
    ],
)
def test_refusal_of_the_platform_says_who_refused_and_sends_the_key_nowhere_else(
    platform, tmp_path, capsys, refusal, text
):
    platform.refusal = refusal
    with pytest.raises(RuntimeError) as error:
        commonvoice.fetch_archive(KEY, tmp_path / "archive")
    assert str(error.value).startswith("the platform refused the download: " + text)
    assert len(platform.requests) == 1 and safe(error, capsys)


def test_error_of_the_client_does_not_show_the_key(platform, tmp_path, capsys):
    # Like http.client for a key that ends with a line break: its error names the value of the header.
    platform.broken = ValueError(f"Invalid header value b'Bearer {KEY}\\n'")
    with pytest.raises(RuntimeError, match="the download was not opened: ValueError") as error:
        commonvoice.fetch_archive(KEY, tmp_path / "archive")
    assert safe(error, capsys)
    platform.broken, platform.refusal = None, (200, {}, "not JSON")
    with pytest.raises(RuntimeError, match="the download was not opened: JSONDecodeError") as error:
        commonvoice.fetch_archive(KEY, tmp_path / "archive")
    assert safe(error, capsys)


@pytest.fixture
def job(archives, monkeypatch, tmp_path):
    """The stand-in with the synthetic archive, a volume below the temporary directory and its disk for the job."""
    stand_in = Platform(archives[1].read_bytes())
    monkeypatch.setattr(urllib.request.HTTPSHandler, "https_open", stand_in)
    monkeypatch.setattr(commonvoice, "ARCHIVE", {"size": len(stand_in.archive), "sha256": digest(stand_in.archive)})
    monkeypatch.setattr(commonvoice, "ROOT", str(tmp_path / "data" / "common-voice-27.0-ja"))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return stand_in


def test_download_takes_its_marker_before_it_spends_a_download(job, tmp_path, archives):
    root, commits = tmp_path / "data" / "common-voice-27.0-ja", []

    def commit():  # what is on the volume, and what was asked of the platform, at each commit
        commits.append((sorted(path.name for path in root.iterdir()), len(job.requests)))

    manifest = commonvoice.download("run-1", time.time() + 60, KEY, commit)
    assert commits == [(["runs"], 0), (["clips", "references.json", "runs"], 2)]
    assert manifest == commonvoice.store(archives[1], tmp_path / "again", lambda: None)
    assert len(list((root / "clips").iterdir())) == 200
    # The archive itself is on the disk of the container, not on the volume.
    assert [path.name for path in tmp_path.glob("*/archive.tar.gz")] == ["archive.tar.gz"]
    assert not list((tmp_path / "data").rglob("*.tar.gz"))


def test_second_attempt_of_a_download_asks_the_platform_for_nothing(job):
    commonvoice.download("run-1", time.time() + 60, KEY, lambda: None)
    del job.requests[:]
    with pytest.raises(RuntimeError, match="run-1 exists: this run was attempted before"):
        commonvoice.download("run-1", time.time() + 60, KEY, lambda: None)
    assert job.requests == []


def test_download_asks_the_platform_for_nothing_after_the_deadline(job, tmp_path):
    with pytest.raises(TimeoutError):
        commonvoice.download("run-1", time.time() - 1, KEY, lambda: None)
    assert job.requests == []
    assert (tmp_path / "data" / "common-voice-27.0-ja" / "runs" / "run-1").exists()  # the attempt is taken first


def test_download_keeps_no_clip_when_the_deadline_passes_during_the_fetch(job, monkeypatch, tmp_path):
    now, fetch = [0.0], commonvoice.fetch_archive

    def slow(key, dest):  # the fetch ends at the deadline
        fetch(key, dest)
        now[0] = 100.0

    monkeypatch.setattr(time, "time", lambda: now[0])
    monkeypatch.setattr(commonvoice, "fetch_archive", slow)
    with pytest.raises(TimeoutError):
        commonvoice.download("run-1", 100.0, KEY, lambda: None)
    assert len(job.requests) == 2
    assert not (tmp_path / "data" / "common-voice-27.0-ja" / "clips").exists()


def test_windows_take_each_free_clip_once_and_none_of_a_held_out_speaker():
    validated = [
        {"client_id": f"s{n % 7}", "path": f"common_voice_ja_{n}.mp3", "sentence": f"文{n}。"} for n in range(70)
    ] + [{"client_id": "s1", "path": "other.mp3", "sentence": "x"}]
    durations = {row["path"]: 4000 + 100 * n for n, row in enumerate(validated)} | {"common_voice_ja_3.mp3": 12_001}
    del durations["common_voice_ja_10.mp3"]  # a clip without a duration is left out
    held = [{"client_id": "s0"}, {"client_id": "s6"}]
    made = commonvoice.windows(validated, held, durations, 100, 4, "seed")
    paths = [clip["path"] for window in made for clip in window]
    free = {f"common_voice_ja_{n}.mp3" for n in range(70) if n % 7 not in (0, 6)} - {
        "common_voice_ja_3.mp3",
        "common_voice_ja_10.mp3",
    }
    assert set(paths) == free and len(paths) == len(free)
    assert {len(window) for window in made} == {1, 2, 3, 4} and all(
        set(clip) == {"path", "sentence"} for clip in made[0]
    )
    assert made == commonvoice.windows(validated, held, durations, 100, 4, "seed")
    assert made != commonvoice.windows(validated, held, durations, 100, 4, "other")
    assert commonvoice.windows(validated, held, durations, 5, 4, "seed") == made[:5]
    long = commonvoice.windows(validated, [], dict.fromkeys(durations, 11_000), 100, 12, "seed")
    assert max(map(len, long)) == 5  # 60 s at most
