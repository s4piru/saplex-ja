"""Qwen3-ForcedAligner: the words of a text and when a clip says them."""

LANGUAGE = "Japanese"


def align(aligner, audio, texts) -> list[list[tuple[str, float, float]]]:
    """For each clip of `audio`, (samples, rate), and its text of `texts`: `(word, start_s, end_s)` for every word.

    The aligner cuts Japanese into words itself (nagisa), leaves out the punctuation and gives times on a grid of
    80 ms. It times the words it is given whether or not the clip says them.
    """
    timed = aligner.align(audio=audio, text=texts, language=LANGUAGE)
    return [[(word.text, word.start_time, word.end_time) for word in words] for words in timed]
