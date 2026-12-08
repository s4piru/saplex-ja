from types import SimpleNamespace

from saplex.align import aligner


def test_align_returns_the_words_of_every_clip_with_their_times():
    class Fake:
        def align(self, audio, text, language):
            assert language == "Japanese" and len(audio) == len(text)
            return [
                [SimpleNamespace(text=word, start_time=k, end_time=k + 0.5) for k, word in enumerate(one)]
                for one in text
            ]

    assert aligner.align(Fake(), [([0.0], 24000), ([0.0], 24000)], ["はい", "ええ"]) == [
        [("は", 0, 0.5), ("い", 1, 1.5)],
        [("え", 0, 0.5), ("え", 1, 1.5)],
    ]
