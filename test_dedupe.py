"""Word-dedupe checks for StreamingASR._new_words. No model, no audio."""
import queue

from asr_engine import StreamingASR, Word


def engine(committed, commit_time):
    eng = StreamingASR(queue.Queue(), None)   # _new_words never touches self.asr
    eng.committed = list(committed)
    eng.commit_time = commit_time
    return eng


def words(*spec):
    return [Word(t, s, e) for t, s, e in spec]


def texts(ws):
    return [w.text for w in ws]


# A drawled vowel comes back as its own long token right after the word it
# belongs to. Measured on a real clip: "So" committed ending 13.66, then
# "o." spanning 13.82-15.42. It must not be emitted ("So o.").
eng = engine(["For", "you.", "So"], 13.66)
out = eng._new_words(words(("So", 12.90, 13.66), ("o.", 13.82, 15.42)))
assert texts(out) == [], texts(out)

# ...but a genuine short word after it must survive. Same shape, real duration.
eng = engine(["For", "you.", "So"], 13.66)
out = eng._new_words(words(("So", 12.90, 13.66), ("I", 13.82, 13.90)))
assert texts(out) == ["I"], texts(out)

# The duration test is what separates the two: "he" after "the" is a suffix
# match too, and dropping it on text alone would eat a real word.
eng = engine(["saw", "the"], 5.00)
out = eng._new_words(words(("the", 4.92, 5.00), ("he", 5.08, 5.16),
                           ("left.", 5.24, 5.60)))
assert texts(out) == ["he", "left."], texts(out)

# Ordinary case: everything after the anchor is new.
eng = engine(["I", "wanted"], 8.55)
out = eng._new_words(words(("wanted", 8.47, 8.55), ("to", 8.87, 8.95),
                           ("do.", 9.19, 9.67)))
assert texts(out) == ["to", "do."], texts(out)

# Punctuation and case must not break the anchor ("now" -> "now,").
eng = engine(["Reloading", "now"], 3.20)
out = eng._new_words(words(("now,", 3.12, 3.20), ("cover", 3.28, 3.44)))
assert texts(out) == ["cover"], texts(out)

print("OK")
