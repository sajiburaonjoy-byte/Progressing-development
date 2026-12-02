"""Transcript helpers: repeated-phrase detection in text, and monotone word->segment assignment.

Principle: the transcript used for TRAINING must match what was SAID. A spoken false start therefore either
stays in the text (literal) or its audio is excluded; it must never silently disappear from the text only.
"""
import numpy as np
from . import text


def words(s):
    return text.normalize(s).split(" ")


def _strip(w):
    return w.strip("।,.?!;:\u2014-\"'\u2018\u2019\u201c\u201d")


def find_text_repeats(s, max_n=6):
    """Adjacent repeated word n-grams, e.g. 'এই তৈরি পোশাক এই তৈরি পোশাক'. -> [(start_word, n)] (first copy)."""
    w = [_strip(x) for x in words(s)]
    out, i = [], 0
    while i < len(w):
        hit = None
        for n in range(min(max_n, (len(w) - i) // 2), 0, -1):
            if w[i:i + n] == w[i + n:i + 2 * n] and all(w[i:i + n]):
                hit = (i, n); break
        if hit:
            out.append(hit); i += 2 * hit[1]
        else:
            i += 1
    return out


def drop_first_copy(s, rep):
    w = words(s); i, n = rep
    return " ".join(w[:i] + w[i + n:])


def assign_words(ws, seg_durs, chars_per_s=None):
    """Monotone assignment of words to consecutive segments: minimise squared difference between the
    estimated spoken duration of the words and the segment duration (every segment gets >= 1 word)."""
    L = np.array([max(1, len(_strip(w))) for w in ws], float)
    S = len(seg_durs)
    if chars_per_s is None:
        chars_per_s = L.sum() / float(sum(seg_durs))
    est = np.concatenate([[0], np.cumsum(L)]) / chars_per_s
    n = len(ws)
    INF = 1e18
    Q = np.full((S + 1, n + 1), INF); back = np.zeros((S + 1, n + 1), int); Q[0, 0] = 0
    for s in range(1, S + 1):
        for k in range(s, n - (S - s) + 1):
            for j in range(s - 1, k):
                c = Q[s - 1, j] + (est[k] - est[j] - seg_durs[s - 1]) ** 2
                if c < Q[s, k]:
                    Q[s, k], back[s, k] = c, j
    cuts, k = [], n
    for s in range(S, 0, -1):
        j = back[s, k]; cuts.append((j, k)); k = j
    cuts.reverse()
    return [(" ".join(ws[a:b]), float(est[b] - est[a]), float(seg_durs[i])) for i, (a, b) in enumerate(cuts)]
