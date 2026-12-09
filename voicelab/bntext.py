"""Bengali text normaliser and sentence splitter: digits and money are spoken words, text is handled as SENTENCES.

"আমাদের কাছে ১০ টাকা আছে" -> "আমাদের কাছে দশ টাকা আছে". Rules only (no network, no external package)."""
import re

_BN = "০১২৩৪৫৬৭৮৯"
_UNITS = ("শূন্য এক দুই তিন চার পাঁচ ছয় সাত আট নয় দশ এগারো বারো তেরো চৌদ্দ পনেরো ষোল সতেরো আঠারো উনিশ কুড়ি "
          "একুশ বাইশ তেইশ চব্বিশ পঁচিশ ছাব্বিশ সাতাশ আটাশ ঊনত্রিশ ত্রিশ একত্রিশ বত্রিশ তেত্রিশ চৌত্রিশ পঁয়ত্রিশ ছত্রিশ সাঁইত্রিশ আটত্রিশ ঊনচল্লিশ "
          "চল্লিশ একচল্লিশ বিয়াল্লিশ তেতাল্লিশ চুয়াল্লিশ পঁয়তাল্লিশ ছেচল্লিশ সাতচল্লিশ আটচল্লিশ ঊনপঞ্চাশ পঞ্চাশ একান্ন বায়ান্ন তিপ্পান্ন চুয়ান্ন পঞ্চান্ন ছাপ্পান্ন সাতান্ন আটান্ন ঊনষাট "
          "ষাট একষট্টি বাষট্টি তেষট্টি চৌষট্টি পঁয়ষট্টি ছেষট্টি সাতষট্টি আটষট্টি ঊনসত্তর সত্তর একাত্তর বাহাত্তর তিয়াত্তর চুয়াত্তর পঁচাত্তর ছিয়াত্তর সাতাত্তর আটাত্তর ঊনআশি "
          "আশি একাশি বিরাশি তিরাশি চুরাশি পঁচাশি ছিয়াশি সাতাশি আটাশি ঊননব্বই নব্বই একানব্বই বিরানব্বই তিরানব্বই চুরানব্বই পঁচানব্বই ছিয়ানব্বই সাতানব্বই আটানব্বই নিরানব্বই").split()
assert len(_UNITS) == 100, len(_UNITS)
_HUNDRED = "শো"

_ABBR = {"ডঃ": "ডাক্তার", "ডা.": "ডাক্তার", "মোঃ": "মোহাম্মদ", "মো.": "মোহাম্মদ", "টা.": "টাকা", "কি.মি.": "কিলোমিটার",
         "কেজি": "কেজি", "%": " শতাংশ", "৳": " টাকা", "$": " ডলার"}


def to_ascii_digits(s):
    return s.translate({ord(c): str(i) for i, c in enumerate(_BN)})


def number_words(n):
    """Non-negative integer to Bengali words (up to কোটি)."""
    n = int(n)
    if n < 100:
        return _UNITS[n]
    parts = []
    for size, name in ((10 ** 7, "কোটি"), (10 ** 5, "লাখ"), (1000, "হাজার")):
        q, n = divmod(n, size)
        if q:
            parts.append(number_words(q) + " " + name)
    q, n = divmod(n, 100)
    if q:
        parts.append(_UNITS[q] + _HUNDRED)
    if n:
        parts.append(_UNITS[n])
    return " ".join(parts)


def _decimal(m):
    whole, frac = m.group(1), m.group(2)
    return number_words(int(whole)) + " দশমিক " + " ".join(_UNITS[int(c)] for c in frac)


def _integer(m):
    digits = m.group(0)
    if len(digits) > 9 and not digits.startswith("0"):
        return " ".join(_UNITS[int(c)] for c in digits)
    if len(digits) > 1 and digits.startswith("0"):
        return " ".join(_UNITS[int(c)] for c in digits)
    return number_words(int(digits))


def normalize_text(s):
    s = to_ascii_digits(s)
    s = re.sub(r"[৳]\s*(\d[\d,.]*)", r"\1 টাকা", s)
    s = re.sub(r"\$\s*(\d[\d,.]*)", r"\1 ডলার", s)
    for a, b in _ABBR.items():
        s = s.replace(a, b)
    s = re.sub(r"(?<=\d),(?=\d{2,3}\b)", "", s)
    s = re.sub(r"(\d+)\.(\d+)", _decimal, s)
    s = re.sub(r"\d+", _integer, s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


_SPLIT = re.compile(r"(?<=[।!?\u0965])\s+|(?<=[.])\s+(?=[\u0980-\u09FFA-Z])")


def sentences(s):
    """Sentence list (danda, question and exclamation marks end a sentence); each is normalised."""
    out = [normalize_text(p) for p in _SPLIT.split(s.strip()) if p and p.strip()]
    return [p for p in out if p]
