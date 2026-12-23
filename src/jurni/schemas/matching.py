"""Cautious, deterministic matching of attraction names.

When in doubt, two names are treated as different: a duplicate entry is less
harmful than mixing the facts of two places.

Finding a name in text uses capital letters and nearby words to decide whether
it is only part of a longer name. This is a heuristic for English text, not
entity recognition.
"""

import re
import unicodedata
from collections.abc import Iterable, Sequence
from difflib import SequenceMatcher
from typing import NamedTuple

FUZZY_MIN_LENGTH = 10
FUZZY_MIN_RATIO = 0.90
FUZZY_MIN_WORD_LENGTH = 6

# Words that may link two names, as in "X, also known as Y".
# A bare "called" often introduces something nearby, so an adverb is required.
_CONNECTOR = re.compile(
    r"(?:(?:is|which is) )?"
    r"(?:also|commonly|popularly|officially|formally) (?:known as|called)"
    r"(?: the)?"
)


def _word_list(words: str) -> list[str]:
    return re.findall(r"\w+", words)


# A following word that makes a different place, even in lower case.
_OTHER_PLACE_WORDS = frozenset(
    _word_list(
        "annex cafe hall hostel hotel inn museum parking restaurant ryokan shop "
        "station stop store"
    )
)
# Capitalised words that may come just before a name without being part of it.
_WORDS_BEFORE = frozenset(
    _word_list(
        "a an also and are at but by discover enjoy explore famous from historic "
        "iconic in is near of on or popular see so the then this to tour try visit "
        "walk with"
    )
)
# Capitalised words that may follow a name, for example in a title or heading.
_WORDS_AFTER = frozenset(
    _word_list(
        "a also an and are area as at but by district for from has have if in is it "
        "its near nor offers on or so that the then this to was were when where "
        "which while who with i"
    )
)
# "Kinkaku-ji Temple" is the same place as "Kinkaku-ji".
_TEMPLE_NAME_ENDINGS = ("dera", "ji", "jingu", "jinja", "taisha")

_WORD = r"[\w\u3099\u309a]+"
_TOKEN = re.compile(rf"{_WORD}(?:['\u2019\u2018`\u2010\u2011-]{_WORD})*|\n|[^\s]")


# Markdown that would otherwise hide which words sit next to each other.
_MARKDOWN_LINK = re.compile(
    r"!?\[([^\[\]]*)\]"  # [text]
    r"\((?:[^()\s]|\([^()\s]*\))*(?:\s+\"[^\"\n]*\")?\)"  # (url "title")
)
_MARKDOWN_EMPHASIS = re.compile(r"\*+|~~|(?<![^\W_])_+|_+(?![^\W_])")


def _plain_text(text: str) -> str:
    """The text as a reader sees it, for matching only.

    Passages themselves are never changed, so quotes still trace exactly.
    """
    return _MARKDOWN_EMPHASIS.sub("", _MARKDOWN_LINK.sub(r"\1", text))


class _Token(NamedTuple):
    key: str  # lower case, without accents, apostrophes or hyphens
    is_word: bool
    capital: bool
    possessive: bool


def _tokens(text: str) -> list[_Token]:
    decomposed = unicodedata.normalize("NFKD", _plain_text(text))
    # Only Latin accents are removed; marks in other scripts carry meaning.
    stripped = "".join(c for c in decomposed if not "\u0300" <= c <= "\u036f")
    tokens = []
    for raw in _TOKEN.findall(unicodedata.normalize("NFC", stripped)):
        is_word = re.match(_WORD, raw) is not None
        key = re.sub(r"['\u2019\u2018`\u2010\u2011-]", "", raw) if is_word else raw
        tokens.append(
            _Token(
                key.casefold(),
                is_word,
                raw[0].isupper(),
                raw.endswith(("'s", "\u2019s")),
            )
        )
    return tokens


def _words(name: str) -> list[str]:
    words = [token.key for token in _tokens(name) if token.is_word]
    return words[1:] if len(words) > 1 and words[0] == "the" else words


def compact(name: str) -> str:
    """The form used for exact comparison: no case, accents or spacing."""
    return "".join(_words(name))


def same_name(first: str, second: str) -> bool:
    """Whether two names refer to the same place, allowing one small typo.

    A fuzzy match needs the same number of words with only one of them
    different, so that "East Garden" never matches "West Garden".
    """
    a, b = compact(first), compact(second)
    if not a or not b:
        return False
    if a == b:
        return True
    if min(len(a), len(b)) < FUZZY_MIN_LENGTH or a[0] != b[0]:
        return False
    if re.findall(r"\d+", a) != re.findall(r"\d+", b):
        return False
    words_a, words_b = _words(first), _words(second)
    if len(words_a) != len(words_b):
        return False
    different = [(x, y) for x, y in zip(words_a, words_b) if x != y]
    if len(different) != 1:
        return False
    x, y = different[0]
    if x[0] != y[0] or max(len(x), len(y)) < FUZZY_MIN_WORD_LENGTH:
        return False
    return SequenceMatcher(None, a, b, autojunk=False).ratio() >= FUZZY_MIN_RATIO


def _part_of_longer_name(tokens: list[_Token], start: int, end: int) -> bool:
    """Whether the words around tokens[start:end] extend it into another name.

    Punctuation and line breaks always end a name.
    """

    def word(index: int) -> _Token | None:
        inside = 0 <= index < len(tokens) and tokens[index].is_word
        return tokens[index] if inside else None

    before = word(start - 1)
    if before:
        capitalised = before.capital and not before.possessive
        if capitalised and before.key not in _WORDS_BEFORE:
            return True
        # "Museum of Kyoto" is not "Kyoto".
        earlier = word(start - 2)
        if before.key == "of" and earlier and earlier.capital:
            return True

    after = word(end)
    if not after:
        return False
    if after.key in _OTHER_PLACE_WORDS:
        return True
    if after.key == "of":
        following = word(end + 1)
        if following and following.key == "the":
            following = word(end + 2)
        return bool(following and following.capital)
    if not after.capital or after.key in _WORDS_AFTER:
        return False
    name = "".join(token.key for token in tokens[start:end])
    return not (
        after.key in ("temple", "shrine") and name.endswith(_TEMPLE_NAME_ENDINGS)
    )


def _spans(tokens: list[_Token], name: str, *, fuzzy: bool) -> list[tuple[int, int]]:
    """Positions where the text names the place in full, as (start, end)."""
    words = _words(name)
    target = "".join(words)
    if not target:
        return []
    found = []
    for start, first in enumerate(tokens):
        if not first.is_word:
            continue
        window: list[str] = []
        for index in range(start, len(tokens)):
            token = tokens[index]
            if token.key == "\n":
                continue  # a name may wrap onto the next line
            if not token.is_word:
                break
            window.append(token.key)
            joined = "".join(window)
            exact = joined == target
            close = (
                fuzzy
                and len(window) == len(words)
                and same_name(name, " ".join(window))
            )
            if exact or close:
                if not _part_of_longer_name(tokens, start, index + 1):
                    found.append((start, index + 1))
                break
            if len(joined) >= len(target) and len(window) >= len(words):
                break
    return found


def mentions(text: str, name: str) -> bool:
    """Whether the text names the place in full, not as part of a longer name."""
    return bool(_spans(_tokens(text), name, fuzzy=True))


def alias_is_linked(
    name: str, alias: str, text: str, *, explicit_only: bool = False
) -> bool:
    """Whether the text links two names, in either order.

    "X, also known as Y" is an explicit statement that they are the same place.
    "X (Y)" is weaker, because brackets often hold a district or city: it can
    support a name against a source, but ``explicit_only`` ignores it.
    Appearing in the same passage is not a link.
    """
    tokens = _tokens(text)
    spans = {n: _spans(tokens, n, fuzzy=False) for n in (name, alias)}
    for first, second in ((name, alias), (alias, name)):
        for _, first_end in spans[first]:
            for second_start, second_end in spans[second]:
                if second_start < first_end:
                    continue
                gap = [
                    t.key
                    for t in tokens[first_end:second_start]
                    if t.key not in (",", "\n")
                ]
                bracketed = gap[:1] == ["("]
                if bracketed:
                    gap = gap[1:]
                if _CONNECTOR.fullmatch(" ".join(gap)):
                    return True
                if (
                    not explicit_only
                    and bracketed
                    and gap in ([], ["the"])
                    and second_end < len(tokens)
                    and tokens[second_end].key == ")"
                ):
                    return True
    return False


def linked_aliases(
    name: str,
    aliases: Iterable[str],
    passages: Sequence[str],
    *,
    explicit_only: bool = False,
) -> list[str]:
    """The aliases that at least one passage links to the name."""
    return [
        alias
        for alias in aliases
        if any(
            alias_is_linked(name, alias, text, explicit_only=explicit_only)
            for text in passages
        )
    ]


def same_attraction(
    name: str,
    aliases: Sequence[str],
    other_name: str,
    other_aliases: Sequence[str],
    passages: Sequence[str],
) -> bool:
    """Whether two entries are the same place and may be merged.

    Only aliases that a passage explicitly states count here; bracketed text
    never causes a merge. Fuzzy matching applies to the main names only.
    """
    if same_name(name, other_name):
        return True
    strong = linked_aliases(name, aliases, passages, explicit_only=True)
    other_strong = linked_aliases(
        other_name, other_aliases, passages, explicit_only=True
    )
    first = {compact(n) for n in (name, *strong)}
    second = {compact(n) for n in (other_name, *other_strong)}
    return bool((first & second) - {""})
