"""
Lexicon sources, normalised to one shape: [(GRAPHEMES, [phoneme, ...]), ...].

English uses CMUdict, whose transcriptions are hand-checked. Every other
language is phonemised with a single tool (espeak-ng) so the cross-linguistic
entropies are comparable -- the comparison is the whole point, and mixing
hand-built dictionaries with rule-based ones would confound orthographic depth
with lexicographic practice.

CAVEAT worth remembering when reading the numbers: espeak-ng is itself
rule-based. Where it suppresses lexical exceptions it reports LOWER entropy than
a lexicographer would; where it transcribes allophones it reports HIGHER entropy
(next caveat). The direction is language-specific, as paper 2's limitations say.
(Corrected 2026-10-16, an internal note: this paragraph used to call the bias "conservative
for our hypothesis"; on English, eSpeak-ng pronunciations of the same frequency
list RAISE alignment-unit entropy by about 0.059 bits, G22 2026-10-15.)

SECOND CAVEAT, pointing the other way, and sourced. Lyytinen et al. (2015)
state that Finnish grapheme-phoneme consistency is "100% in both directions".
Our pipeline reports H_phoneme = 0.095 bits for Finnish, and data/report_fi.txt
shows 63% of that coming from ONE chunk: <I> read as /ɪ/ 72% of the time and
/i/ 28%. Finnish has one /i/ phoneme; that split is espeak-ng notating an
ALLOPHONIC difference, not an orthographic ambiguity a reader has to resolve.
Strip it and Finnish sits near 0.03 bits.

So our Finnish number is an OVER-estimate of Finnish depth, by roughly a factor
of three, for a reason that has nothing to do with the orthography. It does not
threaten the falsification ordering -- it makes the shallowest language
shallower still -- but any claim about the absolute size of the English/Finnish
gap is affected, and the same allophonic inflation may be present in the other
espeak languages without being as easy to spot.
"""
import os
import re
import subprocess
import unicodedata
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(os.path.dirname(HERE), "data", "raw")

# OpenSubtitles frequency lists (hermitdave/FrequencyWords). Frequency-ranked,
# which the MDL partition needs -- P(w) is not optional there.
FREQ_URL = ("https://raw.githubusercontent.com/hermitdave/FrequencyWords/"
            "master/content/2018/{lang}/{lang}_50k.txt")

# espeak-ng voice per language
# The four added for the Ziegler et al. (2010) comparison use the varieties
# their samples were drawn from: European Portuguese (Algarve), metropolitan
# French. pt-br and fr-ca would be different measurements of different
# orthographic practice and are not interchangeable here.
#
# The three North Germanic ones were added to TEST section an earlier note's prediction,
# not to illustrate it. Norwegian is the one place where the wordlist code and
# the voice code differ: hermitdave publishes Bokmaal under "no", espeak-ng
# calls the same variety "nb". Nynorsk is a different orthography and is not
# what "no" contains, so mapping no -> nb is the correct pairing rather than a
# convenience.
VOICE = {"en": "en-us", "es": "es", "it": "it", "fi": "fi", "de": "de",
         "hu": "hu", "nl": "nl", "pt": "pt", "fr": "fr-fr",
         "da": "da", "sv": "sv", "no": "nb"}

# letters that count as part of a word, per language
ALPHA = {
    "en": r"[a-z]",
    "es": r"[a-záéíóúüñ]",
    "it": r"[a-zàèéìòù]",
    "fi": r"[a-zäöå]",
    "de": r"[a-zäöüß]",
    "hu": r"[a-záéíóöőúüű]",
    "nl": r"[a-zäëïöüéèáà]",
    "pt": r"[a-záâãàçéêíóôõúü]",
    "fr": r"[a-zàâäçéèêëîïôöùûüÿœæ]",
    "da": r"[a-zæøå]",
    "sv": r"[a-zåäö]",
    "no": r"[a-zæøå]",
}


def load_cmudict(max_len=14):
    """English: (WORD, [phonemes]) with stress digits stripped, first pron only."""
    from nltk.corpus import cmudict
    d = cmudict.dict()
    out = []
    for w, prons in sorted(d.items()):
        if not re.fullmatch(r"[a-z]+", w) or len(w) > max_len:
            continue
        ph = [re.sub(r"\d", "", x) for x in prons[0]]
        if ph:
            out.append((w.upper(), ph))
    return out


def _download_atomic(url, path, opener=None):
    """
    Download `url` to `path` so that `path` exists only if the download finished.

    an internal note (an earlier run, 2026-11-28). The cache used to be written in place by
    urlretrieve. Parallel jobs in a fresh clone (an earlier run) then read a list
    another job was still writing, and an interrupted or short download left a
    truncated file that every later run trusted (Spanish: 642,688 of 658,626
    bytes). Now the bytes go to a temporary file in the same folder, the byte
    count is checked against Content-Length when the server sends one, and only
    a complete file is renamed into place (os.replace is atomic on one file
    system). On any failure the temporary file is removed and the error raised.
    """
    import tempfile
    opener = opener or urllib.request.urlopen
    folder = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(prefix=os.path.basename(path) + ".", suffix=".part",
                               dir=folder)
    try:
        with os.fdopen(fd, "wb") as out, opener(url) as resp:
            expected = resp.headers.get("Content-Length") if resp.headers else None
            got = 0
            while True:
                block = resp.read(1 << 16)
                if not block:
                    break
                out.write(block)
                got += len(block)
        if expected is not None and got != int(expected):
            raise IOError(f"[corpora] short download {url}: {got} of {expected} bytes")
        if got == 0:
            raise IOError(f"[corpora] empty download {url}")
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def fetch_wordlist(lang, top=20000):
    """
    Frequency-ranked wordlist, cached under data/raw/. Returns [(word, count)].
    The cache file appears only once its download is complete (_download_atomic).
    """
    os.makedirs(RAW, exist_ok=True)
    path = os.path.join(RAW, f"{lang}_50k.txt")
    if not os.path.exists(path):
        url = FREQ_URL.format(lang=lang)
        print(f"[corpora] downloading {url}")
        _download_atomic(url, path)

    pat = re.compile(ALPHA[lang] + r"+$")
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) != 2:
                continue
            w, c = parts[0].lower(), parts[1]
            if not pat.match(w) or len(w) < 2 or len(w) > 14:
                continue
            out.append((w, int(c)))
            if len(out) >= top:
                break
    return out


# espeak-ng decorations we do not want in a phoneme string
_STRIP = "ˈˌː͡ ‿|"
_TIEBAR = "͡"

# espeak-ng writes a VOICE-SWITCH MARKER into the phoneme stream when it decides
# a word belongs to another language: "(en)", "(de)", "(pt-pt)". They were being
# counted as phonemes, so a loanword contributed a spurious reading to whatever
# grapheme it fell on. Forty of them reached the top-20 contributor tables,
# including five German rows. A language tag is not a phoneme and dropping it is
# a parse fix.
#
# NOT the allophony question, and the distinction is the whole reason this is
# done unattended while that is not. Allophony asks whether /ɪ/ and /i/ are one
# phoneme in Finnish -- a linguistic judgement needing a source per language.
# This asks whether "(en)" is a phoneme at all. It is not, in any language.
_LANG_TAG = re.compile(r"^\(.+\)$")

# An older eSpeak-ng, the one that transcribed the released German lexicon, printed
# "??" for the German phoneme U@ (the vowel of <ur> in wurde, durch, Sturm) because
# its phoneme table had no IPA string for it. eSpeak-ng 1.52.0 prints "ʊɐ" for the same
# phoneme. "??" contains no vowel character, so the syllabifier gave those words no
# nucleus there (201 German words, found by the blind G19 rubric of 2026-10-20). The
# mapping is the repair at the transcription step; `ʊɐ` occurs nowhere else in the
# released German alignment, so the relabel is one-to-one and cannot merge two sounds.
_MISSING_IPA = {"??": "ʊɐ"}


def _clean_ipa(s):
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch) or ch == _TIEBAR)
    s = unicodedata.normalize("NFC", s)
    for ch in _STRIP:
        s = s.replace(ch, "")
    s = s.strip()
    s = _MISSING_IPA.get(s, s)
    return "" if _LANG_TAG.match(s) else s


def phonemize(words, lang, batch=800):
    """
    espeak-ng IPA for each word. Returns {word: [phoneme, ...]}.

    Batched, because process startup dominates otherwise. Each word gets a
    trailing full stop: espeak treats its input as running text and will happily
    fold 800 newline-separated words into 8 output lines, which would silently
    pair every word with the wrong pronunciation. The full stop forces one
    sentence -- and so one output line -- per word. The count check below is the
    backstop; misaligning the lexicon would corrupt every number downstream.
    """
    voice = VOICE[lang]
    out = {}
    for i in range(0, len(words), batch):
        chunk = words[i:i + batch]
        proc = subprocess.run(
            ["espeak-ng", "-v", voice, "-q", "--ipa", "--sep=_"],
            input="\n".join(w + "." for w in chunk),
            capture_output=True, text=True,
        )
        lines = [l for l in proc.stdout.split("\n") if l.strip()]
        if len(lines) != len(chunk):
            raise RuntimeError(
                f"espeak returned {len(lines)} lines for {len(chunk)} words "
                f"({lang}); refusing to misalign the lexicon"
            )
        for w, line in zip(chunk, lines):
            phons = [_clean_ipa(p) for p in line.strip().split("_")]
            phons = [p for p in phons if p]
            if phons:
                out[w] = phons
    return out


def load_espeak_lexicon(lang, top=20000):
    """(WORD, [phonemes]) for a non-English language, plus its frequency table."""
    freq = fetch_wordlist(lang, top=top)
    words = [w for w, _c in freq]
    pron = phonemize(words, lang)
    pairs = [(w.upper(), pron[w]) for w, _c in freq if w in pron]
    return pairs, dict(freq)
