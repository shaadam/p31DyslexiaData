# Third-party notices

The alignments in `data/align_<lang>.txt` are derived from two sources: the FrequencyWords lists
(eleven languages) and CMUdict (English). No source file is redistributed here. The alignments were built from the 2018 FrequencyWords
lists and NLTK's copy of CMUdict 0.7a; the aligner and the lists' checksums are in the deposit of
Shavit (2026), the companion paper that measured these orthographies. The alignments do
contain each source's word forms (and, for English, CMUdict's transcriptions), so the sources' notices
travel with them.

The eleven non-English alignment files contain FrequencyWords word forms and are licensed CC BY-SA 4.0,
with attribution, as `LICENSE-DATA.md` states file by file.

## Frequency lists — hermitdave/FrequencyWords: code MIT, list content CC BY-SA 4.0

Eleven of the twelve languages take their word lists from the OpenSubtitles-derived frequency lists
at `https://github.com/hermitdave/FrequencyWords` (2018 release, `<lang>_50k.txt`, generated from
OpenSubtitles2018; Lison, Tiedemann & Kouylekov, 2018, `https://aclanthology.org/L18-1275/`),
phonemised with espeak-ng. The repository's README states its licensing as "MIT License for code" and
"CC-by-sa-4.0 for content"; the frequency lists are content. Attribution: word lists by Hermit Dave,
FrequencyWords, CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). Only word forms from
the lists appear in the alignments; the frequency counts do not. The repository's LICENSE file, which
covers its code, reads:

> MIT License
>
> Copyright (c) 2016 Hermit Dave
>
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
> associated documentation files (the "Software"), to deal in the Software without restriction,
> including without limitation the rights to use, copy, modify, merge, publish, distribute,
> sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or
> substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
> NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
> NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
> DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT
> OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

Retrieved from the repository's own LICENSE file on 2026-10-06 rather than quoted from memory. The README's licensing
statement was read on 2026-10-16; until then this notice quoted only the code licence.

## English words and transcriptions — CMUdict 0.7a

English uses the Carnegie Mellon Pronouncing Dictionary, version 0.7a, read from the copy NLTK
distributes (`python3 -c "import nltk; nltk.download('cmudict')"`; source
`http://www.speech.cs.cmu.edu/cgi-bin/cmudict`). `data/align_en.txt` redistributes CMUdict's words and
transcriptions, so CMUdict's copyright notice, conditions and disclaimer follow verbatim, as its
licence requires. They are copied from the README distributed with that copy:

```
Copyright (C) 1993-2008 Carnegie Mellon University. All rights reserved.
Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.
   The contents of this file are deemed to be source code.

2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in
   the documentation and/or other materials provided with the
   distribution.

This work was supported in part by funding from the Defense Advanced
Research Projects Agency, the Office of Naval Research and the National
Science Foundation of the United States of America, and by member
companies of the Carnegie Mellon Sphinx Speech Consortium. We acknowledge
the contributions of many volunteers to the expansion and improvement of
this dictionary.

THIS SOFTWARE IS PROVIDED BY CARNEGIE MELLON UNIVERSITY ``AS IS'' AND
ANY EXPRESSED OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL CARNEGIE MELLON UNIVERSITY
NOR ITS EMPLOYEES BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## espeak-ng

Every language but English is phonemised with espeak-ng, which is GPL v3. No espeak-ng code or data
is redistributed here; only its output, as transcriptions, which the licence does not cover.

## Japanese sources, not redistributed here

`data/japanese_grains.tsv` holds statistics computed from two sources; neither source is included.
The kanji rows come from JmdictFurigana (below). The mora row comes from UniDic (National Institute
for Japanese Language and Linguistics; the `unidic-lite` 1.0.8 build, tri-licensed BSD, LGPL and
GPL), read with the fugashi tagger over the 2018 Japanese FrequencyWords list (CC BY-SA 4.0
content). The script that measured the mora row is not included, and no check here reruns that row.

## Files the optional checks download, not redistributed here

`fetch_sources.py` downloads these into `data/raw/` and checks each one's SHA-256:

- `lexops.rda`, the LexOPS dataset (Taylor, Beith & Sereno, 2020), from
  https://github.com/JackEdTaylor/lexopsdata. It joins the English Lexicon Project (Balota et al.,
  2007) and the British Lexicon Project (Keuleers et al., 2012) with SUBTLEX frequencies; each
  source keeps its own licence, listed in that repository's `inst/extdata/data-licenses/`.
- `JmdictFurigana.txt`, release 2.3.1+2026-07-25 of JmdictFurigana (Doublevil, MIT), built from
  JMdict and KANJIDIC of the Electronic Dictionary Research and Development Group (CC BY-SA 4.0).
- `fr_50k.txt`, `de_50k.txt`, `es_50k.txt` and `fi_50k.txt`, the 2018 French, German, Spanish and Finnish
  FrequencyWords lists (CC BY-SA 4.0 content).

Two files must be downloaded by hand; `fetch_sources.py` checks them when present:

- `FLP.words.csv`, the French Lexicon Project item file (Ferrand et al., 2010), from Open Lexicon,
  http://www.lexique.org (CC BY-SA 4.0).
- `data_study1_long.sav`, from the deposit of Hess et al. (2026), https://osf.io/3tcu8/, file
  `study_data_and_script_revised.zip`. The article is published under CC BY 4.0; the deposit's own
  licence is the one its OSF page states.

## Published values transcribed into the code

Some scripts compare the model with published results, and the values they compare against are typed
into the code from the publications, with the source named beside each value. No dataset comes with
them:

- `model/ziegler.py`: the regression weights and the hierarchical-model coefficients of Ziegler et al.
  (2010), their Tables 2 and 3, and the onset-entropy depth index they use (Borgwaldt et al., 2005).
- `model/evidence.py` and `data/evidence_scorecard.txt`: the published findings the scorecard tests
  (the paper's Table B1), each with its source.
- `pipeline/run_development.py` and the raw-latency check compare with the coefficients that
  Hess et al. (2026) report.
