"""Download the third-party files the optional checks need, and check their SHA-256.

    python3 fetch_sources.py

Writes into data/raw/. Nothing here is redistributed in this folder. Six files
download automatically; two have to be downloaded by hand (their hosts do not serve
a stable direct link), and this script checks them if they are present.

If Python reports CERTIFICATE_VERIFY_FAILED, point it at a certificate bundle, for
example: SSL_CERT_FILE="$(python3 -m certifi)" python3 fetch_sources.py
"""
import hashlib
import os
import sys
import urllib.request

RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "raw")

AUTO = {
    "lexops.rda": (
        "https://raw.githubusercontent.com/JackEdTaylor/lexopsdata/master/data/lexops.rda",
        "b7d2fedf8e5419c4d78f379bfe03ffd9cb271306a4ce0ba2d8803f4da145078c"),
    "JmdictFurigana.txt": (
        "https://github.com/Doublevil/JmdictFurigana/releases/download/2.3.1%2B2026-07-25/"
        "JmdictFurigana.txt",
        "2d5a6a11195ecfbaa56586720fa4e869e5db146eb2973683161fa54fce3936d7"),
    "fr_50k.txt": (
        "https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2018/fr/"
        "fr_50k.txt",
        "f81f7c570b6433764da99aa30f4dfb08d81c5926301377b709af23a13b1f9596"),
    "de_50k.txt": (
        "https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2018/de/"
        "de_50k.txt",
        "d9e50546fd7e8b6fe6542a2b33c51d1331092b2a3916ec09f80d97856068705b"),
    "es_50k.txt": (
        "https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2018/es/"
        "es_50k.txt",
        "dcff3ad4316192f4dc4ff7d26e637c6ff314ef1ca0f3f720c5649018a71056c0"),
    "fi_50k.txt": (
        "https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2018/fi/"
        "fi_50k.txt",
        "8bc1d43dd54ea0c4432b1f6ae497759a332e984224819cf8a4f2337681c803b4"),
}

BY_HAND = {
    "FLP.words.csv": (
        "French Lexicon Project item file (Ferrand et al., 2010), from Open Lexicon, "
        "http://www.lexique.org (CC BY-SA 4.0)",
        "ce88249324b495804e5e94a82b22a8ada5742f48d1a7a9de0a1cbb7092c3e4e6"),
    "data_study1_long.sav": (
        "Hess et al. (2026), OSF project https://osf.io/3tcu8/, file "
        "study_data_and_script_revised.zip (the article is CC BY 4.0; the deposit names no licence); unzip and keep data_study1_long.sav",
        "538e15500aa557fea5591d8865997641af760999ec9cbb421b226427f564a0dc"),
}


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    os.makedirs(RAW, exist_ok=True)
    bad = 0
    for name, (url, want) in AUTO.items():
        path = os.path.join(RAW, name)
        if not os.path.exists(path):
            print(f"downloading {name}")
            err = None
            for _attempt in range(3):
                try:
                    # write under a temporary name, so a broken download never
                    # leaves a partial file that looks like the source
                    urllib.request.urlretrieve(url, path + ".part")
                    os.replace(path + ".part", path)
                    err = None
                    break
                except Exception as exc:                            # noqa: BLE001
                    err = exc
                    if os.path.exists(path + ".part"):
                        os.remove(path + ".part")
            if err is not None:
                print(f"  could not download {name}: {err}")
                bad += 1
                continue
        got = sha256(path)
        print(f"  {'ok     ' if got == want else 'DIFFERS'}  {name}")
        bad += got != want
    for name, (source, want) in BY_HAND.items():
        path = os.path.join(RAW, name)
        if not os.path.exists(path):
            print(f"  absent   {name}: download by hand from {source}")
            continue
        got = sha256(path)
        print(f"  {'ok     ' if got == want else 'DIFFERS'}  {name}")
        bad += got != want
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
