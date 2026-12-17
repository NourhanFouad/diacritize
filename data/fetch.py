"""Fetch the Tashkeela dev partition (arbml/tashkeela mirror, CC BY 4.0)."""

import pathlib
import urllib.request

URL = ("https://huggingface.co/datasets/arbml/tashkeela/resolve/main/"
       "data/dev-00000-of-00001-17ed3ba16276561e.parquet")


def main():
    target = pathlib.Path(__file__).resolve().parent / "tashkeela-dev.parquet"
    if target.exists():
        print("have %s" % target)
        return
    print("fetching %s" % URL)
    urllib.request.urlretrieve(URL, target)
    print("done: %s" % target)


if __name__ == "__main__":
    main()
