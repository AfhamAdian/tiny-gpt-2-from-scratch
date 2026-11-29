# Merge and clean all books in data/raw/ into one file: data/clean/all_clean.txt
# Run:  .venv/bin/python src/clean_data.py
import glob
import os
import re
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # project folder

# characters we keep (everything else is removed)
allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 \n.,;:!?'\"-()")

# turn fancy symbols into plain ones
replace = {"’": "'", "‘": "'", "“": '"', "”": '"', "—": "-", "–": "-", "«": '"', "»": '"'}

def clean_char(ch):
    ch = replace.get(ch, ch)
    # "é" -> "e" + accent mark; we drop the accent mark and keep the letter
    ch = unicodedata.normalize("NFKD", ch)
    return "".join(c for c in ch if c in allowed)

def clean_book(raw):
    # clean each *different* character once, then swap them all in one fast step
    table = {ord(ch): clean_char(ch) for ch in set(raw)}
    raw = raw.replace("\r", "").translate(table)
    paragraphs = raw.split("\n\n")                       # paragraphs are split by blank lines
    paragraphs = [" ".join(p.split()) for p in paragraphs]  # line breaks inside a paragraph -> one space
    paragraphs = [p for p in paragraphs if p]            # drop empty ones

    # drop front matter (titles, contents): start at the first long paragraph
    first = next(i for i, p in enumerate(paragraphs) if len(p) > 300)
    paragraphs = paragraphs[first:]

    # drop noise lines: page numbers, stray symbols (less than half letters)
    good = []
    for p in paragraphs:
        letters = len(re.sub("[^A-Za-z]", "", p))
        if letters >= 0.5 * len(p):
            good.append(p)
    return "\n\n".join(good)

books = []
for path in sorted(glob.glob(str(ROOT / "data/raw/*.txt"))):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = clean_book(f.read())
    print(f"{path}: cleaned size {len(text)} characters")
    books.append(text)

os.makedirs(ROOT / "data/clean", exist_ok=True)
with open(ROOT / "data/clean/all_clean.txt", "w", encoding="utf-8") as f:
    f.write("\n\n".join(books))

print("total:", sum(len(b) for b in books), "characters")
print("vocab size:", len(set("\n\n".join(books))))
