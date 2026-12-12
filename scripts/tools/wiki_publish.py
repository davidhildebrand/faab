"""Copy the FAAB OL wiki pages (docs/wiki) into a local clone of the shared FAAB wiki (htem/faab.wiki) as Team OL
pages. Only the wiki pages go there, never the code. Writes files, never commits or pushes.

A GitHub wiki is flat (no folders in its URLs) and a page's URL and title both come from its file name, so every
page gets the team-ol prefix, all lowercase (David 2026-12-12: no capitals in the URL), and nothing that is already
in the wiki (Home, Code of Conduct, ...) is touched:
  docs/wiki/Team-OL.md                 -> team-ol.md                       (the landing page, .../wiki/team-ol)
  docs/wiki/Proofreading-guide.md      -> team-ol-proofreading-guide.md
  docs/wiki/SeaTable-dos-and-donts.md  -> team-ol-seatable-dos-and-donts.md
  docs/wiki/README.md                  -> team-ol-readme.md
  docs/wiki/Common-errors.md           -> team-ol-common-errors.md
  docs/wiki/images/*                   -> images/team-ol/*
Changes on the way: links between our pages get the new names, and each image's long alt text also becomes an
italic caption line under the image (GitHub shows no captions). The top '# Title' line stays: the wiki's own page
title is the lowercase file name, so the page keeps its properly written title. Files this script wrote before and
no longer writes (team-ol*.md in any spelling of the case, images/team-ol/*) are removed first, so a renamed page
leaves nothing behind (and a change of case works on a file system that ignores case).

Usage: wiki_publish.py WIKI_CLONE [--dry]
   WIKI_CLONE = a clone of https://github.com/htem/faab.wiki.git (must hold .git and Home.md)"""
import argparse
import os
import re

from faab.config import REPO

WIKI = os.path.join(REPO, "docs", "wiki")
PAGES = {"Team-OL": "team-ol", "Proofreading-guide": "team-ol-proofreading-guide",
         "SeaTable-dos-and-donts": "team-ol-seatable-dos-and-donts", "README": "team-ol-readme",
         "Common-errors": "team-ol-common-errors"}  # faab-ol-bot links its message headings to this page's sections
IMAGES = "images/team-ol"
LINK = re.compile(r"\]\((" + "|".join(sorted(map(re.escape, PAGES), key=len, reverse=True)) + r")(#[^)\s]*)?\)")
IMAGE = re.compile(r"^!\[(?P<alt>[^\]]*)\]\(images/(?P<file>[^)\s]+)\)[ \t]*$", re.M)


def convert(text):
    """one docs/wiki page as its Team OL wiki page; also returns the image files it uses"""
    text = LINK.sub(lambda m: f"]({PAGES[m.group(1)]}{m.group(2) or ''})", text)
    used = []

    def image(m):
        alt, name = m.group("alt").strip(), m.group("file")
        used.append(name)
        short = re.split(r"[.:]", alt, maxsplit=1)[0].strip()
        return f"![{short}]({IMAGES}/{name})\n\n*{alt}*"

    return IMAGE.sub(image, text), used


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clone")
    ap.add_argument("--dry", action="store_true", help="say what would change, write nothing")
    a = ap.parse_args()
    dest = os.path.abspath(a.clone)
    if not (os.path.isdir(os.path.join(dest, ".git")) and os.path.exists(os.path.join(dest, "Home.md"))):
        raise SystemExit(f"{dest} is not a clone of the wiki (no .git or no Home.md)")
    if os.path.commonpath([dest, REPO]) == REPO:
        raise SystemExit("the wiki clone must sit outside the code repo")
    out, images = {}, set()
    for src, name in PAGES.items():
        text, used = convert(open(os.path.join(WIKI, f"{src}.md"), encoding="utf-8").read())
        out[f"{name}.md"] = text.encode("utf-8")
        images.update(used)
    for name in sorted(images):
        out[f"{IMAGES}/{name}"] = open(os.path.join(WIKI, "images", name), "rb").read()
    mine = {f for f in os.listdir(dest) if re.fullmatch(r"team-ol.*\.md", f, re.I)}   # names exactly as on disk
    img_dir = os.path.join(dest, IMAGES)
    mine |= {f"{IMAGES}/{f}" for f in (os.listdir(img_dir) if os.path.isdir(img_dir) else [])}
    n = {"new": 0, "changed": 0, "same": 0, "removed": 0}
    for rel in sorted(mine - set(out)):                 # first: 'Team-OL.md' and 'team-ol.md' are one file on a Mac
        n["removed"] += 1
        print(f"   removed: {rel}")
        if not a.dry:
            os.remove(os.path.join(dest, rel))
    for rel, data in out.items():
        path = os.path.join(dest, rel)
        kind = "new" if rel not in mine else ("same" if open(path, "rb").read() == data else "changed")
        n[kind] += 1
        if kind != "same":
            print(f"   {kind}: {rel}")
            if not a.dry:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                open(path, "wb").write(data)
    others = sorted(f for f in os.listdir(dest) if f.endswith(".md") and f not in out and f not in mine)
    print(f"{'would write' if a.dry else 'wrote'} {len(out)} files to {dest}: {n['new']} new, {n['changed']} changed, "
          f"{n['same']} unchanged, {n['removed']} removed; other pages left alone: {', '.join(others)}")


if __name__ == "__main__":
    main()
