"""Copy the FAAB OL wiki pages (docs/wiki) into a local clone of the wiki that hosts them, the wiki of this code
repo (github.com/davidhildebrand/faab/wiki; David 2026-12-12: keep them off the shared htem/faab wiki). Only the
wiki pages go there, never the code. Writes files, never commits or pushes.

A GitHub wiki is flat (no folders in its URLs), and it prints a page's file name as the page's title (dashes read
as spaces) and lists every page by that name in the sidebar; neither can be switched off. So each file is named
after the title the page should show (David 2026-12-12: "use full titles"), and the page's own top '# Title' line
is dropped so the title shows once. GitHub lists a wiki's pages by name in alphabetical order, and that list cannot
be reordered, so a number in each title sets the order (David 2026-12-13: "Put the README before the Proofreading
guide using numbers in the titles", format "Optic Lobe Team guides 1: README", and the Proofreading guide is named
"Proofreading example"; its source file kept its name):
  docs/wiki/Team-OL.md                 -> Optic-Lobe-Team-guides.md            (the landing page, listed first)
  docs/wiki/README.md                  -> Optic-Lobe-Team-guides-1:-README.md
  docs/wiki/Proofreading-guide.md      -> Optic-Lobe-Team-guides-2:-Proofreading-example.md
  docs/wiki/SeaTable-dos-and-donts.md  -> Optic-Lobe-Team-guides-3:-SeaTable-dos-and-don'ts.md
  docs/wiki/Common-errors.md           -> Optic-Lobe-Team-guides-4:-Common-errors.md
  docs/wiki/images/*                   -> images/optic-lobe-team/*
To reorder or rename, change ORDER below, the table on the landing page (docs/wiki/Team-OL.md), and WIKI_ERRORS in
scripts/bot/faab_ol_bot.py (the number is part of the Common errors page's address).
The wiki finds a page whatever the capitals in its address, so links are written in lowercase
(.../wiki/optic-lobe-team-guides-4%3A-common-errors), which is also what faab-ol-bot links to. The ':' is written
'%3A' in a link, as a bare ':' can make a relative link read as a scheme. Other changes on the way: links
between our pages get the new names, and each image's long alt text also becomes an italic caption line under the
image (GitHub shows no captions). Files this script wrote before and no longer writes (Optic-Lobe-Team*.md and the
older team-ol*.md in any spelling of the case, and their image folders) are removed first, so a renamed page
leaves nothing behind (and a change of case works on a file system that ignores case). Every other page of the
wiki is left alone; --home (never on the htem wiki) also writes a short Home page that points to the landing page
(and removes a _Sidebar.md an earlier version of this script wrote).

Usage: wiki_publish.py WIKI_CLONE [--dry] [--home]     write the pages
       wiki_publish.py WIKI_CLONE --remove [--dry]     take our pages out of that clone, write nothing
   WIKI_CLONE = a clone of a GitHub wiki (must hold .git and Home.md)"""
import argparse
import os
import re

from faab.config import REPO

WIKI = os.path.join(REPO, "docs", "wiki")
LANDING = "Optic Lobe Team guides"                       # the landing page's title, and the start of every title
ORDER = [("README", "README"), ("Proofreading-guide", "Proofreading example"),       # source page, name in the title
         ("SeaTable-dos-and-donts", "SeaTable dos and don'ts"),
         ("Common-errors", "Common errors")]             # faab-ol-bot links its message headings to this page
PAGES = {"Team-OL": LANDING.replace(" ", "-")}           # source page -> file name (= title, spaces as dashes)
PAGES.update({src: f"{LANDING} {i}: {name}".replace(" ", "-") for i, (src, name) in enumerate(ORDER, 1)})
IMAGES = "images/optic-lobe-team"
OURS = re.compile(r"(optic-lobe-team|team-ol).*\.md", re.I)          # page files of ours, now and before
OUR_IMAGES = [IMAGES, "images/team-ol"]
MAIN = "https://github.com/htem/faab/wiki"               # the project's own wiki; we only link to it
HOME = ("This wiki holds the working guides of the optic lobe team for proofreading and annotating the Female Adult "
        "*Aedes aegypti* Brain (FAAB) dataset.\n\nStart here: [Optic Lobe Team guides]({landing})\n\n"
        "The FAAB project as a whole has its own site:\n\n"
        f"- [FAAB community wiki]({MAIN}): the project's main page, with its goals, history, and Steering Committee\n"
        f"- [Code of Conduct]({MAIN}/Code-of-Conduct): the rules everyone who works in the dataset agrees to\n")
LINK = re.compile(r"\]\((" + "|".join(sorted(map(re.escape, PAGES), key=len, reverse=True)) + r")(#[^)\s]*)?\)")
IMAGE = re.compile(r"^!\[(?P<alt>[^\]]*)\]\(images/(?P<file>[^)\s]+)\)[ \t]*$", re.M)


def address(src):
    """the page name of docs/wiki page `src` as written in a link: lowercase, ':' as '%3A'"""
    return PAGES[src].lower().replace(":", "%3A")


def convert(text):
    """one docs/wiki page as its published page (no top title line); also returns the image files it uses"""
    text = re.sub(r"\A# [^\n]*\n+", "", text)
    text = LINK.sub(lambda m: f"]({address(m.group(1))}{m.group(2) or ''})", text)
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
    ap.add_argument("--home", action="store_true", help="also write a short Home page that points to our pages")
    ap.add_argument("--remove", action="store_true", help="remove our pages from the clone and write nothing")
    a = ap.parse_args()
    dest = os.path.abspath(a.clone)
    if not (os.path.isdir(os.path.join(dest, ".git")) and os.path.exists(os.path.join(dest, "Home.md"))):
        raise SystemExit(f"{dest} is not a clone of the wiki (no .git or no Home.md)")
    if os.path.commonpath([dest, REPO]) == REPO:
        raise SystemExit("the wiki clone must sit outside the code repo")
    shared = "htem/faab" in open(os.path.join(dest, ".git", "config"), encoding="utf-8").read()
    if shared and not a.remove:
        raise SystemExit("this clone is the shared htem wiki: our pages stay off it (only --remove works here)")
    out, images = {}, set()
    if not a.remove:
        for src, name in PAGES.items():
            text, used = convert(open(os.path.join(WIKI, f"{src}.md"), encoding="utf-8").read())
            out[f"{name}.md"] = text.encode("utf-8")
            images.update(used)
        for name in sorted(images):
            out[f"{IMAGES}/{name}"] = open(os.path.join(WIKI, "images", name), "rb").read()
        if a.home:
            out["Home.md"] = HOME.format(landing=address("Team-OL")).encode("utf-8")
    mine = {f for f in os.listdir(dest) if OURS.fullmatch(f)}          # names exactly as on disk
    for d in OUR_IMAGES:
        full = os.path.join(dest, d)
        mine |= {f"{d}/{f}" for f in (os.listdir(full) if os.path.isdir(full) else [])}
    if a.home:
        mine |= {f for f in ("Home.md", "_Sidebar.md") if os.path.exists(os.path.join(dest, f))}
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
    if not a.dry:                                        # folders this left empty (git does not track them anyway)
        for d in OUR_IMAGES + ["images"]:
            full = os.path.join(dest, d)
            if os.path.isdir(full) and not os.listdir(full):
                os.rmdir(full)
    others = sorted(f for f in os.listdir(dest) if f.endswith(".md") and f not in out and f not in mine)
    print(f"{'would write' if a.dry else 'wrote'} {len(out)} files to {dest}: {n['new']} new, {n['changed']} changed, "
          f"{n['same']} unchanged, {n['removed']} removed; other pages left alone: {', '.join(others)}")


if __name__ == "__main__":
    main()
