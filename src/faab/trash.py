"""Move files to the macOS Trash instead of an archive folder (David 2026-12-25: "Going forward, let's 'tidy' them
into the Trash, which can be recovered until I empty it" - said of the sheet files: backups, import files, workbooks).
Nothing is ever deleted here: /usr/bin/trash (macOS 15+) is tried first; without it the entry is moved into ~/.Trash
under a name that is free there."""
import datetime
import os
import shutil
import subprocess

TRASH_BIN = "/usr/bin/trash"
HOME_TRASH = os.path.expanduser("~/.Trash")


def to_trash(paths, log=None):
    """move every existing path to the Trash; returns the list moved. log = a TSV file to append
    'UTC time<TAB>original path' lines to (so a later reader knows where an archived file went)"""
    done = []
    paths = [p for p in paths if os.path.lexists(p)]
    if not paths:
        return done
    if os.path.exists(TRASH_BIN):
        for k in range(0, len(paths), 100):
            part = paths[k:k + 100]
            r = subprocess.run([TRASH_BIN, *part], capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"{TRASH_BIN} failed: {(r.stderr or r.stdout).strip()[:300]}")
            done += part
    else:
        os.makedirs(HOME_TRASH, exist_ok=True)
        for p in paths:
            name, n = os.path.basename(p.rstrip("/")), 1
            dst = os.path.join(HOME_TRASH, name)
            while os.path.lexists(dst):
                n += 1
                root, ext = os.path.splitext(name)
                dst = os.path.join(HOME_TRASH, f"{root} {n}{ext}")
            shutil.move(p, dst)
            done.append(p)
    left = [p for p in done if os.path.lexists(p)]
    if left:
        raise RuntimeError(f"{len(left)} entries are still in place after trashing, e.g. {left[0]}")
    if log and done:
        os.makedirs(os.path.dirname(log), exist_ok=True)
        now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        with open(log, "a", encoding="utf-8") as fh:
            for p in done:
                fh.write(f"{now}\t{p}\n")
    return done
