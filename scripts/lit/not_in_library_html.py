"""An HTML worklist of papers that are not in the local library, in the standard format of David's fetch worklists
(GrantWriting/Template/scripts/manual_fetch_worklist.py: grouped by publisher; title, authors, year, journal; DOI
link; Harvard OpenAthens link to the DOI; UH EZproxy link to the resolved PUBLISHER page, because EZproxy drops
doi.org targets on its menu page; why listed).

Input: a JSON list of {doi, notes [..], sources [..], gap, library} (tmp/motion_refs_collect.py); rows with a library
entry are left out. Metadata from Crossref and the publisher page from doi.org, one request a second each, with a
generic client name (no personal details). Open-access papers are marked (never fetch those through a proxy).
Usage: not_in_library_html.py REFS.json OUT.html "Page title" """
import html as _html
import json
import sys
import time
import urllib.parse
import urllib.request
from collections import defaultdict

OPENATHENS = "https://go.openathens.net/redirector/library.harvard.edu?url="
EZPROXY = "https://login.ezproxy.lib.uh.edu/login?url="
UA = {"User-Agent": "Mozilla/5.0 (reference-list builder)"}
REGISTRANT = {
    "10.1038": "Nature / Springer Nature", "10.1016": "Elsevier / ScienceDirect", "10.1523": "Society for Neuroscience",
    "10.1007": "Springer", "10.1017": "Cambridge", "10.1093": "Oxford University Press", "10.1002": "Wiley",
    "10.1126": "Science / AAAS", "10.1146": "Annual Reviews", "10.1073": "PNAS", "10.1152": "American Physiological Society",
    "10.1371": "PLOS", "10.1101": "bioRxiv / Cold Spring Harbor", "10.3389": "Frontiers", "10.1080": "Taylor & Francis",
    "10.1111": "Wiley", "10.64898": "openRxiv (bioRxiv/medRxiv)", "10.7554": "eLife", "10.1242": "Company of Biologists",
    "10.1186": "BMC / Springer Nature", "10.1098": "Royal Society", "10.3791": "JoVE", "10.1167": "ARVO / Journal of Vision",
    "10.1163": "Brill", "10.1603": "Entomological Society of America (OUP)", "10.2307": "JSTOR",
}
OPEN_PREFIX = ("10.7554", "10.1371", "10.3389", "10.1186", "10.64898", "10.1101/20")
OPEN_RE = ("s41467", "s41598", "s42003", "sciadv")


def get(url, timeout=25):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.geturl(), r.read()


def crossref(doi):
    try:
        _, b = get("https://api.crossref.org/works/" + urllib.parse.quote(doi))
        m = json.loads(b)["message"]
        au = [a.get("family") or a.get("name") or "" for a in m.get("author", [])]
        who = au[0] if len(au) == 1 else (" & ".join(au) if len(au) == 2 else (f"{au[0]} et al." if au else ""))
        year = (m.get("issued", {}).get("date-parts") or [[None]])[0][0]
        lic = " ".join(x.get("URL", "") for x in m.get("license", []))
        return dict(title=_html.unescape((m.get("title") or [""])[0]), who=who, year=year,
                    journal=_html.unescape((m.get("short-container-title") or m.get("container-title") or [m.get("institution", [{}])[0].get("name", "") if m.get("institution") else ""])[0]),
                    open="creativecommons" in lic)
    except Exception as e:
        return dict(title="", who="", year=None, journal="", open=False, error=f"{type(e).__name__}")


def landing(doi):
    try:
        url, _ = get("https://doi.org/" + doi)
        return url if "doi.org" not in urllib.parse.urlsplit(url).netloc else ""
    except Exception:
        return ""


def main():
    refs, out, title = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
    rows = [r for r in refs if not r.get("library")]
    for i, r in enumerate(rows):
        r.update(crossref(r["doi"]))
        time.sleep(1.0)
        r["landing"] = landing(r["doi"])
        time.sleep(1.0)
        r["open"] = r["open"] or r["doi"].startswith(OPEN_PREFIX) or any(k in r["doi"] for k in OPEN_RE)
        print(f"  [{i + 1}/{len(rows)}] {r['doi']}: {r['who']} {r['year']} {r['journal']} | {r['title'][:60]} | "
              f"{'landing ok' if r['landing'] else 'NO landing'}{' | open' if r['open'] else ''}", flush=True)
    esc = lambda s: _html.escape(str(s), quote=True)  # noqa: E731
    by = defaultdict(list)
    for r in rows:
        by[REGISTRANT.get(r["doi"].split("/")[0], r["doi"].split("/")[0])].append(r)
    parts = ["""<meta charset="utf-8"><title>%s</title><style>
body{font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;margin:2rem auto;
max-width:66rem;padding:0 1rem;color:#111}
h1{font-size:1.5rem;margin-bottom:.2rem} h2{font-size:1.05rem;margin:2rem 0 .4rem;
border-bottom:2px solid #333;padding-bottom:.2rem}
.note{background:#fffbe6;border-left:4px solid #e0b400;padding:.7rem 1rem;margin:1rem 0}
table{border-collapse:collapse;width:100%%} td,th{border-bottom:1px solid #ddd;
padding:.45rem .5rem;vertical-align:top;text-align:left}
th{font-size:.8rem;text-transform:uppercase;letter-spacing:.04em;color:#555}
.t{font-weight:600} .m{color:#666;font-size:.85rem}
a.p{display:inline-block;font-size:.8rem;padding:.15rem .5rem;margin-right:.3rem;
border:1px solid #0645ad;border-radius:3px;text-decoration:none;white-space:nowrap}
a.p:hover{background:#0645ad;color:#fff}
.w{font-size:.78rem;color:#8a4b00} .n{font-weight:700;color:#b00} .oa{font-weight:700;color:#0a6b2d}
@media print{a.p{border:none;color:#000}}
</style>""" % esc(title)]
    n_all = len(refs)
    parts.append(f"<h1>{esc(title)}</h1>")
    parts.append(f'<p class="m">{len(rows)} paper(s) not in the local library, grouped by publisher. '
                 f'{n_all - len(rows)} of the {n_all} papers on the reading list are already in the library and are '
                 f'excluded.</p>')
    parts.append("""<div class="note"><b>Work one publisher at a time.</b> An OpenAthens session is
established per publisher on the fly, so open the first Harvard link in a group and complete SSO if
prompted; the rest of that group then loads without re-authenticating. Harvard is
<b>OpenAthens only</b> — its EZproxy was retired and now answers with a notice page that looks like
a successful fetch. UH is EZproxy only. If Harvard has no entitlement, try the UH link before
concluding the paper is unavailable.
<br><br><b>The two links carry different targets, deliberately.</b> Harvard's goes to the DOI —
OpenAthens asserts identity wherever the redirect lands. UH's goes to the resolved <i>publisher</i>
URL, because EZproxy matches the target against its list of subscribed databases and drops anything
unrecognised on its menu page; doi.org is not a subscribed database.
<br><br><b>Open access</b> papers are marked: fetch those directly from the DOI link, not through a proxy.</div>""")
    for pub in sorted(by, key=lambda p: (-len(by[p]), p)):
        rs = sorted(by[pub], key=lambda r: (r.get("year") or 0, r["doi"]))
        parts.append(f"<h2>{esc(pub)} <span class='m'>({len(rs)})</span></h2>")
        parts.append("<table><tr><th>Paper</th><th>DOI</th><th>Institutional</th><th>Why listed</th></tr>")
        for r in rs:
            target = "https://doi.org/" + r["doi"]
            doi_a = f'<a href="{esc(target)}">{esc(r["doi"])}</a>'
            if r["open"]:
                inst = "<span class='oa'>open access</span> <span class='m'>use the DOI link</span>"
            else:
                inst = f'<a class="p" href="{esc(OPENATHENS + urllib.parse.quote(target, safe=""))}">Harvard&nbsp;OpenAthens</a>'
                inst += (f'<a class="p" href="{esc(EZPROXY + urllib.parse.quote(r["landing"], safe=""))}">UH&nbsp;EZproxy</a>'
                         if r["landing"] else '<span class="m">UH: DOI would not resolve</span>')
            meta = ", ".join(x for x in (f"{r['who']} {r['year'] or ''}".strip(), r["journal"]) if x)
            why = " · ".join(x for x in ([r.get("gap", "")] + r.get("notes", [])[:1] + ["; ".join(r.get("sources", []))]) if x)
            parts.append(f"<tr><td><span class='t'>{esc(r['title'] or '(title not found at Crossref)')}</span><br>"
                         f"<span class='m'>{esc(meta)}</span></td><td>{doi_a}</td><td>{inst}</td>"
                         f"<td class='w'>not in library · {esc(why)}</td></tr>")
        parts.append("</table>")
    open(out, "w", encoding="utf-8").write("\n".join(parts) + "\n")
    print(f"wrote {out}: {len(rows)} papers")


if __name__ == "__main__":
    main()
