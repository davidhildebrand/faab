# faab-ol-bot: setup walkthrough

faab-ol-bot checks the FAAB optic-lobe tracking sheet once a day and posts what it finds to a Slack channel. It only
reads: the sheet (read-only access), SeaTable (a read-only token), CAVE (the default view key), and nothing is
written anywhere except Slack messages. The code is `faab/scripts/bot/faab_ol_bot.py`.

What it reports (cells are named by full root ids and tab names, never row numbers):

| check | what it means |
|---|---|
| xyz is not on the row's cell | `root_id_curr` is a current root, but the `xyz` lands on another cell (or on empty space) |
| one cell, different statuses on different rows, one of them not a known status | the same cell is listed on several rows (any tabs) with different statuses, and one is a word neither SeaTable nor the update's ranking uses (a typo, say). Differences between known statuses are not reported, because every update gives all rows of a cell its SeaTable status, or the best one (proofread > complete > adequate > review > in progress > stopped) when the cell isn't in SeaTable. Blank, NEW, NEW-DUP, and candidate are ignored |
| one cell, different people on different rows | two rows of the same cell each name someone the other row does not (names compared by initials). A row that lists everyone on the other row plus a new name is not reported, since that person saw who else was on the cell |
| name that is not on the Users tab | a name in a `proofreader` or `checker` column that the roster (Part 6) does not know: a typo, or someone new. Since 2026-12-05 every sheet update writes people as their initials (the ones on the sheet's Users tab, the same as SeaTable's) and converts every spelling it knows, so what is left here needs a person: write the initials, or have the owner add the new person to the roster. One line per name, with its row count and tabs |
| root id that is not an 18-digit id | a number in a root id column that is not 18 digits, e.g. an id with a digit missing or one shown as `6.48518E+17`. Text such as block titles, group lines, and notes is skipped |
| root id stored as a number (Google Sheets keeps only 15 digits) | an id was pasted into a cell formatted as a number, so Sheets kept 15 of its 18 digits and the id now names another cell, or none. Fix: format the column as plain text and paste the id again |
| row with a root id but no usable xyz | the row has an 18-digit root id, but the xyz is empty or not three numbers |
| annotation differs from SeaTable's: which one is right? | the row's `annotation` and the SeaTable label in its own `SeaTable` column name different types, e.g. `L5` vs `ol_intrinsic / visual / Mi`. The sheet update never overwrites an annotation, so the annotator settles it |
| annotation names a type that SeaTable does not have yet: add it to SeaTable? | the annotation is more specific than SeaTable, e.g. `Tm` where SeaTable says only `ol_intrinsic / visual`, or `L2?` where SeaTable says `LMC`. An older or shorter copy of SeaTable's label (e.g. `Mi` for `ol_intrinsic / visual / Mi`) is not reported |
| adequate or proofread on the sheet, but no SeaTable row is on the cell: add it to SeaTable? | a cell marked adequate, complete, proofread, or checked on any row (also inside a list such as `needs_extending; adequate`) that has no SeaTable row: no row's supervoxel is on the cell today. A SeaTable row that stores an old root id, or whose supervoxel sits on a piece that was split off, belongs to another cell, so it does not count. When the row's own `SeaTable` column still says `present` or `added`, the message quotes it, because that mark is out of date. Needs read access to SeaTable (Part 3b); without it this check is skipped and the summary says so |
| status on the sheet differs from SeaTable's: which one is right? (update both; the sheet update leaves them as they are) | a cell that SeaTable has, where a sheet row's `status` is not SeaTable's, e.g. `in progress` on the sheet and `adequate` in SeaTable. Compared as sets of words, so case and order don't matter (`adequate; needs_extending` = `needs_extending, adequate`). A SeaTable row with no status counts as a difference. Blank, NEW, NEW-DUP, and candidate are not reported, because the update fills them. Since 2026-12-18 the sheet update leaves such a status as typed (--hold-status is the default), so the proofreader updates whichever one is wrong. Same SeaTable read as the check above |
| one photoreceptor listed in more than one PR group | on the PRs tab, the same cell is a member of two or more groups. A photoreceptor belongs to one group only. Every sheet update drops the extra rows when the sheet says where the cell belongs (a worked-on group, or a 'SECOND BUNDLE; moved to group X' / 'split from group X' note); what is left is usually one root holding several photoreceptors, a merge to split |
| 'in progress' for 10 days or more, and the cell has not been edited for 10 days or more: still working on it? | a cell with a row whose `status` says in progress, claimed 10 days ago or more (the row's `pr_date`, else the first day the daily check saw it in progress; kept in `in_progress.json` from 2026-12-18 on), whose root has not changed (no merge or split) for 10 days or more (one CAVE `get_root_timestamps` call). `FAAB_OL_BOT_STALE_DAYS` changes the 10. A proofreader still on it re-dates `pr_date` |
| SeaTable row names a proofreader but no annotator at all: one annotator is enough, so add the initials of whoever added the row to the annotator column (the proofreaders do not each have to be annotators) | a SeaTable row on a cell of the sheet whose `proofreader` is filled and whose `annotator` is empty (since 2026-12-29). Whoever adds a row to SeaTable puts their initials as annotator, and as proofreader too if they also proofread the cell. One annotator is enough: a row with any annotator passes, and its proofreaders are never compared with its annotators. One line per SeaTable row, sent to the row's proofreaders. SeaTable rows of cells that are not on the sheet are not reported. Same SeaTable read as the checks above |
| twig capture was run on the cell, but its SeaTable status is not twigs_reviewed: set it to twigs_reviewed if the run was finished | an optic-lobe SeaTable row (on the sheet or not) with a done status other than `twigs_reviewed`, on a cell that was the subject of a twig capture run (since 2026-12-30). The record is the CAVE table `twig_capture_decisions`; who ran it comes from the edit log through the run's accepted merges and the roster's `cave` ids. Sent to that person, and only when they are on the OL team; runs by people outside the team, and runs with no accepted merge, are not reported. Cells that still need work (`needs_extending`, `missing soma`) are not reported. Three or four extra CAVE calls a day, read-only |

Stale `root_id_curr` values are not reported, because every sheet update replaces them with the root at the xyz.
Every report lists every open issue, every day, until it is resolved; a day with none posts an all-clear. The bot
remembers the last report's issues (`state/state.json`, see "Where the bot keeps things" below), so issues that are new
since then are marked *new* and listed first, and the summary counts those resolved since the last report.

The DMs to people (`report dms` or `report both`, Part 6) repeat less often than the report. A person gets a new issue
at the next check. An issue they already got is sent to them again only after `dm_repeat` days (3 at the start) if it
is still open, and a day with nothing new or due sends that person no DM. The DM's last line says how many more of
their issues are still open, and the owner's thread names who got no DM that day. `state.json` also keeps who got
which issue when, for open issues only, so an issue that is fixed and comes back counts as new.

**How it runs.** Like banc-bot, it is a program that stays running inside `tmux` (or `screen`) on an always-on Ubuntu
machine. Once a day it reads the live sheet, runs the checks, and posts. It needs outgoing internet access only; no
ports have to be opened.

**When it runs: 06:30 UTC.** That is the quietest time in the CAVE edit log (2026-07-12 to 2026-11-12): the sheet's
proofreaders did none of their editing between 05:00 and 08:00 UTC in the last four weeks, and all 33 editors together
did 0.2% of theirs between 06:00 and 07:00 UTC. It also comes after the evening sheet updates (about 03:00-04:30 UTC),
and the report is waiting before the European proofreaders start (from about 08:00 UTC). The busiest time is
13:00-16:00 UTC.

The setup has six parts. Parts 1-3 happen on your Mac (try it, create the Slack app, give it read access to the sheet
and to SeaTable),
parts 4 and 5 on the Ubuntu machine (install it, keep it running), and part 6 is optional (@mentions).

---

## Part 1: try it on the Mac without Slack (2 minutes)

A dry run writes the message to a file and posts nothing. From the FAAB folder:

```bash
cd /Users/davidh/Data/Vibe/FAAB
```

```bash
venv/bin/python faab/scripts/bot/faab_ol_bot.py --book "$(ls -t faab/figures/sheets/*_Backup.xlsx | head -n 1)" --all --no-state
```

The `$(ls -t …)` part picks the newest backup in `faab/figures/sheets`. It prints the summary and the path of the message file (`state/reports/<stamp>_message.md`, the `state` folder next to the `faab` repository), which shows exactly what
would be posted. `--all` lists every open issue, and `--no-state` keeps test runs from touching the memory of what was
posted.

---

## Part 2: create the Slack app (10 minutes)

1. Open https://api.slack.com/apps and click **Create New App**, then **Paste a manifest** (under **From scratch**).
2. Pick the workspace where the proofreaders are when asked. Paste the manifest below in place of the example text
   (choose YAML if there is a JSON/YAML switch), click through, check the summary, and click **Create**. The summary
   should list seven bot scopes (`chat:write` to post, `commands` for the `/faab-ol` command, `app_mentions:read` and
   `im:history` to read @mentions of the bot and direct messages to it, `users:read` and `channels:read` to look up
   member ids for Part 6, including people from other organizations in a shared channel, and `mpim:write` to open a
   group DM with the owner in it, used only with `owner_on_dms group`, Part 8), two events
   (`app_mention`, `message.im`), and
   Socket Mode. Socket Mode lets the bot receive commands over a connection it opens itself, so the Ubuntu machine
   needs no open ports or public address. An app that already exists: **App Manifest** in the left menu, paste, **Save
   Changes**, then reinstall it when Slack asks (the new scopes need it).

```yaml
display_information:
  name: faab-ol-bot
  description: Automatic progress and error checker for the FAAB optic lobe team
features:
  app_home:
    home_tab_enabled: false
    messages_tab_enabled: true
    messages_tab_read_only_enabled: false
  bot_user:
    display_name: faab-ol-bot
    always_online: false
  slash_commands:
    - command: /faab-ol
      description: Check current targets, show a cell's rows, or output the bot's status
      usage_hint: "check | cell ROOT_ID | status | help"
      should_escape: false
oauth_config:
  scopes:
    bot:
      - chat:write
      - commands
      - app_mentions:read
      - im:history
      - users:read
      - channels:read
      - mpim:write
settings:
  event_subscriptions:
    bot_events:
      - app_mention
      - message.im
  org_deploy_enabled: false
  socket_mode_enabled: true
  token_rotation_enabled: false
```

3. Without a manifest (**Pick features** instead): name the app `faab-ol-bot`, pick the workspace, then in
   **OAuth & Permissions**, **Scopes**, **Bot Token Scopes**, click **Add an OAuth Scope** and add the scopes
   above; turn on **Socket Mode**; under **Event Subscriptions**, **Subscribe to bot events**, add `app_mention` and
   `message.im`; under **Slash Commands** create `/faab-ol`; under **App Home**, turn on the **Messages Tab** and tick
   "Allow users to send Slash commands and messages from the messages tab".
4. Optional, under **Basic Information**, **Display Information**: an icon.
5. Back in **OAuth & Permissions**, click **Install to Workspace** and **Allow**. If your workspace needs an admin to
   approve apps, Slack sends the request to the admin and the install finishes once they approve.
6. Copy the **Bot User OAuth Token**. It starts with `xoxb-`. Treat it like a password.
6b. For commands, DMs, and @mentions: under **Basic Information**, **App-Level Tokens**, click **Generate Token and
   Scopes**, name it `socket`, add the scope `connections:write`, and click **Generate**. Copy the token (it starts with
   `xapp-`). Treat it like a password too. The daily posts work without it; the bot only needs it to answer.
7. In Slack, pick the channel for the reports. I suggest starting with a private test channel (for example
   `#faab-ol-bot-test`), then switching to the proofreaders' channel once the messages look right. In the channel,
   type `/invite @faab-ol-bot`.
8. Get the channel id: click the channel name at the top, scroll to the bottom of the **About** tab, and copy the
   **Channel ID** (it starts with `C`).

Now store the token and the channel id in a private config file outside the repo. Create the folder:

```bash
mkdir -p ~/.config/faab-ol-bot
```

Create the file, make it readable only by you, and open it in TextEdit:

```bash
touch ~/.config/faab-ol-bot/env && chmod 600 ~/.config/faab-ol-bot/env && open -e ~/.config/faab-ol-bot/env
```

Put these lines in it (with your values), save, and close. The third is for commands, DMs, and @mentions:

```text
SLACK_BOT_TOKEN=xoxb-your-token
FAAB_OL_BOT_CHANNEL=C0123456789
SLACK_APP_TOKEN=xapp-your-token
```

**The owner.** Add a fourth line with your own Slack member id (click your name in Slack, **Profile**, the **⋮**
menu, **Copy member ID**; it starts with `U`):

```text
FAAB_OL_BOT_OWNER=U0123ABCDEF
```

The owner always gets the bot's output and is the only one who can change its switches (Part 8). Two switches decide
whether anyone else hears from it, and both start **off**: `channel` (the daily report goes to the channel; off: to
the owner's direct messages) and `users` (the bot answers other people and @mentions them in reports; off: it writes
to the owner only). So at first everything comes to you alone; the bot checks the switches before each message
leaves the machine and refuses any other. When the reports look right, send the bot `channel on` (and later `users
on`). (`FAAB_OL_BOT_ONLY`, the name of this line before 2026-12-04, still works.)

A first real post to the test channel, from a backup (the summary goes to the channel, the details into its thread):

```bash
venv/bin/python faab/scripts/bot/faab_ol_bot.py --book "$(ls -t faab/figures/sheets/*_Backup.xlsx | head -n 1)" --post --no-state
```

(`--no-state` keeps this test from counting as "already posted", so the Ubuntu bot's first post will still list
everything.)

If the token ever leaks: Slack app page, **OAuth & Permissions**, **Revoke tokens**, then reinstall and put the new
token in the config file.

---

## Part 3: let the bot read the live sheet (1 or 15 minutes)

**If the sheet is shared as "Anyone with the link: Viewer"** (the sheet's **Share** dialog, **General access**), the
bot needs only the sheet's id: it downloads the sheet the way a browser does, with no Google login, and it cannot
edit it. Copy the id from the sheet's URL, the part between `/d/` and `/edit` (the whole URL works too), and add a
line to `~/.config/faab-ol-bot/env`:

```text
FAAB_SHEET_ID=the-id-from-the-url
```

That's all; skip the rest of Part 3. If the sharing is ever restricted, the check stops with a message saying so.

**If the sheet is not shared by link**, the bot reads it through a Google "service account": a robot Google identity
that you share the sheet with as a **Viewer**, so it can read but never edit.

1. Open https://console.cloud.google.com and sign in with the Google account that owns or can share the sheet.
2. Create a project: project menu at the top, **New Project**, name `faab-ol-bot`, **Create**, then select it.
3. Turn on the Drive API: **APIs & Services**, **Library**, search **Google Drive API**, click **Enable**.
4. Create the service account: **IAM & Admin**, **Service Accounts**, **Create service account**. Name `faab-ol-bot`.
   Click **Create and continue**, skip the role and user steps, then click **Done**.
5. Make its key: click the new service account, open **Keys**, **Add key**, **Create new key**, **JSON**,
   **Create**. A `.json` file downloads. Treat it like a password.
6. Move the key next to the config file and lock it (adjust the downloaded file name):

```bash
mv ~/Downloads/faab-ol-bot-*.json ~/.config/faab-ol-bot/google-key.json
```

```bash
chmod 600 ~/.config/faab-ol-bot/google-key.json
```

7. Copy the service account's email address (it looks like `faab-ol-bot@<project-id>.iam.gserviceaccount.com`).
   In the tracking sheet, click **Share**, paste the address, choose **Viewer**, untick **Notify people**, and
   click **Share**.
8. Copy the sheet id from the sheet's URL: the part between `/d/` and `/edit`.
9. Add two lines to `~/.config/faab-ol-bot/env`:

```text
FAAB_SHEET_ID=the-id-from-the-url
GOOGLE_APPLICATION_CREDENTIALS=/Users/davidh/.config/faab-ol-bot/google-key.json
```

Test it on the Mac (a dry run from the live sheet):

```bash
venv/bin/python faab/scripts/bot/faab_ol_bot.py --live
```

If Google refuses to create the key or to share with the service account, your organization blocks it (policies
named "Disable service account key creation" or "Domain restricted sharing"). Then ask the Google Workspace admin for
an exception; until then the bot can only check backups you download (Part 2).

---

## Part 3b: let the bot read SeaTable (5 minutes)

The checks "adequate or proofread on the sheet, but no SeaTable row is on the cell" and "status on the sheet differs
from SeaTable's" read SeaTable's `aedes_main` table once a day (one query for the supervoxel ids and statuses, then one
CAVE call). Give the bot a read-only API token for the base
that holds `aedes_main`, not your own account token.

1. Open FlyTable (https://flytable.mrc-lmb.cam.ac.uk/) and open the base with the `aedes_main` table.
2. Open the base's menu (the **⋯** or the arrow next to the base name), then **Advanced**, **API Token**.
3. Click **Add token**. Name it `faab-ol-bot`, set the permission to **Read-only**, and click **Submit**. Copy the
   token. Treat it like a password. If you don't see **API Token**, you are not an admin of the base: ask the base's
   owner for a read-only token.
4. Add a line to `~/.config/faab-ol-bot/env`:

```text
FAAB_SEATABLE_TOKEN=the-read-only-token
```

Test it on the Mac (a dry run from a backup; the summary has no "SeaTable could not be read" line when it works):

```bash
venv/bin/python faab/scripts/bot/faab_ol_bot.py --book "$(ls -t faab/figures/sheets/*_Backup.xlsx | head -n 1)" --all --no-state
```

On the Mac the check also runs without this line, through your own SeaTable login, still opened read-only. The Ubuntu
machine needs the token.

---

## Part 4: set up the Ubuntu machine (20 minutes)

Below, `USER@HOST` is your login on that machine.

**1. On the Ubuntu machine: Python, git, tmux, the code, and a virtual environment.** Ubuntu 24.04 comes with
Python 3.12.

```bash
sudo apt install -y git python3-venv tmux
```

```bash
mkdir -p ~/faab-ol-bot/tmp && git clone https://github.com/davidhildebrand/faab.git ~/faab-ol-bot/faab
```

```bash
python3 -m venv ~/faab-ol-bot/venv && ~/faab-ol-bot/venv/bin/python -m pip install -U pip
```

```bash
~/faab-ol-bot/venv/bin/python -m pip install -e "$HOME/faab-ol-bot/faab[bot]"
```

(`[bot]` adds what the bot needs beyond the analysis code: `sea-serpent` (the SeaTable reader), `slack_sdk` (for
commands, DMs, and @mentions), `openpyxl`, `google-auth`, and `requests`. On a machine set up before 2026-12-04, run
this line once more.)

The analysis code puts its scratch files in `~/faab-ol-bot/tmp` (next to the repository), as on the Mac, and the bot
keeps its own data in `~/faab-ol-bot/state` ("Where the bot keeps things", below).

**2. From the Mac: copy the credentials.** Make the private folders on the server:

```bash
ssh USER@HOST "mkdir -p ~/.cloudvolume/secrets ~/.config/faab-ol-bot && chmod 700 ~/.cloudvolume/secrets ~/.config/faab-ol-bot"
```

The CAVE view-only key, under its own name:

```bash
scp ~/.cloudvolume/secrets/cave-secret-readonly.json USER@HOST:.cloudvolume/secrets/
```

(On the Ubuntu machine, step 3 links the name the CAVE libraries read, `cave-secret.json`, to it, so the file itself
keeps saying which key it is.)

The bot's config file (if you made it on the Mac; you can also write it on the Ubuntu machine directly), plus the
Google key if you made one in Part 3 (a link-shared sheet needs none):

```bash
scp ~/.config/faab-ol-bot/env USER@HOST:.config/faab-ol-bot/
```

```bash
scp ~/.config/faab-ol-bot/google-key.json USER@HOST:.config/faab-ol-bot/
```

Optional, but it saves a slow first run: the Mac's cache of sheet-point lookups.

```bash
scp /Users/davidh/Data/Vibe/FAAB/tmp/sv_at_xyz.json USER@HOST:faab-ol-bot/tmp/
```

**3. On the Ubuntu machine: lock the files and fix the key path.**

```bash
chmod 600 ~/.cloudvolume/secrets/cave-secret-readonly.json ~/.config/faab-ol-bot/env
```

```bash
ln -s cave-secret-readonly.json ~/.cloudvolume/secrets/cave-secret.json
```

(`ls -l ~/.cloudvolume/secrets/` then shows `cave-secret.json -> cave-secret-readonly.json`.)

With a Google key, also lock it (`chmod 600 ~/.config/faab-ol-bot/google-key.json`), open the config file:

```bash
nano ~/.config/faab-ol-bot/env
```

and change the `GOOGLE_APPLICATION_CREDENTIALS` line to the server's home folder, for example
`GOOGLE_APPLICATION_CREDENTIALS=/home/USER/.config/faab-ol-bot/google-key.json`, then save (Ctrl+O, Return) and quit
(Ctrl+X).

**4. Test it (a dry run from the live sheet):**

```bash
~/faab-ol-bot/venv/bin/python ~/faab-ol-bot/faab/scripts/bot/faab_ol_bot.py --live
```

The message lands in `~/faab-ol-bot/state/reports/`.

The credentials on this machine are readable only by your account, but anyone with `sudo` there could read them. Use
the view-only CAVE key only (as above), never the edit key.

---

## Part 5: keep it running in tmux (5 minutes)

`tmux` keeps a terminal session alive after you log out; you can come back to it any time. (`screen` works the same
way; its keys are given below too.)

Start a session named `faab-ol-bot`:

```bash
tmux new -s faab-ol-bot
```

Inside it, start the bot. `--serve` keeps it running and checks every day at 06:30 UTC, `--post` posts to Slack,
`--pull` updates the code from GitHub before each check (so a change pushed to `main` is used the next morning), and
`--listen` answers commands (Part 8):

```bash
~/faab-ol-bot/venv/bin/python ~/faab-ol-bot/faab/scripts/bot/faab_ol_bot.py --serve --post --pull --listen --run-now
```

`--run-now` makes it check once right away, so you see the first post (to the test channel) without waiting for
06:30 UTC; leave it out on later starts. The bot prints a line for everything it does, for example:

```text
2026-11-15 20:10:03 UTC  faab-ol-bot serving: the check runs every day at 06:30 UTC (posts to Slack; pulls the code first); log ...; stop with Ctrl+C
2026-11-15 20:14:41 UTC  check: done
2026-11-15 20:14:41 UTC  alive; next check 2026-11-16 06:30 UTC
```

Leave the session running: press **Ctrl+B**, then **D** ("detach"). You can now log out. To look at it again:

```bash
tmux attach -t faab-ol-bot
```

The same lines are kept in a log file, which you can read without attaching:

```bash
tail -n 30 ~/faab-ol-bot/state/serve.log
```

`serve.log` holds the current UTC day; at midnight UTC it moves to `~/faab-ol-bot/state/logs/`, named
after its first line's time (for example `20261204d221416tUTC_serve.log`). Old days are kept (about 10 KB each).

To stop the bot: attach, then press **Ctrl+C**. Start it again with the same command (without `--run-now`); it will not
post twice on the same day.

When the messages look right, send them to the proofreaders' channel: `/invite @faab-ol-bot` there, put its id in
`FAAB_OL_BOT_CHANNEL` in `~/.config/faab-ol-bot/env` (no restart needed: each daily check reads the file afresh),
and send the bot `channel on`. `channel off` sends the reports back to you alone.

With `screen` instead of `tmux`: start with `screen -S faab-ol-bot`, detach with **Ctrl+A** then **D**, and come back
with `screen -r faab-ol-bot`.

**After a reboot.** tmux sessions end when the machine restarts. Either start the bot again by hand, or let the machine
start it at boot. Open your crontab:

```bash
crontab -e
```

and add this line at the end, then save:

```text
@reboot tmux new -d -s faab-ol-bot "$HOME/faab-ol-bot/venv/bin/python $HOME/faab-ol-bot/faab/scripts/bot/faab_ol_bot.py --serve --post --pull --listen"
```

**How it behaves.**

- A failed check (for example CAVE or Google briefly down) is retried after 15, 30, and 60 minutes; after that it waits
  for the next day.
- It never posts twice on one day, also not after a restart (`state/last_run.txt`).
- Every day it posts: all open issues (new ones marked), or an all-clear when there are none.
- Once the Ubuntu bot is posting, do not also run `--post` from the Mac without `--no-state`: each machine keeps its
  own memory of what was posted, so both would post the same issues.

---

## Part 6 (optional): @mention the proofreaders

With the owner's `users` switch on (Part 8), the bot can tag the people whose rows have issues. It needs a file
mapping each person to their Slack member id: `~/.config/faab-ol-bot/people.json`, one entry per person, keyed by
their SeaTable initials, with their full name and the other spellings the sheet uses:

```json
{
  "ND": {"name": "Full Name", "aliases": ["Nandita D.", "Nandita D", "Nanditaa"], "slack": "U0123ABCDEF", "teamOL": true},
  "MG": {"name": "Full Name", "aliases": [], "slack": "U0456GHIJKL", "teamOL": false}
}
```

`teamOL` says whether the person is on the optic-lobe team. Only team members are tagged in reports (and, with
`users` on, answered by the bot, Part 8). People outside the team, for example proofreaders whose names reach the sheet
only from SeaTable, are never messaged: a report line that involves them names them, untagged, with "outside the OL
team: ...; ask them only to clarify", so a team member can ask them if needed. Without `teamOL: true` a person counts
as outside the team. `"teamOL": "partly"` is for someone in between: the sheet's Users tab says "partly", and the bot
treats them like a team member (tagged, answered). `roster_update.py --partly KEY` sets it.

`"include": ["XX"]` (optional) puts other people in the conversation of a person's daily DM, for example a
supervisor on the DMs of the students they look after: `"XX": {..., "include": ["YY"]}` sends XX's daily DM to a
group DM of XX, YY, and the bot (and the owner, with `owner_on_dms group`, Part 8). The values are roster initials.
Only OL team members with a Slack member id count, and never the person themselves. It applies to the daily DMs
only, whatever `owner_on_dms` says: the channel report and the bot's answers to commands are unchanged. It needs
the `mpim:write` scope, like `owner_on_dms group`. Where Slack does not open the group DM, the person gets the 1:1
DM and each included person a copy by DM. `roster_update.py --include YY --on XX ZZ` sets it for XX and ZZ (it
writes `people.json.proposed`, as above), or edit the file by hand. The roster is read at every check, so no restart is needed for a change to it.

The member ids need not be copied one by one: with the `users:read` and `channels:read` scopes (Part 2's manifest),
this script reads the workspace's member list and the bot channel's members (people from other organizations in a
shared channel are only found there), read-only, nothing is sent, and fills in every id it can match by full name,
next to the roster as `people.json.proposed`, with a short list of the uncertain and missing ones to check:

```bash
~/faab-ol-bot/venv/bin/python ~/faab-ol-bot/faab/scripts/bot/slack_people.py
```

Check the list it prints, then `mv ~/.config/faab-ol-bot/people.json.proposed ~/.config/faab-ol-bot/people.json`.

A second script (offline) links each person to their CAVE user ids, the ones on the time-spent page (Part 7), fills in
the full name of a code whose letters are a CAVE user's initials (MFM = three words), and sets who is on the OL team;
it also lists the CAVE editors in no entry. Same pattern, a `.proposed` file to check and rename:

```bash
~/faab-ol-bot/venv/bin/python ~/faab-ol-bot/faab/scripts/bot/roster_update.py --team ND DR --not-team MG
```
One id by hand: it is on each Slack profile (click the person, the **⋮** menu, **Copy member ID**). A name on the sheet is
matched by its exact spelling (key, full name, or an alias), else by its initials (first and last word: `Nandita D`
and `Nandita D.` are both `ND`). People without a `"slack"` id yet are simply not tagged. (The first format,
`"ND": "U0123ABCDEF"`, still works.) The file holds names and ids, so it stays out of the repository: keep it next to
the env file, readable only by you (`chmod 600`), and point the bot at it in `~/.config/faab-ol-bot/env` (with your
user name):

```text
FAAB_OL_BOT_PEOPLE=/home/USER/.config/faab-ol-bot/people.json
```

The next daily check uses it; no restart needed.

---

## Part 7 (optional): the proofreaders' time-spent page (10 minutes)

The bot can rebuild the editing-time page (hours per person per day and week, by time of day, with a comparison table)
every day after the check, for everyone who edited in the last 4 months, and publish it into a folder that nginx serves
with a password. Nothing is posted to Slack. The hours come from CAVE's edit log, so they are a lower bound: looking
without editing is not counted. Per-person work hours are sensitive, so the page must never be reachable without the
password: set up the password first, check it, and only then make the folder the bot publishes into (the bot publishes
only into a folder that already exists). Below, `SITE` is your site's web folder (for example
`/webapps/example.org`), the page's folder is `SITE/faab_usercontrib`, and `YOUR-HOST` is the site's name.

**Names.** The edit log has user ids. Looking up names needs your edit key, which never goes on the bot, so copy the
names file from the Mac once (and again whenever new people join, after running `scripts/admin/cave_user_names.py`
with your edit key there). On the Ubuntu machine, make the folder:

```bash
mkdir -p ~/faab-ol-bot/state/activity
```

On the Mac, copy the newest names file (with your Ubuntu user and host name):

```bash
scp "$(ls -t ~/Data/Vibe/FAAB/faab/figures/misc/*_cave_user_names.csv | head -n 1)" USER@UBUNTU:faab-ol-bot/state/activity/cave_user_names.csv
```

Without it, people show up as `user <id>`.

**Skip the slow first read (optional).** The first build reads 4 months of the edit log (about 300 CAVE calls, 5
seconds apart to stay light on CAVE, so roughly half an hour); building the page itself takes seconds, and later runs
only read the new edits. If the Mac has read the edit log already, copy its newest cache over and the Ubuntu machine's
first run is quick too. A refresh by hand on the Mac (`scripts/admin/user_activity_ops.py`) leaves the cache as
`tmp/<run>_ops_raw.parquet` and `tmp/<run>_ops_scanned.txt`, and the bot wants the names `faab_ol_bot_ops_raw.parquet`
and `faab_ol_bot_ops_scanned.txt`, so copy them under those names (with your run stamp and Ubuntu login):

```bash
scp ~/Data/Vibe/FAAB/tmp/RUN_ops_raw.parquet USER@UBUNTU:faab-ol-bot/state/activity/faab_ol_bot_ops_raw.parquet
```

```bash
scp ~/Data/Vibe/FAAB/tmp/RUN_ops_scanned.txt USER@UBUNTU:faab-ol-bot/state/activity/faab_ol_bot_ops_scanned.txt
```

Only do this before the bot's first build. Once it is running, it keeps its own cache, so don't overwrite it.

**1. The password (before anything else).** nginx reads passwords from a file in the "htpasswd" format. `openssl`
(already on Ubuntu) makes the line; it asks for the password twice and stores only a SHA-512 hash:

```bash
printf "david:%s\n" "$(openssl passwd -6)" | sudo tee /etc/nginx/faab_usercontrib.htpasswd > /dev/null
```

Let nginx read it, and nobody else:

```bash
sudo chown root:www-data /etc/nginx/faab_usercontrib.htpasswd && sudo chmod 640 /etc/nginx/faab_usercontrib.htpasswd
```

A second person: the same first line with `sudo tee -a` (append) instead of `sudo tee`. (The `htpasswd` tool from the
`apache2-utils` package does the same; that package holds only Apache's small command-line tools, not the Apache
server.)

**2. nginx.** Add these two blocks inside the `server { ... }` block of your site that has `listen 443 ssl` (in
`/etc/nginx/sites-available/`), with your site's web folder in the `alias` line:

```nginx
location = /faab_usercontrib {
    return 301 /faab_usercontrib/;
}

location ^~ /faab_usercontrib/ {
    alias SITE/faab_usercontrib/;
    index index.html;
    auth_basic "FAAB proofreader time";
    auth_basic_user_file /etc/nginx/faab_usercontrib.htpasswd;
    add_header Cache-Control "no-store";
    add_header X-Robots-Tag "noindex, nofollow";
}
```

The `^~` matters: it stops any other rule of the site (for example one for all `.html` files) from serving the page
without the password. Check the configuration, then reload nginx:

```bash
sudo nginx -t
```

```bash
sudo nginx -s reload
```

**3. Check the password works**, before the page exists. This must print `HTTP/2 401` (or `HTTP/1.1 401`):

```bash
curl -sI https://YOUR-HOST/faab_usercontrib/ | head -n 1
```

**4. Make the page's folder**, owned by you so the bot can write it, and enterable by nginx (nginx runs as
`www-data`; with the usual Ubuntu umask a new folder is `drwxr-x---`, which gives `403 Forbidden`; `751` lets others
enter and open `index.html` by name, but not list the folder):

```bash
mkdir SITE/faab_usercontrib && chmod 751 SITE/faab_usercontrib
```

If that says "Permission denied", make it with sudo and give it to yourself (`USER` = your login):

```bash
sudo mkdir SITE/faab_usercontrib && sudo chown USER: SITE/faab_usercontrib && sudo chmod 751 SITE/faab_usercontrib
```

If the page still gives `403 Forbidden`, `sudo tail -n 5 /var/log/nginx/error.log` says why, and
`namei -l SITE/faab_usercontrib/index.html` shows the permissions of each folder on the way. The bot also warns in its
log when the folder is closed to the web server.

**5. First build**, published into the folder:

```bash
~/faab-ol-bot/venv/bin/python ~/faab-ol-bot/faab/scripts/bot/faab_ol_bot.py --activity-now --site SITE/faab_usercontrib
```

It ends with `time-spent page: published to SITE/faab_usercontrib/index.html`. Open
`https://YOUR-HOST/faab_usercontrib/`: the browser asks for the user name and password, then shows the page. Keep it
on HTTPS only: the password travels with every request. For more safety, add `allow <your network>/24;` and
`deny all;` lines to the `^~` block.

**6. Daily.** Add `--activity --site SITE/faab_usercontrib` to the command that runs in tmux (Part 5) and to the
`@reboot` line:

```bash
~/faab-ol-bot/venv/bin/python ~/faab-ol-bot/faab/scripts/bot/faab_ol_bot.py --serve --post --pull --listen --activity --site SITE/faab_usercontrib
```

After each daily check the bot reads the new edits, rebuilds the page, and replaces `index.html` (all at once, so
nginx never hands out half a page). If the folder is missing, it publishes nothing and says so in its log.

**Without nginx.** `--activity --host` (instead of `--site`) serves the page from the bot itself at
`http://127.0.0.1:8765/`, for this machine only; from the Mac, open a tunnel (`ssh -N -L 8765:127.0.0.1:8765
USER@UBUNTU`, Ctrl+C closes it) and then `http://localhost:8765/`. Leave `--bind` at its default (127.0.0.1).

---

## Where the bot keeps things

The secrets (the tokens) stay in `~/.config/faab-ol-bot/env`, readable only by you. Everything else is in one folder
next to the code, `~/faab-ol-bot/state`:

| in `~/faab-ol-bot/state` | what it is |
|---|---|
| `settings.json` | the owner's switches: `channel`, `users`, `report`, `owner_on_dms`, `dm_repeat`, and the checks turned off (Part 8) |
| `state.json` | the last report's issues, so new ones can be marked and resolved ones counted |
| `last_run.txt` | the day of the last daily check, so a restart does not post twice |
| `serve.log`, `logs/` | today's log, and one file per earlier day |
| `reports/` | each check's message (`<stamp>_message.md`) and all its open issues (`<stamp>_issues.tsv`) |
| `activity/` | the time-spent page: the edit-log cache, its tables, the names file, the page itself |
| `cache/` | throwaway: the downloaded sheet, `cell` answers |
| `snapshots/` | backups: the live sheet (`<stamp>_FAAB_OpticLobeTargets_BotSnapshot.xlsx`, about 1.3 MB) and, since 2026-12-28, SeaTable's whole `aedes_main` table (`<stamp>_SeaTable_aedes_main_BotSnapshot.tsv.gz`, about 1.8 MB: every column, plus SeaTable's own row id, creation time, and last-change time for each row). Taken every hour on the hour (since 2026-12-29; at :30 before that) and by each daily check at 06:30 UTC. A new backup that holds the same as the last one kept is deleted, so a file exists only for hours in which something changed. Kept backups are never deleted. At most about 75 MB a day if both change every hour (an estimate: about 27 GB a year), less on quiet days. `--no-snapshot` turns all of it off |

Until 2026-12-04 this was `~/faab-ol-bot/tmp/faab_ol_bot`. If the bot's log says that folder still holds the old
data, stop the bot (Part 5), move it, and start the bot again:

```bash
mv ~/faab-ol-bot/tmp/faab_ol_bot ~/faab-ol-bot/state
```

(`FAAB_OL_BOT_HOME=/some/folder` in the environment puts the folder elsewhere.)

## Day-to-day

- Each check writes `state/reports/<stamp>_message.md` (the text) and `<stamp>_issues.tsv` (all open issues).
- The bot backs up the sheet and SeaTable into `state/snapshots/` every hour and at each daily check. Both are
  read-only (the SeaTable copy uses the same token as the SeaTable checks). A backup is kept only if it differs from
  the last one kept: "unchanged since <stamp>, not kept" in `serve.log` means the new file was deleted and the earlier
  one stands for both times. For SeaTable "differs" means different bytes. For the sheet it means different cells,
  formatting, links, or notes, because Google's export of an unchanged sheet is never the same bytes twice. If a
  backup fails at the daily check, the day's report says so and the check goes on; an hourly one that fails is in
  `serve.log`, and the next hour tries again. To take the two backups at once, by the same rule (nothing is posted):

```bash
~/faab-ol-bot/venv/bin/python ~/faab-ol-bot/faab/scripts/bot/faab_ol_bot.py --backup-now
```

- To take one SeaTable copy that is kept whatever it holds:

```bash
~/faab-ol-bot/venv/bin/python ~/faab-ol-bot/faab/scripts/bot/faab_ol_bot.py --seatable-backup-now
```

- The hourly backups are part of the running bot, so a change to them needs a restart (Part 5), unlike a change to
  the checks.

- To post the full list again (for example after a sheet update), run once by hand with `--all`:

```bash
~/faab-ol-bot/venv/bin/python ~/faab-ol-bot/faab/scripts/bot/faab_ol_bot.py --live --post --all
```

- To start over, so that the next post lists every open issue as new, move `~/faab-ol-bot/state/state.json`
  somewhere else.

## Part 8: commands, DMs, and @mentions

Like banc-bot, the running bot holds an open connection to Slack ("Socket Mode"; no ports or public address needed),
so it answers within seconds. It needs the Part 2 manifest, the `xapp-` token as `SLACK_APP_TOKEN`, the `slack_sdk`
package (`faab[bot]`, Part 4), and `--listen` on the command in tmux (Part 5).

Send the bot a direct message (or type `/faab-ol ...` anywhere, or @mention it):

| command | what it does |
|---|---|
| `check` | checks the live sheet now and lists every open issue; "new" means not in the last daily post. At most once every 10 minutes, and not while another check runs. It does not change what the daily post remembers |
| `cell 648518347606609544` (or just the id, or the id and `?`) | that cell's rows on the live sheet: rows whose root id is this id, and rows whose xyz is on this cell now (as the daily messages name cells, so stale sheet ids are found too). One CAVE call per lookup, at least 10 seconds apart |
| `status` | when the sheet was last checked, when it is checked next, whether a check is running, and the settings |
| `settings` | the output switches (`channel`, `users`, `report`, `owner_on_dms`, `dm_repeat`) and which checks are turned off |
| `checks` | the numbered list of checks, each with its name (e.g. `types_not_in_seatable`) and whether it is on or off |
| `help` | the list of commands (a greeting such as `hi` gets a hello and the list) |

Only the owner (`FAAB_OL_BOT_OWNER`, Part 2) can change the switches; anyone else is told so. They are kept in
`~/faab-ol-bot/state/settings.json` and hold at once, without a restart:

| owner command | what it does |
|---|---|
| `channel on`, `channel off` | on: the daily report goes to the channel (`FAAB_OL_BOT_CHANNEL`). Off (the start): to the owner's direct messages |
| `users on`, `users off` | on: the bot answers other people (only the members in `FAAB_OL_BOT_ADMINS` when that line is set), with a copy of each answer to the owner, and @mentions proofreaders in reports or DMs them (`report dms` or `report both`, Part 6). Off (the start): it writes to the owner only |
| `report channel`, `report dms`, `report both` | channel (the start): the daily report goes where `channel` says, with proofreaders @mentioned while `users` is on. dms: the full report goes to the owner, and each OL team member (`teamOL` true or `"partly"`, with a Slack member id) gets the issues on rows with their name by DM, once a day until they are fixed. How the owner is included on these DMs is the next switch (the start: a copy of every such DM in the thread under the owner's report). People outside the team are never messaged; their issues stay in the owner's report. While `users` is off nothing goes to them: the thread shows a preview of each DM instead, so you can check the DMs before turning `users` on. A DM Slack refuses (some workspaces of other organizations in a shared channel do not take DMs from another organization's app) is marked "NOT sent" with Slack's reason in its copy. both: the daily report goes where `channel` says, as in channel, and each OL team member also gets their DM, as in dms. Nobody is @mentioned in the channel report then, since the DM already notifies them. The copies of the DMs (or the line naming who was written to, or the previews while `users` is off) go into a thread in the owner's direct messages, under a short message that points to the channel, never into the channel. When the rows name people and the roster cannot reach anyone (no roster on the bot's machine, or no OL team member with a Slack member id in it), the owner gets one line that says why. With `channel` off, both is the same as dms |
| `owner_on_dms copy`, `owner_on_dms group`, `owner_on_dms off` | how the owner is included on the DMs the bot sends other people. copy (the start): each person gets a 1:1 DM, and the owner a copy (daily DMs in the thread under the owner's report, answers to commands in the owner's DM). group: each person's daily DM goes to a group DM of that person, the owner, and the bot, so the owner sees the replies and can answer there; the message @mentions the person, and the owner's thread names who was written to. Needs the `mpim:write` scope (Part 2; reinstall the app once after adding it). Where Slack does not open a group DM (the scope is missing, or the person's organization does not allow it), that person gets the 1:1 DM and the owner a copy that says why. Answers to commands stay 1:1, with a copy to the owner. The bot does not read what people write in a group DM unless they @mention it, and it answers by 1:1 DM. off: 1:1 DMs and no copies; the owner's thread still names who was written to and shows any DM that was not sent |
| `dm_repeat N` (N from 1 to 30) | how many days pass before an issue a person already got by DM is sent to them again, if it is still open. 3 at the start. New issues always go out at the next check, a day with nothing new or due sends that person no DM, and the owner's thread names who got none. 1 = every open issue every day. The owner's and the channel's report are not affected: they list everything every day |
| `pause until 2026-12-27`, `pause 2026-12-25 to 2026-12-27`, `pause off` | a quiet period, for holidays and breaks. During it the daily check still runs (the sheet snapshot and the in-progress history go on), but it posts nothing: no report to the channel or the owner, no DMs to anyone. Nothing is marked as reported, so everything open is reported at the first check after the period. Dates are UTC; a date alone covers the whole day, and a time can follow it (`2026-12-27 12:00`). The daily check runs at 06:30 UTC, which is the evening before in the Americas, so to skip the checks of Thursday, Friday, and Saturday night (US time) pause through the Sunday date. `pause off` (or `resume`) clears the periods set by command. Periods can also be listed in `scripts/bot/pauses.tsv` in the repository (one line each: from, to, reason, separated by tabs); with `--pull` they hold from the next check, without a restart. `settings` and `status` show the periods. Checks on request (`check`) and the other commands answer as usual |
| `off NAME`, `on NAME` | turn a check off or back on, by its name (underscores or hyphens: `off types-not-in-seatable`), its number from `checks`, or a word only it has (`off types`). A check's earlier name still works (`proofreaders` for `proofreader_collision`). A check that is off is left out of every report (daily and on request) until it is turned on again; the summary says it is off, and its issues count as new when it is back |

As in banc-bot, the answer comes in the same direct-message conversation, a long one in a thread under your message,
and messages inside threads are not read. Answers to `/faab-ol` and @mentions also come as a direct message, never in
a channel. Every answer to someone other than the owner is copied to the owner's DM ("Copy of my answer to Name (XX),
who sent `...`"), unless `owner_on_dms` is off.

**Does a DM notify the person?** Yes. Slack notifies someone of every direct message, so the bot's 1:1 DMs carry no
@mention. In the channel report (`report channel` with `users` on) each issue line @mentions the proofreaders on that
row. With `report both` the channel report @mentions nobody, because each person gets a DM as well. In a group DM
(`owner_on_dms group`) the message @mentions the person it is for.

**How-to links.** Under each section heading of a report or DM, the bot adds a link, "How to fix it, with an
example", to that error's section of the Common errors page on this repo's wiki
(<https://github.com/davidhildebrand/faab/wiki/optic-lobe-team-guides-4%3A-common-errors>, source `docs/wiki/Common-errors.md`,
published with `scripts/tools/wiki_publish.py`). Every check has a section there, named like the bot's heading. To point the
links at another copy of the page, or to leave them out, add one of these lines to `~/.config/faab-ol-bot/env`:

```text
FAAB_OL_BOT_WIKI=https://example.org/your-copy-of-the-page
FAAB_OL_BOT_WIKI=off
```

**Who it answers.** The owner always. Others only while `users` is on: the OL team (`teamOL: true` or `"partly"` in
`people.json`, Part 6; without a roster, everyone in the workspace), or, with this line in
`~/.config/faab-ol-bot/env`, only these members (comma-separated):

```text
FAAB_OL_BOT_ADMINS=U0123ABCDEF,U0456GHIJKL
```

Anyone the bot does not answer gets no answer at all (their `/faab-ol` just disappears). Without an owner the listener
stays off.

Run the listener on one machine only. With two running (say the Mac and Ubuntu), Slack hands each message to one of
them at random.
