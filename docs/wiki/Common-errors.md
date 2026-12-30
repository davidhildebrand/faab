# Common errors

## Overview

faab-ol-bot checks the optic lobe targets sheet once a day and tells each of us about the rows with our name that need a fix. Each heading under [Errors the bot reports](#errors-the-bot-reports) is one of its message headings, with an example line, what it means, and how to fix it. You get a new issue at the next daily check. If it is still open a few days later, the bot sends it again, and it keeps doing so until the issue is fixed.

In the bot's lines, the first root_id is the row's cell, the tab name tells you where the row is, and the initials at the end are the row's proofreader. To see every row of a cell, send the bot `cell ROOT_ID` in a direct message. A long note in the answer is shortened and ends in "...": read the full note on the sheet. A cell with many rows gets its answer in several messages in the same thread.

[Troubleshooting](#troubleshooting), at the end, collects problems that are not sheet errors, such as Neuroglancer not loading.

## Errors the bot reports

### Incorrect point_xyz (location on different root_id)

```
• PRs: 648518347543889230: xyz 8251, 19724, 5871 is on 648518347622307716 (root_id_orig 648518347567286213) (XX)
```

**What it means.** The row's root_id_curr (the first ID) is a real, current cell, but the row's xyz is on a different object (the second ID), or "on no cell (empty space)". The automatic sheet and SeaTable updates follow the xyz, not the root_id, so the next update would attach the row, with its status and your name, to that other object.

**How it usually happens.**

- **A split left the xyz behind.** The xyz sat on a part that was later split off, and it went with that part. See [After a split, check the xyz](Proofreading-guide#after-a-split-check-the-xyz) for a drawing and an example.
- **The new xyz landed on a neighbor.** In the example above, the row's xyz was replaced during proofreading, and the new point sits on a neighboring cell that has its own row. The row's earlier xyz was still on the cell.
- **"On no cell (empty space)".** The point is on a mitochondrion or outside the segmentation, where the segment is 0.

**How to fix it.**

1. Open the row's xyz in Neuroglancer and click there. See which segment gets selected.
2. Select the row's cell (the first ID in the bot's line).
3. Choose a new point on its thick main backbone (the primary neurite), in a 2D panel, in clear cytoplasm: not on a mitochondrion, a vesicle cluster, a synapse, a membrane edge, or the soma.
4. Double-check the point: clicking there should select or deselect your cell.
5. Copy the position with the copy button next to the x, y, z readout and paste it into xyz. Put your initials and the date on the row, and delete an "xyz off the cell" note if the row has one.
6. Leave root_id_curr alone. The next update fills it in from the xyz.

If you think the other object is really part of your cell, the two are not merged yet: merge them, or ask.

The full steps, with screenshots, are in the [Proofreading example](Proofreading-guide#4-keep-the-xyz-on-the-cell).

### Incorrect point_xyz (not a point)

```
• T4T5s: 648518347123456789: xyz is '7878, 14205' (XX)
```

**What it means.** The row has a root_id, but its xyz is not three numbers: it is blank, a number is missing, or there is text in the cell.

**How to fix it.** Go to the cell in Neuroglancer, choose a point as in the [Proofreading example](Proofreading-guide#4-keep-the-xyz-on-the-cell), copy it with the copy button, and paste it into xyz. It should read like `7878, 14205, 1225`: three whole numbers, in voxels, separated by commas.

### Incorrect root_id (not 18 digits)

```
• PRg1hop2: root_id_curr is '64851834752138462' (17 digits) on the row of 648518347581857579 (XX)
```

**What it means.** A root_id column holds a number that is not an 18-digit ID. Usually a digit was lost while typing or pasting, or the sheet turned the ID into something like 6.48518E+17.

**How to fix it.**

1. Don't retype the ID by hand.
2. If it is root_id_curr: check that the row's xyz is on the cell, then clear the cell. The next update fills it in from the xyz.
3. If it is root_id_orig: format the cell as plain text first (Format > Number > Plain text), then paste the full ID again.

### Incorrect root_id (stored as a number)

```
• PRs: root_id_curr reads 648518347491044000, but it is stored as a number, so its last digits may have changed. Format the column as plain text and paste the id again (XX)
```

**What it means.** Google Sheets keeps only 15 digits of a number. An 18-digit root_id stored as a number therefore comes back with its last digits changed, and the changed number can be another real cell.

**How to fix it.**

1. Select the cell (or the whole column) and choose Format > Number > Plain text.
2. Paste the ID again from Neuroglancer. An ID that ends in several zeros is a sign that it was rounded.
3. Check that the row's xyz is on the cell. The update repairs root_id_curr from the xyz when the two agree.

### Incorrect status (not a known status word)

```
• 648518347123456789: PRg1hop1 proofred (XX) · PRg1hop2 proofread (XX) (not a known status: 'proofred')
```

**What it means.** The same cell is on several rows with different statuses, and one of them is a word the update does not know, usually a typo. Differences between known statuses are not reported: the update settles those by itself.

**How to fix it.** Correct the word on the row the bot names. Use one of the statuses in the [Proofreading example](Proofreading-guide#statuses-in-the-sheet) (NEW, in progress, to_review, adequate, twigs_reviewed, checked, stopped) or one of [SeaTable's statuses](README#statuses), spelled exactly.

### Conflicting proofreader (different people on one cell)

```
• 648518347123456789: PRg1hop1 XX · PRg1toT4T5 YY
```

**What it means.** Two rows of the same cell each name someone the other row does not. It usually means two people worked on one cell without knowing about each other.

**How to fix it.** Talk to the other person, agree on who continues, and put everyone who edited the cell on each of its rows. A row that lists everyone on the other row plus one more name is fine and is not reported.

### Conflicting annotation (differs from SeaTable)

```
• LMCs: 648518347123456789: annotation 'L5', SeaTable 'ol_intrinsic / visual / Mi' (XX)
```

**What it means.** The row's annotation and SeaTable's label for the same cell name different types. The update never overwrites an annotation, so a person has to decide.

**How to fix it.**

1. Look at the cell and decide which label is right. Ask if you are not sure.
2. If SeaTable is right, change the row's annotation in the sheet.
3. If the sheet is right, contact the SeaTable row's annotator before you change their entry, then correct SeaTable (see [Changing someone else's entry](README#changing-someone-elses-entry)).

### New annotation type (not in SeaTable yet)

```
• PRg1hop1: 648518347123456789: annotation 'Tm', SeaTable 'ol_intrinsic / visual' (XX)
```

**What it means.** The sheet's annotation is more specific than SeaTable's label for the cell. This is a question, not an error: should the type go into SeaTable?

**How to fix it.** If you are confident in the type, add it to the cell's SeaTable row (type, and class or subclass as the other rows of that type have them) and add your initials as annotator. If the type is still a guess (for example "L2?"), leave it. The line stays until SeaTable has the type or the annotation changes.

### Proofread but not in SeaTable

```
• 648518347123456789 (xyz 7878, 14205, 1225): PRg1hop1 proofread; its SeaTable column says 'present: ol_intrinsic / visual', but no SeaTable row is on this cell now
```

**What it means.** The cell has a finished status in the sheet (adequate, twigs_reviewed, complete, proofread, or checked), but no SeaTable row points at it now. Either it was never added, or the SeaTable row's point_xyz is no longer on the cell (for example after a split).

**How to fix it.**

1. Get the cell's current root_id at the row's xyz and search SeaTable for it in your own view (see [Checking whether a cell is already in SeaTable](README#checking-whether-a-cell-is-already-in-seatable)).
2. If there is no row, add one with the [minimal annotation](README#minimal-annotation), using the same xyz as point_xyz, and write "added" in the sheet's SeaTable column.
3. If the cell had a SeaTable row before, its point_xyz is probably off the cell now: move that point back onto the cell instead of adding a second row.

### Photoreceptor assigned to >1 group

```
• PRs: 648518347123456789: groups 3, 7 (R1-R6 in group 3; R1-R6 in group 7)
```

**What it means.** One photoreceptor is listed in two PR groups. A photoreceptor belongs to one group only, so one of the two rows is wrong.

**How to fix it.** Look at the cell. If it turns out to be two photoreceptors merged together, split them and give each row an xyz on its own cell. If it is one photoreceptor, tell David which group it belongs to.

### Unknown name (not on the Users tab)

```
• 'Jon S' on 2 rows (PRg1hop1, PRs): not on the Users tab; write the person's initials, or ask the bot's owner to add a new person
```

**What it means.** A proofreader or checker cell holds a name that the sheet's Users tab does not list, usually a typo or a new spelling.

**How to fix it.** Write your initials exactly as the Users tab has them. If you are new and not on the Users tab yet, ask David to add you.

### Conflicting status (differs from SeaTable)

```
• 648518347123456789: sheet PRg1hop1 proofread (XX); SeaTable 'needs_extending'
```

**What it means.** The cell's status in the sheet differs from its status in SeaTable. The sheet update leaves both as they are, so the difference stays until someone fixes it. The sheet's "checked" counts as the same as SeaTable's "adequate", "twigs_reviewed", or "proofread" and is not reported: the update writes SeaTable's word, and the checker and chk_date columns keep the record of the check.

**How to fix it.** Keep the two in step yourself: whenever you change a cell's status, change it in both the sheet and SeaTable (and add your initials as proofreader in both). Decide which status is right, then correct the other one. For example, after twig capture, set "twigs_reviewed" in SeaTable as well as in the sheet.

### Incomplete SeaTable label (blank where the type's other rows are filled)

```
• T4T5s: 648518347123456789: SeaTable row 12345 has type 'T5' but no superclass (41 of the 45 other 'T5' rows say 'ol_intrinsic')
```

**What it means.** The cell's SeaTable row has a type, but leaves a field blank that the other rows of the same type fill in.

**How to fix it.** Open the SeaTable row (the number in the line is its serial_id) and fill in the blank field with the value the line quotes, if it fits the cell. The next sheet update then shows the full label.

### Stale status (in progress, no recent edits)

```
• PRg1toT4T5: 648518347123456789 (xyz 7112, 17036, 5941): in progress since 2026-11-20 or earlier (28 days), last edited 2025-02-14 (672 days ago)
```

**What it means.** The row has said "in progress" for 10 days or more, and nobody has merged or split the cell for 10 days or more. A last edit in February 2025 means the cell has never been edited: that is the date of the original segmentation. The bot dates the claim from the row's pr_date, or from the first day it saw the row "in progress".

**How to fix it.** If you are still working on the cell, put today's date in pr_date. If you are not, set the status back to NEW and take your name off the row, so that someone else can pick the cell up. If you have finished, set the status to adequate (backbone proofread) or twigs_reviewed (after twig capture), in both the sheet and SeaTable.

### Missing SeaTable annotator (proofreader listed, no annotator)

```
• PRg1toT4T5: 648518347123456789: SeaTable row 12345 has proofreader 'XX', and its annotator column is empty
```

**What it means.** The cell's SeaTable row names a proofreader, but its annotator column is empty. Whoever adds a cell to SeaTable for the first time puts their initials in the annotator column. If that person also proofread the cell, their initials go in the proofreader column too. One annotator is enough. A row with several proofreaders does not need each of them in the annotator column, and a row that already has an annotator is never listed here.

**How to fix it.** Open the SeaTable row (the number in the line is its serial_id). If you added the row, put your initials in the annotator column, and keep them in the proofreader column if you also merged or split the cell. If someone else added the row, ask them to add theirs. When the line went to several proofreaders, only the one who added the row needs to act.

### Outdated status (twig capture run, not twigs_reviewed)

```
• SeaTable: 648518347123456789: SeaTable row 12345 is 'adequate', and twig capture was run on the cell (14 decisions, last on 2026-12-19)
```

**What it means.** The record of twig capture shows that you ran it on this cell, but the cell's SeaTable status still says adequate. The status `twigs_reviewed` is for a cell whose backbone is proofread and that has been through twig capture at least once.

**How to fix it.** If you finished the run, set the status to `twigs_reviewed` in SeaTable, and on the sheet if the cell is listed there. If you stopped the run early, finish it first. The line names the SeaTable row by its serial_id.

## Troubleshooting

### Neuroglancer: the EM panels and the 3D view do not load together

**What you see.** With a large neuron selected (a wide-field cell such as a CT1-like cell, or many neurons at once), the EM panels stay empty or load very slowly while the 3D view is on. As soon as you hide the neuron in the 3D view, the EM appears.

**Why.** Neuroglancer limits how much memory it uses, and the starting limits are low (1 to 2 GB). The mesh of a large neuron uses the limit up, so nothing is left for the EM images.

**How to fix it.**

1. Click the gear button ("Settings") at the far right of the top bar. The Settings panel opens on the left.
2. Find the first two fields, **GPU memory limit** and **System memory limit**. The values are in bytes: 1000000000 is 1 GB.
3. Double both. Click into GPU memory limit, type twice the number that is there (for example `2000000000` in place of `1000000000`), and press Enter. Do the same for System memory limit.
4. Check whether the EM panels and the 3D view now load together.
5. If not, double both limits again, and repeat until they do. Stop at the first values that work.
6. Close the panel with the x at its top right.

![The Settings panel in Neuroglancer. The gear button that opens it is at the far right of the top bar (circled). The first two fields are the GPU memory limit and the System memory limit, in bytes (boxed), here each doubled once from where this link started: 2000000000 (2 GB) and 4000000000 (4 GB)](images/ng-memory-limits.png)

Good to know:

- One doubling was enough in the case that prompted this section. Don't go higher than your computer's memory allows.
- The limits are saved with the link, not in your browser. A link from someone else, or one you saved earlier, opens with its own limits, so set them again there, or keep working from a link you saved after the change.
- For a quick look at the EM without changing anything, switch the large neuron's visibility off while you read the EM, then switch it on again.

## Questions

Message David Hildebrand on Slack, or post on #aedes-proofreading.

## Amendments

New cases are added as they come up. If you hit a problem that is not here, tell David how you solved it, so it can be added.
