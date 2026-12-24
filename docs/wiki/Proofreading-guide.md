# Proofreading example

## Overview

This page takes one cell from "I'd like to work on this" to "done and recorded". It is written for the optic lobe team, who track their cells in the optic lobe targets sheet as well as in SeaTable. As the [Code of Conduct](https://github.com/htem/faab/wiki/Code-of-Conduct) says, only make edits that are clearly correct. The Neuroglancer tools (merge, split, find path) are described in the [README](README#proofreading-functions).

**Use an external mouse with left and right buttons and a scroll wheel.** Proofreading relies on right-clicks (to move the position) and on scrolling (through slices) and control-scrolling (to zoom). With a trackpad, these are slow and easy to get wrong.

## 1. Check SeaTable before you start

This keeps anyone from redoing a cell that someone else has finished or is working on.

1. **Get the cell's current root_id.** Open the row's xyz in Neuroglancer and read the segment ID there. Root IDs change with every edit, so the ID in the sheet or in an old link may be out of date.
2. **Search SeaTable for that root_id** in your own view, not by filtering the default view. SeaTable updates root_id from point_xyz about every 30 minutes, so a cell edited very recently may still be listed under its previous ID. For a quick first look, see the list of visible neurons at the bottom of the Seg tab in Neuroglancer: a neuron that is in SeaTable has a label starting with its serial_id, and one with no label is not in SeaTable (see [the README](README#checking-whether-a-cell-is-already-in-seatable) for a picture).
3. **Check the sheet as well.** The same cell may appear on other tabs. The SeaTable column says "present" (already in SeaTable) or "added" (our team added it).
4. **Decide:**
   - Not in SeaTable and not being worked on in the sheet: go ahead.
   - Someone else is listed as proofreader or annotator and the cell is not finished: message them on Slack before you edit it.
   - Already finished (SeaTable "adequate" or "complete", or "twigs_reviewed", "proofread", or "checked" in the sheet): don't redo it. If you think it needs more work, ask first.
   - Status "duplicate": ignore that row and use the remaining true row.

## 2. Claim it

In the sheet, set the row's status to **in progress** and add your name as proofreader, spelled the same way every time.

Then, before your first edit, move the row's xyz to a good spot on the cell's primary neurite (see [section 4](#4-keep-the-xyz-on-the-cell)). A point there will stay on the cell through the merges and splits that follow.

## 3. Proofread

- Make the clearly correct edits: merge the missing pieces and split the false merges.
- If you split a merge with someone else's neuron, add your initials to that neuron's proofreader column too. If it belongs to another group's project, send them a Slack message.
- **Orphan fragments that belong to glia:** if an orphan fragment in one of our subtables can easily be merged into a glial cell, particularly one with a soma, merge it. Then add that glial cell to SeaTable with superclass "glia", and put "glia" in the row's annotation column. It is a small amount of work that lets us exclude these synapses from some analyses, and it helps future studies of glia.
- If you can't attach a small fragment to anything, set its status to **stopped** and its note to "orphan fragment".

## 4. Keep the xyz on the cell

The xyz is the row's anchor. The automatic sheet and SeaTable updates follow the point (xyz here, point_xyz in SeaTable), not the root_id: a root_id changes every time the cell is merged or split, and the updates read the new one from the point. A point that is off the cell therefore attaches the row to the wrong neuron.

**Set the xyz when you start on a cell.** Put it in clear cytoplasm on the primary neurite (the thick main backbone) before your first edit. Later merges and splits are then unlikely to take it off the cell. Alternatively, check the xyz after every merge or split, which takes one click (step 4 below).

How to choose the point:

1. Choose a point on the main backbone (the primary neurite, if you can tell which it is), in a large profile, in **clear cytoplasm**: not on a mitochondrion, a vesicle cluster, a synapse, a membrane edge, or the soma. A point on a mitochondrion maps to segment 0 (no neuron).
2. Pick it in a 2D panel (the EM data), not in the 3D view. A click on the 3D mesh surface can land on a neighboring speck.
3. Right-click inside the cell's profile.
4. Double-check the point: clicking there should select or deselect your cell. Hovering shows the segment ID, which should be the cell's root_id.
5. Copy the position: click the copy button (two overlapping squares) just to the right of the x, y, z readout at the top left, then paste into xyz (point_xyz in SeaTable).

![Copying the point. The mouse pointer is on the copy button (two overlapping squares, circled in yellow) just to the right of the white x, y, z position at the top left. Click it to copy that position in voxels, then paste it into xyz. The orange numbers further right are only the mouse position, so don't copy those](images/position-readout.png)

![A good point: clear cytoplasm in a large backbone profile. Hovering shows the neuron's ID in the layer bar, and the top-left readout gives the xyz (both boxed)](images/point-good.png)

![A bad point: on a mitochondrion inside the neuron. Hovering shows segment 0, so the row would attach to no neuron](images/point-mitochondrion.png)

A changed root_id is fine by itself: the next update reads the cell's new ID from the xyz. Don't type a new ID into root_id_curr. The xyz only has to move when it is no longer on your cell.

### After a split, check the xyz

A split cuts one object into two, and the xyz stays where it was. If the xyz was on the part you split off, the row now points at that part and not at your cell. faab-ol-bot reports this as "Incorrect `point_xyz` (location on different root_id)" (see [Common errors](Common-errors#incorrect-point_xyz-location-on-different-root_id)).

![What a split can do to a row's point. Left: the xyz (ringed dot) was placed on a side branch. Middle: the side branch did not belong to the cell and was split off (orange), and the xyz went with it, so the row now points at the split-off piece. Right: the fix is a new xyz on the main backbone of the cell you kept (blue)](images/point-after-split.png)

An example from December 2026: a row's xyz sat on a small piece that was then split off. The cell itself kept 294 output synapses and 148 input synapses, and the split-off piece had 1 of each. The xyz was on the split-off piece, so the next sheet update would have attached the row, with its status and proofreader, to that small piece.

What to do:

1. Open the row's xyz in Neuroglancer and click there. If the segment that gets selected is not your cell, the point has to move.
2. Select your cell (the part you kept) and choose a new point on it, following steps 1 to 5 above: on the thick main backbone, in clear cytoplasm, well away from the split.
3. Paste the new position into xyz, and put your name and the date on the row. Leave root_id_curr alone: the next update fills it in from the new xyz.
4. If the cell is in SeaTable, check its point_xyz the same way. SeaTable's updates follow the point too.

When you fix something the sheet flagged (a yellow "xyz off the cell" row, a "missing soma" note), update the row: change the xyz, delete the note that is no longer true, and put your name and the date in. The update scripts remove flags they can confirm are fixed, but they can't read your mind.

## 5. Record it

- **Sheet:** set the status (**adequate** when the backbone is done, **twigs_reviewed** after twig capture, **to_review** if you would like a second look), the pr_date, and a short note if needed (for example, "backbone seems fine"). Type dates year first (26-11-07), not day first.
- **Every change gets your name.** Whenever you change a row (status, xyz, notes), put your name in proofreader and the date in pr_date, even for a small change such as marking an orphan fragment "stopped". Unsigned changes can't be followed up.
- **SeaTable:** if the cell is missing, add it with the [minimal annotation](README#minimal-annotation). If it is there, update its status and add your initials as proofreader (and as annotator if you also labeled it). Then write "added" in the sheet's SeaTable column.
- **Checking:** the checker sets the status to **checked** and fills in chk_date and checker.

## Statuses in the sheet

| Status | Meaning |
|---|---|
| NEW | not started yet |
| in progress | someone is working on it (see proofreader) |
| to_review | proofread, but a second look is requested (SeaTable's word; the update turns "review" or "needs review" into it) |
| adequate | the backbone is proofread |
| twigs_reviewed | the backbone is proofread and the cell has been run through twig capture at least once. This is the most complete status the optic lobe team uses |
| checked | finished and checked by a second person |
| stopped | work stopped, for example an orphan fragment that can't be attached |

There are two stages: mark a cell **adequate** once its backbone is proofread, and **twigs_reviewed** once it has also been through twig capture. Don't use "proofread" as a status any more. It was meant for the second stage and was often used for the first, so older rows that still say "proofread" may not have had twig capture.

## Questions

When in doubt, ask: message David Hildebrand on Slack or post on #aedes-proofreading.
