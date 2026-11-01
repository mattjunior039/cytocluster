# CytoCluster review guide (Discovery cluster)

This guide is for reviewers with a Dartmouth NetID and access to the Discovery cluster and the `VaickusL-nb`
share. The review app runs **on the cluster** and you view it in your own browser through an SSH tunnel. Cells,
slides and your decisions never leave the cluster.

The cohort has 189 slides and 70 million detected cells. The cells are grouped automatically into **13 broad
(L1)** and **122 fine (L2)** clusters of similar-looking cells. You review **slide by slide**: for each slide you
see which cell types (clusters) it contains, its most unusual and atypical cells, and you label clusters and cells.
Labels on a cluster apply to all its cells across the cohort, which is where the time saving comes from.

**Time:** about 10 minutes of setup once, then 5–15 minutes per slide. Stop and resume whenever you like.

---

## 1. Privacy (read first)

- The slides are patient material. Slide IDs in the app are anonymous codes (e.g. `S0198dde4`); do not try to map
  them to accession numbers.
- Do **not** take screenshots, download images or copy cell IDs into email, chat or documents outside the cluster.
  Use the **note** boxes in the app for comments.
- Use the app only on a Dartmouth-managed or otherwise secured computer, and close the tunnel when you are done.

---

## 2. One-time setup

You need a terminal: **Terminal** on macOS, **PowerShell** on Windows 10/11 (both include `ssh`).

1. Off campus, connect to the Dartmouth VPN first.
2. Check you can log in (replace `<netid>` with yours, e.g. `f00abcd`):
   ```bash
   ssh <netid>@discovery8.dartmouth.edu
   ```
3. Check you can see the project folder:
   ```bash
   ls /dartfs/rc/nosnapshots/V/VaickusL-nb/EDIT_Interns_2026/users/Matthew_Flowerhill/cytocluster/slurm/review.sh
   ```
   If this says *Permission denied* or *No such file*, ask Matthew to add you to the share's group.
4. (Optional) To avoid typing your password several times per session, set up an SSH key:
   on your computer run `ssh-keygen` (press Enter at every prompt), then `ssh-copy-id <netid>@discovery8.dartmouth.edu`.
   On Windows, instead of `ssh-copy-id` run
   `type $env:USERPROFILE\.ssh\id_ed25519.pub | ssh <netid>@discovery8.dartmouth.edu "mkdir -p ~/.ssh; cat >> ~/.ssh/authorized_keys"`.

---

## 3. Start a review session

### 3a. Start the server (terminal window 1)

```bash
ssh <netid>@discovery8.dartmouth.edu
cd /dartfs/rc/nosnapshots/V/VaickusL-nb/EDIT_Interns_2026/users/Matthew_Flowerhill/cytocluster
bash slurm/review.sh 4          # 4 = hours the server stays up (max 24)
```

This submits a small job (4 CPUs, no GPU) and waits for it to start, usually under a minute, then about 1–2
minutes while it loads. It finishes by printing something like:

```
Review server ready (job 1234567 on q04, decisions saved to .../review/reviewers/f00abcd.sqlite).
On your laptop, in a NEW terminal window, run and leave open:

  ssh -N -L 8765:localhost:27318 -J f00abcd@discovery8.dartmouth.edu f00abcd@q04

then open http://localhost:8765 in your browser.
When you are finished:  scancel 1234567
```

Your decisions are saved continuously to your own file (`reviewers/<netid>.sqlite`). Running `review.sh` again
another day continues where you stopped.

### 3b. Open the tunnel (terminal window 2, on your computer)

Copy the `ssh -N -L ...` line exactly as printed and run it **on your own computer** (not on the cluster). The
first time you reach a given node it asks *Are you sure you want to continue connecting (yes/no)?*: type `yes`. It
may ask for your password once or twice, then shows nothing: that is correct. Leave this window open.

### 3c. Open the app

Go to **http://localhost:8765** in Chrome, Edge, Firefox or Safari. Type your **initials** in the box at the top
left, next to *CytoCluster* (it is outlined in amber until you do). Every decision is recorded with them.

The left panel has four tabs: **Slides** (opens by default), **Clusters**, **Candidates** and **Label next**. Its
bottom shows your progress and the **Update labels for all cells** button. Class menus show readable names
grouped by category, remember the class you used last, and end with **＋ New class…** for adding a class.

---

## 4. Review slide by slide (main workflow)

The **Slides** tab lists the slides; sort it by **most atypical** (slides with the most high-atypia cells
first, the default), **most outliers**, **largest**, **not reviewed first** or **slide id**. Click a slide.

For each slide:

The label bar at the top of the slide page (it stays visible as you scroll) applies to whatever cells you have selected on that page: click
cells to select them (blue outline; click again to unselect), choose a class in the menu and click **Label
selected cells**, or click **Artifact** for junk.

1. **Overview.** The slide thumbnail shows where cells are. Red dots mark the candidate (rare or atypical)
   cells; the **Candidates / All cells** switch under it toggles to a sample of all cells, and clicking a
   cluster row shows that cluster's cells in blue.
2. **Composition table.** One row per cluster present on the slide: its label (or the automatic name with a
   *?*), how many cells, the share of the slide and **×** = enrichment, how much more common it is here than in
   the cohort (**red** = at least 2×). Red rows are the first place to look.
3. **Click a cluster row** to see 48 random cells from that cluster *on this slide* (**another sample** for
   more). Select the cells that are one cell type and label them. To label the whole cluster (every slide),
   click **open cluster →** (section 5).
4. **Candidates on this slide.** The slide's most unusual and highest-atypia cells, with the reason each was
   picked. Select and label them the same way.
   Once *Update labels for all cells* has run, two collapsed sections appear below the candidates: **Cells to
   check** and **Labels for all cells on this slide** (section 5). Click them to expand.
5. **Label next from this slide** (optional). Batches of cells from this slide that the model learns most from;
   there you also have **Select all**, **Agree with model** and **Unsure**. Label as many or as few as you like.
6. **Slide impression.** Choose NILM, ASC-US, LSIL, ASC-H, HSIL, SCC, AGC, Unsatisfactory or Unsure, add a note
   if useful, then click **Mark reviewed → next slide**.

**See a cell in its slide.** **Double-click any cell image** anywhere in the app. This opens the cell at
150 µm and 600 µm field of view straight from the whole-slide image (the cell is ringed; scale bars shown), and its
position on the slide thumbnail. From there you can label the cell, open its slide or open its cluster. Press
**Esc** to close.

---

## 5. Clusters tab (labels that cover the whole cohort)

Labelling a cluster labels every cell in it, across all slides, so this is the fastest way to cover the data. Do it
whenever a cluster is clearly one cell type, for example after seeing it on several slides.

### Broad (L1, 13 clusters) and Fine (L2, 122 clusters)

Switch between the two levels with the **Broad (L1) / Fine (L2)** toggle at the top of the list. Click a cluster.
You'll see its size, number of slides and its most distinctive features (e.g. *nucleus size ↑*), then **Typical**
cells, **Boundary** cells (closest to other clusters) and **Outliers**. Median measurements, stability and
enrichment are under **Details** at the bottom. Flags: **1 slide** (one slide dominates the cluster) and
**unstable** (the cluster changed between re-runs). Then choose in the label bar at the top:

| Button | Use when |
|---|---|
| **Propose label** (pick a class first) | Most cells are one cell type |
| **Mixed → split** | Several cell types; label its L2 sub-clusters instead |
| **Debris/artifact** | Debris, RBCs, bubbles, blur, empty glass. Also hides these cells from *Label next* |
| **Skip** | Can't decide |

If a class is missing, choose **＋ New class…** at the bottom of the class menu and type its name.

### Purity check (turns a proposal into an accepted label, about 1 minute)

After **Propose label**, click **Load random batch** (30 random cells from the cluster). Click every cell that
**does not** match the label (it turns red), then **Submit batch**. The app reports **accepted** (final; needs about
29 of 30 to agree), **likely mixed** (split or relabel) or **needs more votes** (load another batch). Because the cells are random, this is
an honest estimate of the cluster's purity.

An accepted L1 label covers its L2 children unless you label a child differently. **Sub-clusters** and **Nearest clusters**
jump to related clusters; the small **⇄** next to a nearest cluster flags that the two should be merged.

### Other tabs

- **Candidates:** the rare/atypical candidate cells of the whole cohort. Select cells, then **Label selected** or
  **Artifact** (which also hides look-alike candidates).
- **Label next:** active-learning batches across all slides. Select cells, then **Label selected**, **Agree with
  model**, **Artifact** or **Unsure**; **Select all** and **Skip batch** are on the right of the bar. The first 40
  labels show typical cells; afterwards the left panel shows the model's cross-validated accuracy, which rises
  as you label. Hover over a cell for its size and N:C ratio.

### Tips

- Cell images are 48 µm across; hover to see the cell ID (for notes inside the app only). Labelled cells fade out.
- Prefer **Skip**/**Unsure** over guessing. Notes are very welcome.
- The bottom of the left panel shows accepted clusters, cells covered and slides reviewed.

### Labels for every cell ("Update labels for all cells")

Your labels are saved immediately, but turning them into a label for *every* cell of the cohort is a separate
computation. Click **Update labels for all cells** (bottom of the left panel) whenever you want it
refreshed, for example after a slide or a few clusters. It runs as a separate cluster job for about
8 minutes (longer if the cluster is busy), and you can keep reviewing meanwhile; the bottom of the left panel shows *Updating…* and then *All cells: X% labelled ·
<time>*. It uses the labels saved when you clicked, so click again later to include newer ones.

What it does: a classifier learns from your labelled cells and accepted (or debris) clusters and labels all 70
million cells. Cells you labelled keep your label; cells in an accepted cluster keep the cluster label; other
cells get the classifier's label only if it is fairly sure (otherwise *unlabelled*). Then:

- **Slide page → Labels for all cells on this slide** (collapsed; click to open): the share of each label on the slide (reviews + classifier).
- **Slide page → Cells to check** (collapsed; click to open): cells whose label the classifier strongly disagrees with (a cell in an
  accepted cluster that looks like another class, or a label you gave that the classifier finds inconsistent).
  Relabel any that are wrong; if many come from one cluster, that cluster probably needs **Mixed → split**.
- **Cluster page → Model predicts** (under the title): what the classifier says about this cluster's cells.

The classifier is only as good as the labels it is given: it needs at least two classes, and it is most useful
once several clusters are accepted and a few hundred cells are labelled.

---

## 6. Finish a session

1. In window 2 press **Ctrl+C** to close the tunnel.
2. In window 1 (on the cluster) run the `scancel <job>` command that was printed. (The job also stops by itself
   when its hours run out; nothing is lost either way, as decisions are saved as you go.)
3. Tell Matthew you have finished so he can merge your decisions. Nothing needs to be sent: your file is already
   in the project folder.

---

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `review.sh` says *job ended* | Read the log it names (`~/cc_review_logs/review_<job>.out`) and send Matthew the last lines |
| It waits a long time for a node | The cluster is busy; leave it running, or try fewer hours (`bash slurm/review.sh 2`) |
| Tunnel: *Permission denied* on the node | The job has ended (check `squeue -u $USER` on the cluster); start again with `review.sh` |
| Tunnel: *Address already in use* | Something on your computer uses port 8765. Change the first `8765` in the ssh line to e.g. `8790` and open http://localhost:8790 |
| Browser: *can't connect* | The tunnel window must stay open; check it shows no error, then reload |
| Context view (double-click) is slow | The first view of a slide opens the whole-slide file (a few seconds); later views are fast |
| The first *Label next* batch takes about 30 s | It loads the model's cell pool once per session; later batches take about 3 s |
| *Last update failed* (bottom left) | Click **Update labels for all cells** again; if it fails again hover over the message and send Matthew the log path shown |
| Other reviewers' labels are not shown | Each reviewer works in their own file, so reviews stay independent; Matthew merges them afterwards |

---

## For Matthew: building, merging, other runs

- Build (once per run, after clustering): `bash slurm/submit_pipeline.sh slides` or
  `sbatch --account=free --cpus-per-task=8 --mem=32G --time=1:00:00 slurm/step.sbatch review-slides <run -o overrides>`.
  The full cohort (189 slides, 70M cells) takes about 6 minutes and 17 GB. This writes the slide tables and thumbnails into `outputs/<tag>/review/bundle/`.
- Merge reviewers into the main DB (repeat safely any time), in a job, not on the submit node:
  ```bash
  srun --account=free -c2 --mem=8G -t 30 bash -c 'source slurm/common.sh; \
    cytocluster review-merge outputs/full/review/reviewers/*.sqlite <run -o overrides>'
  ```
- Labels for all cells from the merged main DB: `sbatch --account=free --cpus-per-task=8 --mem=64G --time=2:00:00
  slurm/step.sbatch propagate <run -o overrides>` writes `outputs/<tag>/propagate/` (`labels.parquet` has one row
  per cell: label, confidence, source, model label, suspect/label-issue flags). Full cohort: about 7.5 min, 50 GB. The button writes a reviewer's
  results to `outputs/<tag>/propagate/<reviewer DB name>/` instead; delete those folders whenever you like.
- Review a different run: `RUN_ARGS="-o run.tag=<tag> ..." bash slurm/review.sh 4`. Use a custom file with
  `REVIEW_DB=/path/file.sqlite`.
