# CytoCluster review guide

CytoCluster groups about 70 million cervical-cytology cells from 189 slides into look-alike clusters. You review
**clusters** instead of single cells: one decision about a cluster labels every cell in it. This guide covers
installing the app on your computer, what to do in it, and how to send your work back.

You need about 10 GB of free disk space, Python 3.10 or newer, and internet access the first time only. Plan
on 2–4 hours for a full pass. You can stop and resume whenever you like, because everything saves automatically.

---

## 1. Privacy (read first)

- The package contains small images of individual cells cut from patient slides. Slides are identified only by
  random codes such as `S0198dde4`; there are no names, record numbers or dates. It is still patient-derived
  research data.
- Keep it on a password-protected, encrypted computer. Share and return it only through Dartmouth-approved
  storage (Dartmouth OneDrive/SharePoint), never personal email or public file-sharing sites.
- The app runs only on your computer at `127.0.0.1`. Nothing is uploaded. The only internet use is the one-time
  download of standard, public Python packages.
- When the review is finished and your results are returned, delete the folder.

---

## 2. Install (one time, about 10 minutes)

### 2a. Get Python 3.10 or newer

- **Mac:** download and install Python 3.12 from <https://www.python.org/downloads/>. The `python3` that comes
  with macOS is often 3.9, which is too old; the app will tell you if so.
- **Windows:** install Python 3.12 from <https://www.python.org/downloads/>. On the first installer screen, tick
  **"Add python.exe to PATH"**.
- **Linux:** use your package manager, for example `sudo apt install python3 python3-venv`.

### 2b. Unzip the package

Unzip `cytocluster-review.zip` somewhere with about 10 GB free, for example your Desktop. The folder contains:

| Item | What it is |
|---|---|
| `start-mac.command` / `start-windows.bat` / `start.py` | Starts the app |
| `bundle/` | Clusters and cell images (about 6 GB) |
| `cytocluster-*.whl` | The app itself |
| `taxonomy.yaml`, `settings.json` | Label list and settings |
| `REVIEW_GUIDE.md` | This guide |

### 2c. Start the app

- **Mac:** double-click `start-mac.command`. If macOS says it is from an unidentified developer, right-click it,
  choose **Open**, then **Open** again.
- **Windows:** double-click `start-windows.bat`.
- **Any system, from a terminal:** open a terminal in the folder and run `python3 start.py` (on Windows,
  `py -3 start.py`).

The first start creates a private Python environment inside the folder (`.venv/`) and installs the app. That
takes a few minutes. Later starts take about 30 seconds. Your browser then opens **http://127.0.0.1:8765**
automatically; if it doesn't, open that address yourself. If another port is shown in the window, use that one.

**Leave the terminal window open while you work.** To stop, close the window or press **Ctrl+C** in it.

---

## 3. Review

Type your **initials** in the *Reviewer* box at the top left first. Every action is recorded with them.

The tabs are **L1** (13 broad clusters), **L2** (122 finer sub-clusters), **Candidates** (rare and atypical
cells) and **Label next** (single cells the model learns most from). Work through them in this order.

### Step 1: L1 tab, triage the 13 broad clusters (about 20 minutes)

Click a cluster on the left. You'll see:

- **Typical:** cells representative of the cluster.
- **Boundary:** cells closest to other clusters.
- **Outliers:** the most unusual cells.
- Size, number of slides and median morphometrics. Flags: **1-slide** means one slide dominates the cluster, and
  **unstable** means the cluster changed between re-runs.

Then choose one action:

| Button | Use when |
|---|---|
| **Propose label** (pick a class in the menu first) | Most cells are one cell type |
| **Mixed → split** | Clearly several cell types; label its L2 sub-clusters instead |
| **Debris/artifact** | Debris, RBCs, bubbles, cracks, blur, empty glass. These cells are then hidden from *Label next* |
| **Skip** | Can't decide |

If a needed class is missing, type it into **new class…** and click **add**. The **note** box is for free-text
comments.

### Step 2: Purity check, which turns a proposal into an accepted label (about 1 minute per cluster)

After **Propose label**, click **Load random batch**. This shows 30 random cells from the cluster.

1. Click every cell that **does not** match the label. It turns red.
2. Click **Submit batch**.

The app computes a 95% confidence interval for the share of cells that match:

- **accept**: the label is final (this needs about 29 of 30 to agree).
- **split**: the cluster is too mixed.
- **more**: load another batch.

The ~30 cells are random, so this is an honest estimate of how pure the cluster is.

### Step 3: L2 tab, the 122 finer clusters (about 1–2 hours)

Repeat steps 1–2 for the L2 clusters. Prioritise the L2 children of clusters you marked **Mixed** and anything
diagnostically interesting. An accepted L1 label already covers its L2 children unless you label a child
differently. **Nearest clusters** lets you jump to similar clusters and flag likely merges.

### Step 4: Candidates tab, rare and atypical cells (about 20–30 minutes)

These are the most unusual cells in the cohort, de-duplicated and spread across phenotypes, plus each slide's top cells by an atypia (LSIL/HSIL) score. Click cells to
select them, pick a class and click **Apply to selected**.

**Artifact** marks the selected cells as artifacts and also hides other candidates that look like them. Tick
*show hidden look-alikes* to see those again.

### Step 5: Label next tab, single cells chosen by active learning (as long as you like)

The app picks batches of 24 cells whose labels teach its classifier the most. Under each cell it shows why it was
picked, the model's guess, its area, N:C ratio and cluster.

- Select cells (blue outline), pick a class and click **Apply to selected**. **Select all** helps when a batch is
  uniform.
- **Agree with model** labels the selected cells (or all of them) with the model's guess.
- **Artifact** marks junk. **Unsure** removes a cell without teaching the model.
- **Skip batch** loads the next batch.

The first 40 labels show typical cells. After that, the left panel shows the model's cross-validated accuracy,
which rises as you label. Doing steps 1–3 first matters: before triage, these batches are mostly RBCs and debris.

### Tips

- Images are 48 µm across. Hover over an image to see the cell ID, which is useful in notes.
- If you are unsure, use **Skip** or **Unsure** rather than guessing. Notes are very welcome.
- The top-left progress line shows accepted clusters and how many cells they cover.

---

## 4. Send your work back

1. Stop the app by closing the terminal window or pressing Ctrl+C.
2. In the package folder, find **`review.sqlite`**. It is small and contains all your labels, votes and notes.
3. Rename it to include your initials, for example `review_LV.sqlite`, and return it through the same approved
   channel.

You can keep going afterwards: restart the app and it continues from where you stopped. If you send it again,
the newer file simply adds to the earlier one.

---

## 5. Troubleshooting

| Problem | Fix |
|---|---|
| "Python 3.10 or newer is needed" | Install Python 3.12 from python.org (step 2a) and start again |
| Mac: "cannot be opened" | Right-click `start-mac.command` → **Open**, or run `python3 start.py` in Terminal |
| Windows: window flashes and closes, or `py` is not recognised | Reinstall Python with **Add python.exe to PATH** ticked |
| "installation failed" | Check the internet connection and start again. A half-finished install is repaired automatically |
| Browser shows "can't connect" | Wait about 30 s after the window says *running*, then reload. Use the port printed in the window |
| Images are blank | The `bundle/` folder is incomplete; unzip the package again |
| Want to start over | Delete `review.sqlite`. This erases your labels |

---

## For the sender: building and collecting packages

You only need this section if you are producing the package (Discovery HPC, project folder `cytocluster/`).

1. **Build the app wheel** on a laptop with the repository checked out, then copy it to the project folder:
   ```bash
   cd ~/code/cytocluster && uv build --wheel -o dist     # or: python -m pip wheel --no-deps -w dist .
   scp dist/cytocluster-*.whl f008p2k@discovery8:/dartfs/rc/nosnapshots/V/VaickusL-nb/EDIT_Interns_2026/users/Matthew_Flowerhill/cytocluster/dist/
   ```
2. **Write the package** as a job (16 CPUs; it copies the 200k crops the app can show, about 6 GB):
   ```bash
   cd /dartfs/rc/nosnapshots/V/VaickusL-nb/EDIT_Interns_2026/users/Matthew_Flowerhill/cytocluster
   sbatch --account=free --cpus-per-task=16 --mem=32G --time=4:00:00 --job-name=cc_pack \
     -o logs/cc_pack_%j.out slurm/step.sbatch review-pack \
     -o run.tag=full -o embed.encoder=uni2h -o embed.fov_um=48 -o embed.name=uni2h_fov48 \
     --wheel dist/cytocluster-0.1.0-py3-none-any.whl
   ```
   The output is `outputs/full/review/portable/`. Pass `--out <dir>` to write a fresh package elsewhere; the
   target must be empty.
3. **Zip and share.** With the share mounted on a Mac:
   ```bash
   ditto -c -k --keepParent /Volumes/VaickusL-nb/EDIT_Interns_2026/users/Matthew_Flowerhill/cytocluster/outputs/full/review/portable ~/Desktop/cytocluster-review.zip
   ```
   Upload the zip to Dartmouth OneDrive and share it only with approved reviewers. Each reviewer should get a
   fresh copy, without a `review.sqlite`.
4. **Merge returned reviews** into the project database. This is safe to repeat; rows already present are skipped.
   Then spread the labels to all cells:
   ```bash
   mkdir -p reviews   # copy review_<initials>.sqlite files here
   sbatch --account=free --cpus-per-task=2 --mem=8G --time=0:30:00 -o logs/cc_merge_%j.out \
     slurm/step.sbatch review-merge reviews/review_LV.sqlite -o run.tag=full -o embed.encoder=uni2h \
     -o embed.fov_um=48 -o embed.name=uni2h_fov48
   sbatch --account=free --cpus-per-task=16 --mem=128G --time=4:00:00 -o logs/cc_prop_%j.out \
     slurm/step.sbatch propagate -o run.tag=full -o embed.encoder=uni2h -o embed.fov_um=48 -o embed.name=uni2h_fov48
   ```

**Reviewing on Discovery instead of a package:** submit `review-serve` with the same `-o` options, run
`squeue -u $USER` to find the node, then from a laptop run
`ssh -N -L 8765:localhost:8765 -J <netid>@discovery8 <netid>@<node>` and open http://127.0.0.1:8765.
