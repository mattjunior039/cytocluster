# Review guide

The review app runs where the slides are, and you reach it from your own computer through an SSH tunnel. Slide IDs in the app are random. Use the in-app notes rather than screenshots.

## Start

```bash
LOGIN_HOST=<login node> bash slurm/review.sh 4     # hours
```

The script prints an `ssh` command. Run it on your own computer, leave it open, and go to http://localhost:8765. Type your initials at the top left. Decisions save as you go, and running the script again picks up where you stopped.

## Tabs

- Slides: a thumbnail with candidate cells, the slide's mix of clusters, and its most unusual cells. Label cells, record an impression and move on.
- Clusters: typical, boundary and outlier cells for each cluster. Propose a label, split a mixed cluster, or mark debris.
- Candidates: rare and high-atypia cells from every slide.
- Label next: the cells whose labels would help the classifier most.
- Map: a UMAP of the cells, coloured by cluster, label, score or scanner. Distances on it are only roughly meaningful.
- Held-out: random cells labelled with no hints, used to measure accuracy and never to train.

## Checking a cluster label

After you propose a label, load a random batch of 30 cells and mark the ones that don't fit. The label is accepted when the lower 95% bound on purity is at least 0.80, which takes about 29 of 30. If the upper bound is below 0.60 the cluster is probably mixed. Otherwise the app asks for another batch.

## Labels for every cell

"Update labels for all cells" trains a simple classifier on your labels and applies it to every cell. Cells outside labelled clusters get a label only when the model is at least 60% sure. "Cells to check" lists the ones it disagrees with you about.

## Problems

| Problem | Fix |
|---|---|
| `job ended` | Read `~/cc_review_logs/review_<job>.out` |
| `Permission denied` on the tunnel | The job has ended. Run `review.sh` again |
| `Address already in use` | Change the local port, for example `-L 8790:localhost:<port>` |
| You can't see other reviewers' labels | They are merged afterwards |
