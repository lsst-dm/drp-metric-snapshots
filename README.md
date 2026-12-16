# drp-metric-snapshots

Reference data for the weekly checks in
[drp-metric-monitor](https://github.com/lsst-dm/drp-metric-monitor), and the
scripts that make it.

A weekly check asks two questions of each weekly processing: which metrics
should it have produced, and for which data IDs? This repo holds the answers,
one set per weekly, so every weekly is checked against its own expectations:

- **Metric snapshots** (planned): the metrics the pipeline produces, taken
  from the pipeline graph of the stack the weekly ran with. They are written
  by a weekly cron job using drp-metric-monitor's `list_pipeline_metrics.py`,
  not by anything in this repo.
- **Truth files**: the visit-detectors and tract-patch-bands a weekly is
  expected to produce metrics for. They are curated by hand with the scripts
  below.

drp-metric-monitor reads this repo from a clone next to its own
(`../drp-metric-snapshots`). Code, thresholds and metric descriptions stay in
drp-metric-monitor; this repo holds only data and the scripts that make the
truth files.

## Layout

```
pipelines/<instrument>/<pipeline>/metrics/<stack_tag>.yaml   metric snapshot (planned)
pipelines/<instrument>/<pipeline>/truth/<tag>.yaml           truth file for one weekly
scripts/                                                     truth-file scripts
```

Each weekly has its own truth file, even when it's an unchanged copy of the
previous one, so the history shows which truth each weekly was checked
against. Git stores identical copies only once.

## Truth files

A truth file, written by `make_weekly_truth.py`, contains:

- **Visit-detectors**: the weekly's input list (the ECSV files that define
  it). Every one is expected; any loss is reported.
- **Tract-patch-bands**, from a weekly judged to be good, in three classes by
  nImage coverage (the fraction of the patch's `deep_coadd_n_image` pixels
  above 0):
  - *expected*: coverage at least `--min-coverage` (default 1%);
  - *marginal*: coverage above 0 but below that. These are slivers, e.g.
    partly vignetted inputs or coverage only in the patch's outer border, and
    their coadds come and go between weeks. They're ignored by the check in
    both directions.
  - *empty*: coverage 0, left out.
- **`source_failures`**: what the weekly the file was made from itself
  failed to produce. This describes that run, not the truth.

### When to make a new one

- **The input list changes.** Make a whole new truth file (below) for the
  first weekly with the new inputs.
- **Same inputs, but a pipeline change alters which patches have coverage.**
  The weekly check reports the new patch-bands as unexpected extras and the
  lost ones as missing. If they're genuine, extend the truth with
  `make_weekly_truth.py --extend` (below) for the following weeklies.

Otherwise each weekly gets a copy of the previous truth file.

## Scripts

All three need the LSST stack and a butler, so run them at USDF.
`make_weekly_truth.py` (except with `--extend`) and `weekly_loss_report.py`
without a truth file read every patch's nImage and take about 35 minutes, so
run them as batch jobs, with `-j` for parallel reads.

### `make_weekly_truth.py`

Writes a draft truth file from a weekly's output collection and its input
ECSV files:

```
python scripts/make_weekly_truth.py REPO COLLECTION \
    -i DM-55677_COSMOS.ecsv DM-55677_EDFS.ecsv -o weekly_truth.yaml -j 16
```

`--coverage-csv` writes each patch-band's inputs and coverage, which is useful
for choosing `--min-coverage`.

**Extending a truth file.** With `--extend`, it starts from an existing truth
file instead of making a new one:

```
python scripts/make_weekly_truth.py REPO COLLECTION \
    -i DM-55677_COSMOS.ecsv DM-55677_EDFS.ecsv \
    --extend pipelines/LSSTCam/DRP/truth/w_2026_48.yaml -o weekly_truth.yaml -j 16
```

- It refuses if the input files' visit-detectors differ from the old
  truth's, as changed inputs need a new truth.
- It checks only the weekly's patch-bands that the old truth doesn't list,
  so it is quick, and adds every one that has a `deep_coadd`, as expected or
  marginal by the old truth's `min_coverage`. Patch-bands that move between
  expected and marginal are left as they are.
- Expected patch-bands with no `deep_coadd` in the weekly are reported but
  kept; `--remove-losses` removes them.
- Everything else is kept from the old truth, including its
  `source_failures`. An `extensions` entry records the old file, the weekly
  and how many patch-bands were added and removed.
- It writes a new file and never overwrites the old one.

### `weekly_loss_report.py`

Writes a Markdown report (`loss_<w_YYYY_WW>.md`) that follows a weekly's
input visit-detectors through raw, `visit_summary`, coadd inputs and
`deep_coadd`, and lists what each stage loses. Losses explained by the coadd's
own visit and warp selections are counted separately from unexplained ones.
Use it to check a draft truth file before committing it: an unexplained loss
means the weekly the truth is made from isn't good, or a cut needs a closer
look.

```
python scripts/weekly_loss_report.py REPO COLLECTION -t weekly_truth.yaml
```

Without `-t` it works from the input files instead (`-i`), which is slow.
It imports `make_weekly_truth.py`, so keep the two scripts together.

### `patch_inner_pixels.py`

For patch-bands that list inputs with good pixels but have no `deep_coadd`,
it counts each input warp's good pixels in the patch's inner region. If every
warp is border only, the patch is empty by design. Inner coverage needs a
closer look. It takes the patch-bands from a truth file's `source_failures`
(`-t`) or from the command line (`-p tract:band:patch ...`).

## Making a truth file, step by step

1. Run `make_weekly_truth.py` on the weekly to base it on.
2. Run `weekly_loss_report.py` with the draft, and `patch_inner_pixels.py` on
   any patch-bands with inputs but no coadd.
3. Review the report, and edit the truth file if needed.
4. Commit it as `pipelines/<instrument>/<pipeline>/truth/<tag>.yaml`. Later
   weeklies get copies of it.

## Development

Run `pre-commit install` once per clone. The hooks run ruff (config in
`ruff.toml`, following the LSST stack) and basic YAML and whitespace checks.
Don't install the hooks in the cron job's clone, which commits generated
files only.
