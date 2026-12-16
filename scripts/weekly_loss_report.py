#!/usr/bin/env python
"""Write a Markdown report of what a weekly loses at each stage.

Follows the weekly's input visit-detectors (stage 1: the ECSV files also
given to ``make_weekly_truth.py``) through four more stages, and counts what
is lost at each, every loss charged to the first stage it shows up at:

2. ``raw``: the input has a raw dataset.
3. ``visit_summary``: the visit has one, and the detector has a row with a
   WCS, PSF and PhotoCalib (from the visit-detector table, as in
   ``make_weekly_truth.py``).
4. ``deep_coadd_input_summary``: the visit-detector is listed as a coadd
   input (4a), and with goodpix > 0 in at least one patch-band (4b). Those
   not listed are split by the coadd's own selections, using the configs
   the weekly ran with (``<label>_config`` datasets): visits the coadd visit
   selection (``selectDeepCoaddVisits``) rejects, detectors the warp's
   selection subtask (``makeDirectWarp.select``) rejects, and the rest,
   which neither explains. Their per-patch overlap tests aren't applied.
5. ``deep_coadd``: one of those patch-bands has data (``deep_coadd_n_image``
   above 0 somewhere) and a ``deep_coadd``.

Then the same for patch-bands: listed, with a good input, with data, with
enough data to be expected (nImage above 0 on at least ``--min-coverage``
of the patch, default 1%), with a ``deep_coadd``. Patch-bands with less
are marginal: slivers that can flip between weeks, so only counted.
Losses are listed with IDs for follow-up, except those the selections
explain, which are only counted; a visit that loses every detector is
given as "No detectors", a tract-band that loses every patch as "No
patches".

With the truth file ``make_weekly_truth.py`` wrote for the same collection
(``--truth``, by default ``weekly_truth_<w_YYYY_WW>.yaml`` if it exists),
the inputs, ``visit_summary`` failures and expected and marginal
patch-bands are taken from it, which skips the slow nImage pass;
otherwise they are worked out here from ``--inputs``.

Needs ``make_weekly_truth.py`` in the same folder. Run with the stack set
up (on a compute node if there's no truth file: the nImage check reads
every patch)::

    python weekly_loss_report.py REPO COLLECTION \\
        [-i DM-55677_COSMOS.ecsv DM-55677_EDFS.ecsv] [-t TRUTH] [-j 16]
"""

import argparse
import datetime
import logging
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml
from make_weekly_truth import (
    VISIT_WHERE,
    classify_patches,
    patches_with_data,
    query,
    read_inputs,
    table_problems,
)

from lsst.daf.butler import Butler

VISIT_COLUMNS = ("visit", "visitId", "visit_id")
DETECTOR_COLUMNS = ("detector", "detectorId", "detector_id", "ccd")
REASONS = ("no_row", "no_wcs", "no_psf", "no_photocalib")
SIZE_BINS = ((1, 1, "1"), (2, 5, "2–5"), (6, 20, "6–20"), (21, 10**9, "> 20"))
FWHM_PER_SIGMA = np.sqrt(8.0 * np.log(2.0))


def column_names(butler, ref):
    """Return the column names of a table dataset without reading it."""
    try:
        return list(butler.get(ref.makeComponentRef("columns")))
    except Exception:
        return list(butler.get(ref).colnames)


def pick(names, candidates, what, dataset_type):
    for name in candidates:
        if name in names:
            return name
    sys.exit(f"No {what} column in {dataset_type}; columns: {', '.join(names)}")


def read_input_summary(butler, dataset_type, collection, skymap_name):
    """Return {(visit, detector): {(tract, band, patch): goodpix > 0}}."""
    refs = list(query(butler, dataset_type, collection, where="skymap = name", bind={"name": skymap_name}))
    if len(refs) != 1:
        sys.exit(f"Expected one {dataset_type} in {collection}, found {len(refs)}")
    names = column_names(butler, refs[0])
    visit_col = pick(names, VISIT_COLUMNS, "visit", dataset_type)
    detector_col = pick(names, DETECTOR_COLUMNS, "detector", dataset_type)
    columns = [visit_col, detector_col, "tract", "patch", "band", "goodpix"]
    table = butler.get(refs[0], parameters={"columns": columns})
    good = np.asarray(table["goodpix"]) > 0
    listed = defaultdict(dict)
    rows = zip(table[visit_col], table[detector_col], table["tract"], table["band"], table["patch"], good)
    for visit, detector, tract, band, patch, g in rows:
        key = (int(tract), str(band), int(patch))
        vd = listed[(int(visit), int(detector))]
        vd[key] = vd.get(key, False) or bool(g)
    return listed


def pct(n, total):
    return f"{100 * n / total:.2f}%" if total else "–"


def by_visit(pairs):
    grouped = defaultdict(set)
    for visit, detector in pairs:
        grouped[visit].add(detector)
    return grouped


def visit_lines(lost, expected):
    """Lines for lost visit-detectors: "No detectors" when a visit lost all."""
    lines = []
    for visit, detectors in sorted(by_visit(lost).items()):
        if detectors >= expected[visit]:
            lines.append(f"- {visit}: No detectors")
        else:
            lines.append(f"- {visit}: detectors {', '.join(map(str, sorted(detectors)))}")
    return lines


def patch_lines(lost, expected):
    """Lines for lost patch-bands: "No patches" when a tract-band lost all."""
    grouped = defaultdict(set)
    for tract, band, patch in lost:
        grouped[(tract, band)].add(patch)
    lines = []
    for (tract, band), patches in sorted(grouped.items()):
        if patches >= expected[(tract, band)]:
            lines.append(f"- tract {tract} {band}: No patches")
        else:
            lines.append(f"- tract {tract} {band}: patches {', '.join(map(str, sorted(patches)))}")
    return lines


def plural(n, word):
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def vd_count(pairs):
    return f"{plural(len(pairs), 'visit-detector')}, {plural(len(by_visit(pairs)), 'visit')}"


def pb_count(keys):
    return f"{plural(len(keys), 'patch-band')}, {plural(len({k[:2] for k in keys}), 'tract-band')}"


def section(lines, title, intro, entries, count):
    lines += [f"#### {title} ({count})", ""] + ([intro, ""] if intro else [])
    lines += entries or ["None."]
    lines.append("")


def load_truth(path, collection):
    """Read a truth file, checking it was made from ``collection``."""
    with open(path) as f:
        truth = yaml.safe_load(f)
    made_from = truth["source_failures"]["collection"]
    if made_from != collection:
        sys.exit(f"{path} was made from {made_from}, not {collection}")
    return truth


def truth_inputs(truth):
    """Return {visit: field} and {visit: detector set} from a truth file."""
    sets = {name: set(dets) for name, dets in truth["detector_sets"].items()}
    field_of, detectors = {}, {}
    for field, by_band in truth["visits"].items():
        for by_set in by_band.values():
            for name, visits in by_set.items():
                for visit in visits:
                    field_of[int(visit)] = field
                    detectors[int(visit)] = sets[name]
    return field_of, detectors


def truth_patches(truth, section="tracts"):
    """Return {(tract, band): set of patches} from a truth file's section.

    ``tracts`` holds the expected patch-bands, ``marginal`` the slivers
    (absent from truth files made before it existed).
    """
    n = truth["patches_per_tract"]
    return {
        (int(tract), band): set(range(n)) if patches == "all" else set(patches)
        for tract, by_band in (truth.get(section) or {}).items()
        for band, patches in by_band.items()
    }


class VisitRows:
    """One visit's rows of the visit-detector table, looking like its
    ``visit_summary``: ``find(detector)`` returns a row that is indexed by
    column name, with ``visit`` and ``detector`` as aliases.
    """

    def __init__(self, visit, rows, columns):
        self.visit = visit
        self.rows = rows
        self.columns = columns

    def find(self, detector):
        return self.rows.get(detector)

    def __iter__(self):
        return iter(self.rows.values())


class Row(dict):
    """A visit-detector table row with the ``visit_summary`` column names."""

    def __missing__(self, key):
        alias = {"visit": "visitId", "detector": "detectorId"}.get(key)
        if alias is None:
            raise KeyError(f"visit-detector table has no column {key!r}")
        return self[alias]


def read_detector_table(butler, dataset_type, collection, visits):
    """Return {visit: VisitRows} from the visit-detector table.

    The table is the concatenation of every ``visit_summary``, so it stands
    in for them; a finite ``ra`` stands for a detector with a WCS.
    """
    refs = list(query(butler, dataset_type, collection))
    if len(refs) != 1:
        sys.exit(f"Expected one {dataset_type} in {collection}, found {len(refs)}")
    table = butler.get(refs[0])
    columns = list(table.colnames)
    wanted = set(visits)
    by_visit_rows = defaultdict(dict)
    visit_ids = np.asarray(table["visitId"], dtype=int)
    values = [column_values(table[c]) for c in columns]
    for i in np.flatnonzero(np.isin(visit_ids, list(wanted))):
        row = Row(zip(columns, (v[i] for v in values)))
        by_visit_rows[int(row["visitId"])][int(row["detectorId"])] = row
    return {v: VisitRows(v, rows, columns) for v, rows in by_visit_rows.items()}


def column_values(column):
    """A table column as a plain list, masked numbers as NaN."""
    if hasattr(column, "filled") and column.dtype.kind in "fiu":
        column = column.astype(float).filled(np.nan)
    return np.asarray(column).tolist()


def has_wcs(row):
    return np.isfinite(float(row["ra"]))


def visit_selection_reason(visit_rows, config):
    """Why the coadd visit selection rejects a visit, or None if it doesn't.

    Mirrors the per-visit cuts of ``BestSeeingSelectVisitsTask.run``: mean
    FWHM over detectors with a WCS, MJD range and ``visitSummaryMinValues``.
    The per-patch overlap test and the ``nVisitsMax`` ranking aren't applied.
    """
    rows = [row for row in visit_rows if has_wcs(row)]
    sigma = np.array([row["psfSigma"] for row in rows], dtype=float)
    scale = np.array([row["pixelScale"] for row in rows], dtype=float)
    with np.errstate(invalid="ignore"):
        fwhm = np.nanmean(sigma * scale) * FWHM_PER_SIGMA if rows else np.nan
    if config.maxPsfFwhm and fwhm > config.maxPsfFwhm:
        return f'FWHM {fwhm:.2f}" > {config.maxPsfFwhm}'
    if config.minPsfFwhm and fwhm < config.minPsfFwhm:
        return f'FWHM {fwhm:.2f}" < {config.minPsfFwhm}'
    if config.minMJD or config.maxMJD:
        # visitInfo's date is the exposure midpoint, the same for every row.
        mjd = float(next(iter(visit_rows))["expMidptMJD"])
        if config.minMJD and mjd < config.minMJD:
            return f"MJD {mjd:.2f} < {config.minMJD}"
        if config.maxMJD and mjd > config.maxMJD:
            return f"MJD {mjd:.2f} > {config.maxMJD}"
    for column, minimum in (config.visitSummaryMinValues or {}).items():
        values = np.array([row[column] for row in rows], dtype=float)
        with np.errstate(invalid="ignore"):
            mean = np.nanmean(values) if rows else np.nan
        if mean < minimum:
            return f"mean {column} {mean:.3f} < {minimum}"
    return None


class _Messages(logging.Handler):
    """Keeps the messages a task logs, to give its reasons."""

    def __init__(self):
        super().__init__(logging.DEBUG)
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def warp_rejections(select_task, catalogs, candidates):
    """Return {(visit, detector): reason} for detectors warp selection drops.

    Runs the warp's own selection subtask (``isValid``, the PSF cuts of
    ``PsfWcsSelectImagesTask``) on each candidate's visit-detector table row;
    the reason is the task's own log message. Its WCS overlap test is per
    patch and isn't applied here.
    """
    logger = logging.getLogger(select_task.log.name)
    handler = _Messages()
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    rejected = {}
    try:
        for visit, detector in sorted(candidates):
            handler.messages.clear()
            if not select_task.isValid(catalogs[visit], detector):
                text = handler.messages[-1] if handler.messages else "rejected"
                rejected[(visit, detector)] = text.split(" because ", 1)[-1]
    finally:
        logger.removeHandler(handler)
    return rejected


def stored_config(butler, label, collection):
    """The config a task of the weekly ran with (``<label>_config``)."""
    try:
        return butler.get(f"{label}_config", collections=collection)
    except Exception as err:
        sys.exit(f"Can't read {label}_config from {collection}: {err}")


def build_report(args):
    butler = Butler(args.repo)
    collection = args.collection
    instrument = args.instrument

    truth = load_truth(args.truth, collection) if args.truth else None
    if truth:
        field_of, input_detectors = truth_inputs(truth)
        input_names = truth["inputs"]
    else:
        field_of, input_detectors = read_inputs(args.inputs)
        input_names = [Path(p).name for p in args.inputs]
    visits = sorted(field_of)
    expected = {v: set(d) for v, d in input_detectors.items()}
    stage0 = {(v, d) for v, ds in expected.items() for d in ds}

    # 1. raw (exposure IDs are visit IDs for LSSTCam).
    raw_collection = args.raw_collection or [collection]
    present = set()
    for ref in query(
        butler,
        "raw",
        raw_collection,
        where="instrument = instrument_name AND exposure IN (visits)",
        bind={"visits": visits, "instrument_name": instrument},
    ):
        present.add((int(ref.dataId["exposure"]), int(ref.dataId["detector"])))
    stage1 = stage0 & present
    lost1 = stage0 - stage1
    print(f"raw: {len(stage1)}/{len(stage0)}", file=sys.stderr)

    # 2. visit_summary.
    remaining1 = by_visit(stage1)
    if truth:
        failures = truth["source_failures"]
        no_summary = sorted(v for v in failures["visits_without_summary"] if v in remaining1)
        problems = failures["failed_detectors"]
    else:
        bind = {"visits": visits, "instrument_name": instrument}
        summary_visits = {
            int(ref.dataId["visit"])
            for ref in query(butler, "visit_summary", collection, where=VISIT_WHERE, bind=bind)
        }
        no_summary = sorted(v for v in remaining1 if v not in summary_visits)
        problems = table_problems(
            butler,
            args.detector_table,
            collection,
            {v: remaining1[v] for v in remaining1 if v in summary_visits},
        )
    reasons_of = defaultdict(list)
    for visit, by_reason in problems.items():
        for reason, detectors in by_reason.items():
            for detector in detectors:
                if (int(visit), int(detector)) in stage1:
                    reasons_of[(int(visit), int(detector))].append(reason)
    lost2 = {(v, d) for v in no_summary for d in remaining1[v]} | set(reasons_of)
    stage2 = stage1 - lost2
    print(f"visit_summary: {len(stage2)}", file=sys.stderr)

    # 3. deep_coadd_input_summary.
    coadd_refs = list(query(butler, "deep_coadd", collection))
    skymaps = {ref.dataId["skymap"] for ref in coadd_refs}
    if len(skymaps) != 1:
        sys.exit(f"Expected deep_coadd in one skymap, found {sorted(skymaps)}")
    (skymap_name,) = skymaps
    coadds = {(int(r.dataId["tract"]), r.dataId["band"], int(r.dataId["patch"])) for r in coadd_refs}
    listed = read_input_summary(butler, args.patch_inputs, collection, skymap_name)
    stage3a = {vd for vd in stage2 if vd in listed}
    stage3 = {vd for vd in stage3a if any(listed[vd].values())}
    lost3_unlisted = stage2 - stage3a
    lost3_nogood = stage3a - stage3
    print(f"input summary: {len(stage3a)} listed, {len(stage3)} with goodpix > 0", file=sys.stderr)

    # 4a, split: the coadd's own selections, from the weekly's stored configs.
    visit_config = stored_config(butler, args.visit_selection_label, collection)
    warp_config = stored_config(butler, args.warp_label, collection)
    if visit_config.nVisitsMax >= 0:
        print(
            f"WARNING: {args.visit_selection_label} keeps only the best {visit_config.nVisitsMax} "
            "visits per patch; that ranking isn't applied here.",
            file=sys.stderr,
        )
    catalogs = read_detector_table(butler, args.detector_table, collection, by_visit(stage2))
    visit_reason = {}
    for visit in by_visit(stage2):
        reason = visit_selection_reason(catalogs[visit], visit_config)
        if reason:
            visit_reason[visit] = reason
    warp_reason = {}
    if warp_config.doSelectPreWarp:
        select_task = warp_config.select.apply()
        warp_reason = warp_rejections(
            select_task, catalogs, {vd for vd in stage2 if vd[0] not in visit_reason}
        )
    lost3_deselected = {vd for vd in lost3_unlisted if vd[0] in visit_reason}
    lost3_warp = {vd for vd in lost3_unlisted - lost3_deselected if vd in warp_reason}
    lost3_unexplained = lost3_unlisted - lost3_deselected - lost3_warp
    listed_but_cut = {vd for vd in stage3a if vd[0] in visit_reason or vd in warp_reason}
    print(
        f"not listed: {len(lost3_deselected)} deselected visit-detectors, "
        f"{len(lost3_warp)} rejected at warping, {len(lost3_unexplained)} unexplained; "
        f"listed though cut: {len(listed_but_cut)}",
        file=sys.stderr,
    )

    # 4. deep_coadd, via patch-bands with data.
    if truth:
        if truth["skymap"] != skymap_name:
            sys.exit(f"Truth file is for skymap {truth['skymap']}, deep_coadd for {skymap_name}")
        expected_by_tb = truth_patches(truth)
        marginal_by_tb = truth_patches(truth, "marginal")
        min_coverage = truth.get("min_coverage", 0.0)
    else:
        coverage = {}
        patches_with_data(butler, args.patch_inputs, collection, skymap_name, args.workers, 0.0, coverage)
        coadds_by_tb = defaultdict(set)
        for t, b, p in coadds:
            coadds_by_tb[(t, b)].add(p)
        expected_by_tb, marginal_by_tb, _ = classify_patches(coverage, coadds_by_tb, args.min_coverage)
        min_coverage = args.min_coverage
    expected_pb = {(t, b, p) for (t, b), ps in expected_by_tb.items() for p in ps}
    marginal = {(t, b, p) for (t, b), ps in marginal_by_tb.items() for p in ps}
    with_data = expected_pb | marginal
    done = with_data & coadds
    stage4, lost4_nocoadd, lost4_marginal, lost4_empty = set(), set(), set(), set()
    for vd in stage3:
        good = {k for k, g in listed[vd].items() if g}
        if good & done:
            stage4.add(vd)
        elif good & expected_pb:
            lost4_nocoadd.add(vd)
        elif good & marginal:
            lost4_marginal.add(vd)
        else:
            lost4_empty.add(vd)

    # Patch-bands.
    pb_listed = {k for patches in listed.values() for k in patches}
    pb_good = {k for patches in listed.values() for k, g in patches.items() if g}
    pb_empty = pb_good - with_data
    pb_nocoadd = expected_pb - coadds
    coadd_marginal = coadds & marginal
    coadd_empty = coadds & (pb_listed - with_data)
    coadd_unlisted = coadds - pb_listed
    tb_good = defaultdict(set)
    for t, b, p in pb_good:
        tb_good[(t, b)].add(p)

    return {
        "collection": collection,
        "raw_collection": raw_collection,
        "inputs": input_names,
        "truth": args.truth if truth else None,
        "expected": expected,
        "fields": Counter(field_of.values()),
        "stages": [stage0, stage1, stage2, stage3a, stage3, stage4],
        "lost1": lost1,
        "no_summary": no_summary,
        "remaining1": remaining1,
        "reasons_of": reasons_of,
        "lost3_unlisted": lost3_unlisted,
        "lost3_deselected": lost3_deselected,
        "lost3_warp": lost3_warp,
        "lost3_unexplained": lost3_unexplained,
        "listed_but_cut": listed_but_cut,
        "visit_reason": visit_reason,
        "warp_reason": warp_reason,
        "visit_label": args.visit_selection_label,
        "warp_label": args.warp_label,
        "visit_config": visit_config,
        "warp_select": warp_config.select if warp_config.doSelectPreWarp else None,
        "lost3_nogood": lost3_nogood,
        "lost4_nocoadd": lost4_nocoadd,
        "lost4_marginal": lost4_marginal,
        "lost4_empty": lost4_empty,
        "pb": [pb_listed, pb_good, with_data, expected_pb, expected_pb & coadds],
        "pb_empty": pb_empty,
        "pb_nocoadd": pb_nocoadd,
        "min_coverage": min_coverage,
        "coadd_marginal": coadd_marginal,
        "coadd_empty": coadd_empty,
        "coadd_unlisted": coadd_unlisted,
        "tb_good": tb_good,
        "tb_expected": {k: set(v) for k, v in expected_by_tb.items()},
        "skymap": skymap_name,
        "patch_inputs": args.patch_inputs,
        "detector_table": args.detector_table,
    }


def cut_label(reason):
    """A visit-selection reason without the visit's own value."""
    return re.sub(r' -?[\d.]+"? ([<>]) ', r" \1 ", reason)


def short_reason(text):
    """A log reason without its numbers, for counting."""
    return text.split(":", 1)[0].rstrip(".")


def selection_summary(r):
    """One line giving the cuts applied, as configured in the weekly."""
    c = r["visit_config"]
    cuts = [f'FWHM ≤ {c.maxPsfFwhm}"' if c.maxPsfFwhm else None]
    cuts += [f'FWHM ≥ {c.minPsfFwhm}"' if c.minPsfFwhm else None]
    cuts += [f"MJD ≥ {c.minMJD}" if c.minMJD else None, f"MJD ≤ {c.maxMJD}" if c.maxMJD else None]
    cuts += [f"mean {k} ≥ {v}" for k, v in (c.visitSummaryMinValues or {}).items()]
    text = f"Visit cuts (`{r['visit_label']}`): {', '.join(x for x in cuts if x) or 'none'}"
    if c.nVisitsMax >= 0:
        text += f"; best {c.nVisitsMax} per patch (not applied here)"
    w = r["warp_select"]
    if w is None:
        return text + f". Warp selection (`{r['warp_label']}`): off."
    names = (
        "maxEllipResidual",
        "maxSizeScatter",
        "maxScaledSizeScatter",
        "maxPsfTraceRadiusDelta",
        "maxPsfApFluxDelta",
        "maxPsfApCorrSigmaScaledDelta",
        "maxPsfFwhm",
    )
    warp = [f"{n} {getattr(w, n)}" for n in names if getattr(w, n, None) is not None]
    for n in ("minNPsfStarPerBand", "maxStarEPerBand", "maxStarUnNormalizedEPerBand"):
        value = getattr(w, n, None)
        if value:
            warp.append(f"{n} {dict(value)}")
    return text + f". Detector cuts (`{r['warp_label']}`): {', '.join(warp)}."


def stage2_details(r):
    """Whole visits lost and partial losses, with reasons and size bins."""
    remaining1 = r["remaining1"]
    reasons_of = r["reasons_of"]
    lines = []
    failed_by_visit = by_visit(reasons_of)
    whole_failed = sorted(v for v, ds in failed_by_visit.items() if ds >= remaining1[v])
    partial = {v: ds for v, ds in failed_by_visit.items() if v not in whole_failed}

    whole = [f"- {v}: No detectors (no visit_summary)" for v in r["no_summary"]]
    whole += [f"- {v}: No detectors (every detector failed)" for v in whole_failed]
    section(
        lines,
        "Whole visits lost",
        "No `visit_summary`, or every detector that had a raw failed.",
        whole,
        plural(len(whole), "visit"),
    )

    reason_counts = Counter(reason for rs in reasons_of.values() for reason in rs)
    lines += [
        (
            f"#### Visits losing some detectors ({plural(len(partial), 'visit')}, "
            f"{plural(sum(len(ds) for ds in partial.values()), 'visit-detector')})"
        ),
        "",
        (
            "Detectors without a row in `visit_summary`, or with a row lacking a WCS, "
            "PSF or PhotoCalib. A detector can have several reasons; counts below are "
            "over all failed detectors, whole visits included."
        ),
        "",
        "| Reason | Visit-detectors |",
        "|---|---:|",
    ]
    lines += [f"| {reason} | {reason_counts.get(reason, 0):,} |" for reason in REASONS]
    lines += ["", "| Detectors lost in the visit | Visits |", "|---|---:|"]
    for low, high, label in SIZE_BINS:
        n = sum(1 for ds in partial.values() if low <= len(ds) <= high)
        lines.append(f"| {label} | {n:,} |")
    lines.append("")
    for visit, detectors in sorted(partial.items()):
        groups = defaultdict(list)
        for d in sorted(detectors):
            groups[", ".join(reasons_of[(visit, d)])].append(d)
        parts = [f"{why}: {', '.join(map(str, ds))}" for why, ds in sorted(groups.items())]
        lines.append(f"- {visit}: {'; '.join(parts)}")
    if not partial:
        lines.append("None.")
    lines.append("")
    return lines


def render(r):
    s0, _, s2, _, s3, _ = r["stages"]
    n0 = len(s0)
    visits_of = [len(by_visit(s)) for s in r["stages"]]
    fields = ", ".join(f"{f} {n}" for f, n in sorted(r["fields"].items()))
    today = datetime.date.today().isoformat()
    lines = [
        f"# What `{r['collection']}` loses at each stage",
        "",
        (
            f"Inputs: {', '.join(r['inputs'])} ({len(r['expected'])} visits: {fields}). "
            f"Skymap `{r['skymap']}`. Written {today} by `weekly_loss_report.py`"
            + (
                f", with inputs, `visit_summary` failures and expected and marginal patch-bands "
                f"from `{r['truth']}`."
                if r["truth"]
                else "."
            )
        ),
        "",
        "## Visit-detectors",
        "",
        "Each loss is counted at the first stage it shows up at. Percentages are of the inputs.",
        "",
        "| Stage | Visit-detectors | % of inputs | Lost here | Visits with any |",
        "|---|---:|---:|---:|---:|",
    ]
    labels = [
        "1. Listed as inputs (ECSV)",
        "2. Have a `raw`",
        "3. Usable in `visit_summary`",
        "4a. Listed in `" + r["patch_inputs"] + "`",
        "4b. … with goodpix > 0 somewhere",
        "5. In a patch-band with data and a `deep_coadd`",
    ]
    previous = None
    for label, stage, n_visits in zip(labels, r["stages"], visits_of):
        lost = "–" if previous is None else f"{previous - len(stage):,}"
        lines.append(f"| {label} | {len(stage):,} | {pct(len(stage), n0)} | {lost} | {n_visits:,} |")
        previous = len(stage)

    lines += [
        "",
        f"Of the {len(r['lost3_unlisted']):,} visit-detectors lost at 4a:",
        "",
        "| Why | Visit-detectors | Visits |",
        "|---|---:|---:|",
    ]
    for why, key in (
        (f"Visit deselected for the coadd (`{r['visit_label']}`)", "lost3_deselected"),
        (f"Detector rejected when warping (`{r['warp_label']}`)", "lost3_warp"),
        ("Passed both, never listed", "lost3_unexplained"),
    ):
        lines.append(f"| {why} | {len(r[key]):,} | {len(by_visit(r[key])):,} |")
    lines += ["", selection_summary(r)]

    pb_listed, pb_good, with_data, expected_pb, done = r["pb"]
    min_cov = f"{r['min_coverage']:.0%}" if r["min_coverage"] >= 0.01 else f"{r['min_coverage']:g}"
    lines += [
        "",
        "## Patch-bands",
        "",
        "| Stage | Patch-bands | Lost here |",
        "|---|---:|---:|",
        f"| Listed in `{r['patch_inputs']}` | {len(pb_listed):,} | – |",
        f"| … with an input with goodpix > 0 | {len(pb_good):,} | {len(pb_listed) - len(pb_good):,} |",
        (
            f"| … with data (`deep_coadd_n_image` > 0 somewhere) | {len(with_data):,} | "
            f"{len(pb_good) - len(with_data):,} |"
        ),
        (
            f"| … on at least {min_cov} of the patch (expected) | {len(expected_pb):,} | "
            f"{len(with_data) - len(expected_pb):,} marginal |"
        ),
        f"| … and a `deep_coadd` | {len(done):,} | {len(expected_pb) - len(done):,} |",
        "",
        (
            f"Also: {len(r['coadd_marginal']):,} `deep_coadd`s for marginal patch-bands, "
            f"{len(r['coadd_empty']):,} for patch-bands without data, and "
            f"{len(r['coadd_unlisted']):,} for patch-bands not listed at all."
        ),
        "",
        "## Caveats",
        "",
        (
            "- Stage 3 uses the visit-detector table "
            f"(`{r['detector_table']}`): a NaN `ra`, `psfSigma` or `zeroPoint` stands for "
            "a missing WCS, PSF or PhotoCalib."
        ),
        (
            "- Stages 4–5 trust the coadd inputs to say which visit-detectors went into a "
            "patch; they can list inputs that add nothing (goodpix > 0, nImage 0). A "
            "visit-detector counts as reaching stage 5 if any of its patch-bands has data, "
            "not that it contributed to it."
        ),
        (
            f"- Marginal patch-bands (nImage > 0 on less than {min_cov} of the patch) are "
            "slivers: whether they get a `deep_coadd` can flip between weeks, so they're only "
            "counted. Their pixels are often at the edge of the focal plane (partly "
            "vignetted) or only in the patch's outer border."
        ),
        (
            "- Visit-detectors that only overlap tracts that weren't coadded show up as "
            "lost at stage 4a; this report doesn't tell them apart."
        ),
        "",
        "## Losses, for follow-up",
        "",
        (
            'A visit that lost every detector it still had is given as "No detectors"; '
            'a tract-band that lost every patch as "No patches".'
        ),
        "",
        "### Stage 2: no `raw`",
        "",
    ]
    section(
        lines,
        "Visit-detectors without a raw",
        "",
        visit_lines(r["lost1"], r["expected"]),
        vd_count(r["lost1"]),
    )
    lines += ["### Stage 3: `visit_summary`", ""]
    lines += stage2_details(r)
    lines += [f"### Stage 4: `{r['patch_inputs']}`", ""]
    deselected = by_visit(r["lost3_deselected"])
    visit_cuts = defaultdict(lambda: [0, 0])
    for visit, detectors in deselected.items():
        counts = visit_cuts[cut_label(r["visit_reason"][visit])]
        counts[0] += 1
        counts[1] += len(detectors)
    lines += [
        f"#### Visits deselected for the coadd ({vd_count(r['lost3_deselected'])})",
        "",
        f"Fail a per-visit cut of `{r['visit_label']}`, as configured in the weekly. Counted, not listed.",
        "",
        "| Cut failed | Visits | Visit-detectors |",
        "|---|---:|---:|",
    ]
    for cut, (n_visits, n_vd) in sorted(visit_cuts.items(), key=lambda item: -item[1][1]):
        lines.append(f"| {cut} | {n_visits:,} | {n_vd:,} |")
    lines.append("")
    warp = r["lost3_warp"]
    warp_counts = defaultdict(set)
    for vd in warp:
        warp_counts[short_reason(r["warp_reason"][vd])].add(vd)
    lines += [
        f"#### Detectors rejected when warping ({vd_count(warp)})",
        "",
        (
            f"Fail a PSF cut of the `{r['warp_label']}` selection subtask, as configured in the "
            "weekly. Reasons are the task's own log messages. Counted, not listed."
        ),
        "",
        "| Reason | Visits | Visit-detectors |",
        "|---|---:|---:|",
    ]
    for why, vds in sorted(warp_counts.items(), key=lambda item: -len(item[1])):
        lines.append(f"| {why} | {len(by_visit(vds)):,} | {len(vds):,} |")
    lines.append("")
    expected_at_4 = by_visit(s2)
    section(
        lines,
        "Passed both selections, never listed",
        "Not explained by the selections. Includes detectors that only overlap patches or tracts "
        "that weren't coadded (the selections' overlap tests aren't applied here).",
        visit_lines(r["lost3_unexplained"], expected_at_4),
        vd_count(r["lost3_unexplained"]),
    )
    section(
        lines,
        "Listed, though a selection cuts it",
        "A consistency check: should be empty. If not, the cuts here don't match what ran.",
        visit_lines(r["listed_but_cut"], expected_at_4),
        vd_count(r["listed_but_cut"]),
    )
    section(
        lines,
        "Listed, but goodpix 0 everywhere",
        "",
        visit_lines(r["lost3_nogood"], by_visit(s2)),
        vd_count(r["lost3_nogood"]),
    )
    lines += ["### Stage 5: `deep_coadd`", ""]
    section(
        lines,
        "Only in patch-bands without data",
        "Every patch-band it is a good input to has nImage 0 everywhere.",
        visit_lines(r["lost4_empty"], by_visit(s3)),
        vd_count(r["lost4_empty"]),
    )
    section(
        lines,
        "Only in expected patch-bands without a `deep_coadd`",
        "",
        visit_lines(r["lost4_nocoadd"], by_visit(s3)),
        vd_count(r["lost4_nocoadd"]),
    )
    lines += [
        f"#### Only in marginal patch-bands without a `deep_coadd` ({vd_count(r['lost4_marginal'])})",
        "",
        "Slivers; not listed.",
        "",
    ]
    lines += ["### Patch-bands", ""]
    section(
        lines,
        "With a good input but no data",
        "nImage 0 everywhere: mostly empty padding. Per tract and band.",
        patch_lines(r["pb_empty"], r["tb_good"]),
        pb_count(r["pb_empty"]),
    )
    section(
        lines,
        "Expected but no `deep_coadd`",
        f"nImage > 0 on at least {min_cov} of the patch, yet no `deep_coadd`: a skip or a failure.",
        patch_lines(r["pb_nocoadd"], r["tb_expected"]),
        pb_count(r["pb_nocoadd"]),
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("repo", help="Butler repository.")
    parser.add_argument("collection", help="The weekly's output collection (chain).")
    parser.add_argument(
        "-i",
        "--inputs",
        nargs="+",
        help="ECSV files of input exposures and detectors (without a truth file).",
    )
    parser.add_argument(
        "-t",
        "--truth",
        default=None,
        help="Truth file from make_weekly_truth.py for this collection (default "
        "weekly_truth_<w_YYYY_WW>.yaml if it exists; '' not to use one).",
    )
    parser.add_argument(
        "-o", "--output", default=None, help="Output Markdown file (default loss_<w_YYYY_WW>.md)."
    )
    parser.add_argument("--instrument", default="LSSTCam", help="Instrument of the input exposures.")
    parser.add_argument(
        "--raw-collection",
        nargs="+",
        default=None,
        help="Collections to find raws in, searched in order (default: the weekly's).",
    )
    parser.add_argument(
        "--detector-table",
        default="visit_detector_table",
        help="Per-instrument visit-detector table built from visit_summary.",
    )
    parser.add_argument(
        "--patch-inputs", default="deep_coadd_input_summary", help="Coadd-input summary table."
    )
    parser.add_argument(
        "--visit-selection-label",
        default="selectDeepCoaddVisits",
        help="Task label of the coadd visit selection (its stored config is read).",
    )
    parser.add_argument(
        "--warp-label",
        default="makeDirectWarp",
        help="Task label of the warp maker, whose select subtask drops detectors.",
    )
    parser.add_argument(
        "-j",
        "--workers",
        type=int,
        default=8,
        help="Threads reading deep_coadd_n_image (default 8).",
    )
    parser.add_argument(
        "--min-coverage",
        type=float,
        default=0.01,
        help="Without a truth file: patch-bands with nImage > 0 on less than this fraction of "
        "the patch are marginal (default 0.01). With one, its own value is used.",
    )
    args = parser.parse_args()

    match = re.search(r"w_\d{4}_\d{2}", args.collection)
    tag = match.group(0) if match else "weekly"
    if args.truth is None:
        default = Path(f"weekly_truth_{tag}.yaml")
        args.truth = str(default) if default.exists() else ""
        if args.truth:
            print(f"Using truth file {args.truth}", file=sys.stderr)
    if not args.truth and not args.inputs:
        parser.error("give --inputs, or a truth file with --truth")
    output = args.output or f"loss_{tag}.md"
    report = render(build_report(args))
    Path(output).write_text(report + "\n")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
