#!/usr/bin/env python
"""Write a draft ground-truth file for weekly checks.

The truth for visits and detectors is the weekly's input definition: ECSV
files with ``exposure`` and ``detector`` columns, one per field (the field
name is taken from the file name after its last ``_``, e.g.
``DM-55677_COSMOS.ecsv`` -> ``COSMOS``). The truth for patches is taken
from one weekly judged to be good: each tract, patch and band whose coadd
has data. A patch has data if it has an input with good pixels in
``deep_coadd_input_summary`` and its ``deep_coadd_n_image`` is above 0
somewhere: an input can have good pixels in the patch yet add nothing to
the cell coadd, whatever the number of inputs. Patches with only a
sliver of coverage (nImage above 0 on less than ``--min-coverage`` of the
patch, default 1%) can flip between weeks: they're listed as ``marginal``,
neither expected nor unexpected.
Coadds of empty padding patches are left out, so changes to the padding
don't matter. ``--patch-inputs ''`` takes every ``deep_coadd`` instead.

The weekly's own failures against the input are written in a separate
section, as they describe that run, not the truth: listed visits without a
``visit_summary``, and for the others each listed detector that has no row
in that visit's ``visit_summary``, or a row without a WCS, PSF or
PhotoCalib (or with a NaN ``zeroPoint``), with the reason; and, for
information, patches with good inputs but no ``deep_coadd``. Optionally
(``--detector-dataset``) also listed detectors without a given
per-detector dataset.

Run with the stack set up::

    python make_weekly_truth.py REPO COLLECTION \\
        -i DM-55677_COSMOS.ecsv DM-55677_EDFS.ecsv -o weekly_truth.yaml

Assumes LSSTCam's one-to-one exposure/visit IDs (one snap per visit).
"""

import argparse
import math
import sys
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import pairwise
from pathlib import Path

import numpy as np
import yaml
from astropy.table import Table

from lsst.daf.butler import Butler

VISIT_WHERE = "instrument = instrument_name AND visit IN (visits)"


def read_inputs(paths):
    """Return {visit: field} and {visit: set of detectors} from ECSV files."""
    field_of = {}
    detectors = defaultdict(set)
    for path in paths:
        field = Path(path).stem.rsplit("_", 1)[-1]
        table = Table.read(path, format="ascii.ecsv")
        for exposure, detector in zip(table["exposure"], table["detector"]):
            exposure = int(exposure)
            previous = field_of.setdefault(exposure, field)
            if previous != field:
                sys.exit(f"Exposure {exposure} is in both {previous} and {field}")
            detectors[exposure].add(int(detector))
    return field_of, detectors


def query(butler, dataset_type, collection, where="", bind=None):
    """Find-first query of one dataset type in the weekly's collection."""
    return butler.query_datasets(
        dataset_type,
        collections=collection,
        find_first=True,
        where=where,
        bind=bind or {},
        limit=None,
        explain=False,
    )


def visit_bands(butler, visits, instrument):
    """Return {visit: band} from the registry's visit definitions."""
    data_ids = butler.query_data_ids(
        ["visit", "band"],
        where=VISIT_WHERE,
        bind={"visits": visits, "instrument_name": instrument},
        limit=None,
        explain=False,
    )
    return {int(d["visit"]): d["band"] for d in data_ids}


def detector_problems(catalog, expected):
    """Return {reason: [detectors]} for expected detectors in a visit_summary.

    Reasons: ``no_row``, ``no_wcs``, ``no_psf``, ``no_photocalib`` (none
    attached, or a NaN ``zeroPoint``). A detector can have several.
    """
    rows = {int(record.getId()): record for record in catalog}
    has_zero_point = "zeroPoint" in catalog.schema.getNames()
    problems = defaultdict(list)
    for detector in sorted(expected):
        record = rows.get(detector)
        if record is None:
            problems["no_row"].append(detector)
            continue
        if record.getWcs() is None:
            problems["no_wcs"].append(detector)
        if record.getPsf() is None:
            problems["no_psf"].append(detector)
        no_zero_point = has_zero_point and math.isnan(record["zeroPoint"])
        if record.getPhotoCalib() is None or no_zero_point:
            problems["no_photocalib"].append(detector)
    return dict(problems)


TABLE_COLUMNS = {
    "visitId": None,
    "detectorId": None,
    "ra": "no_wcs",
    "psfSigma": "no_psf",
    "zeroPoint": "no_photocalib",
}


def is_missing(value):
    """True for None, masked or NaN table values."""
    if value is None or np.ma.is_masked(value):
        return True
    try:
        return math.isnan(float(value))
    except (TypeError, ValueError):
        return False


def table_problems(butler, dataset_type, collection, expected):
    """Return {visit: {reason: [detectors]}} from the visit-detector table.

    One row per ``visit_summary`` row; a NaN ``ra``, ``psfSigma`` or
    ``zeroPoint`` stands for a missing WCS, PSF or PhotoCalib.
    """
    refs = list(query(butler, dataset_type, collection))
    if len(refs) != 1:
        sys.exit(f"Expected one {dataset_type} in {collection}, found {len(refs)}")
    table = butler.get(refs[0], parameters={"columns": list(TABLE_COLUMNS)})
    rows = {}
    for row in zip(*(table[c] for c in TABLE_COLUMNS)):
        rows[(int(row[0]), int(row[1]))] = row[2:]
    reasons = [r for r in TABLE_COLUMNS.values() if r]
    result = {}
    for visit, detectors in expected.items():
        problems = defaultdict(list)
        for detector in sorted(detectors):
            values = rows.get((visit, detector))
            if values is None:
                problems["no_row"].append(detector)
                continue
            for reason, value in zip(reasons, values):
                if is_missing(value):
                    problems[reason].append(detector)
        result[visit] = dict(problems)
    return result


COVERAGE_BINS = (0.0, 0.001, 0.01, 0.05, 0.1, 0.5)


def patches_with_data(
    butler, dataset_type, collection, skymap_name, workers, min_coverage=0.0, coverage=None
):
    """Return {(tract, band): set of patches} with data.

    Reads the one coadd-input summary table (a row per patch, band, visit
    and detector, with its number of good pixels ``goodpix``). A patch with
    a good input counts only if the fraction of its ``deep_coadd_n_image``
    pixels above 0 (its coverage) is above 0 and at least ``min_coverage``
    (a patch without an nImage is kept, as it can't be checked). If
    ``coverage`` is a dict, it is filled with {(tract, band, patch):
    (number of good inputs, coverage or None)}. The nImages are read in
    ``workers`` threads, each with its own Butler clone (a Butler must not
    be shared across threads).
    """
    refs = list(query(butler, dataset_type, collection, where="skymap = name", bind={"name": skymap_name}))
    if len(refs) != 1:
        sys.exit(f"Expected one {dataset_type} in {collection}, found {len(refs)}")
    table = butler.get(refs[0], parameters={"columns": ["tract", "patch", "band", "goodpix"]})
    good = np.asarray(table["goodpix"]) > 0
    if len(table) and not good.any():
        print(f"WARNING: goodpix is 0 in every {dataset_type} row; using any row as data.", file=sys.stderr)
        good[:] = True
    n_inputs = Counter(
        (int(tract), str(band), int(patch))
        for tract, patch, band in zip(table["tract"][good], table["patch"][good], table["band"][good])
    )
    to_check = sorted(n_inputs)
    n_image_refs = {}
    for ref in query(
        butler, "deep_coadd_n_image", collection, where="skymap = name", bind={"name": skymap_name}
    ):
        d = ref.dataId
        n_image_refs[(int(d["tract"]), d["band"], int(d["patch"]))] = ref
    if to_check and not n_image_refs:
        print(
            f"WARNING: no deep_coadd_n_image in {collection}; no patch can be checked.",
            file=sys.stderr,
        )
    local = threading.local()

    def covered_fraction(ref):
        if not hasattr(local, "butler"):
            local.butler = butler.clone()
        return float((local.butler.get(ref).array > 0).mean())

    checkable = [k for k in to_check if k in n_image_refs]
    fractions = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(covered_fraction, n_image_refs[k]): k for k in checkable}
        for i, future in enumerate(as_completed(futures), 1):
            fractions[futures[future]] = future.result()
            if i % 100 == 0 or i == len(checkable):
                print(f"  read {i}/{len(checkable)} deep_coadd_n_image", file=sys.stderr)
    empty = {k for k, f in fractions.items() if f == 0}
    sparse = {k for k, f in fractions.items() if 0 < f < min_coverage}
    if coverage is not None:
        coverage.update({k: (n_inputs[k], fractions.get(k)) for k in to_check})
    print(
        f"  patch-bands checked: {len(to_check)}, of which nImage 0: {len(empty)}, "
        f"coverage below {min_coverage:g}: {len(sparse)}, "
        f"no deep_coadd_n_image: {sum(1 for k in to_check if k not in n_image_refs)}",
        file=sys.stderr,
    )
    if fractions:
        edges = [*COVERAGE_BINS, 1.0]
        bins = Counter()
        for f in fractions.values():
            if f == 0:
                bins["0"] += 1
                continue
            for lo, hi in pairwise(edges):
                if lo < f <= hi:
                    bins[f"{lo:g}-{hi:g}"] += 1
                    break
        order = ["0"] + [f"{lo:g}-{hi:g}" for lo, hi in pairwise(edges)]
        print(
            "  nImage coverage (fraction of pixels > 0: patch-bands): "
            + ", ".join(f"{b}: {bins[b]}" for b in order if bins[b]),
            file=sys.stderr,
        )
    if empty:
        counts = Counter(n_inputs[k] for k in empty)
        print(
            "  good inputs of nImage-0 patch-bands (inputs: patch-bands): "
            + ", ".join(f"{n}: {c}" for n, c in sorted(counts.items())),
            file=sys.stderr,
        )
    empty |= sparse
    patches = defaultdict(set)
    for tract, band, patch in n_inputs:
        if (tract, band, patch) not in empty:
            patches[(tract, band)].add(patch)
    return patches


def classify_patches(coverage, coadds, min_coverage):
    """Sort patch-bands with good inputs into expected, marginal and no coadd.

    ``coverage`` is {(tract, band, patch): (good inputs, nImage coverage or
    None)} and ``coadds`` {(tract, band): patches with a deep_coadd}.
    Expected: coverage >= ``min_coverage``, or no nImage but a coadd.
    Marginal: coverage above 0 but below ``min_coverage`` (slivers, which
    can flip between weeks). Coverage 0, or no nImage and no coadd: empty.

    Returns ({(tract, band): expected patches}, {(tract, band): marginal
    patches}, {tract: {band: patches with inputs, not known to be empty,
    but no deep_coadd}}).
    """
    expected = defaultdict(set)
    marginal = defaultdict(set)
    no_coadd = defaultdict(lambda: defaultdict(list))
    for (tract, band, patch), (_, frac) in sorted(coverage.items()):
        has_coadd = patch in coadds.get((tract, band), set())
        if frac is None:
            if has_coadd:
                expected[(tract, band)].add(patch)
            else:
                no_coadd[tract][band].append(patch)
            continue
        if frac == 0:
            continue
        if frac < min_coverage:
            marginal[(tract, band)].add(patch)
        else:
            expected[(tract, band)].add(patch)
        if not has_coadd:
            no_coadd[tract][band].append(patch)
    no_coadd = {t: dict(b) for t, b in no_coadd.items()}
    return dict(expected), dict(marginal), no_coadd


def patch_tree(patches, patches_per_tract=None):
    """Return {tract: {band: 'all' | patches}} from {(tract, band): set}.

    'all' is used only if ``patches_per_tract`` is given.
    """
    tree = defaultdict(dict)
    for (tract, band), p in sorted(patches.items()):
        full = patches_per_tract is not None and len(p) == patches_per_tract
        tree[tract][band] = "all" if full else sorted(p)
    return dict(tree)


def collect_patches(
    butler, collection, skymap_collection, inputs_dataset, workers, min_coverage=0.0, coverage_csv=None
):
    """Return the patch truth.

    See `classify_patches`. With no input summary (``inputs_dataset`` '')
    every ``deep_coadd`` is expected.

    Returns (skymap name, patches_per_tract, {tract: {band: all|list}}
    expected, {tract: {band: list}} marginal, {tract: {band: patches with
    inputs but no deep_coadd}}, number of coadds left out as empty or
    marginal).
    """
    coadds = defaultdict(set)
    skymaps = set()
    for ref in query(butler, "deep_coadd", collection):
        d = ref.dataId
        coadds[(int(d["tract"]), d["band"])].add(int(d["patch"]))
        skymaps.add(d["skymap"])
    if not coadds:
        return None, None, {}, {}, {}, 0
    if len(skymaps) != 1:
        sys.exit(f"deep_coadd found in more than one skymap: {sorted(skymaps)}")
    (skymap_name,) = skymaps
    skymap = butler.get("skyMap", skymap=skymap_name, collections=[skymap_collection, collection])

    if inputs_dataset:
        coverage = {}
        patches_with_data(butler, inputs_dataset, collection, skymap_name, workers, 0.0, coverage)
        expected, marginal, no_coadd = classify_patches(coverage, coadds, min_coverage)
    else:
        coverage = {}
        expected, marginal, no_coadd = dict(coadds), {}, {}
    n_empty = sum(len(p - expected.get(k, set())) for k, p in coadds.items())
    if coverage_csv:
        with open(coverage_csv, "w") as f:
            f.write("tract,band,patch,good_inputs,has_coadd,coverage\n")
            for (tract, band, patch), (n, frac) in sorted(coverage.items()):
                has_coadd = patch in coadds.get((tract, band), set())
                frac_text = "" if frac is None else f"{frac:.6g}"
                f.write(f"{tract},{band},{patch},{n},{int(has_coadd)},{frac_text}\n")
        print(f"  wrote {coverage_csv}", file=sys.stderr)

    sizes = {math.prod(skymap[tract].getNumPatches()) for tract, _ in [*expected, *marginal]}
    if len(sizes) != 1:
        sys.exit(f"Tracts have different numbers of patches: {sorted(sizes)}")
    (patches_per_tract,) = sizes
    return (
        skymap_name,
        patches_per_tract,
        patch_tree(expected, patches_per_tract),
        patch_tree(marginal),
        no_coadd,
        n_empty,
    )


def build_truth(args):
    butler = Butler(args.repo)
    collection = args.collection

    field_of, input_detectors = read_inputs(args.inputs)
    visits = sorted(field_of)
    band_of = visit_bands(butler, visits, args.instrument)
    instrument = args.instrument

    # Name each distinct detector set once (A = most common); visits refer to
    # it by name instead of repeating 180 numbers.
    set_counts = Counter(frozenset(d) for d in input_detectors.values())
    set_names = {dets: chr(ord("A") + i) for i, (dets, _) in enumerate(set_counts.most_common())}
    detector_sets = {name: sorted(dets) for dets, name in set_names.items()}

    truth_visits = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for visit in visits:
        band = band_of.get(visit, "unknown")
        name = set_names[frozenset(input_detectors[visit])]
        truth_visits[field_of[visit]][band][name].append(visit)

    bind = {"visits": visits, "instrument_name": instrument}
    summary_refs = {
        int(ref.dataId["visit"]): ref
        for ref in query(butler, "visit_summary", collection, where=VISIT_WHERE, bind=bind)
    }
    no_summary = [v for v in visits if v not in summary_refs]

    # Per-detector failures: from the one visit-detector table (fast), or by
    # reading every visit's visit_summary (slow, exact).
    if args.detector_table:
        problems_by_visit = table_problems(
            butler, args.detector_table, collection, {v: input_detectors[v] for v in summary_refs}
        )
    else:
        problems_by_visit = {}
        for i, (visit, ref) in enumerate(sorted(summary_refs.items()), 1):
            problems_by_visit[visit] = detector_problems(butler.get(ref), input_detectors[visit])
            if i % 100 == 0 or i == len(summary_refs):
                print(f"  read {i}/{len(summary_refs)} visit_summary tables", file=sys.stderr)
    failed = {v: p for v, p in problems_by_visit.items() if p}

    # Optionally, listed detectors without a given per-detector dataset.
    missing_dataset = {}
    n_detector_datasets = None
    if args.detector_dataset:
        present = defaultdict(set)
        n_detector_datasets = 0
        for ref in query(butler, args.detector_dataset, collection, where=VISIT_WHERE, bind=bind):
            present[int(ref.dataId["visit"])].add(int(ref.dataId["detector"]))
            n_detector_datasets += 1
        if n_detector_datasets == 0:
            print(f"WARNING: no {args.detector_dataset} found in {collection}.", file=sys.stderr)
        for visit in summary_refs:
            missing = sorted(input_detectors[visit] - present[visit])
            if missing:
                missing_dataset[visit] = missing

    skymap_name, patches_per_tract, tracts, marginal, coadds_missing, n_empty = collect_patches(
        butler,
        collection,
        args.skymap_collection,
        args.patch_inputs,
        args.workers,
        args.min_coverage,
        args.coverage_csv,
    )

    truth = {
        "inputs": [Path(p).name for p in args.inputs],
        "patch_source": f"{collection} ({args.patch_inputs or 'deep_coadd'})",
        "min_coverage": args.min_coverage,
        "skymap": skymap_name,
        "patches_per_tract": patches_per_tract,
        "detector_sets": detector_sets,
        "visits": {
            field: {band: dict(sorted(by_set.items())) for band, by_set in sorted(by_band.items())}
            for field, by_band in sorted(truth_visits.items())
        },
        "tracts": tracts,
        "marginal": marginal,
        "source_failures": {
            "collection": collection,
            "visits_without_summary": no_summary,
            "failed_detectors": dict(sorted(failed.items())),
            "inputs_but_no_deep_coadd": coadds_missing,
        },
    }

    if args.detector_dataset:
        truth["source_failures"][f"without_{args.detector_dataset}"] = dict(sorted(missing_dataset.items()))

    n_failed_detectors = len({(v, d) for v, p in failed.items() for ds in p.values() for d in ds})
    by_reason = Counter()
    for p in failed.values():
        for reason, ds in p.items():
            by_reason[reason] += len(ds)
    n_all = sum(1 for t in tracts.values() for p in t.values() if p == "all")
    n_tract_bands = sum(len(t) for t in tracts.values())
    by_field = Counter(field_of.values())
    print(f"input visits: {len(visits)} ({', '.join(f'{f} {n}' for f, n in sorted(by_field.items()))})")
    print(f"input visit-detectors: {sum(len(d) for d in input_detectors.values())}")
    print(f"detector sets: {', '.join(f'{n} {len(d)} detectors' for n, d in detector_sets.items())}")
    print(f"visits without a band in the registry: {sum(1 for v in visits if v not in band_of)}")
    print(f"{collection}:")
    print(f"  visits without visit_summary: {len(no_summary)}")
    print(f"  visits with failed detectors: {len(failed)} ({n_failed_detectors} detectors)")
    for reason in ("no_row", "no_wcs", "no_psf", "no_photocalib"):
        print(f"    {reason}: {by_reason.get(reason, 0)}")
    if args.detector_dataset:
        n_missing = sum(len(d) for d in missing_dataset.values())
        print(f"  {args.detector_dataset} datasets found: {n_detector_datasets}")
        print(f"  listed detectors without {args.detector_dataset}: {n_missing}")
    n_patch_bands = sum(
        patches_per_tract if p == "all" else len(p) for t in tracts.values() for p in t.values()
    )
    n_coadds_missing = sum(len(p) for t in coadds_missing.values() for p in t.values())
    print(f"  tracts: {len(tracts)}; tract-bands: {n_tract_bands}, of which complete ('all'): {n_all}")
    print(f"  patch-bands with data: {n_patch_bands}")
    if args.patch_inputs:
        n_marginal = sum(len(p) for t in marginal.values() for p in t.values())
        print(f"  marginal patch-bands (coverage below {args.min_coverage:g}): {n_marginal}")
        print(f"  deep_coadd left out as empty or marginal: {n_empty}")
        print(f"  patch-bands with good inputs, not known to be empty, but no deep_coadd: {n_coadds_missing}")
    print(f"  patches per tract: {patches_per_tract}")
    return truth


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("repo", help="Butler repository.")
    parser.add_argument("collection", help="The weekly's output collection (chain).")
    parser.add_argument(
        "-i", "--inputs", nargs="+", required=True, help="ECSV files of input exposures and detectors."
    )
    parser.add_argument("-o", "--output", default="weekly_truth.yaml", help="Output YAML file.")
    parser.add_argument("--instrument", default="LSSTCam", help="Instrument of the input exposures.")
    parser.add_argument(
        "--detector-dataset",
        default=None,
        help="Also list detectors without this per-detector dataset (e.g. calibrateImage_metadata).",
    )
    parser.add_argument(
        "--detector-table",
        default="visit_detector_table",
        help="Per-instrument visit-detector table built from visit_summary (fast); "
        "'' to read every visit_summary instead (slow).",
    )
    parser.add_argument(
        "--patch-inputs",
        default="deep_coadd_input_summary",
        help="Coadd-input summary table; a patch counts if it has an input with goodpix > 0. "
        "'' to take every deep_coadd instead.",
    )
    parser.add_argument(
        "-j",
        "--workers",
        type=int,
        default=8,
        help="Threads reading deep_coadd_n_image in parallel (default 8).",
    )
    parser.add_argument(
        "--skymap-collection", default="skymaps", help="Collection holding the skyMap dataset."
    )
    parser.add_argument(
        "--min-coverage",
        type=float,
        default=0.01,
        help="Patch-bands whose fraction of deep_coadd_n_image pixels above 0 is above 0 but "
        "below this are marginal: listed apart, not expected (default 0.01).",
    )
    parser.add_argument(
        "--coverage-csv",
        default=None,
        help="Write each patch-band's good inputs, whether it has a deep_coadd, and its "
        "nImage coverage (blank if it has no deep_coadd_n_image) to this CSV.",
    )
    args = parser.parse_args()

    truth = build_truth(args)
    with open(args.output, "w") as f:
        yaml.safe_dump(truth, f, sort_keys=False, default_flow_style=None, width=110)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
