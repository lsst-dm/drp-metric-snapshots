#!/usr/bin/env python
"""Count each input warp's good pixels in a patch's inner region.

For patch-bands that list inputs with goodpix > 0 in
``deep_coadd_input_summary`` but have no ``deep_coadd``: if every warp has
good pixels only in the patch's outer border (inner = 0), the patch is
empty by design; good pixels in the inner region mean a real failure.

Patch-bands come from ``-p tract:band:patch ...`` or from a truth file's
``source_failures`` list of patches with inputs but no coadd (``-t``).
"""

import argparse
import sys

import numpy as np
import yaml

from lsst.daf.butler import Butler, MissingDatasetTypeError


def targets_from_truth(path):
    """Return [(tract, band, patch)] from a truth file's no-coadd list."""
    with open(path) as f:
        truth = yaml.safe_load(f)
    failures = truth["source_failures"]
    missing = failures.get("inputs_but_no_deep_coadd", failures.get("patches_without_deep_coadd", {}))
    return [(int(t), b, int(p)) for t, bands in missing.items() for b, ps in bands.items() for p in ps]


def parse_target(text):
    tract, band, patch = text.split(":")
    return int(tract), band, int(patch)


def good_pixels(masked_image):
    """Return the number of finite pixels without NO_DATA."""
    nodata = masked_image.mask.getPlaneBitMask("NO_DATA")
    good = ((masked_image.mask.array & nodata) == 0) & np.isfinite(masked_image.image.array)
    return int(good.sum())


def input_visits(butler, dataset_type, skymap_name):
    """Return {(tract, band, patch): set of visits with goodpix > 0}."""
    refs = butler.query_datasets(dataset_type, where=f"skymap = '{skymap_name}'", explain=False)
    if len(refs) != 1:
        sys.exit(f"Expected one {dataset_type}, found {len(refs)}")
    columns = butler.get(refs[0].makeComponentRef("columns"))
    vcol = "visit" if "visit" in columns else "visitId"
    table = butler.get(refs[0], parameters={"columns": ["tract", "patch", "band", vcol, "goodpix"]})
    good = np.asarray(table["goodpix"]) > 0
    visits = {}
    for tract, band, patch, visit in zip(
        table["tract"][good], table["band"][good], table["patch"][good], table[vcol][good]
    ):
        visits.setdefault((int(tract), str(band), int(patch)), set()).add(int(visit))
    return visits


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("repo")
    parser.add_argument("collection")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("-p", "--patches", nargs="+", type=parse_target, help="tract:band:patch ...")
    group.add_argument("-t", "--truth", help="Truth YAML; uses its patches with inputs but no coadd.")
    parser.add_argument("--warp", default="direct_warp", help="Warp dataset type (default direct_warp).")
    parser.add_argument("--skymap", default="lsst_cells_v2")
    parser.add_argument("--skymap-collection", default="skymaps")
    parser.add_argument("--patch-inputs", default="deep_coadd_input_summary")
    args = parser.parse_args()

    targets = args.patches or targets_from_truth(args.truth)
    butler = Butler(args.repo, collections=args.collection)
    try:
        butler.get_dataset_type(args.warp)
    except MissingDatasetTypeError:
        names = sorted(t.name for t in butler.registry.queryDatasetTypes("*warp*"))
        sys.exit(f"No dataset type {args.warp}; candidates: {', '.join(names)}")
    skymap = butler.get("skyMap", skymap=args.skymap, collections=[args.skymap_collection, args.collection])
    inputs = input_visits(butler, args.patch_inputs, args.skymap)

    for tract, band, patch in targets:
        visits = inputs.get((tract, band, patch), set())
        where = f"skymap = '{args.skymap}' AND tract = {tract} AND patch = {patch} AND band = '{band}'"
        warps = {
            int(ref.dataId["visit"]): ref
            for ref in butler.query_datasets(args.warp, where=where, explain=False, limit=None)
        }
        inner = skymap[tract].getPatchInfo(patch).getInnerBBox()
        total_inner = total_outer = 0
        lines = []
        for visit in sorted(visits | warps.keys()):
            if visit not in warps:
                lines.append(f"  {visit}: no warp")
                continue
            warp = butler.get(warps[visit])
            box = inner.clippedTo(warp.getBBox())
            n_inner = 0 if box.isEmpty() else good_pixels(warp.maskedImage[box])
            n_outer = good_pixels(warp.maskedImage)
            total_inner += n_inner
            total_outer += n_outer
            tag = "" if visit in visits else "  (not listed as input)"
            lines.append(f"  {visit}: inner {n_inner:,}  outer {n_outer:,}{tag}")
        verdict = "no warps" if not warps else "border only" if total_inner == 0 else "INNER COVERAGE"
        print(
            f"{tract} {band} {patch}: {len(visits)} input visits, {len(warps)} warps, "
            f"inner {total_inner:,}, outer {total_outer:,} -> {verdict}"
        )
        print("\n".join(lines))


if __name__ == "__main__":
    main()
