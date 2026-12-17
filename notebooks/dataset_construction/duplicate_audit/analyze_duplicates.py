"""Audit of exact-duplicate spectra in MassSpecGym.tsv (pluskal-lab/MassSpecGym#56).

Groups spectra whose `mzs` and `intensities` strings are identical, then
classifies every group whose members carry more than one distinct SMILES.

Pair relation between two distinct SMILES of the same peak-identical group,
checked in this order (first match wins):
  same_molecule      RDKit canonical isomeric SMILES are equal (only the string differs)
  stereo_only        same InChIKey first block (connectivity), different stereo/isotopes
  tautomer_only      different InChIKey first block, but equal after RDKit
                     TautomerEnumerator().Canonicalize() -> InChIKey first block
  isomer             same molecular formula, different connectivity
  different_formula  different molecular formula
A group takes the "worst" relation over all its SMILES pairs.

Every table is printed twice: for all spectra, and for spectra with >= 3 peaks
(the filter used in kruvelab/MassSpecGym_Processing, which gives the 1,189 entries
quoted in #56).

Usage: python analyze_duplicates.py MassSpecGym.tsv [out_dir]
"""
import itertools
import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
ORDER = ["same_molecule", "stereo_only", "tautomer_only", "isomer", "different_formula"]

tsv = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else "dup_audit"
os.makedirs(out, exist_ok=True)

df = pd.read_csv(tsv, sep="\t", dtype=str, keep_default_na=False)
print(f"rows {len(df):,}  RDKit {rdBase.rdkitVersion}")

# 1. Rows identical in every column except `identifier` (definition used in #56).
other_cols = [c for c in df.columns if c != "identifier"]
full_dup = df.duplicated(other_cols, keep=False)
print(f"[all columns but identifier] rows with >=1 copy: {full_dup.sum():,} "
      f"in {df[full_dup].groupby(other_cols).ngroups:,} groups")

# 2. Rows whose peaks (mzs + intensities) are identical.
df["peak_key"] = df["mzs"] + "|" + df["intensities"]
gsize = df.groupby("peak_key")["identifier"].transform("size")
pk = df[gsize > 1].copy()
print(f"[identical mzs+intensities] rows with >=1 copy: {len(pk):,} "
      f"in {pk['peak_key'].nunique():,} groups")

n_smi = pk.groupby("peak_key")["smiles"].transform("nunique")
conf = pk[n_smi > 1].copy()
same = pk[n_smi == 1]
print(f"   ... same SMILES: {len(same):,} rows / {same['peak_key'].nunique():,} groups")
print(f"   ... different SMILES: {len(conf):,} rows / {conf['peak_key'].nunique():,} groups")
n_ik = pk.groupby("peak_key")["inchikey"].transform("nunique")
d_ik = pk[n_ik > 1]
print(f"   ... different InChIKey first block: {len(d_ik):,} rows / {d_ik['peak_key'].nunique():,} groups")

# 3. Classify the different-SMILES groups.
te = rdMolStandardize.TautomerEnumerator()
cache = {}


def chem(smi):
    if smi not in cache:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            cache[smi] = None
        else:
            try:
                taut = Chem.MolToInchiKey(te.Canonicalize(m))[:14]
            except Exception:
                taut = None
            cache[smi] = dict(can=Chem.MolToSmiles(m), ik14=Chem.MolToInchiKey(m)[:14], taut=taut,
                              formula=rdMolDescriptors.CalcMolFormula(m))
    return cache[smi]


def relation(a, b):
    ca, cb = chem(a), chem(b)
    if ca is None or cb is None:
        return "unparsable"
    if ca["can"] == cb["can"]:
        return "same_molecule"
    if ca["ik14"] == cb["ik14"]:
        return "stereo_only"
    if ca["taut"] and ca["taut"] == cb["taut"]:
        return "tautomer_only"
    if ca["formula"] == cb["formula"]:
        return "isomer"
    return "different_formula"


rows = []
for key, g in conf.groupby("peak_key", sort=False):
    smis = list(dict.fromkeys(g["smiles"]))
    rels = [relation(a, b) for a, b in itertools.combinations(smis, 2)]
    worst = max(rels, key=lambda r: ORDER.index(r) if r in ORDER else len(ORDER))
    rows.append(dict(
        n_rows=len(g), n_smiles=len(smis), relation=worst,
        n_peaks=g["mzs"].iloc[0].count(",") + 1,
        folds=",".join(sorted(set(g["fold"]))),
        multi_fold=g["fold"].nunique() > 1,
        same_precursor_mz=g["precursor_mz"].nunique() == 1,
        same_adduct=g["adduct"].nunique() == 1,
        same_instrument=g["instrument_type"].nunique() == 1,
        same_ce=g["collision_energy"].nunique() == 1,
        identifiers=";".join(g["identifier"]),
        smiles=";".join(smis),
        formulas=";".join(dict.fromkeys(g["formula"])),
        precursor_mzs=";".join(dict.fromkeys(g["precursor_mz"])),
    ))
cls = pd.DataFrame(rows)
cls.to_csv(f"{out}/conflicting_smiles_groups.tsv", sep="\t", index=False)

def summarize(c):
    return (c.groupby("relation")
            .agg(groups=("n_rows", "size"), rows=("n_rows", "sum"),
                 multi_fold_groups=("multi_fold", "sum"),
                 test_fold_groups=("folds", lambda f: (f.str.contains("test") & f.str.contains(",")).sum()),
                 same_precursor_mz_groups=("same_precursor_mz", "sum"),
                 same_ce_groups=("same_ce", "sum"),
                 median_peaks=("n_peaks", "median"))
            .reindex([r for r in ORDER + ["unparsable"] if r in set(c["relation"])]))


summary = summarize(cls)
summary3 = summarize(cls[cls["n_peaks"] >= 3])
print("\nDifferent-SMILES groups by relation (all spectra):")
print(summary.to_string())
print(f"\nSame, spectra with >= 3 peaks only ({summary3['rows'].sum():,} rows / {summary3['groups'].sum():,} groups):")
print(summary3.to_string())

# 4. Fold leakage: identical spectra split across train/val/test.
pk_folds = pk.groupby("peak_key")["fold"].nunique()
leak_keys = pk_folds[pk_folds > 1].index
leak = pk[pk["peak_key"].isin(leak_keys)]
fold_pairs = Counter(",".join(sorted(set(g["fold"]))) for _, g in leak.groupby("peak_key"))
print(f"\nIdentical-peak groups spanning >1 fold: {len(leak_keys):,} groups, {len(leak):,} rows; "
      f"fold combinations: {dict(fold_pairs)}")
print(f"   of which same SMILES: {(same['peak_key'].isin(leak_keys)).groupby(same['peak_key']).first().sum():,} groups")

# 5. Root cause check on the released data: does CosineGreedy return exactly 1.0
#    for identical spectra? (notebook 3 used `scores_array == 1.0`)
try:
    from matchms import Spectrum
    from matchms.similarity import CosineGreedy

    cg = CosineGreedy()
    exact, close, total = 0, 0, 0
    vals = []
    for key, g in same.groupby("peak_key", sort=False):
        r = g.iloc[0]
        mz = np.array(r["mzs"].split(","), dtype=float)
        it = np.array(r["intensities"].split(","), dtype=float)
        s = Spectrum(mz=mz, intensities=it, metadata={"precursor_mz": float(r["precursor_mz"])})
        sc = cg.pair(s, s)
        v = float(sc["score"]) if hasattr(sc, "dtype") and sc.dtype.names else float(sc[0])
        vals.append(v)
        total += 1
        exact += v == 1.0
        close += bool(np.isclose(v, 1.0))
    print(f"\nCosineGreedy self-score on {total:,} same-SMILES duplicate spectra: "
          f"== 1.0 for {exact:,}, np.isclose(.,1.0) for {close:,}; min {min(vals)!r}")
except Exception as e:  # matchms optional
    print("matchms check skipped:", e)

json.dump({"rows": len(df), "full_dup_rows": int(full_dup.sum()), "peak_dup_rows": len(pk),
           "peak_dup_groups": int(pk["peak_key"].nunique()),
           "diff_smiles_rows": len(conf), "diff_smiles_groups": int(conf["peak_key"].nunique()),
           "by_relation": summary.reset_index().to_dict("records"),
           "by_relation_min3peaks": summary3.reset_index().to_dict("records"),
           "multi_fold_groups": int(len(leak_keys)), "multi_fold_rows": int(len(leak)),
           "fold_combinations": dict(fold_pairs)},
          open(f"{out}/summary.json", "w"), indent=1, default=int)
print(f"\nwrote {out}/conflicting_smiles_groups.tsv and {out}/summary.json")
