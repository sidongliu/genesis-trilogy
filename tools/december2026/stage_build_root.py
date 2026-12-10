#!/usr/bin/env python3
"""Stage the December 2026 build root from a public checkout of sidongliu/genesis-trilogy.

The December build scripts expect the release-candidate layout:
  <root>/Sources/<ID>/...                       (scientific sources; in the repo they live in papers/<ID>/)
  <root>/Historical_Collection_Sources/collections/<C>/...   (October collection templates)
  <root>/Title_Concept_DOI_Register.tsv, <root>/*.py
This helper copies exactly those inputs (571 source files listed in sources_manifest.csv, the
42 historical templates listed in historical_inputs.csv, six scripts and the register) into an
EMPTY directory and verifies every SHA-256. Files present in the repo but not listed (for example
retained October HAFF scripts) are not build inputs and are not copied.

Usage:  python3 -I stage_build_root.py <repo_checkout> <empty_build_root>
Then, inside <empty_build_root>, follow BUILD_DECEMBER2026.md.
"""
import csv, hashlib, os, shutil, sys

KIT_FILES = ["Build_Individual_PDFs.py", "Build_HAFF_A_Aliases.py", "Finalize_Individual_PDFs.py",
             "PDF_Destination_Tree.py", "Build_Collections.py", "Verify_Publication.py",
             "Title_Concept_DOI_Register.tsv"]
KIT_SHA256 = {}  # filled from kit_manifest.csv when present


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def copy_checked(src, dst, want):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(src, dst)
    got = sha(dst)
    if want and got != want:
        raise SystemExit(f"SHA-256 mismatch: {src} -> {got} (expected {want})")


def main():
    repo, root = sys.argv[1], sys.argv[2]
    kit = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(root, exist_ok=True)
    if os.listdir(root):
        raise SystemExit("build root must be empty")
    km = os.path.join(kit, "kit_manifest.csv")
    if os.path.exists(km):
        for r in csv.DictReader(open(km)):
            KIT_SHA256[r["kit_path"]] = r["sha256"]
    n = 0
    for r in csv.DictReader(open(os.path.join(kit, "sources_manifest.csv"))):
        copy_checked(os.path.join(repo, r["repo_path"]), os.path.join(root, r["build_path"]), r["sha256"])
        n += 1
    h = 0
    for r in csv.DictReader(open(os.path.join(kit, "historical_inputs.csv"))):
        copy_checked(os.path.join(kit, r["kit_path"]), os.path.join(root, r["build_path"]), r["sha256"])
        h += 1
    for f in KIT_FILES:
        copy_checked(os.path.join(kit, f), os.path.join(root, f), KIT_SHA256.get(f))
    print(f"staged {n} sources, {h} historical templates, {len(KIT_FILES)} kit files into {root}")


if __name__ == "__main__":
    main()
