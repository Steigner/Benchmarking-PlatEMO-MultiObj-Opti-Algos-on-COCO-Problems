"""
Keep the first three complete repaired Qwen-family files per algorithm.

Excluded files are archived outside the repaired tree, verified, and removed
from Results_Repaired. All algorithms are checked before any mutation.
Repeating selection with the same files is idempotent.
"""

import argparse
import json
import shutil
from pathlib import Path

from curated_data import SELECTION_FILE, load_curated_results, plan_selection, project_root, sha256


def apply_selection(root, plan, archive):
    root, archive = Path(root).resolve(), Path(archive).resolve()
    results = (root / "Results/Results_Repaired").resolve()
    if archive.is_relative_to(results) or results.is_relative_to(archive):
        raise ValueError("The archive and repaired-results directories must not contain one another.")
    selected_files = {record["file"]: record["sha256"] for record in plan["selected_runs"]}
    manifest = root / SELECTION_FILE
    if manifest.is_file() and not plan["excluded_runs"]:
        existing = json.loads(manifest.read_text(encoding="utf-8"))
        if selected_files == {record["file"]: record["sha256"] for record in existing["selected_runs"]}:
            load_curated_results(root)
            return existing
    # Validate all destinations before copying or deleting any source.
    for record in plan["excluded_runs"]:
        target = (archive / record["file"]).resolve()
        if not target.is_relative_to(archive):
            raise ValueError(f"Archive path escapes its directory: {target}")
        if target.exists() and sha256(target) != record["sha256"]:
            raise FileExistsError(f"Archive file differs; choose another archive directory: {target}")
    for record in plan["excluded_runs"]:
        source, target = results / record["file"], archive / record["file"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(source, target)
        if sha256(target) != record["sha256"] or sha256(source) != record["sha256"]:
            raise ValueError(f"Archive/source verification failed: {source}")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    # Preserve the input plan even if a filesystem operation is interrupted.
    (manifest.parent / "selection_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    for record in plan["excluded_runs"]:
        source = (results / record["file"]).resolve()
        if not source.is_relative_to(results) or sha256(source) != record["sha256"]:
            raise ValueError(f"Refusing to delete a changed/outside response: {source}")
        source.unlink()
    for directory in sorted((path for path in results.rglob("*") if path.is_dir()), key=lambda path: len(path.parts), reverse=True):
        if directory.resolve().is_relative_to(results) and not any(directory.iterdir()):
            directory.rmdir()
    plan["archive_directory"] = str(archive.relative_to(root)) if archive.is_relative_to(root) else str(archive)
    manifest.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    load_curated_results(root)
    return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=project_root())
    parser.add_argument("--archive-dir", type=Path, help="Default: Results/Results_Repaired_Excluded, outside the filtered tree.")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    archive = args.archive_dir or root / "Results/Results_Repaired_Excluded"
    if not archive.is_absolute():
        archive = root / archive
    plan = plan_selection(root)
    print(f"Algorithms: {len(plan['algorithms'])}; questions: {len(plan['questions'])}")
    print(f"Keep {len(plan['selected_runs'])} full Qwen files; exclude {len(plan['excluded_runs'])} files.")
    apply_selection(root, plan, archive)
    print(f"Filtered results verified. Excluded files preserved in {archive}.")


if __name__ == "__main__":
    main()
