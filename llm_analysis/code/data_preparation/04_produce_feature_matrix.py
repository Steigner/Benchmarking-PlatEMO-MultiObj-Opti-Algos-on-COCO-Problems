"""
Export vote averages before and after substituting manual annotations.

feature_matrix_prefix.csv contains the three selected LLM votes averaged before manual correction.
feature_matrix.csv contains the same values with annotated cells replaced.
Both matrices retain full CSV floating-point precision.
"""

import argparse
import json
from pathlib import Path

from curated_data import SELECTION_FILE, averaged_votes, load_curated_results, project_root, read_ground_truths, sha256, write_matrix


def produce_matrix(root):
    root = Path(root).resolve()
    algorithms, questions, votes, selection = load_curated_results(root)
    means = averaged_votes(votes, questions)
    truths, truth_sources = read_ground_truths(root, algorithms, questions)
    final = {algorithm: list(values) for algorithm, values in means.items()}
    override_count = 0
    for algorithm, known in truths.items():
        for q, question in enumerate(questions):
            if question in known:
                final[algorithm][q] = known[question]
                override_count += 1
    output = root / "data/feature_matrix.csv"
    prefix_output = root / "data/feature_matrix_prefix.csv"
    audit = root / "data/curation"
    audit.mkdir(parents=True, exist_ok=True)
    write_matrix(prefix_output, algorithms, questions, means)
    write_matrix(output, algorithms, questions, final)
    manifest = {"schema_version": 1, "runs_per_algorithm": selection["runs_per_algorithm"],
                "algorithms": len(algorithms), "questions": len(questions),
                "selection_manifest_sha256": sha256(root / SELECTION_FILE),
                "prefix_matrix_sha256": sha256(prefix_output),
                "final_matrix_sha256": sha256(output), "ground_truth_sources": truth_sources,
                "ground_truth_overrides": override_count,
                "note": "Raw fractions retained. Ground truths substitute only known cells; error calibration uses unreplaced LLM means."}
    (audit / "feature_matrix_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(algorithms)} algorithms x {len(questions)} questions to {output}.")
    print(f"Wrote unreplaced vote averages to {prefix_output}.")
    print(f"Applied {override_count} manual answers from {len(truths)} annotated algorithms.")
    return final, manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=project_root())
    args = parser.parse_args(argv)
    produce_matrix(args.root)


if __name__ == "__main__":
    main()
