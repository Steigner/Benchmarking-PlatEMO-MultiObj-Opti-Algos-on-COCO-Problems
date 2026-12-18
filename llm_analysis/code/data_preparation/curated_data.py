"""
Shared readers, selection rules and CSV writers for three complete runs.

Only questionnaire answers determine completeness.
Evidence and metadata are retained in the source files but do not vote.
Plus and Preview are pooled as one stated model-family assumption, not assumed to be identical services.
"""

import csv
import hashlib
import json
import math
import re
from pathlib import Path

QWEN_MODELS = ("qwen_qwen3.6-plus", "qwen_qwen3.6-plus-preview")
RUNS_PER_ALGORITHM = 3
SELECTION_FILE = Path("data/curation/selection_manifest.json")


def project_root():
    return Path(__file__).resolve().parents[2]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_questions(root):
    path = Path(root) / "prompt/v5/questionnaire.txt"
    questions = tuple(
        re.findall(
            r"^\s*(\[\d+(?:\.\d+)*\])\s+",
            path.read_text(encoding="utf-8-sig"),
            flags=re.MULTILINE,
        )
    )
    if len(questions) != 108 or len(set(questions)) != len(questions):
        raise ValueError(f"Expected 108 distinct v5 question IDs in {path}.")
    return questions


def read_algorithms(root):
    path = Path(__file__).with_name("algorithm_ids.txt")
    names = tuple(
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    if not names or len(names) != len(set(names)):
        raise ValueError(f"Expected distinct algorithm identifiers in {path}.")
    return tuple(sorted(names))


def binary_value(value):
    if isinstance(value, str):
        return int(value.strip()) if value.strip() in {"0", "1"} else None
    if isinstance(value, (bool, int, float)) and value in (0, 1):
        return int(value)
    return None


def question_block(payload, algorithm, source):
    if not isinstance(payload, dict):
        raise ValueError(f"{source}: expected a JSON object.")
    if isinstance(payload.get(algorithm), dict):
        return payload[algorithm]
    if not payload or any(str(key).startswith("[") for key in payload):
        return payload
    raise ValueError(f"{source}: missing question block for {algorithm}.")


def read_answers(path, algorithm, questions, require_full=True):
    block = question_block(
        json.loads(Path(path).read_text(encoding="utf-8-sig")), algorithm, path
    )
    unexpected = {key for key in block if str(key).startswith("[")} - set(questions)
    if unexpected:
        raise ValueError(f"{path}: unexpected questions: {sorted(unexpected)}")
    answers = tuple(
        binary_value(
            block.get(q, {}).get("answer")
            if isinstance(block.get(q), dict)
            else block.get(q)
        )
        for q in questions
    )
    if require_full and any(value is None for value in answers):
        raise ValueError(f"{path}: all 108 answers must be valid binary values.")
    return answers


def read_ground_truths(root, algorithms, questions):
    truths, sources = {}, []
    for path in sorted((Path(root) / "Ground_Truths").glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict):
            raise ValueError(f"{path}: expected a ground-truth JSON object.")
        blocks = {path.stem: payload} if any(str(key).startswith("[") for key in payload) else payload
        for algorithm, raw in blocks.items():
            if algorithm not in algorithms or not isinstance(raw, dict) or algorithm in truths:
                raise ValueError(f"{path}: unknown, malformed, or duplicate ground truth: {algorithm}")
            block = question_block(raw, algorithm, path)
            extra = {q for q in block if str(q).startswith("[")} - set(questions)
            if extra:
                raise ValueError(f"{path}: unexpected ground-truth keys {sorted(extra)}")
            known = {}
            for q in questions:
                if q not in block:
                    continue
                entry = block[q]
                value = binary_value(entry.get("answer") if isinstance(entry, dict) else entry)
                if value is None:
                    raise ValueError(f"{path}: ground truth for {q} is not binary.")
                known[q] = value
            if not known:
                raise ValueError(f"{path}: no annotated questions for {algorithm}.")
            truths[algorithm] = known
            sources.append({"algorithm": algorithm, "file": path.relative_to(root).as_posix(),
                            "sha256": sha256(path), "annotated_questions": len(known)})
    if not truths:
        raise ValueError("No ground truths found.")
    return truths, sources


def plan_selection(root):
    root = Path(root).resolve()
    results = root / "Results/Results_Repaired"
    algorithms, questions = read_algorithms(root), read_questions(root)
    candidates = {algorithm: [] for algorithm in algorithms}
    records = []
    if not results.is_dir():
        raise FileNotFoundError(results)
    for path in sorted(results.glob("*/*/*.json")):
        if not path.resolve().is_relative_to(results.resolve()) or path.is_symlink():
            raise ValueError(f"Response path escapes the results directory: {path}")
        model, algorithm, filename = path.relative_to(results).parts
        if algorithm not in candidates:
            raise ValueError(f"Unexpected algorithm directory: {algorithm}")
        record = {"file": path.relative_to(results).as_posix(), "model": model, "algorithm": algorithm,
                  "sha256": sha256(path), "selected": False, "rank": None,
                  "reason": "non_qwen_model", "valid_answers": None}
        if model in QWEN_MODELS:
            try:
                answers = read_answers(path, algorithm, questions, require_full=False)
                record["valid_answers"] = sum(value is not None for value in answers)
                record["reason"] = "extra_complete_qwen_run" if all(value is not None for value in answers) else "incomplete_qwen_run"
            except (ValueError, KeyError) as error:
                record["reason"] = "invalid_qwen_json"
                record["detail"] = str(error)
            if record["reason"] == "extra_complete_qwen_run":
                candidates[algorithm].append((filename, model, record))
        records.append(record)
    shortfalls = {algorithm: RUNS_PER_ALGORITHM - len(values) for algorithm, values in candidates.items()
                  if len(values) < RUNS_PER_ALGORITHM}
    if shortfalls:
        raise ValueError(f"Selection aborted before deleting anything: insufficient full Qwen runs: {shortfalls}")
    for algorithm, values in candidates.items():
        for rank, (_, _, record) in enumerate(sorted(values, key=lambda row: (row[0], row[1]))[:RUNS_PER_ALGORITHM], 1):
            record.update(selected=True, rank=rank, reason="selected")
    return {"schema_version": 1, "models": QWEN_MODELS, "runs_per_algorithm": RUNS_PER_ALGORITHM,
            "algorithms": algorithms, "questions": questions,
            "selection_rule": "First three complete repaired JSON files pooled across the Qwen family; timestamp filename then model-directory name.",
            "questionnaire_sha256": sha256(root / "prompt/v5/questionnaire.txt"),
            "selected_runs": [record for record in records if record["selected"]],
            "excluded_runs": [record for record in records if not record["selected"]]}


def load_curated_results(root):
    """Validate the frozen selection and return individual, uncorrected LLM votes."""
    root = Path(root).resolve()
    manifest_path = root / SELECTION_FILE
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Run 03_select_results.py first: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    algorithms, questions = read_algorithms(root), read_questions(root)
    if tuple(manifest["algorithms"]) != algorithms or tuple(manifest["questions"]) != questions:
        raise ValueError("Selection manifest disagrees with algorithm/question identifiers.")
    if manifest["runs_per_algorithm"] != RUNS_PER_ALGORITHM or tuple(manifest["models"]) != QWEN_MODELS:
        raise ValueError("Selection manifest has a different run-count/model protocol.")
    if manifest["questionnaire_sha256"] != sha256(root / "prompt/v5/questionnaire.txt"):
        raise ValueError("Questionnaire changed after filtering; create a new selection.")
    results = root / "Results/Results_Repaired"
    files = {path.relative_to(results).as_posix() for path in results.glob("*/*/*.json")}
    selected = manifest["selected_runs"]
    if files != {record["file"] for record in selected}:
        raise ValueError("Repaired files differ from the frozen selection; run the filter again.")
    votes = {algorithm: [] for algorithm in algorithms}
    for record in selected:
        path = (results / record["file"]).resolve()
        if not path.is_relative_to(results.resolve()) or record["model"] not in QWEN_MODELS:
            raise ValueError("Selected path/model is outside the Qwen protocol.")
        if sha256(path) != record["sha256"]:
            raise ValueError(f"Selected response changed after filtering: {path}")
        votes[record["algorithm"]].append(read_answers(path, record["algorithm"], questions))
    if any(len(values) != RUNS_PER_ALGORITHM for values in votes.values()):
        raise ValueError("Every algorithm must have exactly three complete files.")
    return algorithms, questions, votes, manifest


def averaged_votes(votes, questions):
    return {algorithm: [sum(run[q] for run in runs) / len(runs) for q in range(len(questions))]
            for algorithm, runs in votes.items()}


def read_feature_matrix(path, algorithms, questions):
    """Read the unchanged Algorithm/question CSV format with explicit identity checks."""
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        if next(reader, None) != ["Algorithm", *questions]:
            raise ValueError(f"{path}: expected Algorithm and the questionnaire columns in order.")
        rows = list(reader)
    if [row[0] if row else None for row in rows] != list(algorithms):
        raise ValueError(f"{path}: algorithm rows must be unique and match the expected order.")
    values = {}
    for row in rows:
        if len(row) != len(questions) + 1:
            raise ValueError(f"{path}: wrong number of entries for {row[0]}.")
        try:
            numbers = [float(value) for value in row[1:]]
        except ValueError as error:
            raise ValueError(f"{path}: nonnumeric entry for {row[0]}.") from error
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in numbers):
            raise ValueError(f"{path}: all feature values must be finite and in [0, 1].")
        values[row[0]] = numbers
    return values


def load_feature_matrices(
    root,
    prefix_file="data/feature_matrix_prefix.csv",
    matrix_file="data/feature_matrix.csv",
):
    """Verify prefix + Ground_Truths == final, retaining all annotated identifiers.

    Reference membership comes from the annotation files, including algorithms
    whose existing LLM answers already agree with every annotated answer.
    No response JSONs or selection manifest are needed to load these matrices.
    """
    root = Path(root).resolve()
    algorithms, questions = read_algorithms(root), read_questions(root)
    prefix = read_feature_matrix(root / prefix_file, algorithms, questions)
    final = read_feature_matrix(root / matrix_file, algorithms, questions)
    for algorithm, values in prefix.items():
        if any(abs(value * RUNS_PER_ALGORITHM - round(value * RUNS_PER_ALGORITHM)) > 1e-12
               for value in values):
            raise ValueError(f"{prefix_file}: {algorithm} has a value incompatible with three binary votes.")
    truths, truth_sources = read_ground_truths(root, algorithms, questions)
    for algorithm in algorithms:
        known = truths.get(algorithm, {})
        for index, question in enumerate(questions):
            expected = known.get(question, prefix[algorithm][index])
            if final[algorithm][index] != expected:
                raise ValueError(
                    "Applying Ground_Truths to feature_matrix_prefix.csv does not reproduce "
                    f"feature_matrix.csv at {algorithm} {question}. Rerun matrix preparation."
                )
    return algorithms, questions, prefix, final, truths, truth_sources


def write_matrix(path, algorithms, questions, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Algorithm", *questions])
        writer.writerows([algorithm, *rows[algorithm]] for algorithm in algorithms)
    temporary.replace(path)
