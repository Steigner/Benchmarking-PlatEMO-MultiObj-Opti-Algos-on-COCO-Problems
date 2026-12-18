"""
Recover response entries and enforce questionnaire hierarchy.

Unrecoverable entries are marked X.
Positive children first promote ancestors to 1; missing descendants of false parents are then inferred as 0.
Explicit question-mark answers are not filled by the downward pass.
Every inferred change is recorded in the repair manifest.
This step rebuilds the entire Results/Results_Repaired directory from Results/Result.
"""

import os
import re
import json
import shutil
from collections import defaultdict
from datetime import datetime

# === CONFIGURATION ===
BASE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "Results")
RESULT_DIR = os.path.join(BASE_DIR, "Result")
REPAIRED_DIR = os.path.join(BASE_DIR, "Results_Repaired")
QUESTIONNAIRE_FILE = os.path.join(os.path.dirname(BASE_DIR), "prompt", "v5", "questionnaire.txt")

REPAIR_MANIFEST = os.path.join(REPAIRED_DIR, "Repair_Manifest.json")

MISSING_ANSWER = "X"
MISSING_EVIDENCE = "Missing/unrecoverable in repaired source."
MISSING_META_GAP = "X"
HIERARCHY_REPAIR_EVIDENCE_UPWARDS = "Set to 1 during repair because at least one child question was answered 1."
HIERARCHY_REPAIR_EVIDENCE_DOWNWARDS = "Set to 0 during repair because the parent answered 0 and this field was missing."


# === HELPER FUNCTIONS ===

def read_text_file(filepath):
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def save_json(filepath, data):
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def clear_directory(path):
    if os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)


def extract_questionnaire_keys(questionnaire_text):
    keys = re.findall(r"\[[0-9]+(?:\.[0-9]+)*\]", questionnaire_text)
    return list(dict.fromkeys(keys))


def parse_key(k):
    nums = re.findall(r"\d+", k)
    return [int(x) for x in nums] if nums else [k]


def build_parent_map(question_keys):
    qset = set(question_keys)
    parent_map = {}
    children_map = defaultdict(list)

    for key in question_keys:
        numeric = key.strip("[]")
        parts = numeric.split(".")
        if len(parts) > 1:
            parent = f"[{'.'.join(parts[:-1])}]"
            if parent in qset:
                parent_map[key] = parent
                children_map[parent].append(key)

    return parent_map, dict(children_map)


def infer_model_and_algo_from_path(filepath):
    normalized = os.path.normpath(filepath)
    parts = normalized.split(os.sep)
    # Expected: ... / Result / ModelName / AlgoName / file.(json|txt)
    if len(parts) < 4:
        return None, None
    return parts[-3], parts[-2]


def list_source_files():
    files = []
    skipped = []
    if not os.path.exists(RESULT_DIR):
        return files, skipped

    for root, dirs, filenames in os.walk(RESULT_DIR):
        dirs.sort()
        filenames.sort()
        for name in filenames:
            full = os.path.join(root, name)
            lower = name.lower()
            if lower.endswith(".json") or lower.endswith("_raw.txt"):
                files.append(full)
            else:
                skipped.append(full)

    return files, skipped


def make_missing_entry():
    return {
        "answer": MISSING_ANSWER,
        "evidence": MISSING_EVIDENCE
    }


def make_empty_canonical_block(question_keys):
    block = {}
    for key in question_keys:
        block[key] = make_missing_entry()
    block["meta_gap_note"] = MISSING_META_GAP
    return block


def decode_json_string_content(s):
    try:
        return json.loads(f'"{s}"')
    except Exception:
        return s


def try_parse_json_text_variants(text):
    """
    Try conservative ways to recover a JSON object from text.
    Returns (parsed_obj, method) or (None, None).
    """
    if not text or not text.strip():
        return None, None

    text = text.strip()

    try:
        return json.loads(text), "direct_json"
    except Exception:
        pass

    fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        candidate = fenced.group(1).strip()
        try:
            return json.loads(candidate), "fenced_json"
        except Exception:
            pass

    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        candidate = text[first_brace:last_brace + 1]
        try:
            return json.loads(candidate), "brace_extracted_json"
        except Exception:
            pass

    return None, None


def choose_algorithm_block(raw_data, expected_algo_name, question_keys):
    notes = []

    if not isinstance(raw_data, dict):
        return None, ["Top-level parsed JSON is not an object."]

    if expected_algo_name in raw_data and isinstance(raw_data[expected_algo_name], dict):
        algo_block = raw_data[expected_algo_name]
        if len(raw_data) > 1:
            extra_top = [k for k in raw_data.keys() if k != expected_algo_name]
            if extra_top:
                notes.append(f"Extra top-level keys ignored: {extra_top}")
        return algo_block, notes

    if len(raw_data) == 1:
        only_key = next(iter(raw_data.keys()))
        only_val = raw_data[only_key]
        if isinstance(only_val, dict):
            if only_key != expected_algo_name:
                notes.append(f"Top-level algorithm key mismatch: expected '{expected_algo_name}', found '{only_key}'. Used inner object anyway.")
            return only_val, notes

    if any(k in raw_data for k in question_keys) or "meta_gap_note" in raw_data:
        notes.append("No algorithm wrapper key found; treated top-level object as the algorithm block.")
        return raw_data, notes

    return None, ["Could not locate an algorithm block in parsed JSON."]


def normalize_from_parsed_block(algo_block, question_keys):
    canonical = make_empty_canonical_block(question_keys)
    details = {
        "unexpected_keys_removed": [],
        "invalid_entries_replaced_with_X": [],
        "recovered_question_count": 0,
        "missing_question_count": 0,
        "meta_gap_recovered": False
    }

    allowed_keys = set(question_keys) | {"meta_gap_note"}
    for key in algo_block.keys():
        if key not in allowed_keys:
            details["unexpected_keys_removed"].append(key)

    for qkey in question_keys:
        entry = algo_block.get(qkey)

        if not isinstance(entry, dict):
            details["missing_question_count"] += 1
            if entry is not None:
                details["invalid_entries_replaced_with_X"].append(qkey)
            continue

        answer = entry.get("answer")
        evidence = entry.get("evidence")

        if answer in {"1", "0", "?", "X"} and isinstance(evidence, str) and evidence.strip():
            canonical[qkey] = {
                "answer": answer,
                "evidence": evidence
            }
            if answer != "X":
                details["recovered_question_count"] += 1
            else:
                details["missing_question_count"] += 1
        else:
            details["invalid_entries_replaced_with_X"].append(qkey)
            details["missing_question_count"] += 1

    meta_gap_note = algo_block.get("meta_gap_note")
    if isinstance(meta_gap_note, str) and meta_gap_note.strip():
        canonical["meta_gap_note"] = meta_gap_note
        details["meta_gap_recovered"] = True
    else:
        canonical["meta_gap_note"] = MISSING_META_GAP

    return canonical, details


def salvage_entries_from_text(text, question_keys):
    recovered = {}
    unexpected_keys = []

    pattern_a = re.compile(
        r'"(?P<key>\[[0-9]+(?:\.[0-9]+)*\])"\s*:\s*\{\s*"answer"\s*:\s*"(?P<answer>1|0|\?|X)"\s*,\s*"evidence"\s*:\s*"(?P<evidence>(?:\\.|[^"\\])*)"\s*\}',
        re.DOTALL
    )

    pattern_b = re.compile(
        r'"(?P<key>\[[0-9]+(?:\.[0-9]+)*\])"\s*:\s*\{\s*"evidence"\s*:\s*"(?P<evidence>(?:\\.|[^"\\])*)"\s*,\s*"answer"\s*:\s*"(?P<answer>1|0|\?|X)"\s*\}',
        re.DOTALL
    )

    valid_keys = set(question_keys)

    for pattern in (pattern_a, pattern_b):
        for match in pattern.finditer(text):
            key = match.group("key")
            answer = match.group("answer")
            evidence = decode_json_string_content(match.group("evidence"))

            if key in valid_keys:
                if key not in recovered:
                    recovered[key] = {
                        "answer": answer,
                        "evidence": evidence
                    }
            else:
                unexpected_keys.append(key)

    meta_gap_note = None
    mg_match = re.search(
        r'"meta_gap_note"\s*:\s*"(?P<value>(?:\\.|[^"\\])*)"',
        text,
        re.DOTALL
    )
    if mg_match:
        meta_gap_note = decode_json_string_content(mg_match.group("value"))

    return recovered, meta_gap_note, sorted(set(unexpected_keys))


def build_canonical_from_salvage(question_keys, recovered_entries, recovered_meta_gap):
    canonical = make_empty_canonical_block(question_keys)

    recovered_question_count = 0
    for qkey in question_keys:
        entry = recovered_entries.get(qkey)
        if entry and entry.get("answer") in {"1", "0", "?", "X"} and isinstance(entry.get("evidence"), str) and entry["evidence"].strip():
            canonical[qkey] = {
                "answer": entry["answer"],
                "evidence": entry["evidence"]
            }
            if entry["answer"] != "X":
                recovered_question_count += 1

    if isinstance(recovered_meta_gap, str) and recovered_meta_gap.strip():
        canonical["meta_gap_note"] = recovered_meta_gap
        meta_gap_recovered = True
    else:
        canonical["meta_gap_note"] = MISSING_META_GAP
        meta_gap_recovered = False

    return canonical, recovered_question_count, meta_gap_recovered


def apply_hierarchy_repair(canonical_block, question_keys, children_map):
    """
    If any child is '1', parent must be '1'.
    This is applied transitively by iterating bottom-up until stable.
    Then missing children of '0' parents are set to '0', working top-down.
    Returns:
    - repaired_block
    - hierarchy_repairs: list[dict]
    """
    hierarchy_repairs = []

    # Work on keys in reverse depth order so deeper children propagate upward first
    keys_by_depth_desc = sorted(
        question_keys,
        key=lambda k: (-len(k.strip("[]").split(".")), parse_key(k))
    )

    changed = True
    while changed:
        changed = False
        for parent in keys_by_depth_desc:
            if parent not in children_map:
                continue

            child_keys = children_map[parent]
            any_child_is_one = any(canonical_block.get(child, {}).get("answer") == "1" for child in child_keys)

            if any_child_is_one:
                parent_entry = canonical_block.get(parent)
                current_answer = parent_entry.get("answer") if isinstance(parent_entry, dict) else None

                if current_answer != "1":
                    canonical_block[parent] = {
                        "answer": "1",
                        "evidence": HIERARCHY_REPAIR_EVIDENCE_UPWARDS
                    }
                    hierarchy_repairs.append({
                        "direction": "upwards",
                        "parent": parent,
                        "previous_answer": current_answer,
                        "new_answer": "1",
                        "trigger_children": [
                            c for c in child_keys
                            if canonical_block.get(c, {}).get("answer") == "1"
                        ]
                    })
                    changed = True

    # After upward repair finishes, infer missing children from zero parents.
    for parent in reversed(keys_by_depth_desc):
        if canonical_block[parent]["answer"] != "0":
            continue

        for child in children_map.get(parent, []):
            if canonical_block[child]["answer"] == MISSING_ANSWER:
                canonical_block[child] = {
                    "answer": "0",
                    "evidence": HIERARCHY_REPAIR_EVIDENCE_DOWNWARDS
                }
                hierarchy_repairs.append({
                    "direction": "downwards",
                    "parent": parent,
                    "child": child,
                    "previous_answer": MISSING_ANSWER,
                    "new_answer": "0"
                })

    return canonical_block, hierarchy_repairs


def canonical_wrapper(algo_name, canonical_block):
    return {algo_name: canonical_block}


def build_repaired_output_path(source_path):
    model_name, algo_name = infer_model_and_algo_from_path(source_path)
    filename = os.path.basename(source_path)

    if filename.lower().endswith("_raw.txt"):
        repaired_name = filename[:-8] + ".json"
    elif filename.lower().endswith(".json"):
        repaired_name = filename
    else:
        repaired_name = filename + ".json"

    out_dir = os.path.join(REPAIRED_DIR, model_name, algo_name)
    os.makedirs(out_dir, exist_ok=True)
    return os.path.join(out_dir, repaired_name)


# === MAIN ===

def run_repair():
    if not os.path.exists(QUESTIONNAIRE_FILE):
        print(f"Error: questionnaire file not found: {QUESTIONNAIRE_FILE}")
        return

    questionnaire_text = read_text_file(QUESTIONNAIRE_FILE)
    question_keys = extract_questionnaire_keys(questionnaire_text)
    if not question_keys:
        print("Error: no questionnaire keys found.")
        return

    _, children_map = build_parent_map(question_keys)

    if not os.path.exists(RESULT_DIR):
        print(f"Error: source result directory not found: {RESULT_DIR}")
        return

    clear_directory(REPAIRED_DIR)

    source_files, skipped_files = list_source_files()
    manifest_rows = []

    for source_path in source_files:
        model_name, algo_name = infer_model_and_algo_from_path(source_path)
        if not model_name or not algo_name:
            continue

        filename = os.path.basename(source_path)
        repaired_path = build_repaired_output_path(source_path)
        notes = []
        parse_method = None
        unexpected_keys_removed = []
        recovered_question_count = 0
        missing_question_count = len(question_keys)
        meta_gap_recovered = False
        hierarchy_repairs = []

        canonical_block = make_empty_canonical_block(question_keys)
        status = "all_x_placeholder"

        if filename.lower().endswith(".json"):
            try:
                with open(source_path, "r", encoding="utf-8") as f:
                    raw_data = json.load(f)
                parse_method = "direct_json"
                algo_block, block_notes = choose_algorithm_block(raw_data, algo_name, question_keys)
                notes.extend(block_notes)

                if algo_block is not None:
                    canonical_block, details = normalize_from_parsed_block(algo_block, question_keys)
                    unexpected_keys_removed = details["unexpected_keys_removed"]
                    recovered_question_count = details["recovered_question_count"]
                    missing_question_count = details["missing_question_count"]
                    meta_gap_recovered = details["meta_gap_recovered"]

                    if recovered_question_count == len(question_keys) and not unexpected_keys_removed and meta_gap_recovered:
                        status = "copied_valid_json"
                    else:
                        status = "normalized_json_fixed_schema"
                else:
                    status = "all_x_placeholder"

            except Exception as e:
                text = read_text_file(source_path)
                parsed_obj, text_parse_method = try_parse_json_text_variants(text)
                if parsed_obj is not None:
                    parse_method = f"json_text_recovery:{text_parse_method}"
                    algo_block, block_notes = choose_algorithm_block(parsed_obj, algo_name, question_keys)
                    notes.append(f"Direct .json parse failed: {e}")
                    notes.extend(block_notes)

                    if algo_block is not None:
                        canonical_block, details = normalize_from_parsed_block(algo_block, question_keys)
                        unexpected_keys_removed = details["unexpected_keys_removed"]
                        recovered_question_count = details["recovered_question_count"]
                        missing_question_count = details["missing_question_count"]
                        meta_gap_recovered = details["meta_gap_recovered"]
                        status = "repaired_extracted_json"
                    else:
                        recovered_entries, recovered_meta_gap, unexpected = salvage_entries_from_text(text, question_keys)
                        parse_method = "regex_partial_recovery"
                        unexpected_keys_removed = unexpected
                        canonical_block, recovered_question_count, meta_gap_recovered = build_canonical_from_salvage(
                            question_keys,
                            recovered_entries,
                            recovered_meta_gap
                        )
                        missing_question_count = len(question_keys) - recovered_question_count
                        status = "repaired_partial_recovery" if recovered_question_count > 0 else "all_x_placeholder"
                else:
                    recovered_entries, recovered_meta_gap, unexpected = salvage_entries_from_text(text, question_keys)
                    parse_method = "regex_partial_recovery"
                    notes.append(f"Direct .json parse failed: {e}")
                    unexpected_keys_removed = unexpected
                    canonical_block, recovered_question_count, meta_gap_recovered = build_canonical_from_salvage(
                        question_keys,
                        recovered_entries,
                        recovered_meta_gap
                    )
                    missing_question_count = len(question_keys) - recovered_question_count
                    status = "repaired_partial_recovery" if recovered_question_count > 0 else "all_x_placeholder"

        else:
            text = read_text_file(source_path)
            parsed_obj, text_parse_method = try_parse_json_text_variants(text)

            if parsed_obj is not None:
                parse_method = text_parse_method
                algo_block, block_notes = choose_algorithm_block(parsed_obj, algo_name, question_keys)
                notes.extend(block_notes)

                if algo_block is not None:
                    canonical_block, details = normalize_from_parsed_block(algo_block, question_keys)
                    unexpected_keys_removed = details["unexpected_keys_removed"]
                    recovered_question_count = details["recovered_question_count"]
                    missing_question_count = details["missing_question_count"]
                    meta_gap_recovered = details["meta_gap_recovered"]
                    status = "repaired_extracted_json"
                else:
                    recovered_entries, recovered_meta_gap, unexpected = salvage_entries_from_text(text, question_keys)
                    parse_method = "regex_partial_recovery"
                    unexpected_keys_removed = unexpected
                    canonical_block, recovered_question_count, meta_gap_recovered = build_canonical_from_salvage(
                        question_keys,
                        recovered_entries,
                        recovered_meta_gap
                    )
                    missing_question_count = len(question_keys) - recovered_question_count
                    status = "repaired_partial_recovery" if recovered_question_count > 0 else "all_x_placeholder"
            else:
                recovered_entries, recovered_meta_gap, unexpected = salvage_entries_from_text(text, question_keys)
                parse_method = "regex_partial_recovery"
                unexpected_keys_removed = unexpected
                canonical_block, recovered_question_count, meta_gap_recovered = build_canonical_from_salvage(
                    question_keys,
                    recovered_entries,
                    recovered_meta_gap
                )
                missing_question_count = len(question_keys) - recovered_question_count
                status = "repaired_partial_recovery" if recovered_question_count > 0 else "all_x_placeholder"

        # === HIERARCHY REPAIR PASS ===
        canonical_block, hierarchy_repairs = apply_hierarchy_repair(
            canonical_block,
            question_keys,
            children_map
        )

        repaired_payload = canonical_wrapper(algo_name, canonical_block)
        save_json(repaired_path, repaired_payload)

        manifest_rows.append({
            "source_file": filename,
            "source_path": os.path.relpath(source_path, os.path.dirname(BASE_DIR)),
            "repaired_file": os.path.relpath(repaired_path, REPAIRED_DIR),
            "model": model_name,
            "algorithm": algo_name,
            "status": status,
            "parse_method": parse_method or "none",
            "recovered_question_count": recovered_question_count,
            "missing_question_count": missing_question_count,
            "meta_gap_recovered": meta_gap_recovered,
            "unexpected_keys_removed": unexpected_keys_removed,
            "hierarchy_repairs": hierarchy_repairs,
            "notes": notes
        })

    if skipped_files:
        for path in skipped_files:
            model_name, algo_name = infer_model_and_algo_from_path(path)
            manifest_rows.append({
                "source_file": os.path.basename(path),
                "source_path": os.path.relpath(path, os.path.dirname(BASE_DIR)),
                "repaired_file": None,
                "model": model_name,
                "algorithm": algo_name,
                "status": "skipped_non_supported_extension",
                "parse_method": "none",
                "recovered_question_count": 0,
                "missing_question_count": len(question_keys),
                "meta_gap_recovered": False,
                "unexpected_keys_removed": [],
                "hierarchy_repairs": [],
                "notes": ["Skipped because file extension is not .json or _raw.txt."]
            })

    save_json(REPAIR_MANIFEST, {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "question_count": len(question_keys),
        "source_dir": os.path.relpath(RESULT_DIR, os.path.dirname(BASE_DIR)),
        "repaired_dir": os.path.relpath(REPAIRED_DIR, os.path.dirname(BASE_DIR)),
        "files": manifest_rows
    })


    print("Repair complete.")
    print(f"Repaired outputs: {REPAIRED_DIR}")
    print(f"Manifest: {REPAIR_MANIFEST}")


if __name__ == "__main__":
    run_repair()
