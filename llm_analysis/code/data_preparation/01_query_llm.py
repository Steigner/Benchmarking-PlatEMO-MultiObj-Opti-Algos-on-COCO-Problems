import os
import re
import json
import time
from datetime import datetime
from openrouter import OpenRouter

# === CONFIGURATION ===
API_KEY = os.getenv("OPENROUTER_API_KEY")

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PLATEMO_BASE = os.path.join(BASE_DIR, "PlatEMO-master")

ALGO_PATH = os.path.join(PLATEMO_BASE, "PlatEMO", "Algorithms", "Multi-objective optimization")
UTILS_PATH = os.path.join(PLATEMO_BASE, "PlatEMO", "Algorithms", "Utility functions")

# Additional specific files
ALGORITHM_FILE = os.path.join(PLATEMO_BASE, "PlatEMO", "Algorithms", "ALGORITHM.m")
PROBLEM_FILE = os.path.join(PLATEMO_BASE, "PlatEMO", "Problems", "PROBLEM.m")
SOLUTION_FILE = os.path.join(PLATEMO_BASE, "PlatEMO", "Problems", "SOLUTION.m")

PROMPT_FILE = os.path.join(BASE_DIR, "prompt", "v5", "json_prompt.txt")
QUESTIONNAIRE_FILE = os.path.join(BASE_DIR, "prompt", "v5", "questionnaire.txt")

# Models to compare
MODELS_TO_USE = [
    #"anthropic/claude-3.5-sonnet",
    #"openai/gpt-5.3-codex",
    #"xiaomi/mimo-v2-flash",
    #"openai/gpt-5.1-codex-mini",
    #"anthropic/claude-haiku-4.5"
    #"minimax/minimax-m2.5",
    #"openai/gpt-5.4-nano",
    #"google/gemini-3-flash-preview",
    #"deepseek/deepseek-v3.2",
    #"qwen/qwen3.5-flash-02-23",
    #"stepfun/step-3.5-flash:free",
    "nvidia/nemotron-3-super-120b-a12b:free",
    #"qwen/qwen3.6-plus-preview:free",
    #"arcee-ai/trinity-large-preview:free",
    #"nvidia/nemotron-3-nano-30b-a3b:free",
    #"qwen/qwen3.6-plus:free",
    #"google/gemma-4-26b-a4b-it:free",
    #"google/gemma-4-31b-it:free",
    #"z-ai/glm-4.5-air:free",
    #"qwen/qwen3-next-80b-a3b-instruct:free",
    #"qwen/qwen3-coder:free",
    #"minimax/minimax-m2.5:free",
    #"openai/gpt-oss-120b:free"
    #"openrouter/elephant-alpha"
    #"nvidia/llama-nemotron-embed-vl-1b-v2:free"
    #"google/gemma-3-27b-it:free",
    #"google/gemma-4-26b-a4b-it"
]

ALGO_FULL_LIST = ['MOCMA', 'TiGE2', 'MOEAPC', 'GrEA', 'MOEADDRA', 'SPEAR', 'C3M', 'CMOEAMS', 'MSCMO', 'AGEMOEAII', 'MyODEMR', 'CLIA', 'MOEADFRRMAB', 'NSLS', 'KnEA', 'DPCPRA', 'DNSGAII', 'ToP', 'WASFGA', 'HEA', 'LMOEADS', 'CMMO', 'CAMOEA', 'hpaEA', 'MOMBIII', 'CSEMT', 'PICEAg', 'EAGMOEAD', 'rNSGAII', 'BiCo', 'FRCGM', 'RPEA', 'ARMOEA', 'MOEADSTM', 'VaEA', 'CGLP', 'CCMO', 'DNNSGAII', 'SPEA2SDE', 'CPSMOEA', 'MSOPSII', 'BCEMOEAD', 'CTSEA', 'MOEADMRDL', 'PeEA', 'tDEACPBI', 'LSMOF', 'NSGAIISDR', 'MOSD', 'EMyOC', 'RMMEDA', 'MaOEADDFC', 'IBEA', 'KLNSGAII', 'PPS', 'CMOEACD', 'CAEAD', 'MOEADDE', 'DEAGNG', 'PREA', 'MOPSO', 'WVMOEAP', 'DMOEAeC', 'MCCMO', 'SPEA2', 'TSTI', 'TPCMaO', 'LMEA', 'MOEADDCWV', 'NMPSO', 'eMOEA', 'GWASFGA', 'MOPSOCD', 'MMOPSO', 'AGEMOEA', 'GLMO', 'NSGAII', 'NRVMOEA', 'CMOEAD', 'gNSGAII', 'MOCell', 'MaOEAIGD', 'LCSA', 'AENSGAII', 'ANSGAIII', 'RPDNSGAII', 'SMSEMOA', 'DAEA', 'MOEAD', 'MaOEACSS', 'MOBCA', 'MSEA', 'EMCMO', 'MOEADURAW', 'CMOPSO', 'NSGAIIconflict', 'CMaDPPs', 'MOEAIGDNS', 'SCDAS', 'CMOEMT', 'AdaW', 'LERD', 'Two_Arch2', 'CMOEAMSG', 'onebyoneEA', 'CMME', 'GDE3', 'MaOEAIT', 'MOEADDU', 'SRA', 'IMCMOEAD', 'TSNSGAII', 'EFRRR', 'MOEADAWA', 'tDEA', 'dMOPSO', 'PESAII', 'DRLOSEMCMO', 'SVRNSGAII', 'NSBiDiCo', 'IDBEA', 'GPSOM', 'BiGE', 'MOEADPaS', 'NSGAIII', 'SMPSO', 'CMEGL', 'BCEIBEA', 'ICMA']
ALGO_TEST_LIST = ['NSGAII']

ALGO_MISSING_LIST = ['CMOEAMSG', 'MOEAIGDNS', 'TPCMaO']


#
# TriMOEATAR - discarded
#

ALGO_LIST_1 = ['MOCMA', 'TiGE2', 'MOEAPC', 'GrEA', 'MOEADDRA', 'SPEAR', 'C3M', 'CMOEAMS', 'MSCMO', 'AGEMOEAII', 'MyODEMR', 'CLIA', 'MOEADFRRMAB', 'NSLS', 'KnEA', 'DPCPRA', 'DNSGAII', 'ToP', 'WASFGA', 'HEA', 'LMOEADS', 'CMMO', 'CAMOEA', 'hpaEA']
ALGO_LIST_2 = ['MOMBIII', 'CSEMT', 'PICEAg', 'EAGMOEAD', 'rNSGAII', 'BiCo', 'FRCGM', 'RPEA', 'ARMOEA', 'MOEADSTM', 'VaEA', 'CGLP', 'CCMO', 'DNNSGAII', 'SPEA2SDE', 'CPSMOEA', 'MSOPSII', 'BCEMOEAD', 'CTSEA', 'MOEADMRDL', 'PeEA', 'tDEACPBI', 'LSMOF']
ALGO_LIST_3 = ['NSGAIISDR', 'MOSD', 'EMyOC', 'RMMEDA', 'MaOEADDFC', 'IBEA', 'KLNSGAII', 'PPS', 'CMOEACD', 'CAEAD', 'MOEADDE', 'DEAGNG', 'PREA', 'MOPSO', 'WVMOEAP', 'DMOEAeC', 'MCCMO', 'SPEA2', 'TSTI', 'TPCMaO', 'LMEA', 'MOEADDCWV', 'NMPSO', 'eMOEA']
ALGO_LIST_4 = ['GWASFGA', 'MOPSOCD', 'MMOPSO', 'AGEMOEA', 'GLMO', 'NSGAII', 'NRVMOEA', 'CMOEAD', 'gNSGAII', 'MOCell', 'MaOEAIGD', 'LCSA', 'AENSGAII', 'ANSGAIII', 'RPDNSGAII', 'SMSEMOA', 'DAEA', 'MOEAD', 'MaOEACSS', 'MOBCA', 'MSEA', 'EMCMO']
ALGO_LIST_5 = ['MOEADURAW', 'CMOPSO', 'NSGAIIconflict', 'CMaDPPs', 'MOEAIGDNS', 'SCDAS', 'CMOEMT', 'AdaW', 'LERD', 'Two_Arch2', 'CMOEAMSG', 'onebyoneEA', 'CMME', 'GDE3', 'MaOEAIT', 'MOEADDU', 'SRA', 'IMCMOEAD', 'TSNSGAII', 'EFRRR', 'MOEADAWA', 'tDEA', 'dMOPSO', 'PESAII', 'DRLOSEMCMO', 'SVRNSGAII', 'NSBiDiCo', 'IDBEA', 'GPSOM', 'BiGE', 'MOEADPaS', 'NSGAIII', 'SMPSO', 'CMEGL', 'BCEIBEA', 'ICMA']



TEMPERATURE = 0.25
MAX_TOKENS = 30000



# === HELPER FUNCTIONS ===

def read_text_file(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()


def normalize_name(name):
    """Remove non-alphanumeric characters for tolerant folder matching."""
    return re.sub(r"[^a-zA-Z0-9]", "", name).lower()


def find_actual_folder(base_path, target_name):
    """Find the actual folder whose normalized name matches the target."""
    normalized_target = normalize_name(target_name)
    try:
        for folder in sorted(os.listdir(base_path)):
            if normalize_name(folder) == normalized_target:
                return os.path.join(base_path, folder)
    except FileNotFoundError:
        return None
    return None


def dedupe_preserve_order(items):
    seen = set()
    output = []
    for item in items:
        if item not in seen:
            seen.add(item)
            output.append(item)
    return output


def get_formatted_file_content(filepath):
    """Read a file and prepend its path relative to PLATEMO_BASE."""
    try:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            content = f.read()
        rel_path = os.path.relpath(filepath, PLATEMO_BASE)
        formatted_content = f"--- FILE: {rel_path} ---\n{content}\n\n"
        return formatted_content, rel_path
    except Exception as e:
        return f"[Error reading {filepath}: {e}]\n\n", None


def get_code_from_directory(directory_path):
    """
    Read all .m files in a directory recursively and return:
    - combined formatted content
    - ordered list of relative file paths
    """
    code_content = ""
    used_files = []

    if not directory_path or not os.path.exists(directory_path):
        return "[Directory not found]\n", []

    for root, dirs, files in os.walk(directory_path):
        dirs.sort()
        files.sort()
        for file in files:
            if file.endswith(".m"):
                filepath = os.path.join(root, file)
                content, rel_path = get_formatted_file_content(filepath)
                code_content += content
                if rel_path:
                    used_files.append(rel_path)

    return code_content, used_files


def extract_questionnaire_keys(questionnaire_text):
    """Extract bracketed questionnaire IDs in order of appearance."""
    keys = re.findall(r"\[[0-9]+(?:\.[0-9]+)*\]", questionnaire_text)
    return list(dict.fromkeys(keys))


def build_parent_map(question_keys):
    """
    Build a direct parent map:
    [5.1.1.3.1] -> [5.1.1.3]
    [5.1.1.3]   -> [5.1.1]
    etc.
    """
    question_key_set = set(question_keys)
    parent_map = {}

    for key in question_keys:
        numeric = key.strip("[]")
        parts = numeric.split(".")
        if len(parts) > 1:
            parent_numeric = ".".join(parts[:-1])
            parent_key = f"[{parent_numeric}]"
            if parent_key in question_key_set:
                parent_map[key] = parent_key

    return parent_map


def make_question_entry_schema():
    return {
        "type": "object",
        "properties": {
            "answer": {
                "type": "string",
                "enum": ["1", "0", "?"]
            },
            "evidence": {
                "type": "string"
            }
        },
        "required": ["answer", "evidence"],
        "additionalProperties": False
    }


def generate_json_schema(questionnaire_text, algo_name):
    """
    Generate the OpenRouter JSON schema dynamically from questionnaire keys.
    Output shape:
    {
      "<algo_name>": {
        "[1.1]": {"answer": "...", "evidence": "..."},
        ...
        "meta_gap_note": "none"
      }
    }
    """
    question_keys = extract_questionnaire_keys(questionnaire_text)

    algo_properties = {}
    for key in question_keys:
        algo_properties[key] = make_question_entry_schema()

    algo_properties["meta_gap_note"] = {"type": "string"}

    schema = {
        "name": "platemo_analysis",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                algo_name: {
                    "type": "object",
                    "properties": algo_properties,
                    "required": question_keys + ["meta_gap_note"],
                    "additionalProperties": False
                }
            },
            "required": [algo_name],
            "additionalProperties": False
        }
    }
    return schema


def extract_text_from_message_content(content):
    """
    Normalize provider message content into plain text.
    Handles string content and list-style content blocks.
    """
    if content is None:
        return ""

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                # Common OpenAI/OpenRouter-style content blocks
                if "text" in item and isinstance(item["text"], str):
                    parts.append(item["text"])
                elif "content" in item and isinstance(item["content"], str):
                    parts.append(item["content"])
            else:
                # Best effort for object-like blocks
                text_attr = getattr(item, "text", None)
                if isinstance(text_attr, str):
                    parts.append(text_attr)
        return "\n".join(parts).strip()

    return str(content)


def extract_json_from_text(text):
    """
    Extract JSON from model output.
    Tries:
    1. direct json.loads
    2. fenced ```json ... ```
    3. substring from first '{' to last '}'
    """
    if not text:
        return None

    text = text.strip()

    # Direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Fenced JSON
    fenced_match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if fenced_match:
        candidate = fenced_match.group(1).strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    # Broad brace extraction
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        candidate = text[first_brace:last_brace + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    return None


def validate_result_structure(parsed_json, algo_name, question_keys):
    """
    Validate returned JSON structure and collect warnings.
    This supplements the provider schema validation and also helps during fallback mode.
    """
    warnings = []
    parent_map = build_parent_map(question_keys)

    if not isinstance(parsed_json, dict):
        return ["Parsed result is not a JSON object."]

    if algo_name not in parsed_json:
        return [f"Top-level algorithm key '{algo_name}' is missing."]

    algo_block = parsed_json[algo_name]
    if not isinstance(algo_block, dict):
        return [f"Algorithm block for '{algo_name}' is not an object."]

    # Check required fields
    for key in question_keys:
        if key not in algo_block:
            warnings.append(f"Missing questionnaire key: {key}")
            continue

        entry = algo_block[key]
        if not isinstance(entry, dict):
            warnings.append(f"Entry for {key} is not an object.")
            continue

        if "answer" not in entry:
            warnings.append(f"Entry for {key} is missing 'answer'.")
        else:
            answer = entry["answer"]
            if answer not in {"1", "0", "?"}:
                warnings.append(f"Entry for {key} has invalid answer: {answer}")

        if "evidence" not in entry:
            warnings.append(f"Entry for {key} is missing 'evidence'.")
        else:
            evidence = entry["evidence"]
            if not isinstance(evidence, str) or not evidence.strip():
                warnings.append(f"Entry for {key} has empty or invalid evidence.")

    if "meta_gap_note" not in algo_block:
        warnings.append("Missing required field: meta_gap_note")
    else:
        meta_gap_note = algo_block["meta_gap_note"]
        if not isinstance(meta_gap_note, str):
            warnings.append("meta_gap_note is not a string.")

    # Basic hierarchy consistency check:
    # if a child is 1, its direct parent should usually not be 0
    for child_key, parent_key in parent_map.items():
        child_entry = algo_block.get(child_key)
        parent_entry = algo_block.get(parent_key)
        if not isinstance(child_entry, dict) or not isinstance(parent_entry, dict):
            continue

        child_answer = child_entry.get("answer")
        parent_answer = parent_entry.get("answer")

        if child_answer == "1" and parent_answer == "0":
            warnings.append(
                f"Hierarchy inconsistency: child {child_key}=1 while parent {parent_key}=0"
            )

    return warnings


def count_input_stats(text, used_files):
    return {
        "characters": len(text),
        "words": len(text.split()),
        "lines": text.count("\n"),
        "files_appended": len(used_files)
    }


def print_input_stats(text, used_files):
    stats = count_input_stats(text, used_files)
    print("\n--- Input Stats ---")
    print(f"Characters:     {stats['characters']:,}")
    print(f"Words:          {stats['words']:,}")
    print(f"Lines:          {stats['lines']:,}")
    print(f"Files Appended: {stats['files_appended']}")
    print("-------------------\n")
    return stats


def build_file_manifest(used_files):
    if not used_files:
        return "[No files listed]"
    return "\n".join(f"- {path}" for path in used_files)


def save_text(filepath, text):
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(text)


def save_json(filepath, data):
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def save_results(
    model_id,
    algo_name,
    full_response_data,
    final_json_str,
    parsed_json,
    reasoning_text,
    full_input,
    dynamic_schema,
    used_files,
    validation_warnings,
    mode_used
):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_model_name = model_id.split(":")[0].replace("/", "_")

    base_output_dir = os.path.join(BASE_DIR, "Results")
    full_resp_dir = os.path.join(base_output_dir, "FullResponse", safe_model_name, algo_name)
    result_dir = os.path.join(base_output_dir, "Result", safe_model_name, algo_name)
    reasoning_dir = os.path.join(base_output_dir, "Reasoning", safe_model_name, algo_name)
    input_dir = os.path.join(base_output_dir, "Input", safe_model_name, algo_name)
    metadata_dir = os.path.join(base_output_dir, "Metadata", safe_model_name, algo_name)

    for folder in [full_resp_dir, result_dir, reasoning_dir, input_dir, metadata_dir]:
        os.makedirs(folder, exist_ok=True)

    # Save full API response
    save_json(os.path.join(full_resp_dir, f"{timestamp}.json"), full_response_data)

    # Save parsed result or raw output
    if parsed_json is not None:
        save_json(os.path.join(result_dir, f"{timestamp}.json"), parsed_json)
    else:
        save_text(os.path.join(result_dir, f"{timestamp}_raw.txt"), final_json_str or "")

    # Save provider reasoning if available
    if reasoning_text:
        if not isinstance(reasoning_text, str):
            reasoning_text = str(reasoning_text)
        save_text(os.path.join(reasoning_dir, f"{timestamp}.md"), reasoning_text)

    # Save the full input that was sent
    save_text(os.path.join(input_dir, f"{timestamp}.txt"), full_input)

    # Save metadata
    metadata = {
        "model_id": model_id,
        "algorithm_name": algo_name,
        "timestamp": timestamp,
        "mode_used": mode_used,
        "used_files": used_files,
        "validation_warnings": validation_warnings,
        "schema": dynamic_schema,
        "input_stats": count_input_stats(full_input, used_files)
    }
    save_json(os.path.join(metadata_dir, f"{timestamp}.json"), metadata)


def build_full_input(base_prompt, questionnaire, algo_name, algo_code, utils_code, core_code, used_files):
    final_prompt = base_prompt.replace("[X]", algo_name)
    file_manifest = build_file_manifest(used_files)

    return (
        f"### TASK INSTRUCTIONS\n"
        f"{final_prompt}\n\n"
        f"### FILES INCLUDED\n"
        f"{file_manifest}\n\n"
        f"### ALGORITHM SOURCE CODE\n"
        f"{algo_code}\n\n"
        f"### UTILITY FILES\n"
        f"{utils_code}\n\n"
        f"### CORE PLATEMO FILES\n"
        f"{core_code}\n\n"
        f"### QUESTIONNAIRE\n"
        f"{questionnaire}"
    )


# === MAIN LOGIC ===

def run_analysis():
    try:
        base_prompt = read_text_file(PROMPT_FILE)
        questionnaire = read_text_file(QUESTIONNAIRE_FILE)
    except Exception as e:
        print(f"Error loading prompt/questionnaire files: {e}")
        return

    question_keys = extract_questionnaire_keys(questionnaire)
    if not question_keys:
        print("No questionnaire keys were found. Aborting.")
        return

    with OpenRouter(api_key=API_KEY) as sdk:
        for model_id in MODELS_TO_USE:
            print(f"\n{'=' * 60}")
            print(f"STARTING MODEL: {model_id}")
            print(f"{'=' * 60}")

            for algo_name in ALGO_MISSING_LIST:
                print(f"\nProcessing {algo_name}...")
                all_used_files = []

                # 1. Gather algorithm code
                folder = find_actual_folder(ALGO_PATH, algo_name)
                algo_code, algo_files = get_code_from_directory(folder)
                all_used_files.extend(algo_files)

                # 2. Gather utility files
                utils_code, util_files = get_code_from_directory(UTILS_PATH)
                all_used_files.extend(util_files)

                # 3. Gather core PlatEMO files
                core_code = ""
                for specific_file in [ALGORITHM_FILE, PROBLEM_FILE, SOLUTION_FILE]:
                    if os.path.exists(specific_file):
                        content, rel_path = get_formatted_file_content(specific_file)
                        core_code += content
                        if rel_path:
                            all_used_files.append(rel_path)

                all_used_files = dedupe_preserve_order(all_used_files)

                # 4. Construct prompt input
                full_input = build_full_input(
                    base_prompt=base_prompt,
                    questionnaire=questionnaire,
                    algo_name=algo_name,
                    algo_code=algo_code,
                    utils_code=utils_code,
                    core_code=core_code,
                    used_files=all_used_files
                )

                dynamic_schema = generate_json_schema(questionnaire, algo_name)
                print_input_stats(full_input, all_used_files)

                # 5. Send request with strict JSON schema, then fallback if needed
                response = None
                mode_used = None

                try:
                    print("Attempting strict JSON Schema mode...")
                    response = sdk.chat.send(
                        messages=[{"role": "user", "content": full_input}],
                        model=model_id,
                        temperature=TEMPERATURE,
                        max_completion_tokens=MAX_TOKENS,
                        reasoning={"effort": "high"},
                        response_format={
                            "type": "json_schema",
                            "json_schema": dynamic_schema
                        },
                        provider={"require_parameters": True, "sort": "price"}
                    )
                    mode_used = "json_schema"
                except Exception as e:
                    print(f"Strict mode failed ({e}). Falling back to standard JSON mode...")
                    try:
                        response = sdk.chat.send(
                            messages=[{"role": "user", "content": full_input}],
                            model=model_id,
                            temperature=TEMPERATURE,
                            max_completion_tokens=MAX_TOKENS,
                            reasoning={"effort": "high"},
                            response_format={"type": "json_object"},
                            provider={"sort": "price"}
                        )
                        mode_used = "json_object_fallback"
                    except Exception as fallback_e:
                        print(f"Fallback also failed for {algo_name} with model {model_id}: {fallback_e}")
                        continue

                if response is None:
                    print("No response received.")
                    continue

                # 6. Extract data
                try:
                    msg = response.choices[0].message
                    final_json_str = extract_text_from_message_content(getattr(msg, "content", None))

                    reasoning_text = getattr(msg, "reasoning", None)
                    if not reasoning_text:
                        reasoning_text = getattr(msg, "reasoning_content", None)

                    try:
                        response_dict = response.model_dump()
                    except AttributeError:
                        try:
                            response_dict = json.loads(response.model_dump_json())
                        except Exception:
                            response_dict = {"raw_response_repr": str(response)}

                    parsed_json = extract_json_from_text(final_json_str)
                    validation_warnings = []

                    if parsed_json is None:
                        validation_warnings.append("Could not parse JSON from model output.")
                    else:
                        validation_warnings.extend(
                            validate_result_structure(parsed_json, algo_name, question_keys)
                        )

                    save_results(
                        model_id=model_id,
                        algo_name=algo_name,
                        full_response_data=response_dict,
                        final_json_str=final_json_str,
                        parsed_json=parsed_json,
                        reasoning_text=reasoning_text,
                        full_input=full_input,
                        dynamic_schema=dynamic_schema,
                        used_files=all_used_files,
                        validation_warnings=validation_warnings,
                        mode_used=mode_used
                    )

                    if validation_warnings:
                        print(f"Done: {algo_name} (with {len(validation_warnings)} validation warning(s))")
                        for warning in validation_warnings[:10]:
                            print(f"  - {warning}")
                        if len(validation_warnings) > 10:
                            print(f"  - ... and {len(validation_warnings) - 10} more")
                    else:
                        print(f"Done: {algo_name}")

                except Exception as e:
                    print(f"Error extracting/saving data for {algo_name}: {e}")

                time.sleep(2)


if __name__ == "__main__":
    run_analysis()
