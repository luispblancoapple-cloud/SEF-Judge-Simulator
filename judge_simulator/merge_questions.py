"""Validate and merge LLM-generated judge questions into questions_bank.js.

Usage from the repository root:
    python judge_simulator/merge_questions.py custom_judge_questions.json --dry-run
    python judge_simulator/merge_questions.py custom_judge_questions.json
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

BANK_PATH = Path(__file__).resolve().parent / "questions_bank.js"
RUBRIC_PATH = Path(__file__).resolve().parent / "rubric_engine.js"

VALID_DIFFICULTIES = {"standard", "hard", "adversarial"}
VALID_PERSONAS = {"generalist", "astrophysics", "ml_cv", "rigor"}
VALID_ROLES = {"ishaan", "luis", "advaith", "all"}


def _strip_code_fences(raw_text: str) -> str:
    stripped = raw_text.strip()
    m = re.match(r"^```(?:json)?\s*([\s\S]*?)\s*```$", stripped, flags=re.IGNORECASE)
    return m.group(1).strip() if m else stripped


def _extract_existing_ids(bank_text: str) -> set[str]:
    return {m.group(1).upper() for m in re.finditer(r'id:\s*"(Q\d+)"', bank_text)}


def _validate_and_normalize(items: list[dict], existing_ids: set[str]) -> list[dict]:
    used_ids = set(existing_ids)
    next_num = max(
        [int(qid[1:]) for qid in used_ids if re.match(r"^Q\d+$", qid)] + [42]
    ) + 1

    cleaned: list[dict] = []
    for idx, raw in enumerate(items, start=1):
        if not isinstance(raw, dict):
            raise ValueError(f"Item #{idx}: Expected a JSON object.")

        diff = str(raw.get("difficulty", "")).strip().lower()
        pers = str(raw.get("persona", "")).strip().lower()
        role = str(raw.get("role", "all")).strip().lower()

        if diff not in VALID_DIFFICULTIES:
            raise ValueError(f"Item #{idx}: Invalid difficulty '{diff}'.")
        if pers not in VALID_PERSONAS:
            raise ValueError(f"Item #{idx}: Invalid persona '{pers}'.")
        if role not in VALID_ROLES:
            raise ValueError(f"Item #{idx}: Invalid role '{role}'.")

        q_text = str(raw.get("question_text", "")).strip()
        f_text = str(raw.get("follow_up_prompt", "")).strip()
        m_text = str(raw.get("model_answer", "")).strip()
        if len(q_text) < 15 or len(f_text) < 10 or len(m_text) < 40:
            raise ValueError(f"Item #{idx}: question_text, follow_up_prompt, or model_answer is too short.")

        def _norm_rubric(key: str, min_items: int, need_display: bool = False) -> list[dict]:
            arr = raw.get(key)
            if not isinstance(arr, list) or len(arr) < min_items:
                raise ValueError(f"Item #{idx}: '{key}' must have at least {min_items} item(s).")
            out = []
            for entry in arr:
                if not isinstance(entry, dict) or not entry.get("label") or not entry.get("patterns"):
                    raise ValueError(f"Item #{idx}: Each '{key}' entry requires 'label' and 'patterns'.")
                obj = {
                    "label": str(entry["label"]).strip(),
                    "patterns": [str(p).strip() for p in entry["patterns"] if str(p).strip()],
                }
                if need_display:
                    obj["display"] = str(entry.get("display") or entry["label"]).strip()
                out.append(obj)
            return out

        req_concepts = _norm_rubric("required_concepts", 2)
        quant_anchors = _norm_rubric("quantitative_anchors", 1, need_display=True)
        req_caveats = _norm_rubric("required_caveats", 1)
        anti_patterns = _norm_rubric("anti_patterns", 0) if raw.get("anti_patterns") else []

        qid = str(raw.get("id", "")).strip().upper()
        if not qid or qid in used_ids:
            while f"Q{next_num}" in used_ids:
                next_num += 1
            qid = f"Q{next_num}"
            next_num += 1
        used_ids.add(qid)

        cleaned.append(
            {
                "id": qid,
                "difficulty": diff,
                "persona": pers,
                "role": role,
                "topic": str(raw.get("topic") or "Custom Judge Topic").strip(),
                "question_text": q_text,
                "follow_up_prompt": f_text,
                "required_concepts": req_concepts,
                "quantitative_anchors": quant_anchors,
                "required_caveats": req_caveats,
                "anti_patterns": anti_patterns,
                "model_answer": m_text,
            }
        )
    return cleaned


def _verify_with_node(questions: list[dict]) -> None:
    node_bin = shutil.which("node")
    if not node_bin:
        print("[WARN] Node.js not found on PATH; skipping JS rubric self-score verification.")
        return

    rubric_url = RUBRIC_PATH.as_uri()
    payload = json.dumps(questions)
    script = (
        f"import {{ scoreResponse }} from {json.dumps(rubric_url)};\n"
        f"const qs = {payload};\n"
        "for (const q of qs) {\n"
        "  const res = scoreResponse({ question: q, transcript: q.model_answer, strictness: 'standard', speakingSeconds: 45 });\n"
        "  if (res.overallScore < 75) {\n"
        "    console.error(`Low gold-answer self-score on ${q.id}: ${res.overallScore}/100`, res.gaps);\n"
        "    process.exit(2);\n"
        "  }\n"
        "}\n"
        "console.log(`Node rubric self-check passed for ${qs.length} new question(s).`);\n"
    )
    proc = subprocess.run([node_bin, "--input-type=module", "-e", script], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Node rubric check failed:\n{proc.stdout}\n{proc.stderr}")
    print(proc.stdout.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate & merge LLM-generated questions into questions_bank.js")
    parser.add_argument("json_file", type=Path, help="Path to JSON file containing an array of question objects")
    parser.add_argument("--dry-run", action="store_true", help="Validate without modifying questions_bank.js")
    args = parser.parse_args()

    raw_text = args.json_file.read_text(encoding="utf-8")
    parsed = json.loads(_strip_code_fences(raw_text))
    items = parsed if isinstance(parsed, list) else [parsed]

    bank_text = BANK_PATH.read_text(encoding="utf-8")
    existing_ids = _extract_existing_ids(bank_text)
    cleaned = _validate_and_normalize(items, existing_ids)
    _verify_with_node(cleaned)

    if args.dry_run:
        print(f"[DRY RUN] Validated {len(cleaned)} question(s): {[q['id'] for q in cleaned]}. No files modified.")
        return

    closing_idx = bank_text.rfind("];")
    if closing_idx == -1:
        raise RuntimeError("Could not locate closing '];' of QUESTIONS_BANK in questions_bank.js")

    formatted_entries = ",\n".join("  " + json.dumps(q, indent=2, ensure_ascii=False).replace("\n", "\n  ") for q in cleaned)
    before = bank_text[:closing_idx].rstrip()
    if not before.endswith(","):
        before += ","
    new_bank_text = f"{before}\n{formatted_entries}\n{bank_text[closing_idx:]}"
    BANK_PATH.write_text(new_bank_text, encoding="utf-8")

    node_bin = shutil.which("node")
    if node_bin:
        subprocess.run([node_bin, "--check", str(BANK_PATH)], check=True)

    print(f"Successfully merged {len(cleaned)} question(s) ({[q['id'] for q in cleaned]}) into {BANK_PATH.name}.")


if __name__ == "__main__":
    main()
