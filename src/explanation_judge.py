import argparse
import hashlib
import json
import time
from pathlib import Path

import pandas as pd
import requests
import yaml

from jsonschema import Draft202012Validator
from tqdm import tqdm


ROOT_DIR = Path(__file__).resolve().parents[1]

with open(ROOT_DIR / "config.yaml", encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)

JUDGE_CONFIG = CONFIG["explanation_judge"]

MODEL = JUDGE_CONFIG["model"]

BASE_URL = CONFIG["llm"]["base_url"].rstrip("/")

SEED = CONFIG["project"]["random_seed"]

OUTPUT_DIR = (
    ROOT_DIR / "results/explanation_evaluation"
)

ANNOTATIONS_PATH = (
    OUTPUT_DIR / "explanation_annotations.csv"
)

CACHE_PATH = (
    OUTPUT_DIR / "judge_results.jsonl"
)

SUMMARY_PATH = (
    OUTPUT_DIR / "judge_summary.json"
)

PROMPT_PATH = (
    ROOT_DIR / "prompts/explanation_judge_prompt.txt"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "relevance_score": {
            "type": "integer",
            "minimum": 1,
            "maximum": 5
        },
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {
                        "type": "string",
                        "minLength": 1
                    },
                    "status": {
                        "type": "string",
                        "enum": [
                            "SUPPORTED",
                            "UNSUPPORTED",
                            "CONTRADICTED"
                        ]
                    },
                    "justification": {
                        "type": "string",
                        "minLength": 1
                    }
                },
                "required": [
                    "claim",
                    "status",
                    "justification"
                ],
                "additionalProperties": False
            }
        },
        "notes": {
            "type": "string",
            "minLength": 1
        }
    },
    "required": [
        "relevance_score",
        "claims",
        "notes"
    ],
    "additionalProperties": False
}


def reject_duplicate_keys(pairs):

    result = {}

    for key, value in pairs:

        if key in result:

            raise ValueError(
                f"Duplicate JSON key: {key}"
            )

        result[key] = value

    return result


def parse_arguments():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["pilot", "full"],
        default="pilot"
    )

    return parser.parse_args()


def load_annotations():

    if not ANNOTATIONS_PATH.exists():

        raise FileNotFoundError(
            "Annotation sample not found. Run "
            "explanation_evaluation.py --mode prepare first."
        )

    data = pd.read_csv(
        ANNOTATIONS_PATH,
        encoding="utf-8-sig",
        dtype={
            "user_id": str,
            "parent_asin": str
        }
    )

    required_columns = [
        "annotation_id",
        "user_id",
        "parent_asin",
        "product_title",
        "explanation",
        "user_profile",
        "catalog_data",
        "history_evidence",
        "catalog_evidence",
        "relevance_score",
        "supported_claims",
        "unsupported_claims",
        "notes"
    ]

    missing = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing:

        raise ValueError(
            f"Missing columns: {missing}"
        )

    expected_count = CONFIG["evaluation"][
        "manual_explanation_samples"
    ]

    if len(data) != expected_count:

        raise ValueError(
            f"Expected {expected_count} explanations, "
            f"found {len(data)}."
        )

    if data["annotation_id"].duplicated().any():

        raise ValueError(
            "Duplicate annotation identifiers."
        )

    if data.duplicated(
        ["user_id", "parent_asin"]
    ).any():

        raise ValueError(
            "Duplicate user-product explanations."
        )

    for column in (
        "relevance_score",
        "supported_claims",
        "unsupported_claims"
    ):

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        ).astype("Int64")

    data["notes"] = data["notes"].astype("object")

    return data


def build_judge_input(row):

    return {
        "recommended_product": {
            "title": row["product_title"],
            "catalog_information": json.loads(
                row["catalog_data"]
            )
        },
        "user_profile": json.loads(
            row["user_profile"]
        ),
        "selected_history_evidence": json.loads(
            row["history_evidence"]
        ),
        "selected_catalog_evidence": json.loads(
            row["catalog_evidence"]
        ),
        "explanation": row["explanation"]
    }


def build_fingerprint(input_data, system_prompt):

    fingerprint_data = {
        "model": MODEL,
        "judge_config": JUDGE_CONFIG,
        "seed": SEED,
        "system_prompt": system_prompt,
        "response_schema": RESPONSE_SCHEMA,
        "input_data": input_data
    }

    serialized = json.dumps(
        fingerprint_data,
        sort_keys=True,
        ensure_ascii=False
    )

    return hashlib.sha256(
        serialized.encode("utf-8")
    ).hexdigest()


def load_cache():

    cache = {}

    if not CACHE_PATH.exists():

        return cache

    with open(CACHE_PATH, encoding="utf-8") as file:

        for line in file:

            if not line.strip():

                continue

            record = json.loads(line)

            if record["valid"]:

                cache[record["fingerprint"]] = record

    return cache


def append_cache(record):

    with open(
        CACHE_PATH,
        "a",
        encoding="utf-8"
    ) as file:

        file.write(
            json.dumps(
                record,
                ensure_ascii=False,
                allow_nan=False
            ) + "\n"
        )

        file.flush()


class ExplanationJudge:

    def __init__(self):

        self.model = MODEL

        self.system_prompt = PROMPT_PATH.read_text(
            encoding="utf-8"
        )

        self.session = requests.Session()

        self.validator = Draft202012Validator(
            RESPONSE_SCHEMA
        )

    def build_payload(
        self,
        input_data,
        previous_errors=None
    ):

        user_content = json.dumps(
            input_data,
            ensure_ascii=False
        )

        if previous_errors:

            user_content += (
                "\n\nYour previous response was invalid. "
                "Correct the following errors:\n"
                + "\n".join(previous_errors)
            )

        return {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": self.system_prompt
                },
                {
                    "role": "user",
                    "content": user_content
                }
            ],
            "format": RESPONSE_SCHEMA,
            "stream": False,
            "think": False,
            "keep_alive": JUDGE_CONFIG["keep_alive"],
            "options": {
                "temperature": JUDGE_CONFIG[
                    "temperature"
                ],
                "num_ctx": JUDGE_CONFIG[
                    "num_ctx"
                ],
                "num_predict": JUDGE_CONFIG[
                    "num_predict"
                ],
                "seed": SEED
            }
        }

    def validate_response(self, parsed):

        errors = [
            error.message
            for error in self.validator.iter_errors(
                parsed
            )
        ]

        if errors:

            return errors

        if not parsed["notes"].strip():

            errors.append(
                "Empty overall justification."
            )

        normalized_claims = []

        for claim in parsed["claims"]:

            normalized = (
                " ".join(
                    claim["claim"].lower().split()
                ).rstrip(".")
            )

            if not normalized:

                errors.append(
                    "Empty claim."
                )

            if not claim["justification"].strip():

                errors.append(
                    "Empty claim justification."
                )

            normalized_claims.append(normalized)

        if len(normalized_claims) != len(
            set(normalized_claims)
        ):

            errors.append(
                "Duplicate claims."
            )

        return errors

    def request_judgment(
        self,
        input_data,
        previous_errors=None
    ):

        start = time.perf_counter()

        raw_response = None

        parsed = None

        errors = []

        response_data = {}

        try:

            response = self.session.post(
                f"{BASE_URL}/api/chat",
                json=self.build_payload(
                    input_data,
                    previous_errors
                ),
                timeout=JUDGE_CONFIG[
                    "timeout_seconds"
                ]
            )

            response.raise_for_status()

            response_data = response.json()

            raw_response = response_data[
                "message"
            ]["content"]

            if response_data.get(
                "done_reason"
            ) == "length":

                raise ValueError(
                    "Response truncated by token limit."
                )

            parsed = json.loads(
                raw_response,
                object_pairs_hook=reject_duplicate_keys
            )

            errors = self.validate_response(
                parsed
            )

        except (
            requests.RequestException,
            ValueError,
            TypeError,
            KeyError
        ) as error:

            errors.append(str(error))

        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        return {
            "valid": not errors,
            "errors": errors,
            "raw_response": raw_response,
            "parsed": parsed,
            "statistics": {
                "latency_ms": latency_ms,
                "input_tokens": response_data.get(
                    "prompt_eval_count", 0
                ),
                "output_tokens": response_data.get(
                    "eval_count", 0
                ),
                "done_reason": response_data.get(
                    "done_reason"
                )
            }
        }

    def evaluate(self, input_data):

        attempts = []

        previous_errors = None

        max_attempts = (
            JUDGE_CONFIG["max_retries"] + 1
        )

        for _ in range(max_attempts):

            result = self.request_judgment(
                input_data,
                previous_errors
            )

            attempts.append(result)

            if result["valid"]:

                break

            previous_errors = result["errors"]

        final_attempt = attempts[-1]

        statistics = {
            "attempt_count": len(attempts),
            "retry_count": len(attempts) - 1,
            "total_latency_ms": sum(
                attempt["statistics"]["latency_ms"]
                for attempt in attempts
            ),
            "total_input_tokens": sum(
                attempt["statistics"]["input_tokens"]
                for attempt in attempts
            ),
            "total_output_tokens": sum(
                attempt["statistics"]["output_tokens"]
                for attempt in attempts
            )
        }

        if not final_attempt["valid"]:

            return {
                "valid": False,
                "model": self.model,
                "attempts": attempts,
                "statistics": statistics,
                "judgment": None
            }

        parsed = final_attempt["parsed"]

        claims = parsed["claims"]

        supported = sum(
            claim["status"] == "SUPPORTED"
            for claim in claims
        )

        unsupported = sum(
            claim["status"] == "UNSUPPORTED"
            for claim in claims
        )

        contradicted = sum(
            claim["status"] == "CONTRADICTED"
            for claim in claims
        )

        judgment = {
            "relevance_score": parsed[
                "relevance_score"
            ],
            "supported_claims": supported,

            # Both unsupported and contradicted claims
            # are counted as ungrounded claims.
            "unsupported_claims": (
                unsupported + contradicted
            ),

            "unsupported_only_claims": unsupported,
            "contradicted_claims": contradicted,
            "total_claims": len(claims),
            "claims": claims,
            "notes": parsed["notes"]
        }

        return {
            "valid": True,
            "model": self.model,
            "attempts": attempts,
            "statistics": statistics,
            "judgment": judgment
        }

    def close(self):

        self.session.close()


def update_annotation(data, index, judgment):

    data.at[index, "relevance_score"] = (
        judgment["relevance_score"]
    )

    data.at[index, "supported_claims"] = (
        judgment["supported_claims"]
    )

    data.at[index, "unsupported_claims"] = (
        judgment["unsupported_claims"]
    )

    data.at[index, "notes"] = judgment["notes"]


def clear_annotation(data, index):

    for column in (
        "relevance_score",
        "supported_claims",
        "unsupported_claims",
        "notes"
    ):

        data.at[index, column] = pd.NA


def save_annotations(data):

    temporary_path = ANNOTATIONS_PATH.with_suffix(
        ".tmp"
    )

    data.to_csv(
        temporary_path,
        index=False,
        encoding="utf-8-sig"
    )

    temporary_path.replace(
        ANNOTATIONS_PATH
    )


def main():

    args = parse_arguments()

    start = time.perf_counter()

    data = load_annotations()

    cache = load_cache()

    judge = ExplanationJudge()

    if args.mode == "pilot":

        selected_indices = data.index[
            :JUDGE_CONFIG["pilot_samples"]
        ].tolist()

    else:

        selected_indices = data.index.tolist()

    print("\nLLM-AS-A-JUDGE EVALUATION")

    print("Mode:", args.mode)

    print("Judge model:", MODEL)

    print("Available explanations:", len(data))

    print(
        "Selected explanations:",
        len(selected_indices)
    )

    valid_count = 0

    failed_count = 0

    cached_count = 0

    selected_records = []

    try:

        for index in tqdm(
            selected_indices,
            desc="Evaluating explanations"
        ):

            row = data.loc[index]

            input_data = build_judge_input(row)

            fingerprint = build_fingerprint(
                input_data,
                judge.system_prompt
            )

            if fingerprint in cache:

                record = cache[fingerprint]

                cached_count += 1

            else:

                result = judge.evaluate(
                    input_data
                )

                record = {
                    "annotation_id": int(
                        row["annotation_id"]
                    ),
                    "user_id": row["user_id"],
                    "parent_asin": row["parent_asin"],
                    "fingerprint": fingerprint,
                    "input_data": input_data,
                    **result
                }

                append_cache(record)

                if record["valid"]:

                    cache[fingerprint] = record

            selected_records.append(record)

            if record["valid"]:

                update_annotation(
                    data,
                    index,
                    record["judgment"]
                )

                valid_count += 1

            else:

                clear_annotation(
                    data,
                    index
                )

                failed_count += 1

                tqdm.write(
                    "Failed annotation: "
                    + str(row["annotation_id"])
                )

            save_annotations(data)

    finally:

        judge.close()

    valid_records = [
        record
        for record in selected_records
        if record["valid"]
    ]

    judgments = [
        record["judgment"]
        for record in valid_records
    ]

    supported = sum(
        item["supported_claims"]
        for item in judgments
    )

    unsupported = sum(
        item["unsupported_claims"]
        for item in judgments
    )

    contradicted = sum(
        item["contradicted_claims"]
        for item in judgments
    )

    total_claims = supported + unsupported

    summary = {
        "mode": args.mode,
        "evaluation_method": "LLM-as-a-Judge",
        "judge_model": MODEL,
        "selected_explanations": len(
            selected_indices
        ),
        "valid_evaluations": valid_count,
        "failed_evaluations": failed_count,
        "reused_evaluations": cached_count,
        "new_evaluations": (
            len(selected_indices) - cached_count
        ),
        "mean_relevance_score": (
            sum(
                item["relevance_score"]
                for item in judgments
            ) / valid_count
            if valid_count else None
        ),
        "supported_claims": supported,
        "unsupported_claims": unsupported,
        "contradicted_claims": contradicted,
        "total_claims": total_claims,
        "faithfulness": (
            supported / total_claims
            if total_claims else None
        ),
        "hallucination_rate": (
            unsupported / total_claims
            if total_claims else None
        ),
        "total_llm_requests_for_selected": sum(
            record["statistics"]["attempt_count"]
            for record in selected_records
        ),
        "mean_judge_latency_ms": (
            sum(
                record["statistics"][
                    "total_latency_ms"
                ]
                for record in selected_records
            ) / len(selected_records)
            if selected_records else None
        ),
        "elapsed_run_seconds": (
            time.perf_counter() - start
        )
    }

    with open(
        SUMMARY_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    print("\nJUDGE EVALUATION SUMMARY")

    print(
        json.dumps(
            summary,
            indent=4,
            ensure_ascii=False
        )
    )

    print(
        "\nUpdated annotations:",
        ANNOTATIONS_PATH
    )

    print(
        "Detailed judgments:",
        CACHE_PATH
    )

    print(
        "Summary:",
        SUMMARY_PATH
    )

    if failed_count:

        print(
            "\nSome evaluations failed. "
            "Run the same command again to retry them."
        )

    elif args.mode == "pilot":

        print(
            "\nPilot completed. "
            "Inspect judgments before running full mode."
        )

    else:

        print(
            "\nAll explanations evaluated successfully."
        )

        print(
            "Run explanation_evaluation.py "
            "--mode evaluate to calculate final metrics."
        )


if __name__ == "__main__":

    main()