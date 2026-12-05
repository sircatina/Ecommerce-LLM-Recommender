import json
import time
from pathlib import Path

import requests
import yaml

from jsonschema import Draft202012Validator


ROOT_DIR = Path(__file__).resolve().parents[1]

with open(ROOT_DIR / "config.yaml", encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)

LLM_CONFIG = CONFIG["llm"]

CANDIDATE_COUNT = CONFIG["recommendation"]["candidate_count"]


def reject_duplicate_keys(pairs):

    result = {}

    for key, value in pairs:

        if key in result:
            raise ValueError(
                f"Duplicate JSON key: {key}"
            )

        result[key] = value

    return result


class LLMScorer:

    def __init__(self):

        self.model = LLM_CONFIG["scoring_model"]

        self.base_url = (
            LLM_CONFIG["base_url"].rstrip("/")
        )

        self.timeout = LLM_CONFIG["timeout_seconds"]

        self.max_retries = LLM_CONFIG["max_retries"]

        self.session = requests.Session()

        prompt_path = (
            ROOT_DIR
            / "prompts"
            / "scoring_prompt.txt"
        )

        self.system_prompt = prompt_path.read_text(
            encoding="utf-8"
        ).strip()

        if not self.system_prompt:
            raise ValueError("Empty scoring prompt.")


    def prepare_input(self, profile, candidates):

        if len(candidates) != CANDIDATE_COUNT:

            raise ValueError(
                f"Expected {CANDIDATE_COUNT} candidates."
            )

        product_ids = [
            product["parent_asin"]
            for product in candidates
        ]

        if len(set(product_ids)) != len(product_ids):

            raise ValueError(
                "Duplicate candidate products."
            )

        history_ids = {
            item["parent_asin"]
            for item in profile["history"]
        }

        if history_ids.intersection(product_ids):

            raise ValueError(
                "Candidates overlap with user history."
            )

        candidate_mapping = {}

        compact_candidates = []

        for index, product in enumerate(
            candidates,
            start=1
        ):

            alias = f"P{index:02d}"

            candidate_mapping[alias] = product

            compact_candidates.append({
                "id": alias,
                "title": product["title"],
                "categories": product["categories"],
                "features": product["features"][:2]
            })

        compact_history = [
            {
                "title": item["product_title"],
                "rating": item["rating"],
                "categories": item["categories"],
                "review": item["review_text"]
            }
            for item in profile["history"]
        ]

        input_data = {
            "user_history": compact_history,
            "candidate_products": compact_candidates
        }

        return input_data, candidate_mapping


    def build_schema(self, aliases):

        return {
            "type": "object",

            "properties": {
                "scores": {
                    "type": "object",

                    "properties": {
                        alias: {
                            "type": "integer",
                            "minimum": 0,
                            "maximum": 10
                        }
                        for alias in aliases
                    },

                    "required": aliases,

                    "additionalProperties": False
                }
            },

            "required": ["scores"],

            "additionalProperties": False
        }


    def build_payload(
        self,
        input_data,
        aliases,
        previous_errors=None
    ):

        user_prompt = (
            "Assign a semantic relevance score "
            "to every candidate product.\n\n"

            "Required candidate IDs:\n"

            + ", ".join(aliases)

            + "\n\nReturn one integer score per ID.\n\n"

            + json.dumps(
                input_data,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False
            )
        )

        if previous_errors:

            user_prompt += (
                "\n\nThe previous response was invalid. "
                "Correct these validation errors:\n"

                + "\n".join(previous_errors)

                + "\nReturn the complete corrected object."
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
                    "content": user_prompt
                }
            ],

            "format": self.build_schema(aliases),

            "stream": False,

            "keep_alive": LLM_CONFIG["keep_alive"],

            "options": {
                "temperature": LLM_CONFIG["temperature"],

                "num_ctx": LLM_CONFIG["scoring_num_ctx"],

                "num_predict": (
                    LLM_CONFIG["scoring_num_predict"]
                ),

                "seed": CONFIG["project"]["random_seed"]
            }
        }


    def request_scores(self, payload):

        start = time.perf_counter()

        errors = []
        parsed = None
        raw_response = None
        result = {}

        try:

            response = self.session.post(
                self.base_url + "/api/chat",
                json=payload,
                timeout=self.timeout
            )

            response.raise_for_status()

            result = response.json()

            raw_response = result["message"]["content"]

            parsed = json.loads(
                raw_response,
                object_pairs_hook=reject_duplicate_keys
            )

            validator = Draft202012Validator(
                payload["format"]
            )

            for error in validator.iter_errors(parsed):

                path = ".".join(
                    str(part)
                    for part in error.absolute_path
                )

                errors.append(
                    f"{path or 'root'}: {error.message}"
                )

            if result.get("done_reason") == "length":

                errors.append(
                    "Generation token limit reached."
                )

        except (
            requests.RequestException,
            ValueError,
            TypeError,
            KeyError
        ) as error:

            errors.append(str(error))

        return {
            "valid": not errors,

            "errors": errors,

            "raw_response": raw_response,

            "parsed": parsed,

            "statistics": {
                "latency_ms": (
                    time.perf_counter() - start
                ) * 1000,

                "input_tokens": result.get(
                    "prompt_eval_count", 0
                ),

                "output_tokens": result.get(
                    "eval_count", 0
                ),

                "model_load_seconds": (
                    result.get("load_duration", 0) / 1e9
                ),

                "generation_seconds": (
                    result.get("eval_duration", 0) / 1e9
                ),

                "done_reason": result.get("done_reason")
            }
        }


    def score(self, profile, candidates):

        start = time.perf_counter()

        input_data, candidate_mapping = (
            self.prepare_input(profile, candidates)
        )

        aliases = list(candidate_mapping.keys())

        attempts = []

        previous_errors = None

        scores = None

        for attempt_index in range(
            self.max_retries + 1
        ):

            payload = self.build_payload(
                input_data,
                aliases,
                previous_errors
            )

            attempt = self.request_scores(payload)

            attempt["attempt_number"] = attempt_index + 1

            attempts.append(attempt)

            if attempt["valid"]:

                scores = attempt["parsed"]["scores"]

                break

            previous_errors = attempt["errors"]

        fallback_used = scores is None

        scored_candidates = []

        for alias, product in candidate_mapping.items():

            scored_candidates.append({
                **product,

                "alias": alias,

                "llm_score": (
                    scores[alias]
                    if scores is not None
                    else None
                )
            })

        return {
            "user_id": profile["user_id"],

            "stage": profile["stage"],

            "model": self.model,

            "valid": not fallback_used,

            "fallback_used": fallback_used,

            "attempt_count": len(attempts),

            "retry_count": len(attempts) - 1,

            "attempts": attempts,

            "scored_candidates": scored_candidates,

            "statistics": {
                "total_latency_ms": (
                    time.perf_counter() - start
                ) * 1000,

                "total_input_tokens": sum(
                    attempt["statistics"]["input_tokens"]
                    for attempt in attempts
                ),

                "total_output_tokens": sum(
                    attempt["statistics"]["output_tokens"]
                    for attempt in attempts
                )
            }
        }


    def close(self):

        self.session.close()