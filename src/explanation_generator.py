import json
import time
from pathlib import Path

import requests
import yaml

from jsonschema import Draft202012Validator

from llm_scorer import reject_duplicate_keys


ROOT_DIR = Path(__file__).resolve().parents[1]

with open(ROOT_DIR / "config.yaml", encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)

LLM_CONFIG = CONFIG["llm"]

FINAL_COUNT = CONFIG["recommendation"]["final_count"]


class ExplanationGenerator:

    def __init__(self):

        self.model = LLM_CONFIG["explanation_model"]

        self.base_url = (
            LLM_CONFIG["base_url"].rstrip("/")
        )

        self.timeout = LLM_CONFIG["timeout_seconds"]

        self.max_retries = LLM_CONFIG["max_retries"]

        self.max_words = LLM_CONFIG[
            "max_explanation_words"
        ]

        self.session = requests.Session()

        self.evidence_prompt = (
            ROOT_DIR
            / "prompts"
            / "evidence_selection_prompt.txt"
        ).read_text(encoding="utf-8").strip()

        self.explanation_prompt = (
            ROOT_DIR
            / "prompts"
            / "explanation_prompt.txt"
        ).read_text(encoding="utf-8").strip()

        if not self.evidence_prompt:
            raise ValueError("Empty evidence prompt.")

        if not self.explanation_prompt:
            raise ValueError("Empty explanation prompt.")


    def build_history(self, profile):

        history = {}

        for index, item in enumerate(
            profile["history"],
            start=1
        ):

            alias = f"H{index:02d}"

            history[alias] = {
                "parent_asin": item["parent_asin"],
                "title": item["product_title"],
                "rating": item["rating"],
                "categories": item["categories"],
                "review_title": item["review_title"],
                "review": item["review_text"]
            }

        return history


    def build_catalog_evidence(self, product):

        evidence = {}

        def add_evidence(field, value):

            if not isinstance(value, str):
                return

            value = value.strip()

            if not value:
                return

            alias = f"C{len(evidence) + 1:02d}"

            evidence[alias] = {
                "field": field,
                "value": value
            }

        add_evidence(
            "title",
            product["title"]
        )

        for category in product.get(
            "categories", []
        ):

            add_evidence(
                "categories",
                category
            )

        for feature in product.get(
            "features", []
        ):

            add_evidence(
                "features",
                feature
            )

        add_evidence(
            "description",
            product.get("description", "")
        )

        add_evidence(
            "store",
            product.get("store", "")
        )

        return evidence


    def request_llm(
        self,
        system_prompt,
        input_data,
        schema,
        max_tokens,
        previous_errors=None
    ):

        start = time.perf_counter()

        user_prompt = json.dumps(
            input_data,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False
        )

        if previous_errors:

            user_prompt += (
                "\n\nThe previous response was invalid. "
                "Correct these errors:\n"
                + "\n".join(previous_errors)
                + "\nReturn the complete corrected JSON."
            )

        payload = {
            "model": self.model,

            "messages": [
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": user_prompt
                }
            ],

            "format": schema,

            "stream": False,

            "keep_alive": LLM_CONFIG["keep_alive"],

            "options": {
                "temperature": LLM_CONFIG[
                    "temperature"
                ],

                "num_ctx": LLM_CONFIG[
                    "explanation_num_ctx"
                ],

                "num_predict": max_tokens,

                "seed": CONFIG["project"][
                    "random_seed"
                ]
            }
        }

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

            raw_response = result[
                "message"
            ]["content"]

            parsed = json.loads(
                raw_response,
                object_pairs_hook=reject_duplicate_keys
            )

            validator = Draft202012Validator(schema)

            for error in validator.iter_errors(parsed):

                errors.append(error.message)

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
                    result.get("load_duration", 0)
                    / 1e9
                ),

                "generation_seconds": (
                    result.get("eval_duration", 0)
                    / 1e9
                ),

                "done_reason": result.get(
                    "done_reason"
                )
            }
        }


    def request_with_retry(
        self,
        system_prompt,
        input_data,
        schema,
        max_tokens,
        validate_explanation=False
    ):

        attempts = []

        previous_errors = None

        for index in range(self.max_retries + 1):

            result = self.request_llm(
                system_prompt=system_prompt,
                input_data=input_data,
                schema=schema,
                max_tokens=max_tokens,
                previous_errors=previous_errors
            )

            if (
                result["valid"]
                and validate_explanation
            ):

                explanation = result[
                    "parsed"
                ]["explanation"].strip()

                if not explanation:

                    result["errors"].append(
                        "Empty explanation."
                    )

                if len(explanation.split()) > self.max_words:

                    result["errors"].append(
                        f"Explanation exceeds "
                        f"{self.max_words} words."
                    )

                result["valid"] = not result["errors"]

            result["attempt_number"] = index + 1

            attempts.append(result)

            if result["valid"]:

                return {
                    "valid": True,
                    "parsed": result["parsed"],
                    "attempts": attempts
                }

            previous_errors = result["errors"]

        return {
            "valid": False,
            "parsed": None,
            "attempts": attempts
        }


    def select_evidence(
        self,
        history,
        product,
        catalog_evidence
    ):

        schema = {
            "type": "object",

            "properties": {
                "history_ref": {
                    "type": "string",
                    "enum": list(history.keys())
                },

                "catalog_ref": {
                    "type": "string",
                    "enum": list(
                        catalog_evidence.keys()
                    )
                },

                "connection_strength": {
                    "type": "string",
                    "enum": [
                        "weak",
                        "moderate",
                        "strong"
                    ]
                }
            },

            "required": [
                "history_ref",
                "catalog_ref",
                "connection_strength"
            ],

            "additionalProperties": False
        }

        input_data = {
            "user_history": {
                ref: {
                    "title": item["title"],
                    "rating": item["rating"],
                    "categories": item["categories"],
                    "review": item["review"]
                }

                for ref, item in history.items()
            },

            "candidate_product": {
                "title": product["title"],

                "catalog_evidence": {
                    ref: item["value"]

                    for ref, item in
                    catalog_evidence.items()
                }
            }
        }

        return self.request_with_retry(
            system_prompt=self.evidence_prompt,
            input_data=input_data,
            schema=schema,
            max_tokens=LLM_CONFIG[
                "evidence_num_predict"
            ]
        )


    def generate_grounded_explanation(
        self,
        product,
        selected_history,
        selected_catalog,
        connection_strength
    ):

        schema = {
            "type": "object",

            "properties": {
                "explanation": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 300
                }
            },

            "required": ["explanation"],

            "additionalProperties": False
        }

        input_data = {
            "candidate_product": {
                "title": product["title"],

                "catalog_fact": {
                    "field": selected_catalog["field"],
                    "value": selected_catalog["value"]
                }
            },

            "historical_interaction": {
                "title": selected_history["title"],
                "rating": selected_history["rating"],
                "review": selected_history["review"]
            },

            "estimated_connection_strength": (
                connection_strength
            ),

            "task": (
                "Explain why the candidate product "
                "may be relevant to the user. "
                "Do not recommend the historical product."
            )
        }

        return self.request_with_retry(
            system_prompt=self.explanation_prompt,
            input_data=input_data,
            schema=schema,
            max_tokens=LLM_CONFIG[
                "explanation_num_predict"
            ],
            validate_explanation=True
        )


    def build_fallback_explanation(
        self,
        selected_history=None,
        selected_catalog=None
    ):

        if (
            selected_history is not None
            and selected_catalog is not None
        ):

            if selected_catalog["field"] == "categories":

                category = selected_catalog["value"]

                explanation = (
                    f"You previously rated a product "
                    f"{selected_history['rating']:g}/5. "
                    f"This recommendation belongs to "
                    f"the {category} category; "
                    f"its relevance remains uncertain."
                )

                if len(explanation.split()) <= self.max_words:

                    return explanation

        return (
            "This product was selected by the recommendation "
            "system, but a reliable personalized explanation "
            "could not be generated."
        )


    def explain_product(self, history, product):

        start = time.perf_counter()

        catalog_evidence = (
            self.build_catalog_evidence(product)
        )

        output = {
            "alias": product["alias"],
            "parent_asin": product["parent_asin"],
            "title": product["title"],
            "hybrid_rank": product["hybrid_rank"],

            "valid": False,

            "fallback_used": False,

            "explanation_source": None,

            "explanation": None,

            "connection_strength": None,

            "selected_history": None,

            "selected_catalog": None,

            "evidence_selection": None,

            "generation": None
        }

        if history and catalog_evidence:

            selection = self.select_evidence(
                history,
                product,
                catalog_evidence
            )

            output["evidence_selection"] = selection

            if selection["valid"]:

                selected = selection["parsed"]

                history_ref = selected["history_ref"]

                catalog_ref = selected["catalog_ref"]

                selected_history = history[history_ref]

                selected_catalog = catalog_evidence[
                    catalog_ref
                ]

                strength = selected[
                    "connection_strength"
                ]

                output["selected_history"] = {
                    "reference": history_ref,
                    **selected_history
                }

                output["selected_catalog"] = {
                    "reference": catalog_ref,
                    **selected_catalog
                }

                output["connection_strength"] = strength

                generation = (
                    self.generate_grounded_explanation(
                        product,
                        selected_history,
                        selected_catalog,
                        strength
                    )
                )

                output["generation"] = generation

                if generation["valid"]:

                    output["valid"] = True

                    output["explanation"] = generation[
                        "parsed"
                    ]["explanation"].strip()

                    output["explanation_source"] = "llm"

        if not output["valid"]:

            output["fallback_used"] = True

            output["explanation_source"] = "fallback"

            output["explanation"] = (
                self.build_fallback_explanation(
                    output["selected_history"],
                    output["selected_catalog"]
                )
            )

        attempts = []

        for stage in [
            "evidence_selection",
            "generation"
        ]:

            stage_result = output[stage]

            if stage_result is not None:

                attempts.extend(
                    stage_result["attempts"]
                )

        output["statistics"] = {
            "total_latency_ms": (
                time.perf_counter() - start
            ) * 1000,

            "llm_requests": len(attempts),

            "input_tokens": sum(
                attempt["statistics"]["input_tokens"]
                for attempt in attempts
            ),

            "output_tokens": sum(
                attempt["statistics"]["output_tokens"]
                for attempt in attempts
            )
        }

        return output


    def explain(self, profile, ranking):

        start = time.perf_counter()

        if len(ranking) < FINAL_COUNT:

            raise ValueError(
                f"At least {FINAL_COUNT} products required."
            )

        top_products = ranking[:FINAL_COUNT]

        product_ids = [
            item["parent_asin"]
            for item in top_products
        ]

        if len(set(product_ids)) != FINAL_COUNT:

            raise ValueError(
                "Duplicate products in final ranking."
            )

        if [
            item["hybrid_rank"]
            for item in top_products
        ] != list(range(1, FINAL_COUNT + 1)):

            raise ValueError(
                "Invalid final ranking order."
            )

        history = self.build_history(profile)

        history_ids = {
            item["parent_asin"]
            for item in history.values()
        }

        if history_ids.intersection(product_ids):

            raise ValueError(
                "Recommended products overlap with history."
            )

        explanations = []

        for product in top_products:

            result = self.explain_product(
                history,
                product
            )

            explanations.append(result)

        return {
            "user_id": profile["user_id"],

            "stage": profile["stage"],

            "model": self.model,

            "explanations": explanations,

            "statistics": {
                "total_latency_ms": (
                    time.perf_counter() - start
                ) * 1000,

                "expected_explanations": FINAL_COUNT,

                "returned_explanations": len(
                    explanations
                ),

                "valid_llm_explanations": sum(
                    item["valid"]
                    for item in explanations
                ),

                "fallback_explanations": sum(
                    item["fallback_used"]
                    for item in explanations
                ),

                "llm_requests": sum(
                    item["statistics"]["llm_requests"]
                    for item in explanations
                ),

                "total_input_tokens": sum(
                    item["statistics"]["input_tokens"]
                    for item in explanations
                ),

                "total_output_tokens": sum(
                    item["statistics"]["output_tokens"]
                    for item in explanations
                )
            }
        }


    def close(self):

        self.session.close()