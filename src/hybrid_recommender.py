import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import time
from pathlib import Path

import yaml

from baseline_recommender import BaselineRecommender
from temporal_profile import TemporalProfileBuilder
from prompt_builder import PromptBuilder
from llm_scorer import LLMScorer
from hybrid_ranking import build_hybrid_ranking
from explanation_generator import ExplanationGenerator


ROOT_DIR = Path(__file__).resolve().parents[1]

with open(ROOT_DIR / "config.yaml", encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)


CANDIDATE_COUNT = CONFIG["recommendation"][
    "candidate_count"
]

FINAL_COUNT = CONFIG["recommendation"][
    "final_count"
]

DEFAULT_LLM_WEIGHT = CONFIG["recommendation"][
    "llm_weight"
]


class HybridRecommender:

    def __init__(self, stage="validation"):

        if stage not in ("validation", "test"):

            raise ValueError(
                "Invalid evaluation stage."
            )

        self.stage = stage

        self.baseline = BaselineRecommender(
            stage=stage
        )

        self.profile_builder = TemporalProfileBuilder(
            stage=stage
        )

        self.prompt_builder = PromptBuilder()

        self.scorer = LLMScorer()

        self.explanation_generator = (
            ExplanationGenerator()
        )


    def recommend(
        self,
        user_id,
        llm_weight=DEFAULT_LLM_WEIGHT,
        generate_explanations=True
    ):

        if not 0 <= llm_weight <= 1:

            raise ValueError(
                "LLM weight must be between 0 and 1."
            )

        pipeline_start = time.perf_counter()

        # ==========================================
        # 1. CLASSICAL RECOMMENDATIONS
        # ==========================================

        baseline_start = time.perf_counter()

        baseline_result = self.baseline.recommend(
            user_id,
            n=CANDIDATE_COUNT
        )

        baseline_latency_ms = (
            time.perf_counter() - baseline_start
        ) * 1000

        baseline_candidates = baseline_result[
            "recommendations"
        ]

        baseline_top = baseline_candidates[
            :FINAL_COUNT
        ]

        if len(baseline_candidates) != CANDIDATE_COUNT:

            raise ValueError(
                "Insufficient ALS candidates."
            )

        # ==========================================
        # 2. USER PROFILE
        # ==========================================

        profile_start = time.perf_counter()

        profile = self.profile_builder.build_profile(
            user_id
        )

        profile_latency_ms = (
            time.perf_counter() - profile_start
        ) * 1000

        # ==========================================
        # 3. CATALOG DATA
        # ==========================================

        catalog_start = time.perf_counter()

        candidates = (
            self.prompt_builder.build_candidates(
                baseline_candidates
            )
        )

        catalog_latency_ms = (
            time.perf_counter() - catalog_start
        ) * 1000

        # ==========================================
        # 4. LLM SEMANTIC SCORING
        # ==========================================

        scoring_start = time.perf_counter()

        scoring_result = self.scorer.score(
            profile,
            candidates
        )

        scoring_latency_ms = (
            time.perf_counter() - scoring_start
        ) * 1000

        # ==========================================
        # 5. HYBRID RANKING
        # ==========================================

        ranking_start = time.perf_counter()

        hybrid_ranking = build_hybrid_ranking(
            scoring_result["scored_candidates"],
            llm_weight=llm_weight
        )

        hybrid_top = hybrid_ranking[:FINAL_COUNT]

        ranking_latency_ms = (
            time.perf_counter() - ranking_start
        ) * 1000

        # ==========================================
        # 6. EXPLANATION GENERATION
        # ==========================================

        explanation_result = None

        explanation_latency_ms = 0.0

        if generate_explanations:

            explanation_start = time.perf_counter()

            explanation_result = (
                self.explanation_generator.explain(
                    profile,
                    hybrid_ranking
                )
            )

            explanation_latency_ms = (
                time.perf_counter()
                - explanation_start
            ) * 1000

        # ==========================================
        # 7. FINAL RECOMMENDATIONS
        # ==========================================

        explanation_lookup = {}

        if explanation_result is not None:

            explanation_lookup = {
                item["parent_asin"]: item

                for item in explanation_result[
                    "explanations"
                ]
            }

        final_recommendations = []

        for item in hybrid_top:

            explanation = explanation_lookup.get(
                item["parent_asin"]
            )

            final_recommendations.append({
                **item,

                "explanation": (
                    explanation["explanation"]
                    if explanation is not None
                    else None
                ),

                "explanation_source": (
                    explanation["explanation_source"]
                    if explanation is not None
                    else None
                ),

                "explanation_valid": (
                    explanation["valid"]
                    if explanation is not None
                    else None
                ),

                "explanation_fallback_used": (
                    explanation["fallback_used"]
                    if explanation is not None
                    else None
                ),

                "history_evidence": (
                    explanation["selected_history"]
                    if explanation is not None
                    else None
                ),

                "catalog_evidence": (
                    explanation["selected_catalog"]
                    if explanation is not None
                    else None
                ),

                "connection_strength": (
                    explanation["connection_strength"]
                    if explanation is not None
                    else None
                )
            })

        # ==========================================
        # 8. INTEGRITY VALIDATION
        # ==========================================

        baseline_ids = [
            item["parent_asin"]
            for item in baseline_candidates
        ]

        hybrid_ids = [
            item["parent_asin"]
            for item in hybrid_ranking
        ]

        final_ids = [
            item["parent_asin"]
            for item in final_recommendations
        ]

        if len(hybrid_ids) != CANDIDATE_COUNT:

            raise RuntimeError(
                "Invalid hybrid candidate count."
            )

        if len(set(hybrid_ids)) != CANDIDATE_COUNT:

            raise RuntimeError(
                "Duplicate hybrid candidates."
            )

        if set(baseline_ids) != set(hybrid_ids):

            raise RuntimeError(
                "Candidate integrity violation."
            )

        if len(final_ids) != FINAL_COUNT:

            raise RuntimeError(
                "Invalid final recommendation count."
            )

        seen_items = self.baseline.seen_items.get(
            user_id,
            set()
        )

        if seen_items.intersection(hybrid_ids):

            raise RuntimeError(
                "Previously seen product recommended."
            )

        if generate_explanations:

            if not all(
                item["explanation"]
                for item in final_recommendations
            ):

                raise RuntimeError(
                    "Missing final explanations."
                )

        # ==========================================
        # 9. STATISTICS
        # ==========================================

        total_latency_ms = (
            time.perf_counter() - pipeline_start
        ) * 1000

        baseline_top_ids = {
            item["parent_asin"]
            for item in baseline_top
        }

        hybrid_top_ids = set(final_ids)

        top_overlap = len(
            baseline_top_ids.intersection(
                hybrid_top_ids
            )
        )

        explanation_statistics = (
            explanation_result["statistics"]

            if explanation_result is not None

            else {}
        )

        statistics = {
            "baseline_latency_ms": (
                baseline_latency_ms
            ),

            "profile_latency_ms": (
                profile_latency_ms
            ),

            "catalog_latency_ms": (
                catalog_latency_ms
            ),

            "scoring_latency_ms": (
                scoring_latency_ms
            ),

            "ranking_latency_ms": (
                ranking_latency_ms
            ),

            "explanation_latency_ms": (
                explanation_latency_ms
            ),

            "total_latency_ms": total_latency_ms,

            "candidate_count": CANDIDATE_COUNT,

            "final_count": FINAL_COUNT,

            "top_k_overlap": top_overlap,

            "top_k_overlap_ratio": (
                top_overlap / FINAL_COUNT
            ),

            "scoring_valid": scoring_result[
                "valid"
            ],

            "scoring_fallback_used": scoring_result[
                "fallback_used"
            ],

            "valid_llm_explanations": (
                explanation_statistics.get(
                    "valid_llm_explanations",
                    0
                )
            ),

            "fallback_explanations": (
                explanation_statistics.get(
                    "fallback_explanations",
                    0
                )
            ),

            "total_llm_requests": (
                scoring_result["attempt_count"]

                + explanation_statistics.get(
                    "llm_requests",
                    0
                )
            ),

            "total_input_tokens": (
                scoring_result["statistics"][
                    "total_input_tokens"
                ]

                + explanation_statistics.get(
                    "total_input_tokens",
                    0
                )
            ),

            "total_output_tokens": (
                scoring_result["statistics"][
                    "total_output_tokens"
                ]

                + explanation_statistics.get(
                    "total_output_tokens",
                    0
                )
            )
        }

        return {
            "user_id": user_id,

            "stage": self.stage,

            "llm_weight": llm_weight,

            "scoring_model": self.scorer.model,

            "explanation_model": (
                self.explanation_generator.model
            ),

            "explanations_generated": (
                generate_explanations
            ),

            "temporal_policy": profile[
                "temporal_policy"
            ],

            "user_profile": profile,

            "baseline_candidates": (
                baseline_candidates
            ),

            "baseline_recommendations": (
                baseline_top
            ),

            "hybrid_ranking": hybrid_ranking,

            "hybrid_recommendations": (
                final_recommendations
            ),

            "scoring_result": scoring_result,

            "explanation_result": (
                explanation_result
            ),

            "statistics": statistics
        }


    def close(self):

        self.scorer.close()

        self.explanation_generator.close()