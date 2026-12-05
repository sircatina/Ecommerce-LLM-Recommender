from copy import deepcopy
from pathlib import Path

import yaml

from user_profile import UserProfileBuilder


ROOT_DIR = Path(__file__).resolve().parents[1]

with open(ROOT_DIR / "config.yaml", encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)


class TemporalProfileBuilder:

    def __init__(self, stage="validation"):

        if stage not in ("validation", "test"):

            raise ValueError(
                "Stage must be validation or test."
            )

        self.stage = stage

        self.policy = CONFIG["temporal_policy"]

        if self.policy["profile_history"] != "train_only":

            raise ValueError(
                "Unsupported temporal history policy."
            )

        # The validation profile builder uses
        # training history only.

        self.builder = UserProfileBuilder(
            stage="validation"
        )


    def build_profile(self, user_id):

        original_profile = self.builder.build_profile(
            user_id
        )

        profile = deepcopy(original_profile)

        profile["stage"] = self.stage

        for interaction in profile["history"]:

            if not self.policy["include_review_text"]:

                interaction["review_text"] = ""

            if not self.policy["include_review_title"]:

                interaction["review_title"] = ""

        profile["temporal_policy"] = {
            "history_source": "train",
            "review_text_included": (
                self.policy["include_review_text"]
            ),
            "review_title_included": (
                self.policy["include_review_title"]
            )
        }

        return profile