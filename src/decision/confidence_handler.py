"""Ordered confidence, ambiguity, and unsupported-query decision gates."""
from __future__ import annotations

from typing import Any


class ConfidenceHandler:
    def __init__(self, confidence_config: dict[str, Any]) -> None:
        self.config = confidence_config
        self.reject_threshold = float(confidence_config["reject_threshold"])
        self.answer_threshold = float(confidence_config["answer_threshold"])
        self.minimum_margin = float(confidence_config.get("minimum_score_margin", 0.04))
        self.ambiguity = confidence_config.get("ambiguity", {})
        self.oos_guard = confidence_config.get("oos_guard", {"enabled": False})

    @staticmethod
    def _base_response(response: dict[str, Any]) -> dict[str, Any]:
        results = response.get("results", [])
        top = results[0] if results else None
        second = results[1] if len(results) > 1 else None
        top_score = float(top["ranking_score"]) if top else 0.0
        second_score = float(second["ranking_score"]) if second else 0.0
        best_oos = response.get("best_oos_exemplar_cosine")
        best_faq = response.get("best_faq_dense_cosine")
        gap = float(best_oos) - float(best_faq) if best_oos is not None and best_faq is not None else None
        return {
            "action": "reject",
            "status_label": "Unsupported Query",
            "reason": "No retrieval result was available.",
            "primary_result": None,
            "suggestions": [],
            "top_score": top_score,
            "second_score": second_score,
            "margin": top_score - second_score,
            "oos_signal": {
                "enabled": bool(False),
                "best_oos_exemplar_cosine": best_oos,
                "best_faq_dense_cosine": best_faq,
                "score_gap": gap,
                "triggered": False,
            },
            "corrections": response.get("preprocessing", {}).get("corrections", []),
            "message": "I could not find a reliable answer in the college knowledge base.",
        }

    def _category_suggestions(
        self,
        response: dict[str, Any],
        competing_categories: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        suggestions: list[dict[str, Any]] = []
        seen: set[str] = set()
        if competing_categories:
            scores = response.get("category_scores", {})
            best = response.get("category_best_results", {})
            ordered = sorted(competing_categories, key=lambda category: (-scores.get(category, -1.0), category))
            for category in ordered:
                result = best.get(category)
                if result and category not in seen:
                    suggestions.append(result)
                    seen.add(category)
                if len(suggestions) == 3:
                    return suggestions
        for result in response.get("results", []):
            if result["category"] not in seen:
                suggestions.append(result)
                seen.add(result["category"])
            if len(suggestions) == 3:
                break
        return suggestions

    def decide(self, response: dict[str, Any]) -> dict[str, Any]:
        output = self._base_response(response)
        results = response.get("results", [])
        if not results:
            return output
        top, second = results[0], results[1] if len(results) > 1 else None
        output["primary_result"] = top
        oos_enabled = bool(self.oos_guard.get("enabled", False))
        output["oos_signal"].update({
            "enabled": oos_enabled,
            "minimum_similarity": self.oos_guard.get("minimum_similarity"),
            "minimum_score_gap": self.oos_guard.get("minimum_score_gap"),
        })

        if output["top_score"] < self.reject_threshold:
            output["reason"] = (
                f"Top similarity {output['top_score']:.3f} is below the rejection threshold "
                f"{self.reject_threshold:.3f}."
            )
            output["primary_result"] = None
            return output

        oos = output["oos_signal"]
        minimum_similarity = self.oos_guard.get("minimum_similarity")
        minimum_gap = self.oos_guard.get("minimum_score_gap")
        if (
            oos_enabled
            and minimum_similarity is not None
            and minimum_gap is not None
            and oos["best_oos_exemplar_cosine"] is not None
            and oos["score_gap"] is not None
            and oos["best_oos_exemplar_cosine"] >= float(minimum_similarity)
            and oos["score_gap"] >= float(minimum_gap)
        ):
            oos["triggered"] = True
            output["reason"] = "The query is more similar to an unsupported-intent exemplar than to a college FAQ."
            output["message"] = "This request appears to be outside the CampusIQ college-helpdesk scope."
            output["primary_result"] = None
            return output

        intent_tokens = response.get("preprocessing", {}).get("intent_content_tokens", [])
        max_tokens = int(self.ambiguity.get("max_content_tokens", 2))
        if len(intent_tokens) <= max_tokens:
            category_scores = response.get("category_scores", {})
            eligible = {category: score for category, score in category_scores.items() if score >= self.reject_threshold}
            if eligible:
                highest = max(eligible.values())
                dispersion = float(self.ambiguity.get("category_score_dispersion", 0.08))
                competing = sorted(
                    [category for category, score in eligible.items() if highest - score <= dispersion]
                )
                minimum_competing = int(self.ambiguity.get("minimum_competing_categories", 2))
                if len(competing) >= minimum_competing:
                    output.update({
                        "action": "clarify",
                        "status_label": "Needs Clarification",
                        "reason": f"The short query has {len(competing)} competing categories within {dispersion:.3f} similarity.",
                        "primary_result": None,
                        "suggestions": self._category_suggestions(response, competing),
                        "message": "Your query could refer to multiple college areas. Please choose the most relevant question or add more detail.",
                    })
                    return output

        if second is not None and output["second_score"] >= self.reject_threshold and output["margin"] < self.minimum_margin:
            output.update({
                "action": "clarify",
                "status_label": "Needs Clarification",
                "reason": f"The top-two margin {output['margin']:.3f} is below {self.minimum_margin:.3f} with a relevant second result.",
                "primary_result": None,
                "suggestions": self._category_suggestions(response),
                "message": "I found multiple closely related FAQs. Which question best matches your request?",
            })
            return output

        if output["top_score"] >= self.answer_threshold:
            output.update({
                "action": "answer",
                "status_label": "High Confidence",
                "reason": f"Top similarity {output['top_score']:.3f} meets the answer threshold {self.answer_threshold:.3f} and all decision gates passed.",
                "suggestions": results[1:3],
                "message": top["answer"],
            })
            return output

        output.update({
            "action": "clarify",
            "status_label": "Needs Clarification",
            "reason": f"Top similarity {output['top_score']:.3f} is between the rejection and answer thresholds.",
            "primary_result": None,
            "suggestions": self._category_suggestions(response),
            "message": "I found potentially related FAQs, but I need a more specific question before giving an answer.",
        })
        return output
