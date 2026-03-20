"""
Breast Cancer Dataset Module
Contains dataset, codebook, and personas for the annotation system
"""

from .breast_cancer_dataset import (
    BREAST_CANCER_POSTS,
    get_texts_for_round,
    get_ground_truth_ne,
    get_ground_truth_np,
    NE_CODEBOOK,
    NP_CODEBOOK
)

from .breast_cancer_codebook import (
    COMBINED_CODEBOOK,
    NARRATIVE_EVENTS_CATEGORIES,
    NARRATOR_PERSPECTIVE_CATEGORIES,
    NARRATIVE_EVENTS_INSTRUCTIONS,
    NARRATOR_PERSPECTIVE_INSTRUCTIONS
)

from .breast_cancer_personas import (
    BreastCancerPersona,
    DR_EMILY_CARTER,
    DR_MICHAEL_RODRIGUEZ,
    BREAST_CANCER_PERSONA_TEMPLATES
)

__all__ = [
    "BREAST_CANCER_POSTS",
    "get_texts_for_round",
    "get_ground_truth_ne",
    "get_ground_truth_np",
    "NE_CODEBOOK",
    "NP_CODEBOOK",
    "COMBINED_CODEBOOK",
    "NARRATIVE_EVENTS_CATEGORIES",
    "NARRATOR_PERSPECTIVE_CATEGORIES",
    "NARRATIVE_EVENTS_INSTRUCTIONS",
    "NARRATOR_PERSPECTIVE_INSTRUCTIONS",
    "BreastCancerPersona",
    "DR_EMILY_CARTER",
    "DR_MICHAEL_RODRIGUEZ",
    "BREAST_CANCER_PERSONA_TEMPLATES"
]
