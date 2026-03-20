"""
Evaluation Metrics and Analysis for Breast Cancer Narrative Coding
Calculate and visualize agreement and accuracy metrics
"""
from typing import List, Dict, Tuple, Optional, Any, Set
import logging
import numpy as np
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Mapping from text labels to numeric codes for ground truth comparison
NE_TEXT_TO_CODE = {
    "Prevention": 1,
    "Detection/diagnosis": 2,
    "Detection, diagnosis": 2,
    "Treatment": 3,
    "Survivorship": 4,
    "Fundraising": 5,
    "Fundraising, prosocial or philanthropic activities": 5
}

NP_TEXT_TO_CODE = {
    "Survivor": 1,
    "Family/friends": 2,
    "Mixed": 3,
    "Journalists": 4,
    "Organization": 5
}


@dataclass
class RoundMetrics:
    """Metrics for a single training round."""
    round_number: int
    ne_agreement_rate: float  # Agreement on Narrative Events
    np_agreement_rate: float  # Agreement on Narrator Perspective
    ne_accuracy: float  # Accuracy vs ground truth for NE
    np_accuracy: float  # Accuracy vs ground truth for NP
    num_texts: int
    num_ne_disagreements: int
    num_np_disagreements: int
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "round": self.round_number,
            "ne_agreement_rate": self.ne_agreement_rate,
            "np_agreement_rate": self.np_agreement_rate,
            "ne_accuracy": self.ne_accuracy,
            "np_accuracy": self.np_accuracy,
            "num_texts": self.num_texts,
            "num_ne_disagreements": self.num_ne_disagreements,
            "num_np_disagreements": self.num_np_disagreements
        }


class EvaluationManager:
    """Manages metrics calculation across training rounds."""
    
    def __init__(self):
        self.round_metrics: List[RoundMetrics] = []
        self.all_annotations: Dict[int, Dict] = {}  # round -> annotations
        
    def calculate_ne_agreement(self, annotations: Dict[str, Dict]) -> float:
        """
        Calculate inter-annotator agreement rate for Narrative Events (multi-label).
        
        Uses set-based comparison: two annotators agree if they select the same set of NE codes.
        """
        if not annotations:
            return 0.0
        
        agreements = 0
        for text_id, data in annotations.items():
            # Get NE codes from both personas
            persona_names = [k for k in data.keys() if isinstance(data[k], dict) and "narrative_events" in data[k]]
            if len(persona_names) < 2:
                continue
            
            ne_1 = set(data[persona_names[0]].get("narrative_events", []))
            ne_2 = set(data[persona_names[1]].get("narrative_events", []))
            
            # If consensus was reached through discussion, both should be equal
            if "consensus_ne" in data:
                ne_1 = set(data["consensus_ne"])
                ne_2 = ne_1
            
            if ne_1 == ne_2:
                agreements += 1
        
        return agreements / len(annotations) if annotations else 0.0
    
    def calculate_np_agreement(self, annotations: Dict[str, Dict]) -> float:
        """
        Calculate inter-annotator agreement rate for Narrator Perspective (single-label).
        """
        if not annotations:
            return 0.0
        
        agreements = 0
        for text_id, data in annotations.items():
            # Get NP codes from both personas
            persona_names = [k for k in data.keys() if isinstance(data[k], dict) and "narrator_perspective" in data[k]]
            if len(persona_names) < 2:
                continue
            
            np_1 = data[persona_names[0]].get("narrator_perspective", 0)
            np_2 = data[persona_names[1]].get("narrator_perspective", 0)
            
            # If consensus was reached through discussion
            if "consensus_np" in data:
                np_1 = data["consensus_np"]
                np_2 = np_1
            
            if np_1 == np_2:
                agreements += 1
        
        return agreements / len(annotations) if annotations else 0.0
    
    def calculate_ne_accuracy(self, annotations: Dict[str, Dict], ground_truth_ne: Dict[str, List[int]]) -> float:
        """
        Calculate accuracy for Narrative Events against ground truth.
        
        For multi-label NE: accuracy = (correctly predicted sets) / total
        """
        if not ground_truth_ne:
            logger.warning("No NE ground truth provided")
            return 0.0

        correct = 0
        total = 0

        for text_id, true_ne in ground_truth_ne.items():
            if text_id not in annotations:
                continue

            annotation_data = annotations[text_id]

            # Get predicted NE (should be numeric codes already)
            if "consensus_ne" in annotation_data:
                predicted_ne = annotation_data["consensus_ne"]
            else:
                # Get first persona's NE
                persona_names = [k for k in annotation_data.keys() if isinstance(annotation_data[k], dict)]
                if not persona_names:
                    continue
                predicted_ne = annotation_data[persona_names[0]].get("narrative_events", [])
            
            # Convert to set for comparison
            predicted_ne_set = set(predicted_ne) if isinstance(predicted_ne, list) else {predicted_ne}
            true_ne_set = set(true_ne) if isinstance(true_ne, list) else {true_ne}

            logger.info(f"Text {text_id}: Predicted {predicted_ne_set}, True {true_ne_set}")

            # Exact match: predicted set equals true set
            if predicted_ne_set == true_ne_set:
                correct += 1

            total += 1

        accuracy = correct / total if total > 0 else 0.0
        logger.info(f"NE Accuracy: {correct}/{total} = {accuracy:.2%}")
        return accuracy

    def calculate_np_accuracy(self, annotations: Dict[str, Dict], ground_truth_np: Dict[str, int]) -> float:
        """
        Calculate accuracy for Narrator Perspective against ground truth.
        """
        if not ground_truth_np:
            logger.warning("No NP ground truth provided")
            return 0.0
        
        correct = 0
        total = 0
        
        for text_id, true_np in ground_truth_np.items():
            if text_id not in annotations:
                continue
            
            annotation_data = annotations[text_id]
            
            # Get predicted NP (should be numeric code already)
            if "consensus_np" in annotation_data:
                predicted_np = annotation_data["consensus_np"]
            else:
                # Get first persona's NP
                persona_names = [k for k in annotation_data.keys() if isinstance(annotation_data[k], dict)]
                if not persona_names:
                    continue
                predicted_np = annotation_data[persona_names[0]].get("narrator_perspective", 0)
                
            logger.info(f"Text {text_id}: Predicted {predicted_np}, True {true_np}")
            
            if predicted_np == true_np:
                correct += 1
            
            total += 1
        
        accuracy = correct / total if total > 0 else 0.0
        logger.info(f"NP Accuracy: {correct}/{total} = {accuracy:.2%}")
        return accuracy
    
    def record_round(self, round_number: int, annotations: Dict[str, Dict],
                    ground_truth_ne: Dict[str, List[int]], ground_truth_np: Dict[str, int]) -> RoundMetrics:
        """Record metrics for a training round."""
        
        ne_agreement = self.calculate_ne_agreement(annotations)
        np_agreement = self.calculate_np_agreement(annotations)
        ne_accuracy = self.calculate_ne_accuracy(annotations, ground_truth_ne)
        np_accuracy = self.calculate_np_accuracy(annotations, ground_truth_np)
        
        # Count disagreements
        ne_disagreements = 0
        np_disagreements = 0
        
        for text_id, data in annotations.items():
            if "consensus_ne" not in data:
                persona_names = [k for k in data.keys() if isinstance(data[k], dict)]
                if len(persona_names) >= 2:
                    ne_1 = set(data[persona_names[0]].get("narrative_events", []))
                    ne_2 = set(data[persona_names[1]].get("narrative_events", []))
                    np_1 = data[persona_names[0]].get("narrator_perspective", 0)
                    np_2 = data[persona_names[1]].get("narrator_perspective", 0)
                    
                    if ne_1 != ne_2:
                        ne_disagreements += 1
                    if np_1 != np_2:
                        np_disagreements += 1
        
        metrics = RoundMetrics(
            round_number=round_number,
            ne_agreement_rate=ne_agreement,
            np_agreement_rate=np_agreement,
            ne_accuracy=ne_accuracy,
            np_accuracy=np_accuracy,
            num_texts=len(annotations),
            num_ne_disagreements=ne_disagreements,
            num_np_disagreements=np_disagreements
        )
        
        self.round_metrics.append(metrics)
        self.all_annotations[round_number] = annotations
        
        logger.info(f"Round {round_number} metrics: NE Agree={ne_agreement:.2%}, NP Agree={np_agreement:.2%}, "
                   f"NE Acc={ne_accuracy:.2%}, NP Acc={np_accuracy:.2%}")
        
        return metrics
    
    def get_metrics_dataframe(self):
        """Return metrics as a dictionary of lists for visualization."""
        if not self.round_metrics:
            return None
        
        data = {
            "Round": [m.round_number for m in self.round_metrics],
            "NE Agreement": [m.ne_agreement_rate for m in self.round_metrics],
            "NP Agreement": [m.np_agreement_rate for m in self.round_metrics],
            "NE Accuracy": [m.ne_accuracy for m in self.round_metrics],
            "NP Accuracy": [m.np_accuracy for m in self.round_metrics],
            "Texts": [m.num_texts for m in self.round_metrics],
            "NE Disagreements": [m.num_ne_disagreements for m in self.round_metrics],
            "NP Disagreements": [m.num_np_disagreements for m in self.round_metrics],
        }
        return data
