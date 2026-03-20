"""
Annotation System for Breast Cancer Narrative Analysis
Coordinates LLM-based annotation, discussion, and codebook refinement
Handles multi-label Narrative Events (NE) and single-label Narrator Perspective (NP)
Includes checkpoint/caching to minimize token usage
"""
import json
import os
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime
import logging

from openai import OpenAI
from dotenv import load_dotenv

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()


class BreastCancerAnnotationSystem:
    """
    System for coordinating LLM-based annotation and discussion for breast cancer narrative analysis.
    
    Handles:
    - Narrative Events (NE): Multi-label task (select all that apply from 1-5)
    - Narrator Perspective (NP): Single-label task (select one from 1-5)
    """
    
    def __init__(self, 
                 persona_1: Any,  # BreastCancerPersona
                 persona_2: Any,  # BreastCancerPersona
                 codebook_ne: str,
                 codebook_np: str,
                 checkpoint_manager: Optional[Any] = None,
                 round_number: int = 1,
                 ground_truth_ne: Optional[Dict[str, List[int]]] = None,
                 ground_truth_np: Optional[Dict[str, int]] = None,
                 previous_round_annotations: Optional[Dict[str, Dict]] = None):
        """
        Initialize the annotation system with two personas and codebooks.
        
        Args:
            persona_1: First researcher persona (BreastCancerPersona)
            persona_2: Second researcher persona (BreastCancerPersona)
            codebook_ne: Narrative Events codebook
            codebook_np: Narrator Perspective codebook
            checkpoint_manager: Optional CheckpointManager for caching
            round_number: Which round (1, 2, or 3)
            ground_truth_ne: Ground truth for Narrative Events (for learning)
            ground_truth_np: Ground truth for Narrator Perspective (for learning)
            previous_round_annotations: Annotations from previous round for learning
        """
        self.persona_1 = persona_1
        self.persona_2 = persona_2
        self.codebook_ne = codebook_ne
        self.codebook_np = codebook_np
        self.codebook_history = [(codebook_ne, codebook_np)]  # Track codebook evolution
        self.checkpoint_manager = checkpoint_manager
        self.round_number = round_number
        self.ground_truth_ne = ground_truth_ne or {}
        self.ground_truth_np = ground_truth_np or {}
        self.previous_round_annotations = previous_round_annotations or {}
        self.example_annotations = self._prepare_example_annotations()
        
        # Initialize OpenAI client
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables")
        self.client = OpenAI(api_key=api_key)
        
        # Storage for annotations and discussions
        self.annotations = {}  # {text_id: {"persona_1": annotation, "persona_2": annotation, "text": text}}
        self.discussions = {}  # {text_id: [discussion_turns]}
        
        # Try to load from checkpoint if available
        if self.checkpoint_manager:
            logger.info(f"Attempting to load round {round_number} from checkpoint...")
            saved_annotations = self.checkpoint_manager.load_annotations(round_number)
            if saved_annotations:
                self.annotations = saved_annotations
                logger.info(f"✅ Loaded {len(self.annotations)} cached annotations - SKIPPING API CALLS")
    
    def _prepare_example_annotations(self) -> str:
        """Prepare examples from ground truth or previous rounds for prompt inclusion."""
        examples = []
        
        # If we have previous round annotations with ground truth, use them as examples
        if self.previous_round_annotations and self.ground_truth_ne:
            correct_examples = []
            for text_id, annotation_data in self.previous_round_annotations.items():
                if text_id in self.ground_truth_ne and text_id in self.ground_truth_np:
                    # Find if any persona got it correct
                    persona_names = [k for k in annotation_data.keys() if isinstance(annotation_data[k], dict)]
                    for persona_name in persona_names:
                        pred_ne = set(annotation_data[persona_name].get("narrative_events", []))
                        pred_np = annotation_data[persona_name].get("narrator_perspective", 0)
                        true_ne = set(self.ground_truth_ne[text_id])
                        true_np = self.ground_truth_np[text_id]
                        
                        if pred_ne == true_ne and pred_np == true_np:
                            text = annotation_data.get("text", "")
                            correct_examples.append({
                                "text": text[:200] + "..." if len(text) > 200 else text,
                                "ne": list(true_ne),
                                "np": true_np,
                                "reasoning": annotation_data[persona_name].get("reasoning_ne", "")
                            })
                            break
                
                if len(correct_examples) >= 3:
                    break
            
            if correct_examples:
                examples.append("\n\nEXAMPLES OF CORRECT ANNOTATIONS FROM PREVIOUS ROUNDS:")
                for i, ex in enumerate(correct_examples, 1):
                    examples.append(f"\nExample {i}:")
                    examples.append(f'Text: "{ex["text"]}"')
                    examples.append(f"Correct NE: {ex['ne']}")
                    examples.append(f"Correct NP: {ex['np']}")
                    if ex['reasoning']:
                        examples.append(f"Reasoning: {ex['reasoning'][:150]}")
        
        return "\n".join(examples) if examples else ""
        
    def annotate_text(self, text: str, persona: Any, text_id: str) -> Dict[str, Any]:
        """
        Get annotation from a single persona for a given text.
        Returns a Dict with NE, NP, confidences, and reasoning
        """
        try:
            # Create the annotation prompt with examples
            prompt = f"""You are {persona.name} analyzing a breast cancer narrative.

POST CONTENT:
"{text}"

Task: Identify (1) ALL Narrative Events present and (2) PRIMARY Narrator Perspective.

CRITICAL GUIDELINES:
- Use ONLY codes 1-5 for both categories
- Narrative Events (NE) - SELECT ALL that apply:
  1=Prevention (screenings, awareness, risk reduction)
  2=Detection/Diagnosis (finding cancer, getting diagnosed, test results)
  3=Treatment (chemo, surgery, radiation, treatment effects, milestones)
  4=Survivorship (remission, cancer-free, recurrence, death, long-term effects)
  5=Fundraising (fundraising events, donations, charitable activities)
  
- Narrator Perspective (NP) - SELECT PRIMARY voice:
  1=Survivor (person with cancer speaking directly in first person)
  2=Family/Friends (loved ones speaking about survivor)
  3=Mixed (survivor quote + family commentary in same post)
  4=Media (journalistic third-person reporting)
  5=Organization (nonprofit/org speaking as entity)

KEY DECISION RULES:
- If text mentions chemotherapy, surgery, radiation → includes code 3 (Treatment)
- If survivor uses "I" statements about their cancer → code 1 (Survivor)
- If text is org sharing someone's story → code 5 (Organization)
- Multiple NE codes are common; be comprehensive
- NP should reflect PRIMARY narrator, not subject{self.example_annotations}

Provide JSON:
{{
    "narrative_events": [list of integers 1-5 only],
    "narrator_perspective": integer 1-5 only,
    "confidence_ne": 0.0-1.0,
    "confidence_np": 0.0-1.0,
    "reasoning_ne": "explanation",
    "reasoning_np": "explanation",
    "key_evidence": "quotes/phrases"
}}"""
            
            system_prompt = persona.get_system_prompt()
            
            response = self.client.chat.completions.create(
                model=persona.model,
                temperature=persona.temperature,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ]
            )
            
            # Parse the JSON response
            content = response.choices[0].message.content
            
            # Try to extract JSON from the response
            try:
                # Try multiple JSON extraction methods
                result = None
                
                # Method 1: Find JSON block between { and }
                start_idx = content.find('{')
                end_idx = content.rfind('}') + 1
                if start_idx != -1 and end_idx > start_idx:
                    json_str = content[start_idx:end_idx]
                    try:
                        result = json.loads(json_str)
                    except json.JSONDecodeError:
                        pass
                
                # Method 2: Try parsing the entire content
                if result is None:
                    try:
                        result = json.loads(content)
                    except json.JSONDecodeError:
                        pass
                
                # Method 3: Look for JSON block in code fences
                if result is None:
                    import re
                    json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', content, re.DOTALL)
                    if json_match:
                        try:
                            result = json.loads(json_match.group(1))
                        except json.JSONDecodeError:
                            pass
                
                if result is not None:
                    # Ensure narrative_events is a list of integers between 1-5 ONLY
                    if isinstance(result.get("narrative_events"), list):
                        valid_ne_codes = [int(x) for x in result["narrative_events"] 
                                        if str(x).isdigit() and 1 <= int(x) <= 5]
                        result["narrative_events"] = valid_ne_codes
                        
                        # Log if invalid codes were filtered out
                        original_codes = [x for x in result.get("narrative_events", []) if str(x).isdigit()]
                        if len(valid_ne_codes) != len(original_codes):
                            logger.warning(f"Filtered invalid NE codes from {persona.name}: {original_codes} -> {valid_ne_codes}")
                    else:
                        result["narrative_events"] = []
                    
                    # Ensure narrator_perspective is an integer between 1-5 ONLY
                    if isinstance(result.get("narrator_perspective"), (int, float)):
                        np_code = int(result["narrator_perspective"])
                        if 1 <= np_code <= 5:
                            result["narrator_perspective"] = np_code
                        else:
                            logger.warning(f"Invalid NP code {np_code} from {persona.name}, defaulting to 5")
                            result["narrator_perspective"] = 5  # Default to "Organization" if invalid
                    else:
                        result["narrator_perspective"] = 5  # Default to "Organization" if not provided
                        
                else:
                    # Fallback parsing - log the problematic content for debugging
                    logger.warning(f"Failed to parse JSON from {persona.name}. Content: {content[:200]}...")
                    result = {
                        "narrative_events": [],
                        "narrator_perspective": 0,
                        "confidence_ne": 0.0,
                        "confidence_np": 0.0,
                        "reasoning_ne": "Unable to parse JSON - check raw response",
                        "reasoning_np": "Unable to parse JSON - check raw response", 
                        "key_evidence": content[:500]  # Store first 500 chars for debugging
                    }
            except (json.JSONDecodeError, ValueError) as e:
                result = {
                    "narrative_events": [],
                    "narrator_perspective": 0,
                    "confidence_ne": 0.0,
                    "confidence_np": 0.0,
                    "reasoning_ne": f"Parse error",
                    "reasoning_np": f"Parse error",
                    "key_evidence": content
                }
            
            logger.info(f"Annotation by {persona.name} for {text_id}: NE={result.get('narrative_events')}, NP={result.get('narrator_perspective')}")
            return result
            
        except Exception as e:
            logger.error(f"Error annotating {text_id}: {str(e)}")
            return {
                "narrative_events": [],
                "narrator_perspective": 0,
                "confidence_ne": 0.0,
                "confidence_np": 0.0,
                "reasoning_ne": f"Error",
                "reasoning_np": f"Error",
                "key_evidence": str(e)
            }
    
    def annotate_batch(self, texts: List[Tuple[str, str]]) -> Dict[str, Dict]:
        """Independently annotate a batch of texts with both personas."""
        logger.info(f"Starting batch annotation of {len(texts)} texts")
        
        for text_id, text in texts:
            annotation_1 = self.annotate_text(text, self.persona_1, text_id)
            annotation_2 = self.annotate_text(text, self.persona_2, text_id)
            
            self.annotations[text_id] = {
                self.persona_1.name: annotation_1,
                self.persona_2.name: annotation_2,
                "text": text
            }
        
        logger.info(f"Batch annotation complete")
        
        # Save checkpoint
        if self.checkpoint_manager:
            self.checkpoint_manager.save_annotations(self.round_number, self.annotations)
        
        return self.annotations
    
    def discuss_disagreement(self, text_id: str, max_turns: int = 3) -> List[Dict]:
        """Simulate discussion between personas on disagreed annotations."""
        if text_id not in self.annotations:
            logger.warning(f"Text {text_id} not found")
            return []

        annotation_data = self.annotations[text_id]
        ann_1 = annotation_data[self.persona_1.name]
        ann_2 = annotation_data[self.persona_2.name]

        # Check for parsing errors in annotations
        if (ann_1.get("reasoning_ne") in ["Parse error", "Error", "Unable to parse JSON - check raw response"] or 
            ann_2.get("reasoning_ne") in ["Parse error", "Error", "Unable to parse JSON - check raw response"]):
            logger.warning(f"Skipping discussion for {text_id} due to annotation parsing errors")
            self.discussions[text_id] = {
                "status": "skipped",
                "reason": "annotation_parse_error",
                "turns": [],
                "final_result": {}
            }
            return []

        ne_1 = set(ann_1.get("narrative_events", []))
        ne_2 = set(ann_2.get("narrative_events", []))
        np_1 = ann_1.get("narrator_perspective", 0)
        np_2 = ann_2.get("narrator_perspective", 0)

        text = annotation_data["text"]

        # Check if there's actually disagreement
        if ne_1 == ne_2 and np_1 == np_2:
            logger.info(f"No disagreement for {text_id}")
            # If they agree but we have ground truth, check accuracy and provide feedback
            if text_id in self.ground_truth_ne and text_id in self.ground_truth_np:
                true_ne = set(self.ground_truth_ne[text_id])
                true_np = self.ground_truth_np[text_id]
                if ne_1 != true_ne or np_1 != true_np:
                    logger.info(f"Agreement but incorrect - providing ground truth feedback")
                    self._apply_ground_truth_feedback(text_id, true_ne, true_np)
            return []

        logger.info(f"Starting discussion for {text_id}")
        discussion = []
        
        for turn in range(max_turns):
            # Persona 1 responds to Persona 2
            p1_response = self._get_discussion_response(
                text=text,
                persona=self.persona_1,
                my_ne=list(ne_1),
                my_np=np_1,
                other_ne=list(ne_2),
                other_np=np_2,
                other_reasoning_ne=ann_2.get("reasoning_ne", ""),
                other_reasoning_np=ann_2.get("reasoning_np", "")
            )
            
            discussion.append({
                "turn": turn + 1,
                "persona": self.persona_1.name,
                "response": p1_response
            })
            
            if p1_response.get("willing_to_change_ne"):
                ne_1 = ne_2.copy()
            if p1_response.get("willing_to_change_np"):
                np_1 = np_2
            
            # Validate codes are still in 1-5 range after potential changes
            ne_1 = set([code for code in ne_1 if 1 <= code <= 5])
            if np_1 not in range(1, 6):
                np_1 = np_2  # Revert to original if invalid
            
            # Persona 2 responds to Persona 1
            p2_response = self._get_discussion_response(
                text=text,
                persona=self.persona_2,
                my_ne=list(ne_2),
                my_np=np_2,
                other_ne=list(ne_1),
                other_np=np_1,
                other_reasoning_ne=p1_response.get("my_reasoning_ne", ""),
                other_reasoning_np=p1_response.get("my_reasoning_np", "")
            )
            
            discussion.append({
                "turn": turn + 1,
                "persona": self.persona_2.name,
                "response": p2_response
            })
            
            if p2_response.get("willing_to_change_ne"):
                ne_2 = ne_1.copy()
            if p2_response.get("willing_to_change_np"):
                np_2 = np_1
                
            # Validate codes are still in 1-5 range after potential changes
            ne_2 = set([code for code in ne_2 if 1 <= code <= 5])
            if np_2 not in range(1, 6):
                np_2 = np_1  # Revert to original if invalid
            
            # Check for consensus
            if ne_1 == ne_2 and np_1 == np_2:
                logger.info(f"Consensus reached on round {turn + 1}")
                break
        
        # Update annotations with consensus (ensure codes are 1-5)
        final_ne_codes = [code for code in ne_1 if 1 <= code <= 5]
        final_np_code = np_1 if 1 <= np_1 <= 5 else 5  # Default to "Organization" if invalid
        
        self.annotations[text_id]["consensus_ne"] = final_ne_codes
        self.annotations[text_id]["consensus_np"] = final_np_code
        
        # Check for Low-Trust Consensus
        # If consensus reached but initial confidence was low for both
        conf_ne_1 = ann_1.get("confidence_ne", 1.0)
        conf_ne_2 = ann_2.get("confidence_ne", 1.0)
        if conf_ne_1 < 0.7 and conf_ne_2 < 0.7:
            self.annotations[text_id]["low_trust_consensus"] = True
            logger.warning(f"Low-trust consensus for {text_id} (Low initial confidence)")
        
        self.discussions[text_id] = discussion
        
        # Check against ground truth if available
        if text_id in self.ground_truth_ne and text_id in self.ground_truth_np:
            true_ne = set(self.ground_truth_ne[text_id])
            true_np = self.ground_truth_np[text_id]
            final_ne = set(final_ne_codes)
            final_np = final_np_code
            
            # If consensus is wrong, apply ground truth feedback
            if final_ne != true_ne or final_np != true_np:
                logger.info(f"Consensus incorrect for {text_id} - applying ground truth feedback")
                self._apply_ground_truth_feedback(text_id, true_ne, true_np)
        
        # Save checkpoint
        if self.checkpoint_manager:
            self.checkpoint_manager.save_discussions(self.round_number, self.discussions)
        
        return discussion
    
    def _apply_ground_truth_feedback(self, text_id: str, true_ne: set, true_np: int):
        """Apply ground truth feedback to improve future annotations."""
        if text_id not in self.annotations:
            return
        
        annotation_data = self.annotations[text_id]
        text = annotation_data["text"]
        
        # Store the ground truth as the final consensus
        self.annotations[text_id]["consensus_ne"] = list(true_ne)
        self.annotations[text_id]["consensus_np"] = true_np
        self.annotations[text_id]["ground_truth_corrected"] = True
        
        # Generate feedback about why this is correct
        try:
            feedback_prompt = f"""Analyze why the following is the CORRECT annotation for this text.

TEXT: "{text}"

CORRECT ANNOTATION:
- Narrative Events: {list(true_ne)}
- Narrator Perspective: {true_np}

Provide brief explanation of what textual evidence supports these codes:
"""
            
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                temperature=0.3,
                messages=[
                    {"role": "system", "content": "You are an expert content analyst explaining correct coding decisions."},
                    {"role": "user", "content": feedback_prompt}
                ]
            )
            
            feedback = response.choices[0].message.content.strip()
            self.annotations[text_id]["ground_truth_feedback"] = feedback
            logger.info(f"Generated ground truth feedback for {text_id}")
            
        except Exception as e:
            logger.error(f"Error generating feedback: {e}")
            self.annotations[text_id]["ground_truth_feedback"] = "Ground truth applied"
    
    def _get_discussion_response(self, text: str, persona: Any, my_ne: List[int], my_np: int,
                               other_ne: List[int], other_np: int,
                               other_reasoning_ne: str, other_reasoning_np: str) -> Dict[str, Any]:
        """Get a single discussion response from a persona."""
        try:
            prompt = f"""Discuss coding of: "{text[:100]}..."

YOUR: NE={my_ne}, NP={my_np}
COLLEAGUE: NE={other_ne}, NP={other_np}

Respond (valid JSON):
{{
    "my_reasoning_ne": "explanation",
    "my_reasoning_np": "explanation",
    "willing_to_change_ne": bool,
    "willing_to_change_np": bool,
    "suggested_codebook_refinement": "optional"
}}"""
            
            system_prompt = persona.get_system_prompt()
            
            response = self.client.chat.completions.create(
                model=persona.model,
                temperature=persona.temperature,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ]
            )
            
            content = response.choices[0].message.content
            
            try:
                start_idx = content.find('{')
                end_idx = content.rfind('}') + 1
                if start_idx != -1 and end_idx > start_idx:
                    json_str = content[start_idx:end_idx]
                    result = json.loads(json_str)
                else:
                    result = {"my_reasoning_ne": "", "my_reasoning_np": "",
                             "willing_to_change_ne": False, "willing_to_change_np": False}
            except json.JSONDecodeError:
                result = {"my_reasoning_ne": "", "my_reasoning_np": "",
                         "willing_to_change_ne": False, "willing_to_change_np": False}
            
            return result
            
        except Exception as e:
            logger.error(f"Discussion error: {str(e)}")
            return {"my_reasoning_ne": "", "my_reasoning_np": "",
                   "willing_to_change_ne": False, "willing_to_change_np": False}
    
    def get_agreement_rate(self) -> Tuple[float, float]:
        """Calculate agreement rate for NE and NP."""
        if not self.annotations:
            return 0.0, 0.0
        
        ne_agreements = 0
        np_agreements = 0
        total = 0
        
        for text_id, annotation_data in self.annotations.items():
            ann_1 = annotation_data[self.persona_1.name]
            ann_2 = annotation_data[self.persona_2.name]
            
            if "consensus_ne" in annotation_data:
                ne_1 = set(annotation_data["consensus_ne"])
                ne_2 = ne_1
                np_1 = annotation_data["consensus_np"]
                np_2 = np_1
            else:
                ne_1 = set(ann_1.get("narrative_events", []))
                ne_2 = set(ann_2.get("narrative_events", []))
                np_1 = ann_1.get("narrator_perspective", 0)
                np_2 = ann_2.get("narrator_perspective", 0)
            
            if ne_1 == ne_2:
                ne_agreements += 1
            if np_1 == np_2:
                np_agreements += 1
            total += 1
        
        ne_rate = ne_agreements / total if total > 0 else 0.0
        np_rate = np_agreements / total if total > 0 else 0.0
        
        logger.info(f"Agreement: NE={ne_rate:.2%}, NP={np_rate:.2%}")
        return ne_rate, np_rate
    
    def get_results_summary(self) -> Dict[str, Any]:
        """Get comprehensive summary of this round's results."""
        ne_agreement, np_agreement = self.get_agreement_rate()
        
        return {
            "round": self.round_number,
            "total_texts": len(self.annotations),
            "ne_agreement_rate": ne_agreement,
            "np_agreement_rate": np_agreement,
            "timestamp": datetime.now().isoformat(),
            "persona_1": self.persona_1.name,
            "persona_2": self.persona_2.name
        }
    
    def collect_codebook_refinements(self) -> List[str]:
        """
        Extract all suggested codebook refinements from discussions.
        Returns list of refinement suggestions from all discussion turns.
        """
        refinements = []
        
        for text_id, discussion in self.discussions.items():
            for turn in discussion:
                response = turn.get("response", {})
                refinement = response.get("suggested_codebook_refinement")
                if refinement and refinement.strip():
                    refinements.append(refinement)
        
        logger.info(f"Collected {len(refinements)} codebook refinement suggestions")
        return refinements
    
    def refine_codebook(self) -> Tuple[str, str]:
        """
        Use GPT to synthesize all suggested refinements into updated codebooks.
        Uses ground truth accuracy data to identify problematic areas.
        Returns (updated_codebook_ne, updated_codebook_np)
        """
        try:
            # Collect all refinement suggestions
            refinements = self.collect_codebook_refinements()
            
            # Analyze ground truth errors if available
            error_analysis = self._analyze_ground_truth_errors()
            
            if not refinements and not error_analysis:
                logger.warning("No refinement suggestions or errors found. Using existing codebooks.")
                return self.codebook_ne, self.codebook_np
            
            # Prepare refinement text
            refinement_text = "\n".join([f"- {r}" for r in refinements]) if refinements else "No specific suggestions"
            
            # Create synthesis prompt for NE codebook
            ne_prompt = f"""You are an expert in content analysis codebook development.

CURRENT NARRATIVE EVENTS (NE) CODEBOOK:
{self.codebook_ne}

SUGGESTED REFINEMENTS FROM ANNOTATOR DISCUSSIONS:
{refinement_text}

GROUND-TRUTH TENSION ANALYSIS (Shared Wrong Patterns):
{error_analysis}

TASK: Synthesize the current codebook with the suggested refinements and error patterns to create an IMPROVED version.

CRITICAL INSTRUCTIONS:
1. **Address Shared Wrong Patterns:** For each error case identified above, add a specific rule or boundary clarification to prevent it.
2. **Add Binary Tests:** Convert vague descriptions into binary tests.
   - BAD: "If framed as a life stage..."
   - GOOD: "If the post explicitly mentions 'remission' or 'cancer-free', Code 4. If implied but not stated, do NOT Code 4."
3. **Strengthen Boundaries:** Explicitly state what does NOT belong in each category.

CONSTRAINTS:
- MUST maintain EXACTLY 5 categories numbered 1-5 only
- Category 1: Prevention
- Category 2: Detection, Diagnosis
- Category 3: Treatment
- Category 4: Survivorship
- Category 5: Fundraising, Prosocial Activities
- Output ONLY the updated codebook text, no introduction

IMPROVED NARRATIVE EVENTS CODEBOOK:"""

            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                temperature=0.3,  # Low temperature for consistency
                messages=[
                    {"role": "system", "content": "You are an expert codebook developer. Produce clear, specific, actionable coding instructions that minimize errors."},
                    {"role": "user", "content": ne_prompt}
                ]
            )
            
            updated_codebook_ne = response.choices[0].message.content.strip()
            
            # Create synthesis prompt for NP codebook
            np_prompt = f"""You are an expert in content analysis codebook development.

CURRENT NARRATOR PERSPECTIVE (NP) CODEBOOK:
{self.codebook_np}

SUGGESTED REFINEMENTS FROM ANNOTATOR DISCUSSIONS:
{refinement_text}

GROUND-TRUTH TENSION ANALYSIS (Shared Wrong Patterns):
{error_analysis}

TASK: Synthesize the current codebook with the suggested refinements and error patterns to create an IMPROVED version.

CRITICAL INSTRUCTIONS:
1. **Address Shared Wrong Patterns:** For each error case identified above, add a specific rule or boundary clarification.
2. **Add Binary Tests:** Convert vague descriptions into binary tests.
   - BAD: "If the narrator seems to be a friend..."
   - GOOD: "If the author uses 'I' to refer to the patient, Code 1. If the author uses 'She/He' and signs as a friend, Code 2."
3. **Strengthen Boundaries:** Explicitly state what does NOT belong in each category.

CONSTRAINTS:
- MUST maintain EXACTLY 5 categories numbered 1-5 only
- Category 1: Breast Cancer Survivor
- Category 2: Survivor's Family or Friends
- Category 3: Mixed
- Category 4: Journalists/News Media
- Category 5: Breast Cancer Organization
- Output ONLY the updated codebook text, no introduction

IMPROVED NARRATOR PERSPECTIVE CODEBOOK:"""

            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                temperature=0.3,
                messages=[
                    {"role": "system", "content": "You are an expert codebook developer. Produce clear, specific, actionable coding instructions that minimize errors."},
                    {"role": "user", "content": np_prompt}
                ]
            )
            
            updated_codebook_np = response.choices[0].message.content.strip()
            
            # Update internal state and history
            self.codebook_ne = updated_codebook_ne
            self.codebook_np = updated_codebook_np
            self.codebook_history.append((updated_codebook_ne, updated_codebook_np))
            
            logger.info(f"✅ Codebook refined! History now has {len(self.codebook_history)} versions")
            
            return updated_codebook_ne, updated_codebook_np
            
        except Exception as e:
            logger.error(f"Error refining codebook: {str(e)}")
            return self.codebook_ne, self.codebook_np
    
    def _analyze_ground_truth_errors(self) -> str:
        """Analyze patterns in errors compared to ground truth, focusing on Shared Wrong Patterns."""
        if not self.ground_truth_ne or not self.ground_truth_np:
            return "No ground truth available for error analysis."
        
        error_patterns = []
        ne_shared_errors = {}  # {(predicted, true): count}
        np_shared_errors = {}  # {(predicted, true): count}
        
        for text_id, annotation_data in self.annotations.items():
            if text_id not in self.ground_truth_ne or text_id not in self.ground_truth_np:
                continue
            
            # Get annotations from both personas
            ann_1 = annotation_data.get(self.persona_1.name, {})
            ann_2 = annotation_data.get(self.persona_2.name, {})
            
            ne_1 = set(ann_1.get("narrative_events", []))
            ne_2 = set(ann_2.get("narrative_events", []))
            np_1 = ann_1.get("narrator_perspective", 0)
            np_2 = ann_2.get("narrator_perspective", 0)
            
            true_ne = set(self.ground_truth_ne[text_id])
            true_np = self.ground_truth_np[text_id]
            
            # Check for Shared Wrong Patterns (Agreement but Wrong)
            if ne_1 == ne_2 and ne_1 != true_ne:
                missed = true_ne - ne_1
                extra = ne_1 - true_ne
                if missed:
                    key = (f"Both missed {list(missed)}", tuple(sorted(true_ne)))
                    ne_shared_errors[key] = ne_shared_errors.get(key, 0) + 1
                if extra:
                    key = (f"Both incorrectly added {list(extra)}", tuple(sorted(true_ne)))
                    ne_shared_errors[key] = ne_shared_errors.get(key, 0) + 1
            
            if np_1 == np_2 and np_1 != true_np:
                key = (np_1, true_np)
                np_shared_errors[key] = np_shared_errors.get(key, 0) + 1
        
        if ne_shared_errors:
            error_patterns.append("NE Shared Wrong Patterns (Both personas agreed but were wrong):")
            sorted_ne = sorted(ne_shared_errors.items(), key=lambda x: x[1], reverse=True)[:5]
            for (error_type, true_codes), count in sorted_ne:
                error_patterns.append(f"  - {error_type} (True codes: {true_codes}): {count} times")
                error_patterns.append(f"    -> ACTION: Identify what rule caused this. Add a binary test to prevent it.")
        
        if np_shared_errors:
            error_patterns.append("NP Shared Wrong Patterns (Both personas agreed but were wrong):")
            sorted_np = sorted(np_shared_errors.items(), key=lambda x: x[1], reverse=True)[:5]
            for (pred, true), count in sorted_np:
                error_patterns.append(f"  - Both predicted {pred} instead of {true}: {count} times")
                error_patterns.append(f"    -> ACTION: Clarify boundary between {pred} and {true}. Add a binary test.")
        
        return "\n".join(error_patterns) if error_patterns else "No shared wrong patterns detected."
