"""
Checkpoint Manager for Milestone 1
Saves and restores annotations to avoid redundant API calls
Implements smart caching for token efficiency
"""
import json
import os
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class CheckpointManager:
    """Manages checkpoints for annotations, discussions, and metrics."""
    
    def __init__(self, checkpoint_dir: str = ".checkpoints"):
        """
        Initialize checkpoint manager.
        
        Args:
            checkpoint_dir: Directory to store checkpoint files
        """
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)
        
    def get_checkpoint_path(self, round_number: int, phase: str) -> str:
        """Get path for a specific checkpoint."""
        return os.path.join(self.checkpoint_dir, f"round_{round_number}_{phase}.json")
    
    def save_annotations(self, round_number: int, annotations: Dict[str, Dict]) -> None:
        """
        Save annotations to disk after Phase 1 (Independent Annotation).
        
        Args:
            round_number: Which round (1, 2, or 3)
            annotations: Dict of all annotations
        """
        checkpoint_path = self.get_checkpoint_path(round_number, "annotations")
        
        # Convert sets to lists for JSON serialization
        annotations_serializable = {}
        for text_id, annotation_data in annotations.items():
            annotations_serializable[text_id] = {}
            for key, value in annotation_data.items():
                if isinstance(value, set):
                    annotations_serializable[text_id][key] = list(value)
                else:
                    annotations_serializable[text_id][key] = value
        
        data = {
            "timestamp": datetime.now().isoformat(),
            "round": round_number,
            "phase": "annotations",
            "annotations": annotations_serializable
        }
        
        with open(checkpoint_path, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        
        logger.info(f"✅ Saved annotations to {checkpoint_path}")
        print(f"💾 Checkpoint saved: {checkpoint_path}")
    
    def load_annotations(self, round_number: int) -> Optional[Dict[str, Dict]]:
        """
        Load annotations from disk if they exist.
        
        Args:
            round_number: Which round (1, 2, or 3)
            
        Returns:
            Annotations dict or None if not found
        """
        checkpoint_path = self.get_checkpoint_path(round_number, "annotations")
        
        if not os.path.exists(checkpoint_path):
            return None
        
        try:
            with open(checkpoint_path, 'r') as f:
                data = json.load(f)
            
            annotations = data.get("annotations", {})
            logger.info(f"✅ Loaded annotations from {checkpoint_path}")
            print(f"📂 Checkpoint loaded: {checkpoint_path}")
            return annotations
            
        except Exception as e:
            logger.error(f"Error loading annotations: {str(e)}")
            return None
    
    def save_discussions(self, round_number: int, discussions: Dict[str, List]) -> None:
        """
        Save discussions to disk after Phase 2 (Discussion).
        
        Args:
            round_number: Which round
            discussions: Dict of all discussions
        """
        checkpoint_path = self.get_checkpoint_path(round_number, "discussions")
        
        data = {
            "timestamp": datetime.now().isoformat(),
            "round": round_number,
            "phase": "discussions",
            "discussions": discussions
        }
        
        with open(checkpoint_path, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        
        logger.info(f"✅ Saved discussions to {checkpoint_path}")
        print(f"💾 Checkpoint saved: {checkpoint_path}")
    
    def load_discussions(self, round_number: int) -> Optional[Dict[str, List]]:
        """Load discussions from disk if they exist."""
        checkpoint_path = self.get_checkpoint_path(round_number, "discussions")
        
        if not os.path.exists(checkpoint_path):
            return None
        
        try:
            with open(checkpoint_path, 'r') as f:
                data = json.load(f)
            
            discussions = data.get("discussions", {})
            logger.info(f"✅ Loaded discussions from {checkpoint_path}")
            print(f"📂 Checkpoint loaded: {checkpoint_path}")
            return discussions
            
        except Exception as e:
            logger.error(f"Error loading discussions: {str(e)}")
            return None
    
    def save_metrics(self, round_number: int, metrics: Dict[str, Any]) -> None:
        """
        Save metrics after Phase 3 (Evaluation).
        
        Args:
            round_number: Which round
            metrics: Dict of metrics
        """
        checkpoint_path = self.get_checkpoint_path(round_number, "metrics")
        
        data = {
            "timestamp": datetime.now().isoformat(),
            "round": round_number,
            "phase": "metrics",
            "metrics": metrics
        }
        
        with open(checkpoint_path, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        
        logger.info(f"✅ Saved metrics to {checkpoint_path}")
        print(f"💾 Checkpoint saved: {checkpoint_path}")
    
    def load_metrics(self, round_number: int) -> Optional[Dict[str, Any]]:
        """Load metrics from disk if they exist."""
        checkpoint_path = self.get_checkpoint_path(round_number, "metrics")
        
        if not os.path.exists(checkpoint_path):
            return None
        
        try:
            with open(checkpoint_path, 'r') as f:
                data = json.load(f)
            
            metrics = data.get("metrics", {})
            logger.info(f"✅ Loaded metrics from {checkpoint_path}")
            print(f"📂 Checkpoint loaded: {checkpoint_path}")
            return metrics
            
        except Exception as e:
            logger.error(f"Error loading metrics: {str(e)}")
            return None
    
    def save_complete_round(self, round_number: int, annotations: Dict, 
                          discussions: Dict, metrics: Dict) -> None:
        """Save complete round data."""
        checkpoint_path = os.path.join(self.checkpoint_dir, f"round_{round_number}_complete.json")
        
        data = {
            "timestamp": datetime.now().isoformat(),
            "round": round_number,
            "status": "complete",
            "annotations": annotations,
            "discussions": discussions,
            "metrics": metrics
        }
        
        with open(checkpoint_path, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        
        logger.info(f"✅ Saved complete round to {checkpoint_path}")
        print(f"💾 Complete round saved: {checkpoint_path}")
    
    def load_complete_round(self, round_number: int) -> Optional[Dict]:
        """Load complete round data if it exists."""
        checkpoint_path = os.path.join(self.checkpoint_dir, f"round_{round_number}_complete.json")
        
        if not os.path.exists(checkpoint_path):
            return None
        
        try:
            with open(checkpoint_path, 'r') as f:
                data = json.load(f)
            
            logger.info(f"✅ Loaded complete round from {checkpoint_path}")
            print(f"📂 Complete round loaded: {checkpoint_path}")
            return data
            
        except Exception as e:
            logger.error(f"Error loading complete round: {str(e)}")
            return None
    
    def get_checkpoint_status(self, round_number: int) -> Dict[str, bool]:
        """Get status of all checkpoints for a round."""
        return {
            "annotations_saved": os.path.exists(self.get_checkpoint_path(round_number, "annotations")),
            "discussions_saved": os.path.exists(self.get_checkpoint_path(round_number, "discussions")),
            "metrics_saved": os.path.exists(self.get_checkpoint_path(round_number, "metrics")),
            "codebook_saved": os.path.exists(self.get_checkpoint_path(round_number, "codebook")),
            "complete_saved": os.path.exists(os.path.join(self.checkpoint_dir, f"round_{round_number}_complete.json"))
        }
    
    def list_checkpoints(self) -> List[str]:
        """List all saved checkpoints."""
        if not os.path.exists(self.checkpoint_dir):
            return []
        
        return sorted(os.listdir(self.checkpoint_dir))
    
    def clear_round(self, round_number: int) -> None:
        """Clear all checkpoints for a specific round."""
        patterns = ["annotations", "discussions", "metrics", "codebook"]
        for pattern in patterns:
            path = self.get_checkpoint_path(round_number, pattern)
            if os.path.exists(path):
                os.remove(path)
                logger.info(f"Cleared {path}")
    
    def save_codebook(self, round_number: int, codebook_ne: str, codebook_np: str,
                     codebook_history: List[Tuple[str, str]] = None) -> None:
        """
        Save refined codebooks for next round.
        
        Args:
            round_number: Current round (saves for use in round_number+1)
            codebook_ne: Refined Narrative Events codebook
            codebook_np: Refined Narrator Perspective codebook
            codebook_history: Optional list of all previous versions
        """
        checkpoint_path = self.get_checkpoint_path(round_number, "codebook")
        
        data = {
            "timestamp": datetime.now().isoformat(),
            "round": round_number,
            "refined_for_round": round_number + 1,
            "codebook_ne": codebook_ne,
            "codebook_np": codebook_np,
            "history_length": len(codebook_history) if codebook_history else 1
        }
        
        with open(checkpoint_path, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        
        logger.info(f"✅ Saved refined codebooks to {checkpoint_path}")
    
    def load_codebook(self, round_number: int) -> Optional[Tuple[str, str]]:
        """
        Load refined codebook for a round.
        
        Args:
            round_number: Which round to load codebook for
            
        Returns:
            Tuple of (codebook_ne, codebook_np) or None if not found
        """
        checkpoint_path = self.get_checkpoint_path(round_number - 1, "codebook")
        
        if not os.path.exists(checkpoint_path):
            logger.info(f"No refined codebook found for round {round_number}")
            return None
        
        try:
            with open(checkpoint_path, 'r') as f:
                data = json.load(f)
                return (data["codebook_ne"], data["codebook_np"])
        except Exception as e:
            logger.error(f"Error loading codebook: {e}")
            return None
    
    def clear_all(self) -> None:
        """Clear all checkpoints."""
        import shutil
        if os.path.exists(self.checkpoint_dir):
            shutil.rmtree(self.checkpoint_dir)
            os.makedirs(self.checkpoint_dir, exist_ok=True)
            logger.info("Cleared all checkpoints")
    
    def print_status(self) -> None:
        """Print current checkpoint status."""
        print("\n" + "=" * 70)
        print("CHECKPOINT STATUS")
        print("=" * 70)
        
        for round_num in range(1, 4):
            status = self.get_checkpoint_status(round_num)
            print(f"\nRound {round_num}:")
            print(f"  📝 Annotations: {'✅ Saved' if status['annotations_saved'] else '❌ Not saved'}")
            print(f"  💬 Discussions: {'✅ Saved' if status['discussions_saved'] else '❌ Not saved'}")
            print(f"  📊 Metrics:     {'✅ Saved' if status['metrics_saved'] else '❌ Not saved'}")
            print(f"  📦 Complete:    {'✅ Saved' if status['complete_saved'] else '❌ Not saved'}")
        
        checkpoints = self.list_checkpoints()
        print(f"\n📂 Checkpoint Files ({len(checkpoints)}):")
        for cp in checkpoints:
            file_path = os.path.join(self.checkpoint_dir, cp)
            file_size = os.path.getsize(file_path) / 1024  # KB
            print(f"  - {cp} ({file_size:.1f} KB)")


# Token usage tracker
class TokenTracker:
    """Track API token usage across runs."""
    
    def __init__(self, tracker_file: str = ".token_usage.json"):
        """Initialize token tracker."""
        self.tracker_file = tracker_file
        self.load_usage()
    
    def load_usage(self) -> None:
        """Load token usage from disk."""
        if os.path.exists(self.tracker_file):
            try:
                with open(self.tracker_file, 'r') as f:
                    data = json.load(f)
                    self.usage = data.get("usage", {})
            except:
                self.usage = {}
        else:
            self.usage = {}
    
    def add_usage(self, round_number: int, phase: str, prompt_tokens: int, 
                 completion_tokens: int, total_tokens: int) -> None:
        """Record token usage for a phase."""
        key = f"round_{round_number}_{phase}"
        
        if key not in self.usage:
            self.usage[key] = {
                "calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0
            }
        
        self.usage[key]["calls"] += 1
        self.usage[key]["prompt_tokens"] += prompt_tokens
        self.usage[key]["completion_tokens"] += completion_tokens
        self.usage[key]["total_tokens"] += total_tokens
        
        self.save_usage()
    
    def save_usage(self) -> None:
        """Save token usage to disk."""
        with open(self.tracker_file, 'w') as f:
            json.dump({"usage": self.usage}, f, indent=2)
    
    def get_total_usage(self) -> Dict[str, int]:
        """Get total token usage across all phases."""
        total = {
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0
        }
        
        for phase_data in self.usage.values():
            total["calls"] += phase_data.get("calls", 0)
            total["prompt_tokens"] += phase_data.get("prompt_tokens", 0)
            total["completion_tokens"] += phase_data.get("completion_tokens", 0)
            total["total_tokens"] += phase_data.get("total_tokens", 0)
        
        return total
    
    def print_usage_report(self) -> None:
        """Print detailed token usage report."""
        print("\n" + "=" * 70)
        print("TOKEN USAGE REPORT")
        print("=" * 70)
        
        for key, data in sorted(self.usage.items()):
            print(f"\n{key}:")
            print(f"  Calls: {data['calls']}")
            print(f"  Prompt tokens: {data['prompt_tokens']:,}")
            print(f"  Completion tokens: {data['completion_tokens']:,}")
            print(f"  Total tokens: {data['total_tokens']:,}")
        
        total = self.get_total_usage()
        print("\n" + "-" * 70)
        print("TOTAL ACROSS ALL PHASES:")
        print(f"  Total calls: {total['calls']}")
        print(f"  Total prompt tokens: {total['prompt_tokens']:,}")
        print(f"  Total completion tokens: {total['completion_tokens']:,}")
        print(f"  Total tokens: {total['total_tokens']:,}")
        print("=" * 70)
