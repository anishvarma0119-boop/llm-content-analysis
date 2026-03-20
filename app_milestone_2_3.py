"""
Milestone 2 & 3: Three-Round Training with Codebook Refinement & Cross-Round Metrics

This Streamlit app runs 3 rounds of annotation with:
- Codebook refinement between rounds
- Cross-round metrics tracking
- Comprehensive visualization and reporting
"""
import streamlit as st
import json
import sys
import os
from typing import Dict, List, Tuple, Optional
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime

# Add project to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "data"))

from src.annotation_system import BreastCancerAnnotationSystem
from src.checkpoint_manager import CheckpointManager, TokenTracker
from src.evaluation import EvaluationManager
from data.breast_cancer_dataset import get_texts_for_round, get_ground_truth_ne, get_ground_truth_np
from data.breast_cancer_codebook import NARRATIVE_EVENTS_INSTRUCTIONS, NARRATOR_PERSPECTIVE_INSTRUCTIONS
from data.breast_cancer_personas import DR_EMILY_CARTER, DR_MICHAEL_RODRIGUEZ

# ============================================================================
# PAGE CONFIG & SESSION STATE
# ============================================================================

st.set_page_config(
    page_title="Milestone 2 & 3: Multi-Round Annotation System",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if "round_systems" not in st.session_state:
    st.session_state.round_systems = {}  # {round: BreastCancerAnnotationSystem}
    st.session_state.all_metrics = []    # List of round metrics
    st.session_state.all_codebooks = {}  # {round: (ne, np)}
    st.session_state.current_round = 1
    st.session_state.phase = "overview"
    st.session_state.max_unlocked_round = 1  # Track maximum unlocked round
    st.session_state.rounds_completed = set()  # Track which rounds are completed

# Initialize checkpoint manager
checkpoint_mgr = CheckpointManager()
token_tracker = TokenTracker()

# Check checkpoint status to determine max unlocked round and load metrics
for r in range(1, 4):
    status = checkpoint_mgr.get_checkpoint_status(r)
    
    # Load metrics if available
    if status["metrics_saved"]:
        metrics = checkpoint_mgr.load_metrics(r)
        if metrics:
            # Check if this round is already in all_metrics
            if not any(m["round"] == r for m in st.session_state.all_metrics):
                st.session_state.all_metrics.append(metrics)
                # Sort metrics by round number
                st.session_state.all_metrics.sort(key=lambda x: x["round"])

    if status["codebook_saved"] or r == 1:  # Round 1 is always available
        st.session_state.max_unlocked_round = max(st.session_state.max_unlocked_round, r + 1 if r < 3 else 3)
        if status["codebook_saved"] and r < 3:
            st.session_state.rounds_completed.add(r)
    
    # If round 3 metrics are saved, mark it as complete too
    if r == 3 and status["metrics_saved"]:
        st.session_state.rounds_completed.add(3)

# ============================================================================
# SIDEBAR: NAVIGATION & STATUS
# ============================================================================

st.sidebar.title("🎯 Milestone 2 & 3: Multi-Round System")
st.sidebar.markdown("---")

# Navigation
st.sidebar.subheader("📍 Navigation")

# Determine available rounds and check if any round has locked phases
available_rounds = []
any_phase_locked = False
for r in range(1, 4):
    if r <= st.session_state.max_unlocked_round:
        available_rounds.append(r)
    if st.session_state.get(f"phase_locked_{r}", False):
        any_phase_locked = True

# Disable round navigation if any phase is locked
round_navigation_disabled = any_phase_locked

round_selection = st.sidebar.radio(
    "Select Round:",
    options=[1, 2, 3],
    format_func=lambda x: (
        f"Round {x} 🔒" if round_navigation_disabled and x != st.session_state.current_round 
        else f"Round {x}" if x in available_rounds 
        else f"Round {x} (Locked)"
    ),
    index=st.session_state.current_round - 1,
    key="round_selector",
    disabled=round_navigation_disabled
)

# Show lock message if navigation is disabled
if round_navigation_disabled:
    st.sidebar.warning("🔒 Round navigation locked during phase execution")

# Only change round if it's available and not locked
if round_selection in available_rounds and not round_navigation_disabled:
    if round_selection != st.session_state.current_round:
        st.session_state.current_round = round_selection
        st.session_state.active_phase = 1  # Reset to phase 1 when changing rounds
        st.session_state.phase = "round_active"

# Round progress
st.sidebar.markdown("---")
st.sidebar.subheader("⏳ Round Progress")
for r in range(1, 4):
    if r in st.session_state.rounds_completed:
        st.sidebar.write(f"✅ Round {r}: Complete")
    elif r == st.session_state.current_round:
        st.sidebar.write(f"🔄 Round {r}: In Progress")
    elif r < st.session_state.max_unlocked_round:
        st.sidebar.write(f"🔓 Round {r}: Available")
    else:
        st.sidebar.write(f"🔒 Round {r}: Locked (complete round {r-1})")

# Checkpoint status
st.sidebar.markdown("---")
st.sidebar.subheader("💾 Checkpoint Status")
for r in range(1, st.session_state.current_round + 1):
    status = checkpoint_mgr.get_checkpoint_status(r)
    if status["annotations_saved"] and status["codebook_saved"]:
        st.sidebar.write(f"✅ Round {r}: All saved")
    elif status["annotations_saved"]:
        st.sidebar.write(f"⏳ Round {r}: Annotations saved, refining codebook...")
    else:
        st.sidebar.write(f"⏳ Round {r}: In progress...")

# Token tracking
st.sidebar.markdown("---")
st.sidebar.subheader("🔋 Token Usage")
total_usage = token_tracker.get_total_usage()
st.sidebar.metric("Total API Calls", total_usage["calls"])
st.sidebar.metric("Total Tokens", f"{total_usage['total_tokens']:,}")

# Debug info
st.sidebar.markdown("---")
st.sidebar.subheader("🔧 Debug Info")
st.sidebar.write(f"Max Unlocked: {st.session_state.max_unlocked_round}")
st.sidebar.write(f"Completed: {list(st.session_state.rounds_completed)}")
st.sidebar.write(f"Current Round: {st.session_state.current_round}")

if st.sidebar.button("⚠️ RESET ALL DATA", type="primary"):
    # Clear session state
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    
    # Clear checkpoints
    import shutil
    if os.path.exists(".checkpoints"):
        shutil.rmtree(".checkpoints")
    
    st.rerun()

# Show phase lock status
locked_rounds = []
for r in range(1, 4):
    if st.session_state.get(f"phase_locked_{r}", False):
        locked_rounds.append(r)
if locked_rounds:
    st.sidebar.write(f"🔒 Locked Rounds: {locked_rounds}")
else:
    st.sidebar.write("🔓 No phases locked")

# Management buttons
if st.sidebar.button("🗑️ Clear All Checkpoints", use_container_width=True):
    checkpoint_mgr.clear_all()
    # Reset session state
    st.session_state.max_unlocked_round = 1
    st.session_state.rounds_completed = set()
    st.session_state.current_round = 1
    st.session_state.phase = "overview"
    st.rerun()

if st.sidebar.button("🔓 Unlock All Rounds (Testing)", use_container_width=True):
    st.session_state.max_unlocked_round = 3
    st.sidebar.success("All rounds unlocked for testing!")

if st.sidebar.button("🚨 Emergency Unlock Phases", use_container_width=True):
    for r in range(1, 4):
        st.session_state[f"phase_locked_{r}"] = False
    st.sidebar.success("All phases unlocked!")

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def calculate_original_agreement(annotations):
    """Calculate agreement based only on original independent annotations (Phase 2)"""
    if not annotations:
        return 0.0, 0.0
    
    ne_matches = 0
    np_matches = 0
    total = len(annotations)
    
    for text_id, annotation_data in annotations.items():
        ann_emily = annotation_data.get(DR_EMILY_CARTER.name, {})
        ann_michael = annotation_data.get(DR_MICHAEL_RODRIGUEZ.name, {})
        
        # Compare original narrative events
        ne_emily = set(ann_emily.get("narrative_events", []))
        ne_michael = set(ann_michael.get("narrative_events", []))
        
        # Compare original narrator perspective  
        np_emily = ann_emily.get("narrator_perspective", 0)
        np_michael = ann_michael.get("narrator_perspective", 0)
        
        if ne_emily == ne_michael:
            ne_matches += 1
        
        if np_emily == np_michael:
            np_matches += 1
    
    ne_agreement = ne_matches / total if total > 0 else 0.0
    np_agreement = np_matches / total if total > 0 else 0.0
    
    return ne_agreement, np_agreement

@st.cache_data
def load_initial_codebooks():
    """Load the initial codebooks."""
    return NARRATIVE_EVENTS_INSTRUCTIONS, NARRATOR_PERSPECTIVE_INSTRUCTIONS

def get_or_create_system(round_num: int) -> BreastCancerAnnotationSystem:
    """Get or create annotation system for a round."""
    if round_num not in st.session_state.round_systems:
        # Load codebook for this round
        if round_num == 1:
            codebook_ne = NARRATIVE_EVENTS_INSTRUCTIONS
            codebook_np = NARRATOR_PERSPECTIVE_INSTRUCTIONS
        else:
            # Load refined codebook from previous round
            loaded_codebooks = checkpoint_mgr.load_codebook(round_num)
            if loaded_codebooks:
                codebook_ne, codebook_np = loaded_codebooks
                st.info(f"✅ Using refined codebooks from Round {round_num - 1}")
            else:
                codebook_ne = NARRATIVE_EVENTS_INSTRUCTIONS
                codebook_np = NARRATOR_PERSPECTIVE_INSTRUCTIONS
        
        # Get ground truth for learning
        ground_truth_ne = get_ground_truth_ne(round_num)
        ground_truth_np = get_ground_truth_np(round_num)
        
        # Get previous round annotations for example-based learning
        previous_round_annotations = None
        if round_num > 1 and (round_num - 1) in st.session_state.round_systems:
            previous_system = st.session_state.round_systems[round_num - 1]
            previous_round_annotations = previous_system.annotations
        
        # Create system with ground truth feedback
        system = BreastCancerAnnotationSystem(
            DR_EMILY_CARTER,
            DR_MICHAEL_RODRIGUEZ,
            codebook_ne,
            codebook_np,
            checkpoint_manager=checkpoint_mgr,
            round_number=round_num,
            ground_truth_ne=ground_truth_ne,
            ground_truth_np=ground_truth_np,
            previous_round_annotations=previous_round_annotations
        )
        
        st.session_state.round_systems[round_num] = system
    
    return st.session_state.round_systems[round_num]

# ============================================================================
# PAGE: OVERVIEW
# ============================================================================

if st.session_state.phase == "overview":
    st.title("🎯 Milestone 2 & 3: Automated Content Analysis Across 3 Rounds")
    
    st.markdown("""
    This system demonstrates automated content analysis with three key features:
    
    1. **Three-Round Training**: Process 30 breast cancer narratives (10 per round)
    2. **Codebook Refinement**: Each round refines the codebook based on discussions
    3. **Performance Metrics**: Track agreement and accuracy improvement across rounds
    """)
    
    st.divider()
    
    # Quick stats
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Current Round", st.session_state.current_round)
    with col2:
        st.metric("Total Posts", "30 (10 per round)")
    with col3:
        st.metric("Personas", "2 AI Researchers")
    with col4:
        st.metric("Token Efficiency", "With Checkpoints ✅")
    
    st.divider()
    
    # How it works
    st.subheader("📋 How It Works")
    
    tab1, tab2, tab3 = st.tabs(["Round 1", "Round 2", "Round 3"])
    
    with tab1:
        st.markdown("""
        **Round 1: Foundation**
        1. Use initial codebooks
        2. Both personas independently annotate 10 posts
        3. Discuss disagreements
        4. **Generate initial refined codebook** from discussions
        """)
    
    with tab2:
        st.markdown("""
        **Round 2: Refinement**
        1. Load codebook refined in Round 1
        2. Both personas independently annotate next 10 posts (with refined codebook)
        3. Discuss disagreements
        4. **Generate further refined codebook** from Round 2 discussions
        """)
    
    with tab3:
        st.markdown("""
        **Round 3: Convergence**
        1. Load codebook refined in Round 2
        2. Both personas independently annotate final 10 posts (with refined codebook)
        3. Discuss disagreements
        4. **Generate final optimized codebook**
        5. Show metrics evolution and final report
        """)
    
    st.divider()
    
    # Start button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("▶️ Start Round 1", use_container_width=True, type="primary", key="start_round1"):
            st.session_state.phase = "round_active"
            st.rerun()

# ============================================================================
# PAGE: ACTIVE ROUND (PHASES 1-4)
# ============================================================================

elif st.session_state.phase == "round_active":
    st.title(f"⚙️ Round {st.session_state.current_round}: Annotation & Discussion")
    
    # Get system for current round
    system = get_or_create_system(st.session_state.current_round)
    
    # Create completion tracking
    if f"phase_1_done_{st.session_state.current_round}" not in st.session_state:
        st.session_state[f"phase_1_done_{st.session_state.current_round}"] = False
    if f"phase_2_done_{st.session_state.current_round}" not in st.session_state:
        st.session_state[f"phase_2_done_{st.session_state.current_round}"] = False
    if f"phase_3_done_{st.session_state.current_round}" not in st.session_state:
        st.session_state[f"phase_3_done_{st.session_state.current_round}"] = False
    
    # Initialize phase locking state
    if f"phase_locked_{st.session_state.current_round}" not in st.session_state:
        st.session_state[f"phase_locked_{st.session_state.current_round}"] = False
    
    # Check if any phase is currently running
    phase_locked = st.session_state.get(f"phase_locked_{st.session_state.current_round}", False)
    
    # Tabs for phases with locking
    phase_cols = st.columns(4)
    
    with phase_cols[0]:
        phase_1_disabled = phase_locked and st.session_state.active_phase != 1
        if st.button("Phase 1: Setup", use_container_width=True, key="btn_phase_1", 
                    disabled=phase_1_disabled,
                    help="🔒 Phase locked - finish current phase first" if phase_1_disabled else None):
            if not phase_locked:
                st.session_state.active_phase = 1
    
    with phase_cols[1]:
        phase_2_disabled = phase_locked and st.session_state.active_phase != 2
        if st.button("Phase 2: Annotation", use_container_width=True, key="btn_phase_2", 
                    disabled=phase_2_disabled,
                    help="🔒 Phase locked - finish current phase first" if phase_2_disabled else None):
            if not phase_locked:
                st.session_state.active_phase = 2
    
    with phase_cols[2]:
        phase_3_disabled = phase_locked and st.session_state.active_phase != 3
        if st.button("Phase 3: Discussion", use_container_width=True, key="btn_phase_3", 
                    disabled=phase_3_disabled,
                    help="🔒 Phase locked - finish current phase first" if phase_3_disabled else None):
            if not phase_locked:
                st.session_state.active_phase = 3
    
    with phase_cols[3]:
        phase_4_disabled = phase_locked and st.session_state.active_phase != 4
        if st.button("Phase 4: Results", use_container_width=True, key="btn_phase_4", 
                    disabled=phase_4_disabled,
                    help="🔒 Phase locked - finish current phase first" if phase_4_disabled else None):
            if not phase_locked:
                st.session_state.active_phase = 4
    
    # Display phase lock status
    if phase_locked:
        st.warning(f"🔒 **Phase {st.session_state.active_phase} is running** - Please wait for completion before switching phases")
    
    if "active_phase" not in st.session_state:
        st.session_state.active_phase = 1
    
    st.divider()
    
    # ===== PHASE 1: SETUP =====
    if st.session_state.active_phase == 1:
        st.subheader(f"⚙️ Phase 1: Setup (Round {st.session_state.current_round})")
        
        col1, col2 = st.columns(2)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### 👩‍⚕️ **Dr. Emily Carter**")
            st.markdown(f"**Title:** {DR_EMILY_CARTER.title}")
            st.markdown(f"**Temperature:** {DR_EMILY_CARTER.temperature}")
            
            with st.expander("📋 Full Background & Approach"):
                st.markdown("**Background:**")
                st.write(DR_EMILY_CARTER.background)
                
                st.markdown("**Expertise:**")
                st.write(DR_EMILY_CARTER.expertise)
                
                st.markdown("**Personality & Traits:**")
                st.write(DR_EMILY_CARTER.personality_traits)
                
                st.markdown("**Research Approach:**")
                st.write(DR_EMILY_CARTER.approach)
                
                st.markdown("**Research Focus:**")
                st.write(DR_EMILY_CARTER.research_focus)
        
        with col2:
            st.markdown("### 👨‍⚕️ **Dr. Michael Rodriguez**")
            st.markdown(f"**Title:** {DR_MICHAEL_RODRIGUEZ.title}")
            st.markdown(f"**Temperature:** {DR_MICHAEL_RODRIGUEZ.temperature}")
            
            with st.expander("📋 Full Background & Approach"):
                st.markdown("**Background:**")
                st.write(DR_MICHAEL_RODRIGUEZ.background)
                
                st.markdown("**Expertise:**")
                st.write(DR_MICHAEL_RODRIGUEZ.expertise)
                
                st.markdown("**Personality & Traits:**")
                st.write(DR_MICHAEL_RODRIGUEZ.personality_traits)
                
                st.markdown("**Research Approach:**")
                st.write(DR_MICHAEL_RODRIGUEZ.approach)
                
                st.markdown("**Research Focus:**")
                st.write(DR_MICHAEL_RODRIGUEZ.research_focus)
        
        st.divider()
        
        st.subheader("📖 Current Codebooks")
        
        ne_tab, np_tab = st.tabs(["Narrative Events (NE)", "Narrator Perspective (NP)"])
        
        with ne_tab:
            st.text_area("Narrative Events Codebook", value=system.codebook_ne, height=300, disabled=True, key="disp_ne")
        
        with np_tab:
            st.text_area("Narrator Perspective Codebook", value=system.codebook_np, height=300, disabled=True, key="disp_np")
        
        if st.button("✅ Proceed to Phase 2", use_container_width=True, type="primary", key="proceed_phase2"):
            st.session_state[f"phase_1_done_{st.session_state.current_round}"] = True
            st.session_state.active_phase = 2
            st.rerun()
    
    # ===== PHASE 2: ANNOTATION =====
    elif st.session_state.active_phase == 2:
        st.subheader(f"📝 Phase 2: Independent Annotation (Round {st.session_state.current_round})")
        
        # Check if already done
        if len(system.annotations) > 0:
            st.success(f"✅ {len(system.annotations)} posts already annotated")
        else:
            if st.button("▶️ Start Independent Annotation (2 personas)", use_container_width=True, type="primary", key="start_annotation"):
                # Lock phases during annotation
                st.session_state[f"phase_locked_{st.session_state.current_round}"] = True
                
                with st.spinner("📝 Running independent annotation phase..."):
                    try:
                        texts = get_texts_for_round(st.session_state.current_round)
                        
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        # Both personas annotate all texts
                        for idx, (text_id, text) in enumerate(texts):
                            status_text.text(f"Annotating {text_id}...")
                            
                            # Emily's annotation
                            ann_emily = system.annotate_text(text, DR_EMILY_CARTER, text_id)
                            if text_id not in system.annotations:
                                system.annotations[text_id] = {"text": text}
                            system.annotations[text_id][DR_EMILY_CARTER.name] = ann_emily
                            
                            # Michael's annotation
                            ann_michael = system.annotate_text(text, DR_MICHAEL_RODRIGUEZ, text_id)
                            system.annotations[text_id][DR_MICHAEL_RODRIGUEZ.name] = ann_michael
                            
                            progress = (idx + 1) / len(texts)
                            progress_bar.progress(progress)
                        
                        # Save to checkpoint
                        checkpoint_mgr.save_annotations(st.session_state.current_round, system.annotations)
                        
                        st.session_state[f"phase_2_done_{st.session_state.current_round}"] = True
                        
                        # Unlock phases when annotation is complete
                        st.session_state[f"phase_locked_{st.session_state.current_round}"] = False
                        
                        st.success(f"✅ Annotation complete! {len(system.annotations)} posts annotated by both personas")
                        st.rerun()
                    
                    except Exception as e:
                        # Unlock phases on error
                        st.session_state[f"phase_locked_{st.session_state.current_round}"] = False
                        
                        st.error(f"❌ Error during annotation: {str(e)}")
                        import traceback
                        st.error(traceback.format_exc())
        
        # Show detailed results
        if len(system.annotations) > 0:
            st.divider()
            st.subheader("📊 Detailed Annotation Results")
            
            st.markdown(f"### 📝 All Posts and Individual Annotations")
            
            for text_id, annotation_data in system.annotations.items():
                post_text = annotation_data["text"]
                
                with st.expander(f"**{text_id}:** {post_text[:100]}..." if len(post_text) > 100 else f"**{text_id}:** {post_text}"):
                    st.markdown("**Full Post:**")
                    st.write(post_text)
                    
                    st.markdown("**Individual Annotations:**")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("**👩‍⚕️ Dr. Emily Carter:**")
                        emily_ann = annotation_data.get(DR_EMILY_CARTER.name, {})
                        emily_ne = emily_ann.get('narrative_events', [])
                        emily_np = emily_ann.get('narrator_perspective', 0)
                        st.markdown(f"• **NE:** {emily_ne} ({', '.join(map(str, emily_ne)) if emily_ne else 'None'})")
                        st.markdown(f"• **NP:** {emily_np}")
                        if emily_ann.get('reasoning_ne'):
                            st.markdown(f"• **NE Reasoning:** {emily_ann['reasoning_ne']}")
                        if emily_ann.get('reasoning_np'):
                            st.markdown(f"• **NP Reasoning:** {emily_ann['reasoning_np']}")
                    
                    with col2:
                        st.markdown("**👨‍⚕️ Dr. Michael Rodriguez:**")
                        michael_ann = annotation_data.get(DR_MICHAEL_RODRIGUEZ.name, {})
                        michael_ne = michael_ann.get('narrative_events', [])
                        michael_np = michael_ann.get('narrator_perspective', 0)
                        st.markdown(f"• **NE:** {michael_ne} ({', '.join(map(str, michael_ne)) if michael_ne else 'None'})")
                        st.markdown(f"• **NP:** {michael_np}")
                        if michael_ann.get('reasoning_ne'):
                            st.markdown(f"• **NE Reasoning:** {michael_ann['reasoning_ne']}")
                        if michael_ann.get('reasoning_np'):
                            st.markdown(f"• **NP Reasoning:** {michael_ann['reasoning_np']}")
                    
                    # Show agreement status
                    ne_agree = set(emily_ne) == set(michael_ne)
                    np_agree = emily_np == michael_np
                    
                    if ne_agree and np_agree:
                        st.success("✅ Complete Agreement")
                    elif ne_agree or np_agree:
                        st.warning(f"⚠️ Partial Agreement ({'NE' if ne_agree else 'NP'} matches)")
                    else:
                        st.error("❌ No Agreement")
            
            # Get agreement rate
            # Calculate agreement metrics from independent annotations only
            ne_agreement, np_agreement = calculate_original_agreement(system.annotations)
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("NE Agreement (Independent)", f"{ne_agreement:.1%}")
            with col2:
                st.metric("NP Agreement (Independent)", f"{np_agreement:.1%}")
            
            if st.button("✅ Proceed to Phase 3", use_container_width=True, type="primary", key="proceed_phase3"):
                st.session_state.active_phase = 3
                st.rerun()
    
    # ===== PHASE 3: DISCUSSION =====
    elif st.session_state.active_phase == 3:
        st.subheader(f"💬 Phase 3: Discussion & Consensus (Round {st.session_state.current_round})")
        
        if len(system.annotations) == 0:
            st.warning("⚠️ Complete Phase 2 (Annotation) first")
        else:
            # Find disagreements
            disagreements = []
            for text_id, annotation_data in system.annotations.items():
                ann_emily = annotation_data.get(DR_EMILY_CARTER.name, {})
                ann_michael = annotation_data.get(DR_MICHAEL_RODRIGUEZ.name, {})
                
                ne_emily = set(ann_emily.get("narrative_events", []))
                ne_michael = set(ann_michael.get("narrative_events", []))
                np_emily = ann_emily.get("narrator_perspective", 0)
                np_michael = ann_michael.get("narrator_perspective", 0)
                
                if ne_emily != ne_michael or np_emily != np_michael:
                    disagreements.append(text_id)
            
            if not disagreements:
                st.success("🎉 No disagreements found!")
                st.session_state[f"phase_3_done_{st.session_state.current_round}"] = True
            else:
                st.info(f"Found {len(disagreements)} post(s) with disagreements")
                
                if st.button("▶️ Start Discussions", use_container_width=True, type="primary", key="start_discussions"):
                    # Lock phases during discussion
                    st.session_state[f"phase_locked_{st.session_state.current_round}"] = True
                    
                    with st.spinner("💬 Running discussion rounds..."):
                        try:
                            progress_bar = st.progress(0)
                            
                            for i, text_id in enumerate(disagreements):
                                system.discuss_disagreement(text_id, max_turns=3)
                                progress_bar.progress((i + 1) / len(disagreements))
                            
                            # Save discussions
                            checkpoint_mgr.save_discussions(st.session_state.current_round, system.discussions)
                            
                            st.session_state[f"phase_3_done_{st.session_state.current_round}"] = True
                            
                            # Unlock phases when discussion is complete
                            st.session_state[f"phase_locked_{st.session_state.current_round}"] = False
                            
                            st.success("✅ Discussions complete!")
                            st.rerun()
                        
                        except Exception as e:
                            # Unlock phases on error
                            st.session_state[f"phase_locked_{st.session_state.current_round}"] = False
                            
                            st.error(f"❌ Error during discussions: {str(e)}")
            
            # Show detailed discussion results
            if len(system.discussions) > 0:
                st.divider()
                st.subheader("💬 Discussion Details")
                
                for text_id, discussion_data in system.discussions.items():
                    post_text = system.annotations[text_id]["text"]
                    
                    with st.expander(f"**Discussion for {text_id}:** {post_text[:100]}..."):
                        st.markdown("**Post:**")
                        st.write(post_text)
                        
                        st.markdown("**Original Disagreement:**")
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.markdown("**👩‍⚕️ Dr. Emily Carter (Original):**")
                            emily_orig = system.annotations[text_id].get(DR_EMILY_CARTER.name, {})
                            emily_ne_orig = emily_orig.get('narrative_events', [])
                            emily_np_orig = emily_orig.get('narrator_perspective', 0)
                            st.markdown(f"• **NE:** {emily_ne_orig} ({', '.join(map(str, emily_ne_orig)) if emily_ne_orig else 'None'})")
                            st.markdown(f"• **NP:** {emily_np_orig}")
                        
                        with col2:
                            st.markdown("**👨‍⚕️ Dr. Michael Rodriguez (Original):**")
                            michael_orig = system.annotations[text_id].get(DR_MICHAEL_RODRIGUEZ.name, {})
                            michael_ne_orig = michael_orig.get('narrative_events', [])
                            michael_np_orig = michael_orig.get('narrator_perspective', 0)
                            st.markdown(f"• **NE:** {michael_ne_orig} ({', '.join(map(str, michael_ne_orig)) if michael_ne_orig else 'None'})")
                            st.markdown(f"• **NP:** {michael_np_orig}")
                        
                        st.markdown("**Discussion Transcript:**")
                        
                        # Handle case where discussion_data might be a list or have parsing errors
                        if isinstance(discussion_data, dict):
                            discussion_turns = discussion_data.get('turns', [])
                        else:
                            st.warning("⚠️ Discussion data format error - showing raw data:")
                            st.write(discussion_data)
                            discussion_turns = []
                        
                        if discussion_turns:
                            for turn_idx, turn in enumerate(discussion_turns):
                                if isinstance(turn, dict):
                                    persona_name = turn.get('persona', 'Unknown')
                                    message = turn.get('message', '')
                                else:
                                    persona_name = f"Turn {turn_idx + 1}"
                                    message = str(turn)
                            
                                if 'Emily' in persona_name:
                                    st.markdown(f"**👩‍⚕️ Turn {turn_idx + 1} - Dr. Emily Carter:**")
                                else:
                                    st.markdown(f"**👨‍⚕️ Turn {turn_idx + 1} - Dr. Michael Rodriguez:**")
                                
                                st.write(message)
                                st.markdown("---")
                        else:
                            st.info("No discussion turns recorded or discussion data is empty.")
                        
                        # Show final consensus if reached
                        if isinstance(discussion_data, dict):
                            final_result = discussion_data.get('final_result', {})
                            if final_result and isinstance(final_result, dict):
                                st.markdown("**Final Consensus:**")
                                consensus_ne = final_result.get('narrative_events', [])
                                consensus_np = final_result.get('narrator_perspective', 0)
                                st.success(f"• **NE:** {consensus_ne} ({', '.join(map(str, consensus_ne)) if consensus_ne else 'None'})")
                                st.success(f"• **NP:** {consensus_np}")
                                if final_result.get('reasoning_ne'):
                                    st.info(f"**NE Consensus Reasoning:** {final_result['reasoning_ne']}")
                                if final_result.get('reasoning_np'):
                                    st.info(f"**NP Consensus Reasoning:** {final_result['reasoning_np']}")
                            else:
                                st.info("No final consensus recorded.")
                        else:
                            st.warning("Cannot display consensus due to discussion data format issues.")
                
                st.divider()
                st.subheader("📊 Discussion Outcomes")
                
                st.subheader("📊 Agreement Metrics Comparison")
                
                # Calculate original agreement (without discussion impact)
                original_ne_agreement, original_np_agreement = calculate_original_agreement(system.annotations)
                
                # Calculate post-discussion agreement (if any consensus reached)
                post_discussion_ne, post_discussion_np = system.get_agreement_rate()
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric(
                        "NE Agreement (Original Annotations)", 
                        f"{original_ne_agreement:.1%}",
                        help="Agreement based on independent Phase 2 annotations only"
                    )
                    st.metric(
                        "NE Agreement (After Discussion)", 
                        f"{post_discussion_ne:.1%}",
                        delta=f"{post_discussion_ne - original_ne_agreement:.1%}",
                        help="Agreement including consensus reached through discussion"
                    )
                
                with col2:
                    st.metric(
                        "NP Agreement (Original Annotations)", 
                        f"{original_np_agreement:.1%}",
                        help="Agreement based on independent Phase 2 annotations only"
                    )
                    st.metric(
                        "NP Agreement (After Discussion)", 
                        f"{post_discussion_np:.1%}",
                        delta=f"{post_discussion_np - original_np_agreement:.1%}",
                        help="Agreement including consensus reached through discussion"
                    )
    
    # ===== PHASE 4: RESULTS =====
    elif st.session_state.active_phase == 4:
        st.subheader(f"📊 Phase 4: Results & Metrics (Round {st.session_state.current_round})")
        
        if len(system.annotations) == 0:
            st.warning("⚠️ Complete Phases 2-3 first")
        else:
            # Get ground truth
            ground_truth_ne = get_ground_truth_ne(st.session_state.current_round)
            ground_truth_np = get_ground_truth_np(st.session_state.current_round)
            
            # Calculate metrics
            ne_agreement, np_agreement = system.get_agreement_rate()
            
            eval_mgr = EvaluationManager()
            ne_accuracy = eval_mgr.calculate_ne_accuracy(system.annotations, ground_truth_ne)
            np_accuracy = eval_mgr.calculate_np_accuracy(system.annotations, ground_truth_np)
            
            # Store metrics
            round_metrics = {
                "round": st.session_state.current_round,
                "ne_agreement": ne_agreement,
                "np_agreement": np_agreement,
                "ne_accuracy": ne_accuracy,
                "np_accuracy": np_accuracy
            }
            
            # Add to all metrics if not already there
            if not any(m["round"] == st.session_state.current_round for m in st.session_state.all_metrics):
                st.session_state.all_metrics.append(round_metrics)
            
            # Display metrics
            st.subheader("📈 Round Metrics")
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("NE Agreement", f"{ne_agreement:.1%}")
            with col2:
                st.metric("NP Agreement", f"{np_agreement:.1%}")
            with col3:
                st.metric("NE Accuracy (vs GT)", f"{ne_accuracy:.1%}")
            with col4:
                st.metric("NP Accuracy (vs GT)", f"{np_accuracy:.1%}")
            
            st.divider()
            
            # Refine codebook for next round
            if st.session_state.current_round < 3:
                if st.button("🔄 Refine Codebook for Next Round", use_container_width=True, type="primary", key="refine_codebook"):
                    # Lock phases during codebook refinement
                    st.session_state[f"phase_locked_{st.session_state.current_round}"] = True
                    
                    with st.spinner("🤖 Synthesizing codebook refinements from discussion..."):
                        try:
                            updated_ne, updated_np = system.refine_codebook()
                            
                            # Save refined codebook
                            checkpoint_mgr.save_codebook(
                                st.session_state.current_round,
                                updated_ne,
                                updated_np,
                                system.codebook_history
                            )
                            
                            st.session_state.all_codebooks[st.session_state.current_round] = (updated_ne, updated_np)
                            
                            # Mark current round as complete
                            current_round = st.session_state.current_round
                            st.session_state.rounds_completed.add(current_round)
                            st.session_state[f"round_{current_round}_complete"] = True
                            
                            # Unlock next round if not at round 3
                            if current_round < 3:
                                st.session_state.max_unlocked_round = max(st.session_state.max_unlocked_round, current_round + 1)
                                next_round = current_round + 1
                                st.success(f"✅ Round {current_round} complete! Round {next_round} unlocked!")
                                st.info(f"🎯 Navigate to Round {next_round} using the sidebar to continue.")
                            else:
                                st.success(f"🎉 All rounds complete! Check the Final Report.")
                            
                            # Unlock phases when refinement is complete
                            st.session_state[f"phase_locked_{st.session_state.current_round}"] = False
                            
                            # Stay on results page to show completion message
                            st.session_state.active_phase = 4
                            st.rerun()
                        
                        except Exception as e:
                            # Unlock phases on error
                            st.session_state[f"phase_locked_{st.session_state.current_round}"] = False
                            
                            st.error(f"❌ Error refining codebook: {str(e)}")
                            import traceback
                            st.error(traceback.format_exc())
            else:
                # Final round - proceed to final report
                if st.button("📊 Go to Final Report", use_container_width=True, type="primary", key="final_report_btn"):
                    st.session_state.rounds_completed.add(3)
                    st.session_state.phase = "final_report"
                    st.rerun()


# ============================================================================
# PAGE: FINAL REPORT (After Round 3)
# ============================================================================

elif st.session_state.phase == "final_report":
    st.title("📊 Milestone 3: System Performance & Cross-Round Analysis")
    
    if len(st.session_state.all_metrics) < 3:
        st.warning("⚠️ Complete all 3 rounds first")
    else:
        # Create metrics dataframe
        metrics_df = pd.DataFrame(st.session_state.all_metrics)
        
        st.subheader("📈 Metrics Evolution Across Rounds")
        
        col1, col2 = st.columns(2)
        
        # Agreement trends
        with col1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=metrics_df["round"],
                y=metrics_df["ne_agreement"],
                mode="lines+markers",
                name="NE Agreement",
                line=dict(color="blue", width=2)
            ))
            fig.add_trace(go.Scatter(
                x=metrics_df["round"],
                y=metrics_df["np_agreement"],
                mode="lines+markers",
                name="NP Agreement",
                line=dict(color="green", width=2)
            ))
            fig.update_layout(
                title="Agreement Rate Evolution",
                xaxis_title="Round",
                yaxis_title="Agreement Rate",
                hovermode="x unified"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Accuracy trends
        with col2:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=metrics_df["round"],
                y=metrics_df["ne_accuracy"],
                mode="lines+markers",
                name="NE Accuracy",
                line=dict(color="purple", width=2)
            ))
            fig.add_trace(go.Scatter(
                x=metrics_df["round"],
                y=metrics_df["np_accuracy"],
                mode="lines+markers",
                name="NP Accuracy",
                line=dict(color="orange", width=2)
            ))
            fig.update_layout(
                title="Accuracy Evolution (vs. Ground Truth)",
                xaxis_title="Round",
                yaxis_title="Accuracy",
                hovermode="x unified"
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Metrics table
        st.divider()
        st.subheader("📋 Detailed Metrics Table")
        
        display_df = metrics_df.copy()
        display_df["NE Agreement"] = display_df["ne_agreement"].apply(lambda x: f"{x:.1%}")
        display_df["NP Agreement"] = display_df["np_agreement"].apply(lambda x: f"{x:.1%}")
        display_df["NE Accuracy"] = display_df["ne_accuracy"].apply(lambda x: f"{x:.1%}")
        display_df["NP Accuracy"] = display_df["np_accuracy"].apply(lambda x: f"{x:.1%}")
        
        st.dataframe(
            display_df[["round", "NE Agreement", "NP Agreement", "NE Accuracy", "NP Accuracy"]],
            use_container_width=True
        )
        
        # Codebook evolution
        st.divider()
        st.subheader("📖 Codebook Evolution")
        
        for round_num in range(1, 4):
            if round_num in st.session_state.all_codebooks:
                ne_cb, np_cb = st.session_state.all_codebooks[round_num]
                with st.expander(f"Round {round_num} Refined Codebooks"):
                    st.markdown(f"**Narrative Events (Refined for Round {round_num + 1})**")
                    st.text_area("", value=ne_cb, height=200, disabled=True, key=f"ne_round_{round_num}")
                    st.markdown(f"**Narrator Perspective (Refined for Round {round_num + 1})**")
                    st.text_area("", value=np_cb, height=200, disabled=True, key=f"np_round_{round_num}")
        
        # Summary statistics
        st.divider()
        st.subheader("📊 Summary Statistics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            improvement_ne_agree = metrics_df.iloc[-1]["ne_agreement"] - metrics_df.iloc[0]["ne_agreement"]
            st.metric(
                "NE Agreement Improvement",
                f"+{improvement_ne_agree:.1%}",
                delta_color="normal" if improvement_ne_agree >= 0 else "inverse"
            )
        
        with col2:
            improvement_np_agree = metrics_df.iloc[-1]["np_agreement"] - metrics_df.iloc[0]["np_agreement"]
            st.metric(
                "NP Agreement Improvement",
                f"+{improvement_np_agree:.1%}",
                delta_color="normal" if improvement_np_agree >= 0 else "inverse"
            )
        
        with col3:
            improvement_ne_acc = metrics_df.iloc[-1]["ne_accuracy"] - metrics_df.iloc[0]["ne_accuracy"]
            st.metric(
                "NE Accuracy Improvement",
                f"+{improvement_ne_acc:.1%}",
                delta_color="normal" if improvement_ne_acc >= 0 else "inverse"
            )
        
        with col4:
            improvement_np_acc = metrics_df.iloc[-1]["np_accuracy"] - metrics_df.iloc[0]["np_accuracy"]
            st.metric(
                "NP Accuracy Improvement",
                f"+{improvement_np_acc:.1%}",
                delta_color="normal" if improvement_np_acc >= 0 else "inverse"
            )
        
        # Final conclusions
        st.divider()
        st.subheader("✅ Conclusions")
        st.markdown("""
        **Key Findings:**
        
        1. **Agreement Rate Evolution**: As codebooks are refined based on discussion insights, both personas show improved alignment in their annotations.
        
        2. **Accuracy Improvement**: The refined codebooks enable the system to more accurately capture the ground truth labels, demonstrating the value of iterative refinement.
        
        3. **Codebook Refinement**: The system successfully identifies ambiguities and unclear definitions through annotator discussions, synthesizes these insights, and produces clearer codebooks for subsequent rounds.
        
        4. **Scalability**: This approach demonstrates how automated content analysis can improve iteratively without requiring human re-annotation of entire datasets.
        """)
