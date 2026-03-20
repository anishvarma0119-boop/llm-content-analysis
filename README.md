# AI Breast Cancer Narrative Annotation System

This application uses AI to automatically annotate breast cancer social media posts for narrative events and narrator perspectives, with collaborative discussion between AI personas to improve accuracy.

## 📋 What it does

- **Analyzes 30 breast cancer posts** (10 per round) using two AI personas
- **Codes narrative events** (1-5): Prevention, Detection/Diagnosis, Treatment, Survivorship, Fundraising  
- **Identifies narrator perspective** (1-5): Survivor, Family/Friends, Mixed, Media, Organization
- **Facilitates AI discussions** when personas disagree to reach consensus
- **Refines codebooks** between rounds based on lessons learned
- **Tracks accuracy** against expert ground truth annotations

## 🛠️ Setup Instructions

### 1. Prerequisites
- Python 3.8 or higher
- OpenAI API key (get from https://platform.openai.com/api-keys)

### 2. Installation
```bash
# Clone or download this project
cd 411project

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Configuration
Create a `.env` file in the project root with your OpenAI API key:
```
OPENAI_API_KEY=sk-proj-your-api-key-here
```

### 4. Run the Application
```bash
streamlit run app_milestone_2_3.py
```

The app will open in your browser at `http://localhost:8501`

## 🎯 How to Use

1. **Phase 1**: Click "Run Round 1" to start initial AI annotations
2. **Phase 2**: Click "Run Discussions" to see AI personas debate disagreements  
3. **Phase 3**: Click "Refine Codebooks" to improve guidelines for next round
4. **Repeat**: Continue through Rounds 2 and 3 to see progressive improvement

## 📊 Features

- **Enhanced Transparency**: View full persona backgrounds and all individual annotations
- **Detailed Discussions**: See turn-by-turn AI conversations and consensus building
- **Separate Metrics**: Track annotation accuracy vs. discussion agreement rates
- **Progress Protection**: Phase locking prevents accidental workflow interruption
- **Data Persistence**: Automatic checkpoints save progress between sessions

## 🏥 Data

The system analyzes real breast cancer social media posts with expert-validated ground truth annotations. All codes are constrained to the 1-5 range matching the original study methodology.

## 🤖 AI Personas

- **Dr. Emily Carter**: Precision-focused oncologist emphasizing clinical accuracy
- **Dr. Michael Rodriguez**: Context-sensitive researcher considering broader narratives

## 💡 Tips

- Complete each phase fully before moving to the next
- Check the accuracy metrics to see AI performance vs. expert annotations  
- Review refined codebooks to see how AI learns from discussions
- The system gets more accurate across rounds as codebooks improve

## 📞 Support

If you encounter issues:
1. Check your OpenAI API key is valid and has credits
2. Ensure all dependencies are installed (`pip install -r requirements.txt`)
3. Try refreshing the browser if the interface becomes unresponsive

---

**Note**: This system requires OpenAI API credits. Each full run (3 rounds) typically costs $2-5 depending on discussion complexity.