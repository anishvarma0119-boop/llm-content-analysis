"""
Breast Cancer Narrative Analysis Codebook
For coding social media posts from nonprofit organizations
"""

NARRATIVE_EVENTS_INSTRUCTIONS = """
NARRATIVE EVENT(S) RELATED TO BREAST CANCER - "NE"
[Choose all that apply - multiple selections possible]

Definition: A narrative event involves specific events or actions experienced by a character or narrator in the post. Please code the occurrences of all events in the post, such as "3", "2,4", or "2,4,5".

1. PREVENTION

2. DETECTION, DIAGNOSIS

3. TREATMENT
   - Receiving treatment (e.g., getting the IV chemo, lying in the hospital bed)
   - Treatment effects (e.g., bald head, flat chest, wearing a head wrap)
   - Treatment milestone or completion (e.g., ringing the chemo bell, showing radiation therapy completion certificate)

4. SURVIVORSHIP
   Complete remission/cancer free; recurrence; a second cancer; and death.
"""

NARRATOR_PERSPECTIVE_INSTRUCTIONS = """
NARRATOR PERSPECTIVE - "NP"
[Choose ONE]

Definition: Narrator is the person telling the story. When coding, prioritize a perspective that is NOT the breast cancer organization.

1. BREAST CANCER SURVIVOR

2. BREAST CANCER SURVIVOR'S FAMILY OR FRIENDS

3. MIXED (i.e., survivor + family or friends)

4. JOURNALISTS/NEWS MEDIA

5. BREAST CANCER ORGANIZATION
"""

# Combined codebook for display in app
COMBINED_CODEBOOK = f"""
BREAST CANCER FACEBOOK NARRATIVE ANALYSIS CODEBOOK

{NARRATIVE_EVENTS_INSTRUCTIONS}

{'='*80}

{NARRATOR_PERSPECTIVE_INSTRUCTIONS}
"""

# Quick reference
NARRATIVE_EVENTS_CATEGORIES = {
    1: "Prevention",
    2: "Detection, diagnosis",
    3: "Treatment (receiving, effects, milestones)",
    4: "Survivorship (remission, recurrence, death)",
    5: "Fundraising, prosocial activities"
}

NARRATOR_PERSPECTIVE_CATEGORIES = {
    1: "Breast cancer survivor",
    2: "Survivor's family or friends",
    3: "Mixed (survivor + family/friends)",
    4: "Journalists/news media",
    5: "Breast cancer organization"
}
