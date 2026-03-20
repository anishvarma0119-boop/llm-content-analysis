"""
Breast Cancer Facebook Posts Dataset
Real data from nonprofit organizations with narrative events and narrator perspective annotations
"""
import json
from typing import Dict, List, Tuple

# Real dataset with actual breast cancer narratives
BREAST_CANCER_POSTS = [
    {
        "id": "post_001",
        "organization": "Susan G. Komen",
        "url": "https://www.facebook.com/SusanGKomen/posts/10164261942040157",
        "content": "I started chemotherapy on February 10, 2020…After that I will have 25 days of radiation. Reconstruction will begin six months after that. So, 2020 has not been the year I hoped it would be. My ordeal combined with the COVID-19 pandemic has been surreal. But through it all, I have had great support from my family and friends.- Darlene Langley, breast cancer survivor. We love your positive attitude! Show Darlene some love in comments 👇",
        "ground_truth_ne": [3, 4],
        "ground_truth_np": 1
    },
    {
        "id": "post_002",
        "organization": "Susan G. Komen",
        "url": "https://www.facebook.com/SusanGKomen/posts/10163260996165157",
        "content": "My name is Nikia. I was diagnosed with breast cancer at 16 years old in 1994 at a time when breast cancer treatment options were limited. Not only that – I was fighting for my life at a time when all of my friends' biggest concerns were which dress they'd wear to prom. As you can imagine, breast cancer rocked my world. I'd like to personally share more of my journey with you – will you please click this link so we can connect? 👉",
        "ground_truth_ne": [2, 3],
        "ground_truth_np": 1
    },
    {
        "id": "post_003",
        "organization": "Susan G. Komen",
        "url": "https://www.facebook.com/SusanGKomen/posts/10158092934480157",
        "content": "Four kids and metastatic breast cancer. Tabatha Ann's powerful story explains the realities of living with metastatic breast cancer while being a mom. It's not easy but she refuses to ever give up. Read on:",
        "ground_truth_ne": [4],
        "ground_truth_np": 5
    },
    {
        "id": "post_004",
        "organization": "Susan G. Komen",
        "url": "https://www.facebook.com/SusanGKomen/posts/10161016943465157",
        "content": "This is a picture of my best friend for the last 46 years, who has put his life on hold for a year to support me and stay by my side every day. That is what love is all about. – Kathy, breast cancer survivor. Yesterday marked Kathy's last day of treatment – join us in celebrating this incredible milestone with her! <3",
        "ground_truth_ne": [3, 4],
        "ground_truth_np": 1
    },
    {
        "id": "post_005",
        "organization": "Susan G. Komen",
        "url": "https://www.facebook.com/SusanGKomen/posts/10159543767925157",
        "content": "I was diagnosed with Stage 2A Invasive Ductal Carcinoma, at the age of 32, and since this day my life has completely changed. -Holly Gustafson Tell us your story.",
        "ground_truth_ne": [2],
        "ground_truth_np": 1
    },
    {
        "id": "post_006",
        "organization": "Susan G. Komen",
        "url": "https://www.facebook.com/SusanGKomen/posts/10157588557775157",
        "content": "Rest in peace to Jill Cohen, a powerful breast cancer advocate and friend, who passed away after 17 years of fighting breast cancer. Our hearts are with her family and friends. <3",
        "ground_truth_ne": [4],
        "ground_truth_np": 5
    },
    {
        "id": "post_007",
        "organization": "Breast Cancer Now",
        "url": "https://www.facebook.com/breastcancernow/posts/10156806808190306",
        "content": "I had a bilateral mastectomy and had decided I did not want a reconstruction. It took a lot of work to feel at peace with my decision. My breasts had fed both of my children and served me well, but now it was time to let them go. I feel proud to still be here and to have highlighted that beauty comes in different shapes and sizes. It is what is inside us that shines out. Today, I am enough. Boobless and all.",
        "ground_truth_ne": [3, 4],
        "ground_truth_np": 1
    },
    {
        "id": "post_008",
        "organization": "Breast Cancer Now",
        "url": "https://www.facebook.com/breastcancernow/posts/10158553032395306",
        "content": "It's cancer: two words you never think you're going to be told, let alone at the age of 25. You can imagine my confusion when the lump I found turned out to be trying to kill me. I was examined for all of two seconds. I still remember the exact words: You are very young. At 24, you are hormonal at this age, the scan isn't needed. It's normal. Normal. For 18 months I went around thinking that my lump was just normal. Fast forward to July 2020. I was in the shower and I noticed a puckering of my skin. I knew this wasn't normal. - Fran",
        "ground_truth_ne": [2],
        "ground_truth_np": 1
    },
    {
        "id": "post_009",
        "organization": "Breast Cancer Now",
        "url": "https://www.facebook.com/breastcancernow/posts/10158576355725306",
        "content": "As soon as my hair grew back and I looked like myself again, people assumed I'd moved on from breast cancer. They certainly had, and they didn't want to hear me mention it again. It seemed to them that I was fine now, I look good, and I should not look to the past. I've had comments that continuing to go on about cancer in your blogs is not healthy, and I really should move on. I go for check-ups every couple of months and I get scan anxiety. Until they tell me everything is clear I'm practically holding my breath fearing the worst. When I get the all clear I feel lightheaded and elated, but a couple of days later the thoughts come back again.",
        "ground_truth_ne": [4, 2],
        "ground_truth_np": 1
    },
    {
        "id": "post_010",
        "organization": "Breast Cancer Now",
        "url": "https://www.facebook.com/breastcancernow/posts/10158354349400306",
        "content": "My story starts in January 1979. I had undergone a biopsy, which was an operation in those days, and was due to get my results before returning home. All went well for the next 14 years, after which I became aware of a granular feeling in my other breast. This turned out to be another primary cancer which would require a mastectomy. 12 years later, I had a feeling of discomfort under my arm and found a large lump there the night before Christmas Eve. The next day I made an appointment to see the doctor immediately after Christmas and with all the family coming that afternoon did my best to forget about it and enjoy the festivities.",
        "ground_truth_ne": [2, 3, 4],
        "ground_truth_np": 1
    }
]

# Expanded dataset for multi-round training
EXTENDED_BREAST_CANCER_POSTS = [
    {
        "id": "post_011",
        "organization": "Breast Cancer Now",
        "url": "https://www.facebook.com/breastcancernow/posts/10158008547620306",
        "content": "Looking back, I was an emotional wreck, but being in work gave me something to focus on. I found it difficult to sit still and rest when I had my operations as I'm usually such an active person, but came to terms with the fact that I needed to do it in order to heal.",
        "ground_truth_ne": [3, 2],
        "ground_truth_np": 1
    },
    {
        "id": "post_012",
        "organization": "Breast Cancer Now",
        "url": "https://www.facebook.com/breastcancernow/posts/10155928881810306",
        "content": "Breast cancer wasn't on the cards. It wasn't part of my life plan. Unfortunately, breast cancer had other ideas.",
        "ground_truth_ne": [2],
        "ground_truth_np": 1
    },
    {
        "id": "post_013",
        "organization": "National Breast Cancer Foundation",
        "url": "https://www.facebook.com/NBCFAustralia/posts/10155752106019524",
        "content": "We would like to acknowledge Connie Johnson, of Love Your Sister, for her commitment to breast cancer research. Our thoughts are with her family and friends at this time.",
        "ground_truth_ne": [4],
        "ground_truth_np": 5
    },
    {
        "id": "post_014",
        "organization": "National Breast Cancer Foundation",
        "url": "https://www.facebook.com/NBCFAustralia/posts/10159402590769524",
        "content": "Zahriya's mum was diagnosed with breast cancer when she was only 25 years old. She sadly passed away a year later and at the time, Zahriya was only four years old. This year, Zahriya was inspired to shave her head in memory of her mum and to support much-needed research. No one should lose their mum to breast cancer.",
        "ground_truth_ne": [2, 4],
        "ground_truth_np": 2
    },
    {
        "id": "post_015",
        "organization": "National Breast Cancer Foundation",
        "url": "https://www.facebook.com/nationalbreastcancer/posts/10157848435948822",
        "content": "I'm 39 years old and I was diagnosed with Invasive Ductal Carcinoma in December. After I was diagnosed, everything seemed to move pretty quickly. I had a single left mastectomy in late January and, shortly after, I started undergoing chemotherapy. I now have 6 rounds left of chemo to complete. It's definitely a surreal time to be undergoing treatment.",
        "ground_truth_ne": [2, 3],
        "ground_truth_np": 1
    },
    {
        "id": "post_016",
        "organization": "National Breast Cancer Foundation",
        "url": "https://www.facebook.com/nationalbreastcancer/posts/10158093811403822",
        "content": "June 2 I found a lump on my right breast. The next day, I had a doctor appointment followed by mammogram and ultrasound. The next week, I did a biopsy and two days later I received a phone call while at work that confirmed I had breast cancer. I was diagnosed with metaplastic breast cancer (less than 1% of breast cancer patients have this) stage two and lymph nodes clear. I took a minute to cry with my head on my desk, then I stood up and told my boss I've got to fight.",
        "ground_truth_ne": [2, 3],
        "ground_truth_np": 1
    },
    {
        "id": "post_017",
        "organization": "National Breast Cancer Foundation",
        "url": "https://www.facebook.com/nationalbreastcancer/posts/10158206037213822",
        "content": "When I was going through breast cancer, I made a decision to not tell my family until after I had completed my treatments. One thing I learned during this time is to never shut your family out. It's always good to have supportive loved ones by your side when you are going through something life-changing.",
        "ground_truth_ne": [3],
        "ground_truth_np": 1
    },
    {
        "id": "post_018",
        "organization": "National Breast Cancer Foundation",
        "url": "https://www.facebook.com/nationalbreastcancer/posts/10155283971638822",
        "content": "This past March, Evelyn received the heartbreaking news that she had breast cancer. Reflecting on that experience, she said: I felt like my life was in jeopardy and after crying the entire day I convinced myself there wasn't anything else to do but fight hard. We admire her strength and resilience!",
        "ground_truth_ne": [2],
        "ground_truth_np": 1
    },
    {
        "id": "post_019",
        "organization": "A Future Without Breast Cancer - Canadian Cancer Society",
        "url": "https://www.facebook.com/CanadianBreastCancerCCS/posts/10153289259027633",
        "content": "Deanna King was a participant and wonderful supporter of the Canadian Breast Cancer Foundation CIBC Run for the Cure. We are very saddened by the news of her passing. Our thoughts are with her family and friends.",
        "ground_truth_ne": [4],
        "ground_truth_np": 5
    },
    {
        "id": "post_020",
        "organization": "A Future Without Breast Cancer - Canadian Cancer Society",
        "url": "https://www.facebook.com/CanadianBreastCancerCCS/posts/10154645957467633",
        "content": "I was diagnosed with breast cancer three weeks after my father's death in the spring of 2003. I had discovered lumps while taking my morning shower. A core biopsy would confirm not one, but two types of breast cancer in one breast. Surgery, chemotherapy and radiation would follow. My mother was a breast cancer survivor and I have written a cheque for the breast cancer cause every year since my mother was diagnosed, but I never thought that I'd be going through what she'd gone through 15 years earlier.",
        "ground_truth_ne": [2, 3],
        "ground_truth_np": 1
    }
]

# Additional posts for round 3
ADDITIONAL_BREAST_CANCER_POSTS = [
    {
        "id": "post_021",
        "organization": "Susan G. Komen",
        "url": "https://www.facebook.com/SusanGKomen/posts/10163338346885157",
        "content": "My name is Felicia Robinson and if you had told me that by the age of 50 I would have a breast cancer diagnosis, 4 rounds of chemotherapy, and a 22-year old daughter stepping up as my caregiver, I would not have believed you. Yet here I am. Susan G. Komen is only able to help women like Felicia if you donate and fundraise to fuel our mission.",
        "ground_truth_ne": [2, 3],
        "ground_truth_np": 1
    },
    {
        "id": "post_022",
        "organization": "Susan G. Komen",
        "url": "https://www.facebook.com/SusanGKomen/posts/10157485335025157",
        "content": "We are moved by Shannen Doherty opening up about the emotional journey she's been on while fighting breast cancer. Her real and raw images are nothing short of powerful!",
        "ground_truth_ne": [3],
        "ground_truth_np": 5
    },
    {
        "id": "post_023",
        "organization": "Susan G. Komen",
        "url": "https://www.facebook.com/SusanGKomen/posts/10164719978850157",
        "content": "A dimple, a mammogram, a traumatic biopsy, and a lot of lost sleep later, You have breast cancer, honey. You're about to go on a life-changing journey. Then came appointments I don't remember. My memories of those days are blurry like a rain-washed windshield. Surgeon, oncologists. So sick. An ache I can't explain. A pain so consuming, I had no idea where it was coming from. Somewhere in there came COVID and I locked myself tighter into the safety of my home.- Taddie Darsey.",
        "ground_truth_ne": [2, 3],
        "ground_truth_np": 1
    },
    {
        "id": "post_024",
        "organization": "Susan G. Komen",
        "url": "https://www.facebook.com/SusanGKomen/posts/10162759478700157",
        "content": "It's #unacceptable that Olivia Newton-John and so many others are living with metastatic breast cancer. Watch as she opens up about her reality in such a positive way on CBS Sunday Morning!",
        "ground_truth_ne": [3],
        "ground_truth_np": 5
    },
    {
        "id": "post_025",
        "organization": "Susan G. Komen",
        "url": "https://www.facebook.com/SusanGKomen/posts/10162697481810157",
        "content": "Nancy was diagnosed with breast cancer at 36 years old. She always maintained a healthy lifestyle and thought that was enough to make her untouchable. But she quickly realized that this #unacceptable disease has no barriers. Breast cancer does not discriminate. Do you know someone who was diagnosed?",
        "ground_truth_ne": [2, 1],
        "ground_truth_np": 5
    },
    {
        "id": "post_026",
        "organization": "Susan G. Komen",
        "url": "https://www.facebook.com/SusanGKomen/posts/10161161865105157",
        "content": "When you are first diagnosed with breast cancer, your brain starts thinking all kinds of thoughts. It's like you enter into another dimension for a moment and nothing makes sense. – Cindy Lawler, breast cancer survivor. Share with us what went through your mind when you were first diagnosed.",
        "ground_truth_ne": [2],
        "ground_truth_np": 1
    },
    {
        "id": "post_027",
        "organization": "Breast Cancer Now",
        "url": "https://www.facebook.com/breastcancernow/posts/10157738954840306",
        "content": "As soon as my hair grew back and I looked like myself again, people assumed I'd moved on from breast cancer. They certainly had, and they didn't want to hear me mention it again. Four years on from her diagnosis, Susan reflects on how difficult moving on from breast cancer treatment truly is.",
        "ground_truth_ne": [4, 2, 3],
        "ground_truth_np": 1
    },
    {
        "id": "post_028",
        "organization": "Breast Cancer Now",
        "url": "https://www.facebook.com/breastcancernow/posts/10156218125205306",
        "content": "Almost five years after Jo finished treatment for primary breast cancer, she found out she had a secondary diagnosis. Her beautiful poem explores how she felt, and how she has come to terms with an incurable disease.",
        "ground_truth_ne": [3, 4],
        "ground_truth_np": 5
    },
    {
        "id": "post_029",
        "organization": "Breast Cancer Now",
        "url": "https://www.facebook.com/breastcancernow/posts/10157887271220306",
        "content": "Everyone at Breast Cancer Now is devastated to learn that our friend and colleague, Tracey Williams, has passed away peacefully from secondary breast cancer. Tracey was so passionate about our charity and the services we offer. Her passion, tenacity and commitment to supporting anyone affected by breast cancer was felt by anyone who ever met or worked with her.",
        "ground_truth_ne": [4, 2, 3],
        "ground_truth_np": 5
    },
    {
        "id": "post_030",
        "organization": "Breast Cancer Now",
        "url": "https://www.facebook.com/breastcancernow/posts/10155271057885306",
        "content": "Until you reach that point, you don't realise the mental affect that a mastectomy can have on you. I was used to wearing lovely underwear, so after looking at the choice of bras available for post-op, I was devastated that they all resembled something my grandmother would wear. Read about finding beautiful mastectomy bras on BECCA, our free app with hints and tips for women moving forward after breast cancer.",
        "ground_truth_ne": [3],
        "ground_truth_np": 1
    }
]


# Narrative Events Codebook
NE_CODEBOOK = {
    1: "Prevention",
    2: "Detection, diagnosis",
    3: "Treatment (including receiving treatment, treatment effects, and treatment milestones)",
    4: "Survivorship (complete remission/cancer free, recurrence, second cancer, or death)",
    5: "Fundraising, prosocial or philanthropic activities"
}

# Narrator Perspective Codebook
NP_CODEBOOK = {
    1: "Breast cancer survivor",
    2: "Breast cancer survivor's family or friends",
    3: "Mixed (survivor + family or friends)",
    4: "Journalists/news media",
    5: "Breast cancer organization"
}


def get_texts_for_round(round_number: int) -> List[Tuple[str, str]]:
    """
    Get texts for a specific training round.
    
    Args:
        round_number: Which round (1, 2, or 3)
        
    Returns:
        List of (text_id, text_content) tuples
    """
    if round_number == 1:
        posts = BREAST_CANCER_POSTS
    elif round_number == 2:
        posts = EXTENDED_BREAST_CANCER_POSTS
    elif round_number == 3:
        posts = ADDITIONAL_BREAST_CANCER_POSTS
    else:
        raise ValueError(f"Invalid round number: {round_number}")
    
    return [(p["id"], p["content"]) for p in posts]


def get_ground_truth_ne(round_number: int) -> Dict[str, list]:
    """Get ground truth for Narrative Events for a round."""
    if round_number == 1:
        posts = BREAST_CANCER_POSTS
    elif round_number == 2:
        posts = EXTENDED_BREAST_CANCER_POSTS
    elif round_number == 3:
        posts = ADDITIONAL_BREAST_CANCER_POSTS
    else:
        raise ValueError(f"Invalid round number: {round_number}")
    
    return {p["id"]: p["ground_truth_ne"] for p in posts}


def get_ground_truth_np(round_number: int) -> Dict[str, int]:
    """Get ground truth for Narrator Perspective for a round."""
    if round_number == 1:
        posts = BREAST_CANCER_POSTS
    elif round_number == 2:
        posts = EXTENDED_BREAST_CANCER_POSTS
    elif round_number == 3:
        posts = ADDITIONAL_BREAST_CANCER_POSTS
    else:
        raise ValueError(f"Invalid round number: {round_number}")
    
    return {p["id"]: p["ground_truth_np"] for p in posts}


def export_sample_data(filepath: str):
    """Export sample data to JSON file."""
    data = {
        "round_1": {
            "posts": BREAST_CANCER_POSTS,
            "count": len(BREAST_CANCER_POSTS)
        },
        "round_2": {
            "posts": EXTENDED_BREAST_CANCER_POSTS,
            "count": len(EXTENDED_BREAST_CANCER_POSTS)
        },
        "round_3": {
            "posts": ADDITIONAL_BREAST_CANCER_POSTS,
            "count": len(ADDITIONAL_BREAST_CANCER_POSTS)
        },
        "codebook_ne": NE_CODEBOOK,
        "codebook_np": NP_CODEBOOK
    }
    
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)
