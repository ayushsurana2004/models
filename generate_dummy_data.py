import pandas as pd

good_scores = {"subject": 18, "complaint": 22, "diagnosis": 22, "repair": 18}
partial_scores = {"subject": 12, "complaint": 15, "diagnosis": 15, "repair": 12}
poor_scores = {"subject": 5, "complaint": 5, "diagnosis": 5, "repair": 5}

texts = {
    "good": {
        "subject": "Very detailed description of the subject", 
        "complaint": "Extremely detailed customer complaint regarding the equipment failure", 
        "diagnosis": "Comprehensive diagnosis, tested multiple components and found root cause", 
        "repair": "Full repair, replaced damaged components, and verified functionality"
    },
    "partial": {
        "subject": "Equipment failure reported", 
        "complaint": "Customer said the machine stopped working suddenly", 
        "diagnosis": "Checked basic things and found issue", 
        "repair": "Replaced part and tested"
    },
    "poor": {
        "subject": "broken", 
        "complaint": "does not work", 
        "diagnosis": "bad board", 
        "repair": "fixed it"
    }
}

data = []
# Ensure we have at least 5 samples of each class (good, partial, poor) for training.
for label in ["good", "partial", "poor"]:
    for i in range(10): # 10 samples per class = 30 samples total
        row = {
            "text_subject": f"{texts[label]['subject']} {i}",
            "score_subject": good_scores["subject"] if label=="good" else partial_scores["subject"] if label=="partial" else poor_scores["subject"],
            
            "text_complaint": f"{texts[label]['complaint']} {i}",
            "score_complaint": good_scores["complaint"] if label=="good" else partial_scores["complaint"] if label=="partial" else poor_scores["complaint"],
            
            "text_diagnosis": f"{texts[label]['diagnosis']} {i}",
            "score_diagnosis": good_scores["diagnosis"] if label=="good" else partial_scores["diagnosis"] if label=="partial" else poor_scores["diagnosis"],
            
            "text_repair": f"{texts[label]['repair']} {i}",
            "score_repair": good_scores["repair"] if label=="good" else partial_scores["repair"] if label=="partial" else poor_scores["repair"]
        }
        data.append(row)

df = pd.DataFrame(data)
df.to_excel("labeled_ftir.xlsx", index=False)
print(f"Successfully generated labeled_ftir.xlsx with {len(df)} rows.")
