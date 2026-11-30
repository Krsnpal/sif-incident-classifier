"""
Preprocessing for SIF Incident-Report Classification (OSHA Severe Injury Reports 2015-2025).

Problem: every row in the raw file is already a *severe* injury (hospitalization / amputation /
loss of eye), so Hospitalized/Amputation/Loss of Eye cannot be used as a 0/1 label by themselves.
Fix: define SIF = life-altering / life-threatening outcome, vs. "other severe injury".

Run:  python preprocess_sif.py <raw_csv> <out_dir>
"""
import re, sys, os
import pandas as pd
from sklearn.model_selection import train_test_split

RAW = sys.argv[1] if len(sys.argv) > 1 else "January2015toDecember2025.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "."
SEED = 42

df = pd.read_csv(RAW, encoding="utf-8", low_memory=False)
n_raw = len(df)

# ---------- 1. basic cleaning ----------
df = df.rename(columns={"Final Narrative": "narrative_raw"})
df["narrative_raw"] = df["narrative_raw"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
df = df[df["narrative_raw"].str.len() >= 30]                       # drop empty / meaningless
df = df.drop_duplicates(subset="ID")
df = df.drop_duplicates(subset="narrative_raw")                    # exact duplicate narratives
for c in ["Hospitalized", "Amputation", "Loss of Eye"]:
    df[c] = df[c].fillna(0)
df["year"] = pd.to_datetime(df["EventDate"], errors="coerce").dt.year
for c in ["NatureTitle", "Part of Body Title", "EventTitle"]:      # two OIICS versions -> stray spaces
    df[c] = df[c].fillna("").str.strip()

# ---------- 2. SIF label (from STRUCTURED fields only, never from narrative) ----------
LIFE_THREAT = re.compile(
    r"intracranial|skull|brain|spinal cord|internal organs|internal injur|crushing|"
    r"third or fourth degree|third degree or higher|electrocution|electrical burns|"
    r"poison.*asphyxia|asphyxia|gunshot|multiple severe|multiple traumatic|"
    r"heat stroke|enucleation", re.I)

def sif_reason(r):
    if r["Loss of Eye"] >= 1:                       return "loss_of_eye"
    if r["Amputation"] >= 1:                        return "amputation"
    if LIFE_THREAT.search(r["NatureTitle"]) or \
       re.search(r"brain|spinal cord", r["Part of Body Title"], re.I):
        return "life_threatening_injury"
    return "other_severe_injury"

df["label_reason"] = df.apply(sif_reason, axis=1)
df["label"] = (df["label_reason"] != "other_severe_injury").astype(int)

# ---------- 3. narrative cleaning + leakage masking ----------
# Words that describe the OUTCOME used to build the label would let the model "read the answer".
LEAK = re.compile(
    r"amputat\w*|sever(ed|ing|ance)\b|enucleat\w*|avuls\w*|lost (his|her|the|their|an?) \w*\s?(eye|vision|sight)\w*|"
    r"loss of (an |the )?(eye|vision|sight)|fractur\w*|broke\w*|skull|intracranial|hemorrhag\w*|brain|"
    r"concuss\w*|spinal cord|paraly\w*|electrocut\w*|asphyxia\w*|died|death|fatal\w*|deceased|"
    r"3rd degree|third degree|crush\w*", re.I)

def clean(t):
    t = t.lower()
    t = re.sub(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b", " ", t)              # dates
    t = re.sub(r"\b\d+(\.\d+)?\b", " <num> ", t)                    # numbers
    t = re.sub(r"[^a-z<>\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()

df["narrative_clean"] = df["narrative_raw"].apply(clean)                          # with outcome words
df["narrative_masked"] = df["narrative_raw"].apply(lambda t: clean(LEAK.sub(" ", t)))  # leakage-free (use this!)
df = df[df["narrative_masked"].str.len() >= 20]

# ---------- 4. helper columns for the dashboard ----------
def incident_type(e):
    e = e.lower()
    if "fall" in e:                                    return "Fall"
    if "caught" in e or "compressed" in e:             return "Caught-in/between"
    if "struck by" in e or "struck against" in e:      return "Struck-by/against"
    if "electr" in e:                                  return "Electrical"
    if "heat" in e or "temperature" in e:              return "Heat/temperature"
    if "vehicle" in e or "transport" in e or "highway" in e: return "Vehicle/transport"
    if "chemical" in e or "harmful substance" in e:    return "Chemical exposure"
    if "violence" in e or "assault" in e:              return "Violence"
    if "overexertion" in e or "bodily reaction" in e:  return "Overexertion"
    return "Other"
df["incident_type"] = df["EventTitle"].apply(incident_type)
df["industry_naics2"] = df["Primary NAICS"].astype(str).str[:2]

# ---------- 5. stratified 70/15/15 split ----------
train, tmp = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=SEED)
val, test = train_test_split(tmp, test_size=0.50, stratify=tmp["label"], random_state=SEED)
df.loc[train.index, "split"] = "train"; df.loc[val.index, "split"] = "val"; df.loc[test.index, "split"] = "test"

keep = ["ID", "EventDate", "year", "State", "industry_naics2", "incident_type", "EventTitle", "NatureTitle",
        "Part of Body Title", "Hospitalized", "Amputation", "Loss of Eye", "label", "label_reason",
        "narrative_raw", "narrative_clean", "narrative_masked", "split"]
os.makedirs(OUT, exist_ok=True)
df[keep].to_csv(f"{OUT}/sif_cleaned.csv", index=False)

print(f"raw rows: {n_raw}  ->  cleaned rows: {len(df)}")
print(df["label"].value_counts().rename({0: "non-SIF", 1: "SIF"}))
print(df["label_reason"].value_counts())
print(df.groupby("split")["label"].agg(["count", "mean"]))
