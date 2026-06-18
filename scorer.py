"""
FTIR Quality Scoring Engine
============================
Fully local. No LLM. No internet at runtime.
Uses: spaCy (en_core_web_sm), NLTK, sklearn, pandas, re

Scoring Parameters (MSIL):
  Subject              : 20 pts
  Customer Complaint   : 25 pts
  Distributor Diagnosis: 25 pts
  Vehicle Repair Status: 20 pts
  Attachments          : 10 pts
  TOTAL                : 100 pts

Grades:
  A : >= 85
  B : 60 - 84
  C : < 60
"""

import re
import math
import spacy
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk import pos_tag

# ── Download NLTK data (first run only, no login needed) ──────────────────────
for pkg in ['punkt', 'averaged_perceptron_tagger', 'stopwords', 'punkt_tab']:
    try:
        nltk.data.find(f'tokenizers/{pkg}')
    except LookupError:
        nltk.download(pkg, quiet=True)

try:
    STOP_WORDS = set(stopwords.words('english'))
except Exception:
    STOP_WORDS = set()

# ── Load spaCy model (install: python -m spacy download en_core_web_sm) ───────
try:
    NLP = spacy.load('en_core_web_sm')
except OSError:
    raise SystemExit(
        "[ERROR] spaCy model not found.\n"
        "Run: python -m spacy download en_core_web_sm"
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  DOMAIN VOCABULARY
# ═══════════════════════════════════════════════════════════════════════════════

DEFECT_WORDS = [
    "noise","vibration","rattle","shake","squeak","leak","smoke","overheating",
    "stall","no start","hard start","misfire","pull","drift","shimmy","failure",
    "broken","crack","worn","seized","stuck","loose","play","slack","cut off",
    "hesitation","surge","jerky","rough","burning smell","oil consumption",
    "no crank","backfire","misfiring","knocking","tapping","grinding","hissing",
    "rattling","clunking","whining","squealing","dripping","seeping","melting",
    "dead","intermittent","slow","weak","loss of power","not working","not cooling",
    "not heating","not charging","not starting","not engaging","not disengaging",
]

PART_WORDS = [
    "engine","gearbox","transmission","clutch","brake","suspension","steering",
    "wiring","harness","sensor","pump","motor","ecu","abs","ac","alternator",
    "battery","radiator","tyre","wheel","door","window","seat","instrument",
    "cluster","injector","throttle","catalytic","exhaust","compressor","axle",
    "bearing","caliper","rotor","maf sensor","oxygen sensor","fuel pump",
    "water pump","power steering","rack","pinion","tie rod","cv joint",
    "shock absorber","strut","coil spring","leaf spring","differential",
    "propeller shaft","drive shaft","transfer case","timing belt","timing chain",
    "camshaft","crankshaft","piston","cylinder","head gasket","valve","turbo",
    "intercooler","dpf","egr","throttle body","idle air control","coolant sensor",
    "crank sensor","cam sensor","knock sensor","tps","map sensor","iac","iac valve",
    "fuel rail","fuel regulator","fuel filter","air filter","oil filter","belt",
    "pulley","tensioner","idler","starter","solenoid","relay","fuse","switch",
    "lamp","bulb","horn","wiper","washer","mirror","lock","handle","hinge",
    "hood","bonnet","trunk","boot","bumper","fender","mudguard","panel",
]

CONDITION_WORDS = [
    "while driving","at idle","on acceleration","during braking","at startup",
    "cold start","hot condition","highway","city","rain","after service",
    "intermittent","always","occasionally","at high speed","low speed",
    "gear change","uphill","downhill","hard acceleration","sudden braking",
    "left turn","right turn","speed bump","rough road","smooth road",
    "first time","every time","sometimes","after 10 minutes","after warm up",
    "morning","night","summer","winter","loaded","empty","full tank",
    "low fuel","long drive","short drive","after wash","after rain",
]

LOCATION_WORDS = [
    "highway","city","village","road","slope","parking","traffic","service",
    "home","office","while driving","front","rear","left","right","under",
    "above","inside","outside","dashboard","engine bay","boot","under hood",
]

DIAGNOSIS_ACTION_VERBS = [
    "check","inspect","test","measure","scan","verify","observe","listen",
    "smell","road test","confirm","diagnose","analyse","analyze","examine",
    "monitor","record","compare","evaluate","connect","disconnect","remove",
    "replace","clean","adjust","reset","clear","read","log","capture",
    "perform","carry out","conduct","run","execute",
]

FINDING_WORDS = [
    "found","confirmed","observed","detected","result","measured","reading",
    "normal","abnormal","faulty","ok","no fault","dtc","code","error","fault",
    "noted","identified","determined","revealed","showed","indicated","proved",
    "verified","established","concluded","diagnosed","traced","isolated",
]

TOOL_WORDS = [
    "sdt","scan tool","multimeter","oscilloscope","pressure gauge","dial gauge",
    "torque wrench","road test","test drive","diagnostic tool","obd","scanner",
    "diagnostic scanner","data logger","smoke machine","leak detector","feeler gauge",
]

REPAIR_VERBS = [
    "replaced","repaired","adjusted","cleaned","tightened","calibrated",
    "updated","flashed","programmed","lubricated","topped up","bled","reset",
    "realigned","overhauled","reconditioned","welded","sealed","removed",
    "installed","fitted","reconnected","re-soldered","patched","re-gassed",
    "recharged","refilled","restarted","re-programmed","re-calibrated",
    "re-aligned","re-balanced","re-torqued","re-checked","re-inspected",
]

NOT_REPAIRED_PHRASES = [
    "not repaired","pending","under observation","awaiting parts",
    "customer refused","no fault found","part not available",
    "to be re-inspected","deferred","cannot reproduce","intermittent fault",
    "no defect found","ndf","cannot duplicate","cdl","to be followed up",
]


# ═══════════════════════════════════════════════════════════════════════════════
#  HELPER UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

def clean(text: str) -> str:
    """Lowercase, strip extra spaces."""
    if not text:
        return ""
    return re.sub(r'\s+', ' ', str(text).lower().strip())


def word_count(text: str) -> int:
    tokens = word_tokenize(clean(text))
    return len([t for t in tokens if t.isalpha()])


def info_density(text: str) -> float:
    """Ratio of content words to total words. Higher = more informative."""
    tokens = word_tokenize(clean(text))
    alpha = [t for t in tokens if t.isalpha()]
    content = [t for t in alpha if t not in STOP_WORDS]
    return len(content) / max(len(alpha), 1)


def keyword_hits(text: str, wordlist: list) -> list:
    t = clean(text)
    return [w for w in wordlist if w in t]


def has_pos(doc, pos: str) -> bool:
    return any(t.pos_ == pos for t in doc)


def get_pos_tokens(doc, pos: str) -> list:
    return [t.text for t in doc if t.pos_ == pos and not t.is_stop]


# ═══════════════════════════════════════════════════════════════════════════════
#  PARAMETER 1: SUBJECT  (max 20 pts)
# ═══════════════════════════════════════════════════════════════════════════════

def score_subject(text: str) -> dict:
    """
    Checks:
      1. Word count / length              (0-4 pts)
      2. Defect description keyword       (0-6 pts) + spaCy VERB fallback
      3. Part name keyword                (0-6 pts) + spaCy NOUN fallback
      4. Condition of occurrence keyword  (0-4 pts) + spaCy PREP fallback
    """
    result = {"score": 0, "max": 20, "breakdown": [], "keywords_found": [], "keywords_missing": []}
    t = clean(text)

    if not t or len(t) < 3:
        result["breakdown"].append(("Empty or too short", 0))
        result["keywords_missing"] = ["defect description", "part name", "condition of occurrence"]
        return result

    doc = NLP(t)
    wc = word_count(t)

    # ── Check 1: Word count ───────────────────────────────────────────────────
    if wc >= 8:
        pts = 4
    elif wc >= 5:
        pts = 2
    elif wc >= 3:
        pts = 1
    else:
        pts = 0
    result["score"] += pts
    result["breakdown"].append((f"Word count ({wc} words)", pts))

    # ── Check 2: Defect description ───────────────────────────────────────────
    defect_hit = keyword_hits(t, DEFECT_WORDS)
    if defect_hit:
        result["score"] += 6
        result["breakdown"].append((f"Defect: '{defect_hit[0]}'", 6))
        result["keywords_found"].append(defect_hit[0])
    else:
        verbs = get_pos_tokens(doc, "VERB")
        if verbs:
            result["score"] += 3
            result["breakdown"].append((f"Action verb (partial): '{verbs[0]}'", 3))
        else:
            result["breakdown"].append(("No defect description found", 0))
            result["keywords_missing"].append("defect description")

    # ── Check 3: Part name ────────────────────────────────────────────────────
    part_hit = keyword_hits(t, PART_WORDS)
    if part_hit:
        result["score"] += 6
        result["breakdown"].append((f"Part: '{part_hit[0]}'", 6))
        result["keywords_found"].append(part_hit[0])
    else:
        nouns = get_pos_tokens(doc, "NOUN")
        if nouns:
            result["score"] += 2
            result["breakdown"].append((f"Generic noun (partial): '{nouns[0]}'", 2))
        else:
            result["breakdown"].append(("No part name found", 0))
            result["keywords_missing"].append("part name")

    # ── Check 4: Condition of occurrence ─────────────────────────────────────
    cond_hit = keyword_hits(t, CONDITION_WORDS)
    if cond_hit:
        result["score"] += 4
        result["breakdown"].append((f"Condition: '{cond_hit[0]}'", 4))
        result["keywords_found"].append(cond_hit[0])
    else:
        preps = [tok.text for tok in doc if tok.dep_ in ("prep", "advmod") and not tok.is_stop]
        if preps:
            result["score"] += 2
            result["breakdown"].append((f"Prepositional phrase (partial): '{preps[0]}'", 2))
        else:
            result["breakdown"].append(("No condition of occurrence found", 0))
            result["keywords_missing"].append("condition of occurrence")

    result["score"] = min(result["score"], 20)
    return result


# ═══════════════════════════════════════════════════════════════════════════════
#  PARAMETER 2: CUSTOMER COMPLAINT  (max 25 pts)
# ═══════════════════════════════════════════════════════════════════════════════

CUSTOMER_VOICE_PATTERNS = [
    r'\b(customer|owner|driver|client|user)\b.{0,30}(said|reported|complaint|complain|told|mentioned|stated)',
    r'\b(i|my|we|our)\b',
    r'"[^"]{3,}"',
    r"'[^']{3,}'",
]

OCCURRENCE_PATTERNS = [
    r'\b(while|during|at|on|after|before|when|whenever)\b.{1,40}(drive|driving|brake|braking|accelerat|start|idle|park|turn|corner|reverse)',
    r'\b(always|sometimes|intermittent|every time|first time|occasionally|randomly|frequently)\b',
    r'\b(speed|rpm|gear|kmph|kph|mph)\b',
]

def score_complaint(text: str) -> dict:
    """
    Checks:
      1. Length + information density      (0-8 pts)
      2. Customer voice / direct speech    (0-7 pts)
      3. Incident location                 (0-5 pts)
      4. Occurrence condition (POS + regex)(0-5 pts)
    """
    result = {"score": 0, "max": 25, "breakdown": [], "keywords_found": [], "keywords_missing": []}
    t = clean(text)

    if not t or len(t) < 5:
        result["breakdown"].append(("Empty or too short", 0))
        result["keywords_missing"] = ["customer voice", "incident location", "occurrence condition"]
        return result

    doc = NLP(t)
    wc = word_count(t)
    density = info_density(t)

    # ── Check 1: Length + density ─────────────────────────────────────────────
    if wc >= 20 and density >= 0.45:
        pts = 8
    elif wc >= 12 and density >= 0.35:
        pts = 6
    elif wc >= 8:
        pts = 4
    elif wc >= 4:
        pts = 2
    else:
        pts = 0
    result["score"] += pts
    result["breakdown"].append((f"Detail level (wc={wc}, density={density:.2f})", pts))

    # ── Check 2: Customer voice ───────────────────────────────────────────────
    voice_found = any(re.search(p, t) for p in CUSTOMER_VOICE_PATTERNS)
    if voice_found:
        result["score"] += 7
        result["breakdown"].append(("Customer voice / direct speech detected", 7))
        result["keywords_found"].append("customer voice")
    else:
        result["breakdown"].append(("No customer voice indicator", 0))
        result["keywords_missing"].append("customer voice")

    # ── Check 3: Incident location ────────────────────────────────────────────
    loc_hit = keyword_hits(t, LOCATION_WORDS)
    if loc_hit:
        result["score"] += 5
        result["breakdown"].append((f"Location: '{loc_hit[0]}'", 5))
        result["keywords_found"].append(loc_hit[0])
    else:
        # spaCy GPE / LOC entities
        locs = [ent.text for ent in doc.ents if ent.label_ in ("GPE", "LOC", "FAC")]
        if locs:
            result["score"] += 3
            result["breakdown"].append((f"Location entity (partial): '{locs[0]}'", 3))
        else:
            result["breakdown"].append(("No incident location found", 0))
            result["keywords_missing"].append("incident location")

    # ── Check 4: Occurrence condition ─────────────────────────────────────────
    cond_hit = any(re.search(p, t) for p in OCCURRENCE_PATTERNS)
    cond_kw = keyword_hits(t, CONDITION_WORDS)
    if cond_hit or cond_kw:
        result["score"] += 5
        label = cond_kw[0] if cond_kw else "condition pattern"
        result["breakdown"].append((f"Occurrence condition: '{label}'", 5))
        result["keywords_found"].append(label)
    else:
        result["breakdown"].append(("No occurrence condition found", 0))
        result["keywords_missing"].append("occurrence condition")

    result["score"] = min(result["score"], 25)
    return result


# ═══════════════════════════════════════════════════════════════════════════════
#  PARAMETER 3: DISTRIBUTOR DIAGNOSIS  (max 25 pts)
# ═══════════════════════════════════════════════════════════════════════════════

def score_diagnosis(checked_content: str, checked_result: str) -> dict:
    """
    Checks:
      1. Both fields filled               (0-5 pts)
      2. Diagnosis action verbs (steps)   (0-8 pts)
      3. Findings documented              (0-7 pts)
      4. Tool usage mentioned             (0-5 pts)
    """
    result = {"score": 0, "max": 25, "breakdown": [], "keywords_found": [], "keywords_missing": []}
    cc = clean(checked_content)
    cr = clean(checked_result)
    combined = (cc + " " + cr).strip()

    if not combined or len(combined) < 5:
        result["breakdown"].append(("Both checked content and result empty", 0))
        result["keywords_missing"] = ["diagnosis steps", "findings", "diagnostic tool"]
        return result

    # ── Check 1: Both fields filled ───────────────────────────────────────────
    pts = 0
    if cc and len(cc) > 5:
        pts += 3
        result["breakdown"].append(("Checked content filled", 3))
    else:
        result["keywords_missing"].append("checked content")
    if cr and len(cr) > 5:
        pts += 2
        result["breakdown"].append(("Checked result filled", 2))
    else:
        result["keywords_missing"].append("checked result")
    result["score"] += pts

    # ── Check 2: Action verbs (procedural steps) ──────────────────────────────
    action_hits = keyword_hits(combined, DIAGNOSIS_ACTION_VERBS)
    # Also use spaCy VERB lemmas as fallback
    doc = NLP(combined)
    spacy_verbs = [t.lemma_ for t in doc if t.pos_ == "VERB" and not t.is_stop]

    if len(action_hits) >= 3:
        pts = 8
    elif len(action_hits) == 2:
        pts = 6
    elif len(action_hits) == 1:
        pts = 4
    elif len(spacy_verbs) >= 2:
        pts = 2  # partial — verbs found but not domain-specific
    else:
        pts = 0

    result["score"] += pts
    if action_hits:
        result["breakdown"].append((f"Diagnosis steps: {', '.join(action_hits[:3])}", pts))
        result["keywords_found"].extend(action_hits[:3])
    elif spacy_verbs:
        result["breakdown"].append((f"Generic verbs (partial): {', '.join(spacy_verbs[:2])}", pts))
    else:
        result["breakdown"].append(("No diagnosis action verbs found", 0))
        result["keywords_missing"].append("diagnosis steps")

    # ── Check 3: Findings documented ─────────────────────────────────────────
    finding_hits = keyword_hits(combined, FINDING_WORDS)
    if len(finding_hits) >= 2:
        pts = 7
    elif len(finding_hits) == 1:
        pts = 4
    else:
        pts = 0
    result["score"] += pts
    if finding_hits:
        result["breakdown"].append((f"Findings: '{finding_hits[0]}'", pts))
        result["keywords_found"].append(finding_hits[0])
    else:
        result["breakdown"].append(("No finding keywords found", 0))
        result["keywords_missing"].append("findings documented")

    # ── Check 4: Tool usage ───────────────────────────────────────────────────
    tool_hits = keyword_hits(combined, TOOL_WORDS)
    if tool_hits:
        result["score"] += 5
        result["breakdown"].append((f"Tool: '{tool_hits[0]}'", 5))
        result["keywords_found"].append(tool_hits[0])
    else:
        result["breakdown"].append(("No diagnostic tool mentioned", 0))
        result["keywords_missing"].append("diagnostic tool")

    result["score"] = min(result["score"], 25)
    return result


# ═══════════════════════════════════════════════════════════════════════════════
#  PARAMETER 4: VEHICLE REPAIR STATUS  (max 20 pts)
# ═══════════════════════════════════════════════════════════════════════════════

def score_repair(repair_status: str, repair_contents: str, problem_solved: str) -> dict:
    """
    Checks:
      1. Repair status field filled + meaningful  (0-5 pts)
      2. Repair action verbs in contents          (0-8 pts)
      3. Word count in repair contents            (0-4 pts)
      4. Problem solved field                     (0-3 pts)
    """
    result = {"score": 0, "max": 20, "breakdown": [], "keywords_found": [], "keywords_missing": []}
    rs = clean(repair_status)
    rc = clean(repair_contents)
    ps = clean(problem_solved)

    # ── Check 1: Repair status field ──────────────────────────────────────────
    repaired_words = ['repaired', 'fixed', 'completed', 'done', 'resolved', 'ok', 'rectified']
    if any(w in rs for w in repaired_words):
        result["score"] += 5
        result["breakdown"].append((f"Status: Repaired ('{rs}')", 5))
        result["keywords_found"].append(rs)
    elif any(p in rs for p in NOT_REPAIRED_PHRASES):
        result["score"] += 4
        result["breakdown"].append((f"Status: Not repaired with reason ('{rs}')", 4))
        result["keywords_found"].append(rs)
    elif rs and len(rs) > 2:
        result["score"] += 2
        result["breakdown"].append((f"Status filled but vague ('{rs}')", 2))
    else:
        result["breakdown"].append(("Repair status not filled", 0))
        result["keywords_missing"].append("repair status")

    # ── Check 2: Repair action verbs ──────────────────────────────────────────
    verb_hits = keyword_hits(rc, REPAIR_VERBS)
    nr_hits = [p for p in NOT_REPAIRED_PHRASES if p in rc]

    if len(verb_hits) >= 2:
        pts = 8
        label = f"Repair actions: {', '.join(verb_hits[:2])}"
    elif len(verb_hits) == 1:
        pts = 5
        label = f"Repair action: '{verb_hits[0]}'"
    elif nr_hits:
        pts = 5
        label = f"Non-repair reason: '{nr_hits[0]}'"
    elif rc and len(rc) > 10:
        pts = 2
        label = "Contents filled but no clear action verb"
    else:
        pts = 0
        label = "Repair contents empty or too vague"

    result["score"] += pts
    result["breakdown"].append((label, pts))
    if verb_hits:
        result["keywords_found"].extend(verb_hits[:2])
    elif not rc or len(rc) <= 10:
        result["keywords_missing"].append("repair action")

    # ── Check 3: Repair contents word count ───────────────────────────────────
    wc = word_count(rc)
    if wc >= 12:
        pts = 4
    elif wc >= 6:
        pts = 2
    elif wc >= 3:
        pts = 1
    else:
        pts = 0
    result["score"] += pts
    result["breakdown"].append((f"Repair detail length ({wc} words)", pts))

    # ── Check 4: Problem solved ───────────────────────────────────────────────
    if any(w in ps for w in ['yes', 'resolved', 'solved', 'confirmed', 'ok', 'rectified']):
        result["score"] += 3
        result["breakdown"].append(("Problem confirmed solved", 3))
        result["keywords_found"].append("problem solved: yes")
    elif any(w in ps for w in ['no', 'partial', 'pending', 'observation', 'monitoring']):
        result["score"] += 1
        result["breakdown"].append(("Problem status acknowledged", 1))
    elif ps:
        result["score"] += 1
        result["breakdown"].append((f"Problem solved field filled: '{ps}'", 1))
    else:
        result["breakdown"].append(("Problem solved field empty", 0))
        result["keywords_missing"].append("problem solved status")

    result["score"] = min(result["score"], 20)
    return result


# ═══════════════════════════════════════════════════════════════════════════════
#  PARAMETER 5: ATTACHMENTS  (max 10 pts)
# ═══════════════════════════════════════════════════════════════════════════════

def score_attachments(text: str) -> dict:
    """
    Rule-based only. Checks for photo, video, SDT, audio.
    """
    result = {"score": 0, "max": 10, "breakdown": [], "keywords_found": [], "keywords_missing": []}
    t = clean(text)

    has_photo = bool(re.search(r'photo|image|picture|jpg|jpeg|png|photograph', t))
    has_video = bool(re.search(r'video|mp4|mov|avi|clip|footage|recording', t))
    has_sdt   = bool(re.search(r'sdt|snapshot|scan|diagnostic report|obd report', t))
    has_audio = bool(re.search(r'audio|sound recording|voice|wav|mp3', t))
    has_yes   = bool(re.search(r'\byes\b|attached|provided|available|\d+\s*(file|attachment|photo|image)', t))

    if has_photo:
        result["score"] += 4
        result["breakdown"].append(("Photos attached", 4))
        result["keywords_found"].append("photos")
    else:
        result["keywords_missing"].append("photographs")

    if has_video:
        result["score"] += 3
        result["breakdown"].append(("Video attached", 3))
        result["keywords_found"].append("video")
    else:
        result["keywords_missing"].append("video")

    if has_sdt:
        result["score"] += 2
        result["breakdown"].append(("SDT / scan snapshot attached", 2))
        result["keywords_found"].append("SDT snapshot")
    else:
        result["keywords_missing"].append("SDT snapshot")

    if has_audio:
        result["score"] += 1
        result["breakdown"].append(("Audio recording attached", 1))
        result["keywords_found"].append("audio")

    if has_yes and not any([has_photo, has_video, has_sdt]):
        result["score"] += 3
        result["breakdown"].append(("Attachments confirmed (type unspecified)", 3))

    result["score"] = min(result["score"], 10)
    return result


# ═══════════════════════════════════════════════════════════════════════════════
#  MASTER SCORER
# ═══════════════════════════════════════════════════════════════════════════════

GRADE_THRESHOLDS = {"A": 85, "B": 60}

def get_grade(total: int) -> str:
    if total >= GRADE_THRESHOLDS["A"]:
        return "A"
    elif total >= GRADE_THRESHOLDS["B"]:
        return "B"
    return "C"


def score_ftir(row: dict) -> dict:
    """
    Score one FTIR report row (dict with column names).
    Returns full scoring result.
    """
    s = score_subject(row.get("subject", ""))
    c = score_complaint(row.get("customer_complaint", ""))
    d = score_diagnosis(row.get("checked_content", ""), row.get("checked_result", ""))
    r = score_repair(row.get("repair_status", ""), row.get("repair_contents", ""), row.get("problem_solved", ""))
    a = score_attachments(row.get("attachments", ""))

    total = s["score"] + c["score"] + d["score"] + r["score"] + a["score"]
    grade = get_grade(total)

    suggestions = _build_suggestions(s, c, d, r, a)

    return {
        "ftir_no"           : row.get("ftir_no", ""),
        "subject_score"     : s["score"],
        "complaint_score"   : c["score"],
        "diagnosis_score"   : d["score"],
        "repair_score"      : r["score"],
        "attachment_score"  : a["score"],
        "total"             : total,
        "grade"             : grade,
        "subject_detail"    : s,
        "complaint_detail"  : c,
        "diagnosis_detail"  : d,
        "repair_detail"     : r,
        "attachment_detail" : a,
        "suggestions"       : suggestions,
    }


def _build_suggestions(s, c, d, r, a) -> list:
    suggestions = []
    if s["score"] < 14:
        missing = s.get("keywords_missing", [])
        if "defect description" in missing:
            suggestions.append("Subject: Add a clear defect description (e.g. 'engine knocking', 'brake noise')")
        if "part name" in missing:
            suggestions.append("Subject: Mention the defective part name (e.g. 'front brake caliper')")
        if "condition of occurrence" in missing:
            suggestions.append("Subject: State when/how defect occurs (e.g. 'while driving at high speed')")
    if c["score"] < 18:
        missing = c.get("keywords_missing", [])
        if "customer voice" in missing:
            suggestions.append("Complaint: Include customer's exact words or quote ('customer said...')")
        if "incident location" in missing:
            suggestions.append("Complaint: Mention where incident happened (highway, city, slope, etc.)")
        if "occurrence condition" in missing:
            suggestions.append("Complaint: State under what condition it occurred (speed, temperature, load, etc.)")
    if d["score"] < 18:
        missing = d.get("keywords_missing", [])
        if "checked content" in missing:
            suggestions.append("Diagnosis: Fill in the checked content field with steps taken")
        if "checked result" in missing:
            suggestions.append("Diagnosis: Fill in checked result with findings from each step")
        if "diagnosis steps" in missing:
            suggestions.append("Diagnosis: List action steps (e.g. 'inspected wiring', 'road tested', 'measured voltage')")
        if "diagnostic tool" in missing:
            suggestions.append("Diagnosis: Mention tool used (SDT scan, multimeter, pressure gauge, etc.)")
    if r["score"] < 14:
        missing = r.get("keywords_missing", [])
        if "repair status" in missing:
            suggestions.append("Repair: Set the repair status field (Repaired / Not Repaired + reason)")
        if "repair action" in missing:
            suggestions.append("Repair: Describe how vehicle was repaired (replaced, adjusted, cleaned, etc.)")
        if "problem solved status" in missing:
            suggestions.append("Repair: Fill in 'Problem Solved' field (Yes / No / Pending)")
    if a["score"] < 7:
        missing = a.get("keywords_missing", [])
        if "photographs" in missing:
            suggestions.append("Attachments: Add photographs of the defect area")
        if "video" in missing:
            suggestions.append("Attachments: Include video if defect is intermittent or sound-related")
        if "SDT snapshot" in missing:
            suggestions.append("Attachments: Attach SDT/OBD scan snapshot for electronic/sensor faults")
    return suggestions
