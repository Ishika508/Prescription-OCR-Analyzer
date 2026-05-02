"""
medicine_db.py - Medicine database and robust matching utilities.
"""

import re
from rapidfuzz import process, fuzz

MEDICINE_DATABASE = [
    # Analgesics / Antipyretics
    "Paracetamol", "Acetaminophen", "Aspirin", "Ibuprofen", "Diclofenac",
    "Naproxen", "Ketorolac", "Mefenamic Acid", "Nimesulide", "Celecoxib",
    "Etoricoxib", "Tramadol", "Codeine", "Morphine", "Oxycodone",
    "Dolo 650", "Dolo 500", "Crocin", "Calpol", "Combiflam", "Meftal",

    # Antibiotics
    "Amoxicillin", "Ampicillin", "Azithromycin", "Clarithromycin",
    "Erythromycin", "Ciprofloxacin", "Levofloxacin", "Norfloxacin",
    "Ofloxacin", "Doxycycline", "Tetracycline", "Metronidazole",
    "Tinidazole", "Clindamycin", "Vancomycin", "Linezolid",
    "Ceftriaxone", "Cefixime", "Cefpodoxime", "Cefuroxime",
    "Amoxicillin Clavulanate", "Augmentin", "Sulbactam", "Tazobactam",
    "Co-amoxiclav", "Piperacillin", "Meropenem", "Imipenem",
    "Aztreonam", "Nitrofurantoin", "Trimethoprim", "Cotrimoxazole",
    "Azee", "Taxim", "Zithromax", "Flagyl", "Ciprobay",

    # Antifungals / Antivirals
    "Fluconazole", "Itraconazole", "Ketoconazole", "Voriconazole",
    "Clotrimazole", "Miconazole", "Terbinafine", "Nystatin",
    "Acyclovir", "Valacyclovir", "Oseltamivir", "Remdesivir",

    # Antihistamines / Respiratory
    "Cetirizine", "Levocetirizine", "Fexofenadine", "Loratadine",
    "Desloratadine", "Diphenhydramine", "Chlorpheniramine",
    "Hydroxyzine", "Promethazine", "Bilastine", "Rupatadine",
    "Allegra", "Zyrtec", "Claritin", "Levocet", "Montek LC",
    "Montelukast", "Asthalin", "Foracort", "Budecort", "Seroflo",

    # GI / Antacid
    "Omeprazole", "Pantoprazole", "Esomeprazole", "Lansoprazole",
    "Rabeprazole", "Ranitidine", "Famotidine", "Sucralfate",
    "Domperidone", "Metoclopramide", "Ondansetron", "Loperamide",
    "Dicyclomine", "Pan 40", "Omez", "Pantodac", "Nexium", "Nexpro",

    # Cardio / Metabolic
    "Atenolol", "Metoprolol", "Amlodipine", "Telmisartan", "Telma",
    "Losartan", "Atorvastatin", "Rosuvastatin", "Ecosprin", "Clopidogrel",
    "Metformin", "Glimepiride", "Sitagliptin", "Empagliflozin",

    # Vitamins / Supplements
    "Vitamin C", "Vitamin D", "Vitamin D3", "Vitamin B12",
    "Vitamin B Complex", "Folic Acid", "Iron", "Zinc", "Calcium",
    "Zincovit", "Shelcal", "Becosules", "ORS", "Multivitamin",
]

DOSAGE_PATTERNS = {
    r'\b1[-–]0[-–]1\b': 'Morning & Night (2x/day)',
    r'\b1[-–]1[-–]1\b': 'Morning, Afternoon & Night (3x/day)',
    r'\b0[-–]0[-–]1\b': 'Night only (1x/day)',
    r'\b1[-–]0[-–]0\b': 'Morning only (1x/day)',
    r'\b0[-–]1[-–]0\b': 'Afternoon only (1x/day)',
    r'\b0[-–]1[-–]1\b': 'Afternoon & Night (2x/day)',
    r'\b1[-–]1[-–]0\b': 'Morning & Afternoon (2x/day)',
    r'\b1[-–]0[-–]0[-–]1\b': 'Morning & Night (2x/day)',
    r'\bOD\b': 'Once Daily',
    r'\bBD\b': 'Twice Daily',
    r'\bTDS\b': 'Thrice Daily (3x/day)',
    r'\bQID\b': 'Four Times Daily',
    r'\bHS\b': 'At Bedtime',
    r'\bSOS\b': 'As Needed (when required)',
    r'\bPRN\b': 'As Needed (when required)',
    r'\bAC\b': 'Before Meals',
    r'\bPC\b': 'After Meals',
    r'\bbefore food\b': 'Before food',
    r'\bafter food\b': 'After food',
    r'\bonce daily\b': 'Once Daily',
    r'\btwice daily\b': 'Twice Daily',
    r'\bthrice daily\b': 'Thrice Daily',
    r'\bevery 8 hours\b': 'Every 8 Hours (3x/day)',
    r'\bevery 12 hours\b': 'Every 12 Hours (2x/day)',
    r'\b(\d+)\s*mg\b': lambda m: f'{m.group(1)} mg dose',
    r'\b(\d+)\s*ml\b': lambda m: f'{m.group(1)} mL dose',
    r'\b(\d+)\s*tablet[s]?\b': lambda m: f'{m.group(1)} tablet(s)',
    r'\b(\d+)\s*capsule[s]?\b': lambda m: f'{m.group(1)} capsule(s)',
}

NOISE_WORDS = {
    'dr', 'doctor', 'name', 'age', 'sex', 'address', 'street', 'road',
    'district', 'state', 'india', 'mobile', 'phone', 'bill', 'invoice',
    'date', 'time', 'patient', 'rx', 'mrp', 'cash', 'total', 'clinic',
    'hospital', 'diagnosis', 'followup', 'next', 'visit', 'fees'
}


_def_nonalpha = re.compile(r'[^a-z0-9]+')
_alpha_num_boundary = re.compile(r'([a-zA-Z]+)(\d+)$')

COMMON_OCR_ALIASES = {
    'paracitamol': 'Paracetamol',
    'paracetmol': 'Paracetamol',
    'amoxycillin': 'Amoxicillin',
    'amoxcillin': 'Amoxicillin',
    'cetirizne': 'Cetirizine',
    'metfornin': 'Metformin',
    'levofloxacn': 'Levofloxacin',
    'fexofinadine': 'Fexofenadine',
    'crocm': 'Crocin',
    'pan40': 'Pan 40',
    'dolo650': 'Dolo 650',
}


def _normalize(text):
    return _def_nonalpha.sub('', text.lower())


def _normalize_ocr_token(text):
    """OCR-tolerant normalized token used for fuzzy candidate retrieval."""
    s = text.strip().lower()
    s = s.replace('|', 'l').replace('!', 'i')
    s = s.replace('0', 'o')
    s = re.sub(r'\s+', ' ', s)
    return s


def _tokenize(text):
    return [t for t in re.split(r'\s+', text.strip()) if t]


def is_noise_token(token):
    return _normalize(token) in NOISE_WORDS


def _soundex(word):
    """Simple Soundex implementation for phonetic matching."""
    word = re.sub(r'[^A-Za-z]', '', word.upper())
    if not word:
        return ''
    mappings = {
        'B': '1', 'F': '1', 'P': '1', 'V': '1',
        'C': '2', 'G': '2', 'J': '2', 'K': '2', 'Q': '2', 'S': '2', 'X': '2', 'Z': '2',
        'D': '3', 'T': '3',
        'L': '4',
        'M': '5', 'N': '5',
        'R': '6',
    }
    first = word[0]
    digits = []
    prev = ''
    for ch in word[1:]:
        d = mappings.get(ch, '0')
        if d != prev and d != '0':
            digits.append(d)
        prev = d
    code = first + ''.join(digits)
    return (code + '000')[:4]


def _ngram_jaccard(a, b, n=3):
    a = _normalize(a)
    b = _normalize(b)
    if len(a) < n or len(b) < n:
        return 0.0
    a_set = {a[i:i+n] for i in range(len(a) - n + 1)}
    b_set = {b[i:i+n] for i in range(len(b) - n + 1)}
    inter = len(a_set & b_set)
    union = len(a_set | b_set)
    return (inter / union) if union else 0.0


def get_all_medicines():
    return MEDICINE_DATABASE


def find_best_medicine_match(word, threshold=83):
    """
    Return (best_name, score, is_match).
    Uses fuzzy, prefix, phonetic and n-gram scoring with strict rejection.
    """
    token = word.strip().strip('"\'`').rstrip('.,;:()[]{}')
    norm = _normalize(token)

    if len(norm) < 3:
        return word, 0, False
    if norm in NOISE_WORDS:
        return word, 0, False

    alias = COMMON_OCR_ALIASES.get(norm)
    if alias:
        return alias, 94.0, True

    # Ignore short mostly-numeric tokens, but allow brand+strength forms like Pan40.
    if re.search(r'\d', norm) and len(norm) <= 5 and not re.search(r'[a-zA-Z]+\d+', token):
        return word, 0, False

    boundary_match = _alpha_num_boundary.match(token.strip())
    if boundary_match:
        token = f"{boundary_match.group(1)} {boundary_match.group(2)}"
        norm = _normalize(token)

    # Fast exact and prefix checks.
    for med in MEDICINE_DATABASE:
        med_norm = _normalize(med)
        if norm == med_norm:
            return med, 100, True
        if norm == _normalize(med.replace(' ', '')):
            return med, 96, True

    best_name = word
    best_score = 0.0

    # Rapidfuzz candidate shortlist.
    canonical = _normalize_ocr_token(token)
    candidates = process.extract(
        canonical,
        MEDICINE_DATABASE,
        scorer=fuzz.WRatio,
        processor=lambda s: _normalize_ocr_token(s),
        limit=10
    )

    token_sound = _soundex(canonical)

    for med, fuzz_score, _ in candidates:
        med_norm = _normalize(med)

        prefix_score = 0.0
        if med_norm.startswith(norm) or norm.startswith(med_norm[:max(3, min(6, len(med_norm))) ]):
            prefix_score = 96.0

        phonetic_score = 0.0
        med_parts = _tokenize(med)
        med_head = med_parts[0] if med_parts else med
        if token_sound and token_sound == _soundex(med_head):
            phonetic_score = 90.0

        ngram_score = _ngram_jaccard(canonical, med) * 100.0
        partial_score = fuzz.partial_ratio(canonical, _normalize_ocr_token(med))

        composite = (
            (fuzz_score * 0.50) +
            (prefix_score * 0.20) +
            (phonetic_score * 0.10) +
            (ngram_score * 0.10) +
            (partial_score * 0.10)
        )

        if composite > best_score:
            best_score = composite
            best_name = med

    effective_threshold = threshold
    if re.search(r'[a-zA-Z]+\s*\d+', token):
        effective_threshold = min(effective_threshold, 76)
    if len(norm) >= 8:
        effective_threshold = min(effective_threshold, 81)

    if best_score >= effective_threshold:
        return best_name, round(best_score, 1), True

    return word, round(best_score, 1), False


def correct_medicine_names(text_tokens):
    """
    Returns list of dicts with original/corrected medicine candidates.
    """
    results = []
    for token in text_tokens:
        clean = token.strip().strip('"\'`').rstrip('.,;:()[]{}')
        if len(_normalize(clean)) < 3:
            results.append({
                'original': token,
                'corrected': token,
                'score': 0,
                'is_medicine': False
            })
            continue

        matched, score, is_match = find_best_medicine_match(clean)

        # Extra guard against accidental noisy matches.
        if is_match and _normalize(clean) in NOISE_WORDS:
            matched, score, is_match = token, 0, False

        results.append({
            'original': token,
            'corrected': matched if is_match else token,
            'score': round(score, 1),
            'is_medicine': is_match
        })

    return results
