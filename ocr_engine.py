"""
ocr_engine.py - Multi-engine prescription OCR with medical post-processing.
"""

import logging
import os
import re
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image

from medicine_db import (
    DOSAGE_PATTERNS,
    correct_medicine_names,
    find_best_medicine_match,
    is_noise_token,
)

logger = logging.getLogger(__name__)
os.environ.setdefault('PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK', 'True')

try:
    import easyocr
except Exception:  # pragma: no cover - optional import
    easyocr = None

try:
    from paddleocr import PaddleOCR
except Exception:  # pragma: no cover - optional import
    PaddleOCR = None

try:
    import pytesseract
except Exception:  # pragma: no cover - optional import
    pytesseract = None


_easy_reader = None
_paddle_reader = None
_paddle_unavailable = False

NOISE_LINE_PATTERNS = [
    re.compile(r'\b(?:phone|mobile|tel|invoice|bill|gst|address|pin)\b', re.IGNORECASE),
    re.compile(r'\b\d{10}\b'),
    re.compile(r'\b(?:www\.|@|http)\b', re.IGNORECASE),
]

DOSAGE_REGEX = re.compile(
    r'(?:\b\d[-–]\d[-–]\d(?:[-–]\d)?\b|\b(?:OD|BD|TDS|QID|SOS|HS|AC|PC|PRN)\b|\b(?:before|after)\s+food\b)',
    re.IGNORECASE,
)

MED_FORM_HINTS = re.compile(
    r'\b(?:tab(?:let)?s?|cap(?:sule)?s?|syrup|susp(?:ension)?|inj(?:ection)?|drops?)\b',
    re.IGNORECASE,
)


def get_easy_reader():
    global _easy_reader
    if _easy_reader is None and easyocr is not None:
        logger.info('Initializing EasyOCR...')
        _easy_reader = easyocr.Reader(['en'], gpu=False, verbose=False)
    return _easy_reader


def get_paddle_reader():
    global _paddle_reader, _paddle_unavailable
    if _paddle_unavailable:
        return None
    if _paddle_reader is None and PaddleOCR is not None:
        logger.info('Initializing PaddleOCR...')
        try:
            _paddle_reader = PaddleOCR(lang='en')
        except Exception as e:
            logger.warning('PaddleOCR init failed, falling back to other engines: %s', e)
            _paddle_unavailable = True
            _paddle_reader = None
    return _paddle_reader


def _normalize_token(t):
    return re.sub(r'[^a-z0-9]+', '', t.lower())


def _is_noisy_line(text):
    if not text or len(text.strip()) < 2:
        return True
    for pattern in NOISE_LINE_PATTERNS:
        if pattern.search(text):
            return True
    # Too many symbols is usually OCR garbage.
    symbols = sum(1 for ch in text if not ch.isalnum() and not ch.isspace())
    return symbols > max(6, int(len(text) * 0.35))


def _line_cleanliness(text):
    if not text:
        return 0.0
    valid = sum(1 for ch in text if ch.isalnum() or ch.isspace() or ch in '-/()')
    return round((valid / max(len(text), 1)) * 100, 1)


def crop_document_area(img_bgr):
    """Auto-crop largest paper-like area, fallback to original image."""
    try:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        edges = cv2.dilate(edges, kernel, iterations=2)

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return img_bgr

        h, w = img_bgr.shape[:2]
        img_area = h * w
        best = None
        best_area = 0

        for c in contours:
            x, y, cw, ch = cv2.boundingRect(c)
            area = cw * ch
            if area > best_area and area > img_area * 0.35:
                best = (x, y, cw, ch)
                best_area = area

        if not best:
            return img_bgr

        x, y, cw, ch = best
        pad_x = int(cw * 0.03)
        pad_y = int(ch * 0.03)

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + cw + pad_x)
        y2 = min(h, y + ch + pad_y)

        return img_bgr[y1:y2, x1:x2]
    except Exception:
        return img_bgr


def deskew_image(img_bgr):
    """Deskew image using minAreaRect on text pixels."""
    try:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        inv = cv2.bitwise_not(thresh)
        coords = np.column_stack(np.where(inv > 0))
        if coords.shape[0] < 500:
            return img_bgr

        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle

        if abs(angle) < 0.4:
            return img_bgr
        if abs(angle) > 15:
            return img_bgr

        h, w = img_bgr.shape[:2]
        m = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        return cv2.warpAffine(
            img_bgr,
            m,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
    except Exception:
        return img_bgr


def build_preprocess_variants(img_bgr):
    """Generate multiple enhanced variants for robust OCR."""
    variants = []

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Variant A: CLAHE + denoise + adaptive threshold + sharpen
    clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8))
    v1 = clahe.apply(gray)
    v1 = cv2.fastNlMeansDenoising(v1, h=10)
    v1 = cv2.adaptiveThreshold(
        v1, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 9
    )
    k = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    v1 = cv2.filter2D(v1, -1, k)
    variants.append(v1)

    # Variant B: soft contrast + blur (good for thin/faint text)
    v2 = clahe.apply(gray)
    v2 = cv2.GaussianBlur(v2, (3, 3), 0)
    variants.append(v2)

    # Variant C: OTSU binary
    _, v3 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants.append(v3)

    # Upscaled versions (2x and 3x) for very small writing.
    out = []
    for base in variants:
        h, w = base.shape[:2]
        out.append(base)
        out.append(cv2.resize(base, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC))
        out.append(cv2.resize(base, (w * 3, h * 3), interpolation=cv2.INTER_CUBIC))

    return out


def detect_text_line_boxes(img_bgr):
    """Detect candidate text lines by morphology and connected components."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    bin_inv = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        12,
    )

    h, w = gray.shape[:2]
    kernel_w = max(20, w // 20)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 3))
    merged = cv2.dilate(bin_inv, kernel, iterations=1)

    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        area = cw * ch
        if area < (w * h) * 0.0004:
            continue
        if ch < 10 or cw < 30:
            continue
        if ch > h * 0.25:
            continue

        # Expand a bit to keep full characters.
        px = max(4, int(cw * 0.01))
        py = max(2, int(ch * 0.2))
        x1 = max(0, x - px)
        y1 = max(0, y - py)
        x2 = min(w, x + cw + px)
        y2 = min(h, y + ch + py)
        boxes.append((x1, y1, x2, y2))

    boxes.sort(key=lambda b: (b[1], b[0]))
    return _merge_nearby_line_boxes(boxes)


def _merge_nearby_line_boxes(boxes):
    if not boxes:
        return []
    merged = [list(boxes[0])]
    for x1, y1, x2, y2 in boxes[1:]:
        last = merged[-1]
        same_row = abs(y1 - last[1]) <= 10 or abs(y2 - last[3]) <= 12
        overlap = not (x2 < last[0] or x1 > last[2])
        if same_row and overlap:
            last[0] = min(last[0], x1)
            last[1] = min(last[1], y1)
            last[2] = max(last[2], x2)
            last[3] = max(last[3], y2)
        else:
            merged.append([x1, y1, x2, y2])
    return [tuple(b) for b in merged]


def _ocr_easy(img):
    reader = get_easy_reader()
    if reader is None:
        return '', 0.0
    try:
        results = reader.readtext(
            img,
            detail=1,
            paragraph=False,
            decoder='beamsearch',
            beamWidth=8,
            text_threshold=0.58,
            low_text=0.3,
            link_threshold=0.2,
            canvas_size=2560,
            mag_ratio=1.5,
        )
        if not results:
            return '', 0.0
        words = []
        confs = []
        for item in results:
            if len(item) >= 3:
                txt = str(item[1]).strip()
                if txt:
                    words.append(txt)
                    confs.append(float(item[2]) * 100.0)
        if not words:
            return '', 0.0
        return ' '.join(words), float(np.mean(confs)) if confs else 0.0
    except Exception:
        return '', 0.0


def _ocr_paddle(img):
    reader = get_paddle_reader()
    if reader is None:
        return '', 0.0
    try:
        out = reader.ocr(img, cls=True)
        if not out or not out[0]:
            return '', 0.0
        words = []
        confs = []
        for item in out[0]:
            if len(item) < 2:
                continue
            txt = str(item[1][0]).strip()
            conf = float(item[1][1]) * 100.0
            if txt:
                words.append(txt)
                confs.append(conf)
        if not words:
            return '', 0.0
        return ' '.join(words), float(np.mean(confs)) if confs else 0.0
    except Exception:
        return '', 0.0


def _ocr_tesseract(img):
    if pytesseract is None:
        return '', 0.0
    try:
        cfg = '--oem 3 --psm 7'
        data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT, config=cfg)
        words = []
        confs = []
        n = len(data.get('text', []))
        for i in range(n):
            txt = str(data['text'][i]).strip()
            if not txt:
                continue
            try:
                conf = float(data['conf'][i])
            except Exception:
                conf = -1
            if conf < 0:
                continue
            words.append(txt)
            confs.append(conf)
        if not words:
            return '', 0.0
        return ' '.join(words), float(np.mean(confs)) if confs else 0.0
    except Exception:
        return '', 0.0


def ocr_line_with_ensemble(line_img_bgr):
    """Run multiple preprocess variants + OCR engines and choose best line."""
    variants = build_preprocess_variants(line_img_bgr)
    best = {'text': '', 'confidence': 0.0, 'engine': 'none'}

    for v in variants:
        candidates = []
        easy_txt, easy_conf = _ocr_easy(v)
        if easy_txt:
            candidates.append(('easyocr', easy_txt, easy_conf))

        paddle_txt, paddle_conf = _ocr_paddle(v)
        if paddle_txt:
            candidates.append(('paddleocr', paddle_txt, paddle_conf))

        tess_txt, tess_conf = _ocr_tesseract(v)
        if tess_txt:
            candidates.append(('tesseract', tess_txt, tess_conf))

        for engine, text, conf in candidates:
            text = re.sub(r'\s+', ' ', text).strip()
            clean = _line_cleanliness(text)
            med_hint = _medicine_hint_score(text)

            # Rank by OCR confidence + line quality + medicine-likeness.
            rank = (conf * 0.50) + (clean * 0.20) + (med_hint * 0.30)

            if rank > ((best['confidence'] * 0.50) + (_line_cleanliness(best['text']) * 0.20) + (_medicine_hint_score(best['text']) * 0.30)):
                best = {
                    'text': text,
                    'confidence': round(conf, 1),
                    'engine': engine,
                }

    return best


def fallback_fullpage_easyocr_lines(img_bgr):
    """Fallback OCR directly on full page when line boxes are poor."""
    reader = get_easy_reader()
    if reader is None:
        return []

    lines = []
    try:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        variants = [
            img_bgr,
            gray,
        ]

        best_results = []
        best_mean = -1.0
        for v in variants:
            results = reader.readtext(v, detail=1)
            confs = [float(r[2]) * 100.0 for r in results if len(r) >= 3]
            mean_conf = float(np.mean(confs)) if confs else 0.0
            if mean_conf > best_mean:
                best_mean = mean_conf
                best_results = results

        for item in best_results:
            if len(item) < 3:
                continue
            bbox, text, conf = item[0], str(item[1]).strip(), float(item[2]) * 100.0
            if not text:
                continue
            xs = [int(p[0]) for p in bbox]
            ys = [int(p[1]) for p in bbox]
            lines.append({
                'bbox': (min(xs), min(ys), max(xs), max(ys)),
                'text': re.sub(r'\s+', ' ', text),
                'confidence': round(conf, 1),
                'engine': 'easyocr-fallback',
            })
    except Exception:
        return []

    lines.sort(key=lambda l: (l['bbox'][1], l['bbox'][0]))
    return lines


def _medicine_hint_score(text):
    score = 0.0
    tokens = re.findall(r'[A-Za-z][A-Za-z0-9-]{2,}', text)
    for t in tokens[:8]:
        _, m_score, is_match = find_best_medicine_match(t, threshold=80)
        if is_match:
            score = max(score, m_score)
    if DOSAGE_REGEX.search(text):
        score = min(100.0, score + 8.0)
    return score


def _merge_line_sets(primary_lines, secondary_lines):
    """Merge two OCR line lists by y-position and normalized text key."""
    merged = {}

    def add_line(line):
        text = re.sub(r'\s+', ' ', line.get('text', '')).strip()
        if not text:
            return
        y = int((line['bbox'][1] + line['bbox'][3]) / 2)
        key = f"{y // 12}:{_normalize_token(text)}"

        prev = merged.get(key)
        if prev is None or line.get('confidence', 0) > prev.get('confidence', 0):
            merged[key] = {
                'bbox': line['bbox'],
                'text': text,
                'confidence': float(line.get('confidence', 0)),
                'engine': line.get('engine', 'unknown'),
            }

    for ln in primary_lines:
        add_line(ln)
    for ln in secondary_lines:
        add_line(ln)

    out = list(merged.values())
    out.sort(key=lambda l: (l['bbox'][1], l['bbox'][0]))
    return out


def classify_lines(lines, image_height):
    """Classify lines into header/body/footer using position and content clues."""
    if not lines:
        return [], [], []

    header, body, footer = [], [], []

    for line in lines:
        y_mid = (line['bbox'][1] + line['bbox'][3]) / 2.0
        rel_y = y_mid / max(image_height, 1)
        txt = line['text']

        if rel_y < 0.18 and not DOSAGE_REGEX.search(txt):
            header.append(line)
            continue

        if rel_y > 0.86 or _is_noisy_line(txt):
            footer.append(line)
            continue

        body.append(line)

    # If body is too small, use middle lines as fallback.
    if len(body) < 2:
        body = [
            ln for ln in lines
            if 0.20 <= ((ln['bbox'][1] + ln['bbox'][3]) / 2.0) / max(image_height, 1) <= 0.85
        ]

    return header, body, footer


def extract_medicines_from_lines(body_lines):
    """Detect medicine names with strict filtering and contextual ranking."""
    detected = []
    rejected = []

    for idx, line in enumerate(body_lines):
        text = line['text']
        normalized_text = re.sub(r'([A-Za-z]{5,})(\d+)', r'\1 \2', text)
        normalized_text = re.sub(r'(\d)([A-Za-z])', r'\1 \2', normalized_text)
        tokens = re.findall(r'[A-Za-z][A-Za-z0-9-]{2,}', normalized_text)
        if not tokens:
            continue

        # Build phrase candidates up to tri-grams for names like "Mefenamic Acid".
        phrase_candidates = set()
        for tok in tokens:
            if is_noise_token(tok):
                continue
            phrase_candidates.add(tok)

        for i in range(len(tokens)):
            if i + 1 < len(tokens):
                left, right = tokens[i], tokens[i + 1]
                if not is_noise_token(left) and not is_noise_token(right):
                    phrase_candidates.add(left + ' ' + right)
            if i + 2 < len(tokens):
                a, b, c = tokens[i], tokens[i + 1], tokens[i + 2]
                if not is_noise_token(a) and not is_noise_token(b) and not is_noise_token(c):
                    phrase_candidates.add(a + ' ' + b + ' ' + c)

        line_dosages = detect_dosage_patterns(text)

        for phrase in phrase_candidates:
            best, score, is_match = find_best_medicine_match(phrase, threshold=82)

            # Contextual salvage for medium matches.
            has_dosage = bool(line_dosages)
            has_form_hint = bool(MED_FORM_HINTS.search(text))
            short_rx_like_line = len(tokens) <= 9 and not _is_noisy_line(text)
            contextual_accept = (score >= 72) and (has_dosage or has_form_hint or short_rx_like_line)

            if (not is_match) and contextual_accept:
                is_match = True

            if not is_match:
                if len(phrase) >= 4 and phrase.lower() not in ('tablet', 'capsule', 'syrup'):
                    rejected.append({'word': phrase, 'line': idx + 1, 'score': round(score, 1)})
                continue

            # Context bonus: medicines often near dosage patterns or short line structures.
            context_bonus = 0.0
            if has_dosage:
                context_bonus += 4.0
            if short_rx_like_line:
                context_bonus += 2.0
            if has_form_hint:
                context_bonus += 3.0

            final_score = min(99.5, score + context_bonus)

            detected.append({
                'original': phrase,
                'corrected': best,
                'score': round(final_score, 1),
                'is_medicine': True,
                'line_index': idx,
                'line_text': text,
                'dosage': None,
            })

    # Deduplicate by corrected medicine name (keep highest confidence).
    best_map = {}
    for item in detected:
        key = item['corrected'].lower()
        prev = best_map.get(key)
        if prev is None or item['score'] > prev['score']:
            best_map[key] = item

    deduped = sorted(best_map.values(), key=lambda x: (-x['score'], x['corrected']))
    rejected = sorted(rejected, key=lambda x: x['score'])

    return deduped, rejected


def detect_dosage_patterns(text):
    detected = []
    text_normalized = text.strip()

    for pattern, readable in DOSAGE_PATTERNS.items():
        matches = re.finditer(pattern, text_normalized, re.IGNORECASE)
        for match in matches:
            human = readable(match) if callable(readable) else readable
            detected.append({
                'raw': match.group(0),
                'human_readable': human,
                'position': match.start(),
            })

    # Deduplicate dosage patterns in same line.
    out = []
    seen = set()
    for d in sorted(detected, key=lambda x: x['position']):
        k = d['raw'].upper()
        if k in seen:
            continue
        seen.add(k)
        out.append(d)
    return out


def attach_dosage_to_medicines(medicines, body_lines):
    """Attach dosage from same line, else nearest following dosage line."""
    if not medicines:
        return medicines, []

    line_to_dosage = {}
    all_dosage = []
    for i, line in enumerate(body_lines):
        ds = detect_dosage_patterns(line['text'])
        if ds:
            line_to_dosage[i] = ds
            all_dosage.extend(ds)

    for med in medicines:
        idx = med['line_index']
        if idx in line_to_dosage:
            med['dosage'] = line_to_dosage[idx][0]['raw']
            continue

        # nearest dosage line in +/-2 window
        nearest = None
        nearest_dist = 999
        for li, ds in line_to_dosage.items():
            dist = abs(li - idx)
            if dist <= 2 and dist < nearest_dist:
                nearest = ds[0]
                nearest_dist = dist
        if nearest is not None:
            med['dosage'] = nearest['raw']

    return medicines, all_dosage


def run_layout_ocr(image_path):
    """Main OCR extraction with auto-crop, deskew, line detection and OCR ensemble."""
    pil_img = Image.open(image_path).convert('RGB')
    img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    # Basic resolution normalization.
    h, w = img.shape[:2]
    if w < 1400:
        scale = 1400.0 / w
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)

    img = crop_document_area(img)
    img = deskew_image(img)

    line_boxes = detect_text_line_boxes(img)

    lines = []
    for box in line_boxes:
        x1, y1, x2, y2 = box
        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        ocr_best = ocr_line_with_ensemble(crop)
        if not ocr_best['text']:
            continue

        lines.append({
            'bbox': box,
            'text': ocr_best['text'],
            'confidence': ocr_best['confidence'],
            'engine': ocr_best['engine'],
        })

    lines.sort(key=lambda l: (l['bbox'][1], l['bbox'][0]))

    # Always merge with full-page OCR detections to recover missed text lines.
    fallback_lines = fallback_fullpage_easyocr_lines(img)
    if fallback_lines:
        lines = _merge_line_sets(lines, fallback_lines)

    # If segmentation remains weak, rely on full-page set.
    weak_lines = (not lines) or (float(np.mean([ln['confidence'] for ln in lines])) < 22.0)
    if weak_lines and fallback_lines:
        lines = fallback_lines

    if not lines:
        return {
            'header_lines': [],
            'body_lines': [],
            'footer_lines': [],
            'image_size': {'width': img.shape[1], 'height': img.shape[0]},
        }

    header, body, footer = classify_lines(lines, img.shape[0])

    # Drop very noisy body lines unless they contain dosage pattern.
    body_filtered = [
        ln for ln in body
        if (not _is_noisy_line(ln['text'])) or DOSAGE_REGEX.search(ln['text'])
    ]

    return {
        'header_lines': header,
        'body_lines': body_filtered,
        'footer_lines': footer,
        'image_size': {'width': img.shape[1], 'height': img.shape[0]},
    }


def calculate_accuracy(body_lines, medicines, rejected_words):
    """Realistic useful confidence metric requested by user."""
    if body_lines:
        ocr_conf = round(float(np.mean([ln['confidence'] for ln in body_lines])), 1)
        clean_vals = [_line_cleanliness(ln['text']) for ln in body_lines]
        line_clean = round(float(np.mean(clean_vals)), 1)
    else:
        ocr_conf = 0.0
        line_clean = 0.0

    if medicines:
        med_conf = round(float(np.mean([m['score'] for m in medicines])), 1)
    else:
        med_conf = 0.0

    # Penalty when too many rejected noisy tokens compared to accepted meds.
    noise_penalty = min(15.0, max(0.0, (len(rejected_words) - (len(medicines) * 2)) * 0.8))

    overall = (ocr_conf * 0.40) + (med_conf * 0.40) + (line_clean * 0.20) - noise_penalty
    overall = max(0.0, min(99.5, round(overall, 1)))

    return {
        'overall': overall,
        'ocr_confidence': ocr_conf,
        'medicine_match_confidence': med_conf,
        'line_cleanliness': line_clean,
        'medicine_match_rate': round((len(medicines) / max(len(medicines) + len(rejected_words), 1)) * 100, 1),
        'uncertain_words': [rw['word'] for rw in rejected_words[:10]],
    }


def build_highlighted_lines(body_lines, medicines):
    med_map = defaultdict(list)
    for m in medicines:
        med_map[m['line_index']].append(m)

    highlighted = []
    for i, line in enumerate(body_lines):
        words = []
        text_words = line['text'].split()

        for w in text_words:
            matched_med = None
            for m in med_map.get(i, []):
                if _normalize_token(w) in _normalize_token(m['corrected']) or _normalize_token(m['original']) in _normalize_token(w):
                    matched_med = m
                    break

            if matched_med:
                words.append({
                    'text': matched_med['corrected'],
                    'original': w,
                    'is_medicine': True,
                    'score': matched_med['score'],
                })
            else:
                words.append({
                    'text': w,
                    'original': w,
                    'is_medicine': False,
                    'score': 0,
                })

        highlighted.append({'confidence': line['confidence'], 'words': words})

    return highlighted


def tokenize_and_correct(region_data):
    tokens = []
    for item in region_data:
        text = re.sub(r'([A-Za-z]{5,})(\d+)', r'\1 \2', item['text'])
        text = re.sub(r'(\d)([A-Za-z])', r'\1 \2', text)
        parts = re.findall(r'[A-Za-z][A-Za-z0-9-]{2,}', text)
        tokens.extend(parts)
    return correct_medicine_names(tokens)


def process_prescription(image_path):
    """Full medical OCR pipeline with multi-engine and contextual medicine detection."""
    try:
        ocr_data = run_layout_ocr(image_path)

        header_lines = ocr_data['header_lines']
        body_lines = ocr_data['body_lines']
        footer_lines = ocr_data['footer_lines']

        raw_header = ' '.join(ln['text'] for ln in header_lines)
        raw_medicine = '\n'.join(ln['text'] for ln in body_lines)
        raw_notes = ' '.join(ln['text'] for ln in footer_lines)

        medicines, rejected_words = extract_medicines_from_lines(body_lines)
        medicines, dosage_results = attach_dosage_to_medicines(medicines, body_lines)

        corrected_tokens = tokenize_and_correct(body_lines)
        highlighted_lines = build_highlighted_lines(body_lines, medicines)
        accuracy = calculate_accuracy(body_lines, medicines, rejected_words)

        corrected_text_lines = []
        for i, line in enumerate(body_lines):
            line_text = line['text']
            meds_on_line = [m for m in medicines if m['line_index'] == i]
            meds_on_line.sort(key=lambda m: len(m['original']), reverse=True)

            for med in meds_on_line:
                if med['line_index'] == i:
                    pattern = r'(?<![A-Za-z0-9])' + re.escape(med['original']) + r'(?![A-Za-z0-9])'
                    line_text = re.sub(
                        pattern,
                        med['corrected'],
                        line_text,
                        flags=re.IGNORECASE,
                    )
            corrected_text_lines.append(line_text)

        corrected_full_text = '\n'.join(corrected_text_lines)

        # Keep old response keys for frontend compatibility, and add new ones.
        return {
            'success': True,
            'raw_text': {
                'header': raw_header,
                'medicine': raw_medicine,
                'notes': raw_notes,
                'full': '\n'.join([raw_header, raw_medicine, raw_notes]).strip(),
                'corrected': corrected_full_text,
            },
            'corrected_medicines': [
                {
                    'original': m['original'],
                    'corrected': m['corrected'],
                    'score': m['score'],
                    'is_medicine': True,
                    'dosage': m.get('dosage'),
                }
                for m in medicines
            ],
            'all_corrected_tokens': corrected_tokens,
            'dosage_instructions': dosage_results,
            'accuracy': accuracy,
            'highlighted_lines': highlighted_lines,
            'rejected_noisy_words': rejected_words[:25],
            'header_info': raw_header,
            'region_stats': {
                'header_words': len(header_lines),
                'medicine_words': len(body_lines),
                'notes_words': len(footer_lines),
            },
            'engines': {
                'easyocr': easyocr is not None,
                'paddleocr': (PaddleOCR is not None) and (not _paddle_unavailable),
                'tesseract': pytesseract is not None,
            },
        }

    except Exception as e:
        logger.error('Processing failed: %s', e, exc_info=True)
        return {'success': False, 'error': str(e)}
