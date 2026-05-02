# 🏥 MediScan AI

> An intelligent OCR system for medical prescriptions and receipts — combining region-based preprocessing, multi-engine OCR, and domain-specific correction to handle even noisy, handwritten inputs.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=flat-square&logo=python)
![Flask](https://img.shields.io/badge/Flask-Web%20App-lightgrey?style=flat-square&logo=flask)
![EasyOCR](https://img.shields.io/badge/EasyOCR-enabled-orange?style=flat-square)
![Tesseract](https://img.shields.io/badge/Tesseract-enabled-green?style=flat-square)
![Status](https://img.shields.io/badge/Status-Active%20Development-yellow?style=flat-square)

> ⚠️ **Medical prescriptions are inherently difficult.** Current accuracy is ~60% on challenging handwritten inputs, with ongoing improvements targeting 75–85%.

---

## 📌 Overview

MediScan AI is a web-based OCR system designed to extract and interpret text from medical prescriptions and receipts — including noisy and partially handwritten documents.

Rather than applying a single fixed OCR pipeline, the system follows a **diagnose → process → evaluate → correct** approach. Each image region is analysed first, a tailored preprocessing strategy is applied, multiple OCR engines are run, and domain-specific correction is used to improve medicine name accuracy.

---

## 🚀 Pipeline

```
Upload Image
     │
     ▼
Region-wise Feature Analysis
(contrast · skew · noise · edge density · text size)
     │
     ▼
Selective Preprocessing
(per-region, feature-driven)
     │
     ▼
Multi-pass OCR
(EasyOCR + Tesseract — best result selected)
     │
     ▼
Result Evaluation
(confidence score · similarity scoring · uncertain word flagging)
     │
     ▼
Medicine Name Correction
(fuzzy matching against medicine database)
     │
     ▼
Final Structured Output
```

---

## 🧠 Core Features

### 1. Region-Based Processing
The image is split into three zones, each processed independently:

| Zone | Content | Focus |
|---|---|---|
| Header | Hospital / clinic info | Printed text, high contrast |
| Medicine area | Drug names, dosage | Main OCR target |
| Notes | Doctor remarks | Mixed handwriting |

### 2. Feature Extraction (Image Diagnosis)
Before any processing, each region is analysed for:
- **Contrast** — determines enhancement strategy
- **Skew** — detects tilt for deskewing
- **Edge density** — measures sharpness
- **Noise level** — guides denoising filter choice
- **Text size** — informs upscaling factor

### 3. Adaptive Preprocessing Pipeline
Preprocessing is applied dynamically based on the extracted features:

- Grayscale conversion
- Denoising — Gaussian or Median filter
- Contrast enhancement — CLAHE
- Adaptive thresholding
- Sharpening
- Resizing — 2× or 3× upscaling
- Deskewing

Multiple variations are tested per region and the best OCR result is selected.

### 4. Multi-Engine OCR

| Engine | Best For |
|---|---|
| **EasyOCR** | Noisy / handwritten text |
| **Tesseract OCR** | Clean printed text |

Both engines run on each region; outputs are evaluated and the higher-confidence result is used.

### 5. Medicine Name Correction
OCR errors are corrected via fuzzy matching:
- Extracted words are compared against a medicine database
- Prefix + length filtering prevents false matches
- Significantly improves reliability of detected drug names

### 6. Dosage Pattern Detection
Common prescription patterns are automatically identified:

| Pattern | Meaning |
|---|---|
| `1-0-1` | Morning & Night |
| `0-1-0` | Afternoon only |
| `OD` | Once Daily |
| `BD` | Twice Daily |
| `TDS` | Three Times Daily |

### 7. Confidence & Evaluation
Every OCR result is evaluated before output:
- OCR confidence score per word
- Text similarity scoring across engine outputs
- Flagging of uncertain / low-confidence words

---

## 📊 Current Performance

| Aspect | Status |
|---|---|
| OCR Accuracy (handwritten) | ~60% |
| OCR Accuracy (printed) | High |
| Medicine Name Detection | Moderate — improving |
| Dosage Detection | Basic support |

---

## 🔧 Tech Stack

| Library | Role |
|---|---|
| **Flask** | Web server and API |
| **OpenCV** | Image preprocessing and region analysis |
| **EasyOCR** | Handwritten / noisy text recognition |
| **Tesseract OCR** | Printed text recognition |
| **RapidFuzz** | Fuzzy medicine name matching |
| **NumPy / Pillow** | Image array manipulation |

---

## 📁 Project Structure

```
mediscan/
│
├── app.py                  # Flask routes and request handling
├── ocr_engine.py           # Multi-engine OCR and result selection
├── preprocess.py           # Feature extraction and adaptive preprocessing
├── medicine_matcher.py     # Fuzzy matching against medicine database
├── requirements.txt
│
├── templates/
│   └── index.html          # Upload UI
│
├── static/
│   ├── style.css
│   └── script.js
│
└── uploads/                # Temp storage for uploaded images
```

---

## ⚙️ Setup & Run

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Install Tesseract** (system dependency)
```bash
# macOS
brew install tesseract

# Ubuntu / Debian
sudo apt install tesseract-ocr

# Windows — download installer from https://github.com/UB-Mannheim/tesseract/wiki
```

**3. Run the app**
```bash
python app.py
```

**4. Open in browser**
```
http://127.0.0.1:5000/
```

---

## ⚠️ Limitations

- Highly distorted or cursive handwriting reduces accuracy significantly
- Fuzzy matching can still produce occasional incorrect medicine matches
- Medicine database is currently limited in scope
- No large labelled prescription dataset available for model training

---

## 🔮 Roadmap

- [ ] Integrate **PaddleOCR** for improved text detection
- [ ] Expand medicine database — Indian generics + branded drugs
- [ ] Add **LLM-based context-aware correction** for ambiguous words
- [ ] Feature-driven preprocessing selection using a trained classifier
- [ ] Target accuracy: **75–85%** on challenging handwritten inputs

---

## 💡 Key Insight

> OCR accuracy on medical documents can be significantly improved by combining **feature-based preprocessing + multi-pass evaluation + domain-specific correction** — rather than relying on a single OCR pass with a fixed pipeline.

---

## 🤝 Contributing

Contributions are welcome, especially in these areas:

- **OCR optimisation** — better preprocessing strategies or engine tuning
- **Medicine dataset expansion** — more drug names, Indian generics
- **Model-based correction** — integrating an LLM or NLP layer

To contribute:
```bash
git fork https://github.com/YOUR_USERNAME/mediscan-ai
git checkout -b feature/your-feature-name
# make changes
git commit -m "Add: your feature description"
git push origin feature/your-feature-name
# open a Pull Request
```

---

## 📄 License

MIT — free to use, modify, and distribute.