# PulseAI – Multi-Modal Clinical Healthcare & Diagnostic Assistant
**MCA Project | AI Healthcare Analysis & Tele-Health Intelligence System**

PulseAI is an advanced multi-modal healthcare decision-support and triage platform built with **Python, Flask, NLP (TF-IDF & Scikit-Learn), Computer Vision (OpenCV), SQLite, and Chart.js**. Designed for clinical simulation and academic demonstrations, it bridges multi-modal artificial intelligence with an intuitive glassmorphic clinical interface.

---

## 🌟 Key Features & Health Suites

### 1. 🩺 Intelligent NLP Symptom Checker & Clinical Triage
- **Natural Language Parsing**: Accepts everyday spoken or written descriptions of ailments.
- **Voice-to-Text Input**: Integrated Web Speech API microphone dictation for hands-free symptom recording.
- **Interactive Quick-Add Symptom Cloud**: Anatomically organized chips (*General*, *Cardiac & Chest*, *Thyroid & Endocrine*, *Skin & Dermatology*, *Head & ENT*, *Digestive*).
- **Ensemble Inference**: Combines TF-IDF Vectorization and Logistic Regression ML classification with emergency heuristic safety overrides.
- **Triage Priority Stratification**: Categorizes urgency into **Urgent Emergency (Red)**, **Moderate Clinical (Amber)**, or **Mild Home Care (Green)** based on duration and severity.
- **Integrated Doctor & Hospital Referral**: Instantly surfaces matching specialist doctors and nearest emergency hospitals for the diagnosed condition.

### 2. 🧴 Dedicated Dermatology & Skin Disease AI Clinic (`/dermatology`)
- **Advanced Cutaneous Analysis**: Inspects skin photos (rashes, eczema, psoriasis, ringworm, acne, moles).
- **Clinical ABCD Criteria Evaluation**:
  - **A (Asymmetry)**: Axis aspect ratio difference of the lesion mask.
  - **B (Border Irregularity)**: Compactness ratio `P² / (4πA)`. Higher values (>1.8) signify jagged, irregular borders characteristic of atypical lesions.
  - **C (Color Variegation)**: Evaluates multi-chromatic color variance across RGB and HSV spaces.
  - **D (Diameter / Coverage)**: Computes lesion coverage percentage.
- **Texture Roughness & Erythema Index**: Quantifies cutaneous inflammation and scaling.
- **Dual Visual Heatmap Overlays**: Produces both **Lesion Contour & Bounding Box** and **JET Colormap Inflammation Heatmaps**.
- **Care Plans & Specialist Booking**: Direct access to senior Dermatologists and skin care hospitals.

### 3. 🦋 Dedicated Thyroid Health Suite & Lab Interpreter (`/thyroid`)
- **Clinical Symptom Screener**: Differentiates between **Hypothyroidism** (sluggishness, cold intolerance, weight gain, dry skin, hair thinning, goiter) and **Hyperthyroidism** (heat intolerance, weight loss, palpitations, hand tremors, sweating, insomnia).
- **TSH, Free T3 & Free T4 Blood Report Interpreter**: Patient enters blood lab values; PulseAI evaluates against clinical reference standards to diagnose *Euthyroid (Normal)*, *Primary Hypothyroidism*, *Subclinical Hypothyroidism*, *Primary Hyperthyroidism*, or *Subclinical Hyperthyroidism*.
- **Nutrition Protocols**: Evidence-based advice regarding iodine, selenium, goitrogen moderation, and medication timing.
- **Specialist Booking**: Instant appointment scheduling with Endocrinologists.

### 4. ❤️ Dedicated Cardiac Health & Emergency Center (`/cardiac`)
- **Blood Pressure Staging (AHA/ACC 2017 Guidelines)**: Evaluates systolic and diastolic readings (Normal, Elevated, Stage 1, Stage 2, Hypertensive Crisis) with flashing emergency alerts.
- **Chest Pain Triage Screener (Angina vs Reflux vs Musculoskeletal)**: Evaluates crushing central pressure, left arm/jaw radiation, diaphoresis, and exertion triggers to detect acute coronary syndromes.
- **10-Year ASCVD Cardiovascular Risk Calculator**: Computes personalized 10-year risk percentages factoring age, cholesterol, HDL, smoking, and blood pressure.
- **Emergency Heart Attack Protocol**: Step-by-step guidance including 300mg soluble aspirin instructions and 1-click 108/112 dialing.

### 5. 👨‍⚕️ Doctor Consultancy & Appointment Booking (`/consultancy`)
- **Specialty & Symptom-Based Matching**: Matches doctors across Cardiology, Dermatology, Endocrinology, Pulmonology, Gastroenterology, and General Medicine.
- **Doctor Profiles**: Displays qualifications (MD, DM, FRCP), hospital affiliation, experience, patient ratings, consultation fees, and available time slots.
- **Appointment Ledger (`/appointments`)**: Confirms bookings with unique booking codes (`PA-XXXXX`), status tracking, and cancellation controls.

### 6. 🏥 Geolocation-Enabled Nearby Hospital Locator (`/hospitals`)
- **Live GPS Proximity Sorting**: Uses HTML5 Geolocation to calculate distances using the **Haversine Formula**.
- **Hospital Directory**: Details accredited multi-specialty, cardiac catheterization, and trauma centers with:
  - Distance in KM
  - 24/7 Emergency helpline direct dial (`tel:`)
  - Dedicated ambulance response lines
  - ICU bed capacity
  - **1-Click Google Maps Navigation** (`https://www.google.com/maps/search/?api=1&query=...`).

### 7. 📊 Clinical Analytics & Epidemiological Dashboard (`/dashboard`)
- **KPI Metrics**: Total Consultations, Urgent Triages, Average Confidence, Top Condition, and Doctor Bookings.
- **Interactive Chart.js Visualizations**: Condition distribution, triage severity, and symptom frequency ranking.
- **Searchable Consultation Registry**: Filterable logs with CSV export.

---

## 📂 Project Architecture

```
AI_Healthcare_Analysis/
├── app.py                         # Main Flask web application controller
├── train_model.py                 # ML training script (TF-IDF + Logistic Regression)
├── requirements.txt               # Dependencies (Flask, pandas, scikit-learn, OpenCV, numpy)
├── healthcare.db                  # SQLite database (analyses & appointments tables)
│
├── dataset/
│   └── symptoms_disease.csv       # Training dataset with Thyroid, Cardiac, and Skin conditions
│
├── model/ & models/
│   ├── healthcare_model.pkl       # Serialized ML pipeline
│   ├── symptom_model.pkl          # Trained classifier
│   └── tfidf_vectorizer.pkl       # Fitted vocabulary vectorizer
│
├── nlp/
│   └── symptom_prediction.py      # Typo-tolerant NLP taxonomy & ensemble triage engine
│
├── computer_vision/
│   └── image_analysis.py          # OpenCV ABCD skin disease analyzer & JET heatmaps
│
├── data/
│   └── healthcare_providers.py    # Curated specialist doctors, hospitals & Haversine formula
│
├── database/
│   └── database.py                # Schema migrations, analytics queries & appointment booking
│
├── utils/
│   └── report_generator.py        # CSV export & printable patient report summaries
│
├── static/
│   ├── style.css                  # Responsive glassmorphic design system (Dark/Light mode)
│   └── app.js                     # Web Speech API, live AJAX preview, and Chart.js
│
└── templates/
    ├── base.html                  # Responsive navigation header, theme switch, disclaimer
    ├── index.html                 # Symptom checker with voice input & feature cards
    ├── result.html                # Triage assessment with matching doctors & hospitals
    ├── dermatology.html           # Dedicated Skin AI Clinic (ABCD analyzer & heatmaps)
    ├── thyroid.html               # Dedicated Thyroid Suite (Screener & TSH Lab Interpreter)
    ├── cardiac.html               # Dedicated Cardiac Center (BP staging, angina screener)
    ├── consultancy.html           # Doctor consultancy & appointment booking
    ├── appointments.html          # Booked appointments ledger & management
    ├── hospitals.html             # Nearby hospital locator with GPS distance & Google Maps
    ├── dashboard.html             # Clinical analytics dashboard with Chart.js
    └── emergency.html             # Emergency hotline directory & first aid protocols
```

---

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.10+ installed.

### 2. Installation
```bash
# Clone or navigate to the directory
cd AI_Healthcare_Analysis

# Create and activate virtual environment (recommended)
python -m venv venv

# Windows:
venv\Scripts\activate

# Linux / macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. (Optional) Retrain Machine Learning Model
```bash
python train_model.py
```

### 4. Run the Application
```bash
python app.py
```
Open your browser and navigate to:
**`http://127.0.0.1:5000`**

---

## ⚕️ Educational Disclaimer
*PulseAI is designed solely as an academic MCA software prototype demonstrating Artificial Intelligence, NLP, and Computer Vision integration in healthcare informatics. The outputs, predictions, and risk levels are not certified clinical diagnoses or prescriptions. For actual medical emergencies or health concerns, always consult a licensed medical professional or dial emergency services (108 / 112 / 911) immediately.*
