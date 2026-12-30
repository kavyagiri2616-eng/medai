# 🩺 MediBot — AI Medical Chatbot

A production-ready medical chatbot powered by **API-based Generation** with support for **5 Indian languages** and a full **Admin Panel**.

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     MediBot System                          │
├──────────────────┬──────────────────────────────────────────┤
│   Frontend       │   Backend (FastAPI + Python)             │
│  ─────────       │  ───────────────────────────             │
│  index.html      │   LangChain   →  LLM Integration         │
│  admin.html      │   Groq API    →  LLM (llama3-70b)        │
│                  │   HuggingFace →  Embeddings (if needed)  │
└──────────────────┴──────────────────────────────────────────┘
```

## 🚀 Quick Start

### 1. Get a Groq API Key
1. Go to [https://console.groq.com](https://console.groq.com)
2. Sign up / log in → Create an API Key
3. Copy the key (starts with `gsk_…`)

### 2. Setup Backend

```bash
cd backend

# Create virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your GROQ_API_KEY and ADMIN_KEY

# Start the server
cd "e:\medical chatbot\backend"; .\env\Scripts\activate; uvicorn app:app --reload --port 8000
```

### 3. Open Frontend

Simply open `frontend/index.html` in your browser.
*(No build step required — pure HTML/CSS/JS)*

Or serve with a simple HTTP server:
```bash
cd frontend
python -m http.server 3000
# Open http://localhost:3000
```

---

## 📁 Project Structure

```
medical_chatbot/
├── backend/
│   ├── app.py                 # FastAPI backend (main)
│   ├── requirements.txt       # Python dependencies
│   ├── .env.example           # Environment variables template
│   ├── uploads/               # Uploaded medical documents
│   └── documents_meta.json    # Document metadata
│
└── frontend/
    ├── index.html             # Main chat interface
    └── admin.html             # Admin panel
```

---

## 🌐 Language Support

| Language   | Script       | Trigger       |
|------------|-------------|----------------|
| English    | Latin        | Default        |
| Tamil      | தமிழ்        | தமிழ் button   |
| Kannada    | ಕನ್ನಡ        | ಕನ್ನಡ button   |
| Telugu     | తెలుగు       | తెలుగు button  |
| Malayalam  | മലയാളം       | മലയാളം button  |

---

## 🔌 API Endpoints

### Public
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | System health check |
| POST | `/chat` | Send a message (API response) |
| GET | `/history/{session_id}` | Get chat history |
| DELETE | `/history/{session_id}` | Clear session |

### Admin (require `admin_key`)
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/admin/upload` | Upload & index a document |
| GET | `/admin/documents` | List all indexed documents |
| DELETE | `/admin/document` | Delete a document + rebuild index |
| GET | `/admin/stats` | System statistics |
| GET | `/admin/sessions` | List active sessions |
| GET | `/admin/session/{id}` | View session messages |

---

## 🔧 Configuration

Edit `backend/.env`:

```env
GROQ_API_KEY=gsk_your_actual_key_here
ADMIN_KEY=your_secure_admin_password
```

---

## � AI Pipeline Details

1. **Query Processing** → User question analyzed for medical relevance using comprehensive keyword detection
2. **Medical Intent Recognition** → Advanced pattern matching for symptoms, conditions, treatments, and body parts
3. **Language Detection** → Support for 5 Indian languages
4. **LLM Generation** → Groq `llama3-70b-8192` generates medical answers
5. **Response Formatting** → Clear, concise medical guidance in requested language

**Enhanced Medical Recognition:** The system now recognizes over 200 medical terms including specific conditions (appendix, ulcer, tumor), symptoms, body parts, medications, and medical procedures.

---

## 🔐 Default Credentials

- **Admin Key**: `admin123` (change in `.env` before production!)

---

## 🏥 Recommended Medical Documents to Upload

- Clinical Practice Guidelines (CPG)
- WHO Disease Fact Sheets
- Drug formularies & medication guides
- First Aid handbooks
- Medical symptom reference sheets
- Nutrition & wellness guidelines

---

## 🩺 Medical Recognition Features

MediBot now recognizes a comprehensive range of medical topics:

- **Specific Conditions**: Appendix, ulcer, tumor, arthritis, migraine, diabetes, cancer, etc.
- **Body Parts & Organs**: Heart, brain, liver, kidney, stomach, lungs, skin, bones, etc.
- **Symptoms & Signs**: Pain, fever, cough, nausea, dizziness, fatigue, swelling, etc.
- **Medical Procedures**: Surgery, biopsy, MRI, CT scan, endoscopy, chemotherapy, etc.
- **Medications**: Antibiotics, painkillers, insulin, steroids, vitamins, etc.
- **Medical Specialties**: Cardiology, neurology, dermatology, oncology, etc.

The chatbot uses advanced pattern matching to identify medical intent, including:
- Direct medical term recognition
- Symptom descriptions ("my stomach hurts")
- Treatment questions ("how to treat ulcers")
- Diagnostic queries ("what causes tumors")

MediBot is for **educational and informational purposes only**.
It is **NOT a substitute** for professional medical advice, diagnosis, or treatment.
Always consult a qualified healthcare provider for medical decisions.
For emergencies, call **108** (India) immediately.
