# Salesforce Resume Screening & ML Classification System

## 📝 Problem Statement

Large organizations receive hundreds of resumes for every Salesforce Engineer vacancy. Manual screening is time-consuming, inconsistent, and biased.  
**Objective:** Build an automated pipeline to:
- Parse 100–200 resumes (PDF/DOCX/TXT)
- Extract structured information (skills, experience, education, certifications, keywords, contacts)
- Match resumes to a provided Salesforce Engineer job description (JD)
- Score and classify resumes as "Highly Relevant", "Moderate", or "Irrelevant"
- Output results and visualize analysis with top-candidate ranking, keyword cloud, skill distribution (via dashboard)

---

## 💡 Approach & Technologies Used

### 1. **Resume Parsing and Feature Extraction (NLP)**
- Used `spaCy` NER, regex, and keyword matching for extracting name, contact info, skills, experience, education, certifications.
- Supported multi-format parsing (`PyPDF2`, `python-docx`, plain text).

### 2. **Job Matching using NLP**
- Used `TF-IDF vectorization` (`sklearn`) to compute cosine similarity between resume text and job description.
- Engineered features: number of matching skills, years of experience, certification count, education level.

### 3. **Classification & Ranking (ML + Heuristics)**
- Created a synthetic, labeled dataset for model training using diverse generated resumes.
- Performed feature engineering with both structured (numeric/categorical) and TF-IDF text features.
- Trained a `Random Forest` classifier (sklearn) to assign resumes to relevance classes, increasing precision over rule-thresholds alone.
- Provided additional traditional (rule-based) weighted scoring for interpretability.

### 4. **Dashboard & Visualization**
- Interactive analytics dashboard built with `Streamlit` for real-time filtering, skill word cloud, experience & location breakdown, candidate list export, and custom report generation.

**Why this approach?**   
- NLP ensures reliable, explainable feature extraction and skill-based matching.
- ML enables robust pattern learning, overcoming rule-only limitations and improving classification accuracy, especially with ambiguous/complex profiles.
- Combined, they deliver both transparency and strong predictive performance.

---



### Key Capabilities
- ✅ Process 100-200 resumes automatically
- ✅ Extract structured data (25% evaluation weight)
- ✅ ML-based job matching (30% evaluation weight)  
- ✅ Clean code structure (20% evaluation weight)
- ✅ Interactive dashboard (15% evaluation weight)
- ✅ Bonus features (10% evaluation weight)

## 🚀 Quick Start

[52]

### 1. Environment Setup
   python -m venv venv

   venv\Scripts\activate


### 2. Install Dependencies
   pip install -r requirements.txt


### 3. Download NLP Models
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"


### 4. Run Main Processing Pipeline
python main.py


### 5. Launch Interactive Dashboard
streamlit run dashboard.py