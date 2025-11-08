import streamlit as st
import pdfplumber
import spacy
import re
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
import numpy as np
from io import BytesIO

# Load spaCy model for NLP
nlp = spacy.load("en_core_web_sm")

# Predefined job categories and their required skills
JOB_CATEGORIES = [
    "Software Engineer",
    "Marketing",
    "Data Analyst",
    "Project Manager",
    "Graphic Designer"
]

REQUIRED_SKILLS = {
    "Software Engineer": ["python", "java", "sql", "machine learning", "git", "agile"],
    "Marketing": ["seo", "content marketing", "social media", "analytics", "branding"],
    "Data Analyst": ["excel", "sql", "python", "tableau", "statistics", "data visualization"],
    "Project Manager": ["agile", "scrum", "leadership", "risk management", "communication"],
    "Graphic Designer": ["photoshop", "illustrator", "ui/ux", "typography", "branding"]
}

# Sample training data for BPNN (in real scenario, use a larger dataset)
# Each entry: (resume_text, category)
TRAIN_DATA = [
                 ("Experienced in Python, Java, and SQL. Built machine learning models.", "Software Engineer"),
                 ("Skilled in SEO, content creation, and social media marketing.", "Marketing"),
                 ("Proficient in Excel, SQL, and data visualization with Tableau.", "Data Analyst"),
                 ("Led projects using Agile and Scrum methodologies.", "Project Manager"),
                 ("Expert in Photoshop and Illustrator for UI/UX design.", "Graphic Designer"),
                 # Add more samples for better training...
             ] * 20  # Duplicate for demo purposes

# Preprocess training data
texts, labels = zip(*TRAIN_DATA)
vectorizer = TfidfVectorizer(max_features=100)
X_train = vectorizer.fit_transform(texts).toarray()

label_encoder = LabelEncoder()
y_train = label_encoder.fit_transform(labels)


# Define BPNN model
class BPNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(BPNN, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.softmax(self.fc2(x))
        return x


# Train the model (in real app, load pre-trained)
input_size = X_train.shape[1]
hidden_size = 50
output_size = len(JOB_CATEGORIES)

model = BPNN(input_size, hidden_size, output_size)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.long)

for epoch in range(100):  # Train for 100 epochs
    optimizer.zero_grad()
    outputs = model(X_train_tensor)
    loss = criterion(outputs, y_train_tensor)
    loss.backward()
    optimizer.step()


# Function to extract text from PDF
def extract_text_from_pdf(pdf_file):
    text = ""
    with pdfplumber.open(pdf_file) as pdf:
        for page in pdf.pages:
            text += page.extract_text() or ""
    return text


# Clean text
def clean_text(text):
    text = re.sub(r'\s+', ' ', text)  # Remove extra spaces
    text = re.sub(r'[^\w\s]', '', text)  # Remove punctuation
    text = text.lower()  # Lowercase
    return text


# Parse resume: find name, email, phone, sections
def parse_resume(text):
    doc = nlp(text)

    name = None
    email = None
    phone = None
    skills = []
    education = []
    experience = []

    # Extract entities using spaCy NER
    for ent in doc.ents:
        if ent.label_ == "PERSON" and not name:
            name = ent.text
        elif ent.label_ == "EMAIL":
            email = ent.text
        elif ent.label_ == "PHONE":
            phone = ent.text

    # Heuristic section splitting (simple rule-based)
    sections = re.split(r'(skills|education|experience|projects)', text.lower())
    for i in range(1, len(sections), 2):
        section_name = sections[i]
        section_content = sections[i + 1].strip()
        if section_name == "skills":
            skills = [s.strip() for s in section_content.split(',') if s.strip()]
        elif section_name == "education":
            education = section_content.split('\n')[:3]  # Top 3 lines
        elif section_name == "experience":
            experience = section_content.split('\n')[:5]  # Top 5 lines

    # Keyword-based skills detection (programming, tools, soft skills)
    all_skills = set(REQUIRED_SKILLS["Software Engineer"] + REQUIRED_SKILLS["Marketing"] +
                     REQUIRED_SKILLS["Data Analyst"] + REQUIRED_SKILLS["Project Manager"] +
                     REQUIRED_SKILLS["Graphic Designer"])
    detected_skills = [skill for skill in all_skills if skill in text.lower()]
    skills.extend(detected_skills)
    skills = list(set(skills))  # Unique

    return {
        "name": name,
        "email": email,
        "phone": phone,
        "skills": skills,
        "education": education,
        "experience": experience,
        "clean_text": clean_text(text)
    }


# Classify resume using BPNN
def classify_resume(text):
    vec = vectorizer.transform([text]).toarray()
    vec_tensor = torch.tensor(vec, dtype=torch.float32)
    with torch.no_grad():
        output = model(vec_tensor)
        pred = torch.argmax(output, dim=1).item()
    return label_encoder.inverse_transform([pred])[0]


# Compute skill match score
def compute_skill_match(resume_skills, job_category):
    required = set(REQUIRED_SKILLS.get(job_category, []))
    resume_set = set(s.lower() for s in resume_skills)
    matched = required.intersection(resume_set)
    score = (len(matched) / len(required)) * 100 if required else 0
    return score, list(matched)


# ATS-style scoring
def ats_score(parsed_resume, job_category):
    skills_score, _ = compute_skill_match(parsed_resume["skills"], job_category)
    experience_score = 80 if parsed_resume["experience"] else 0  # Simple check
    education_score = 70 if parsed_resume["education"] else 0
    keyword_score = skills_score  # Reuse
    overall = (skills_score + experience_score + education_score + keyword_score) / 4
    return {
        "skills": skills_score,
        "experience": experience_score,
        "education": education_score,
        "keywords": keyword_score,
        "overall": overall
    }


# Strengths and suggestions
def get_feedback(ats_scores, matched_skills):
    strengths = f"Strong in skills: {', '.join(matched_skills)}" if matched_skills else "No strong skills detected."
    suggestions = []
    if ats_scores["skills"] < 50:
        suggestions.append("Add more relevant skills.")
    if ats_scores["experience"] < 50:
        suggestions.append("Elaborate on experience.")
    if ats_scores["education"] < 50:
        suggestions.append("Include education details.")
    return strengths, suggestions


# Streamlit App
st.title("AI-Powered Resume Analyzer")

# Privacy option
mask_personal = st.checkbox("Mask Personal Info (Name, Email, Phone) for Privacy")

# Job category selection
selected_job = st.selectbox("Select Target Job Category", JOB_CATEGORIES)

# File uploader
uploaded_file = st.file_uploader("Upload PDF Resume", type="pdf")

if uploaded_file:
    with st.spinner("Processing Resume..."):
        pdf_bytes = BytesIO(uploaded_file.read())
        raw_text = extract_text_from_pdf(pdf_bytes)
        parsed = parse_resume(raw_text)

        # Mask personal info if requested
        if mask_personal:
            display_name = "Candidate"
            display_email = "Hidden"
            display_phone = "Hidden"
        else:
            display_name = parsed["name"] or "Not Found"
            display_email = parsed["email"] or "Not Found"
            display_phone = parsed["phone"] or "Not Found"

        # Classify
        predicted_category = classify_resume(parsed["clean_text"])

        # Skill matching
        match_score, matched_skills = compute_skill_match(parsed["skills"], selected_job)

        # ATS scores
        scores = ats_score(parsed, selected_job)

        # Feedback
        strengths, suggestions = get_feedback(scores, matched_skills)

    # Display results
    st.header("Extracted Personal Info")
    st.write(f"Name: {display_name}")
    st.write(f"Email: {display_email}")
    st.write(f"Phone: {display_phone}")

    st.header("Resume Text Preview")
    st.text_area("Extracted Text", raw_text, height=200)

    st.header("Detected Skills")
    for skill in parsed["skills"]:
        st.info(skill)

    st.header("Classification")
    st.write(f"Predicted Job Category: {predicted_category}")

    st.header("Job-Skill Matching")
    st.write(f"Match Score for {selected_job}: {match_score:.2f}%")
    st.write(f"Matched Skills: {', '.join(matched_skills)}")

    st.header("ATS-Style Score Breakdown")
    st.write(f"Skills Score: {scores['skills']:.2f}%")
    st.write(f"Experience Check: {scores['experience']:.2f}%")
    st.write(f"Education Check: {scores['education']:.2f}%")
    st.write(f"Keyword Matching: {scores['keywords']:.2f}%")
    st.write(f"Overall Score: {scores['overall']:.2f}%")

    st.header("Strengths & Suggestions")
    st.subheader("Strengths")
    st.write(strengths)
    st.subheader("Suggestions")
    for sug in suggestions:
        st.write(f"- {sug}")

# Bonus: Heuristics for name detection (already in parse_resume using NER)
# For fonts/structure, pdfplumber can extract more, but simplified here.