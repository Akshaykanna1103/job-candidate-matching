
import random
import pandas as pd

from pathlib import Path

# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
random.seed(SEED)

BASE_DIR = Path(__file__).resolve().parents[2]

RAW_DIR = BASE_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

CV_OUTPUT = RAW_DIR / "resumes.csv"
JD_OUTPUT = RAW_DIR / "job_descriptions.csv"


# ============================================================
# 2. JOB FAMILY DEFINITIONS
# ============================================================

JOB_FAMILIES = {

    "Data Science": {
        "skills": [
            "Python", "SQL", "Machine Learning",
            "Statistics", "Pandas", "NumPy",
            "Scikit-learn", "Data Visualization",
            "Deep Learning", "Feature Engineering"
        ],
        "tools": [
            "Jupyter", "Matplotlib", "Seaborn"
        ],
        "roles": [
            "Data Science Intern",
            "Junior Data Scientist"
        ],
        "domain": "predictive modelling and statistical analysis"
    },

    "Data Analyst": {
        "skills": [
            "SQL", "Excel", "Power BI", "Tableau",
            "Python", "Data Cleaning", "Reporting",
            "Statistics", "Data Visualization", "ETL"
        ],
        "tools": [
            "Power BI", "Excel", "Tableau"
        ],
        "roles": [
            "Data Analyst",
            "Business Data Analyst"
        ],
        "domain": "business reporting and data analysis"
    },

    "Machine Learning Engineer": {
        "skills": [
            "Python", "Machine Learning", "TensorFlow",
            "PyTorch", "Scikit-learn", "Docker",
            "Model Deployment", "MLOps",
            "Feature Engineering", "REST API"
        ],
        "tools": [
            "Git", "Docker", "MLflow"
        ],
        "roles": [
            "ML Engineer",
            "Junior ML Engineer"
        ],
        "domain": "machine learning model development and deployment"
    },

    "Software Developer": {
        "skills": [
            "Java", "Python", "C++", "Data Structures",
            "Algorithms", "SQL", "Git", "REST API",
            "OOP", "Unit Testing"
        ],
        "tools": [
            "Git", "Maven", "Postman"
        ],
        "roles": [
            "Software Developer",
            "Backend Developer"
        ],
        "domain": "software engineering and backend development"
    },

    "Web Developer": {
        "skills": [
            "HTML", "CSS", "JavaScript", "React",
            "Node.js", "Express.js", "REST API",
            "MongoDB", "MySQL", "Next.js"
        ],
        "tools": [
            "Git", "VS Code", "Postman"
        ],
        "roles": [
            "Web Developer",
            "Frontend Developer"
        ],
        "domain": "web application development"
    },

    "Business Analyst": {
        "skills": [
            "Business Analysis", "Excel", "SQL",
            "Power BI", "Requirements Gathering",
            "Stakeholder Management", "Agile",
            "Documentation", "Process Mapping",
            "Data Visualization"
        ],
        "tools": [
            "Jira", "Confluence", "Excel"
        ],
        "roles": [
            "Business Analyst",
            "Junior Business Analyst"
        ],
        "domain": "business requirements and process improvement"
    }
}


# ============================================================
# 3. SYNTHETIC CV GENERATION
# ============================================================

def generate_cv(candidate_id, family, profile):

    skills = profile["skills"]

    selected_skills = random.sample(
        skills,
        k=random.randint(5, len(skills))
    )

    experience_years = random.randint(0, 7)

    education_options = [
        "BSc Computer Science",
        "BTech Information Technology",
        "MSc Data Science",
        "BSc Mathematics",
        "MSc Computer Science"
    ]

    summary = (
        f"Motivated professional interested in "
        f"{profile['domain']}. Experienced in working "
        f"with {', '.join(selected_skills[:4])}."
    )

    experience = (
        f"Worked on projects involving "
        f"{', '.join(selected_skills)}. "
        f"Used {', '.join(profile['tools'])} "
        f"to solve practical technical problems."
    )

    projects = (
        f"Completed practical projects related to "
        f"{profile['domain']}, using "
        f"{', '.join(selected_skills[:5])}."
    )

    education = random.choice(education_options)

    raw_text = " ".join([
        summary,
        experience,
        projects,
        f"Education: {education}."
    ])

    return {

        "candidate_id": candidate_id,

        "job_family": family,

        "job_title": random.choice(profile["roles"]),

        "skills": ", ".join(selected_skills),

        "experience_years": experience_years,

        "education": education,

        "summary": summary,

        "experience_text": experience,

        "projects": projects,

        "raw_text": raw_text
    }


# ============================================================
# 4. JOB DESCRIPTION GENERATION
# ============================================================

def generate_jd(family, profile):

    skills = ", ".join(profile["skills"])

    paragraphs = [

        # Paragraph 1: Introduction
        (
            f"We are looking for a motivated professional "
            f"to join our {family} team. The successful "
            f"candidate will contribute to projects involving "
            f"{profile['domain']}. This position requires "
            f"strong analytical thinking, problem solving "
            f"and communication abilities."
        ),

        # Paragraph 2: Technical requirements
        (
            f"The candidate should demonstrate practical "
            f"knowledge of {skills}. They should understand "
            f"how these technologies are applied in real-world "
            f"projects and should be comfortable working "
            f"with technical teams and business stakeholders."
        ),

        # Paragraph 3: Responsibilities
        (
            f"Responsibilities include designing solutions, "
            f"analysing requirements, developing technical "
            f"components, maintaining documentation and "
            f"collaborating with other team members. The "
            f"candidate should be able to identify problems, "
            f"evaluate possible solutions and communicate "
            f"their findings clearly."
        ),

        # Paragraph 4: Education and experience
        (
            f"A bachelor's or master's degree in a relevant "
            f"discipline is preferred. Candidates with academic "
            f"projects, internships or practical experience "
            f"will also be considered. Experience with "
            f"collaborative development, version control "
            f"and structured problem solving is beneficial."
        ),

        # Paragraph 5: Candidate expectations
        (
            f"The ideal applicant is curious, adaptable and "
            f"interested in continuous learning. They should "
            f"be capable of managing assigned tasks, meeting "
            f"project deadlines and contributing to a supportive "
            f"team environment. The position provides an "
            f"opportunity to develop professional skills "
            f"and contribute to meaningful projects."
        ),

        # Paragraph 6: Additional requirements
        (
            f"The recruitment team values candidates who can "
            f"demonstrate their knowledge through practical "
            f"assignments and clearly explain their technical "
            f"decisions. Applicants should also demonstrate "
            f"attention to detail, responsible problem solving, "
            f"professional communication and the ability to "
            f"adapt to changing project requirements. Previous "
            f"internships and academic projects are considered "
            f"valuable evidence of applied knowledge."
        ),

        # Paragraph 7: Working environment
        (
            f"Successful candidates will work in an environment "
            f"that encourages collaboration, knowledge sharing "
            f"and continuous improvement. They should be able "
            f"to document their work, communicate progress "
            f"and accept constructive feedback. The ability "
            f"to prioritise tasks, investigate unfamiliar "
            f"problems and develop practical solutions is "
            f"important. Candidates should also understand "
            f"the importance of accuracy, reliability and "
            f"maintaining professional standards throughout "
            f"the project lifecycle."
        )
    ]

    jd_text = " ".join(paragraphs)

    return jd_text


# ============================================================
# 5. DATASET VALIDATION
# ============================================================

def validate_datasets(cv_df, jd_df):

    print("\n" + "=" * 60)
    print("DATASET VALIDATION")
    print("=" * 60)

    # CV count
    assert len(cv_df) == 300, (
        "Expected exactly 300 CV records."
    )

    # JD count
    assert len(jd_df) == 6, (
        "Expected exactly 6 job descriptions."
    )

    # Unique candidates
    assert cv_df["candidate_id"].is_unique, (
        "Duplicate candidate IDs detected."
    )

    # Six job families
    assert cv_df["job_family"].nunique() == 6

    assert jd_df["job_family"].nunique() == 6

    # Exactly 50 CVs per family
    family_counts = cv_df["job_family"].value_counts()

    assert (family_counts == 50).all(), (
        "Each job family must contain 50 CVs."
    )

    # JD word count
    assert jd_df["word_count"].between(200, 400).all(), (
        "Job descriptions must contain 200-400 words."
    )

    # Missing values
    assert not cv_df.isnull().any().any(), (
        "Missing values detected in CV dataset."
    )

    assert not jd_df.isnull().any().any(), (
        "Missing values detected in JD dataset."
    )

    # Non-empty text
    assert cv_df["raw_text"].str.strip().ne("").all()

    assert jd_df["jd_text"].str.strip().ne("").all()

    print("\n[PASS] CV count = 300")

    print("[PASS] JD count = 6")

    print("[PASS] Unique candidate IDs")

    print("[PASS] Six job families")

    print("[PASS] 50 CVs per job family")

    print("[PASS] JD word counts between 200 and 400")

    print("[PASS] No missing values")

    print("[PASS] No empty text records")

    print("\nALL DATASET VALIDATIONS PASSED")


# ============================================================
# 6. MAIN PIPELINE
# ============================================================

def main():

    print("\nSTARTING SYNTHETIC DATA GENERATION")

    print("=" * 60)

    cv_records = []

    jd_records = []

    candidate_number = 1

    # --------------------------------------------------------
    # Generate CVs and JDs
    # --------------------------------------------------------

    for family, profile in JOB_FAMILIES.items():

        print(f"\nGenerating data for: {family}")

        # 50 CVs per job family
        for _ in range(50):

            candidate_id = f"CAND_{candidate_number:04d}"

            cv = generate_cv(
                candidate_id,
                family,
                profile
            )

            cv_records.append(cv)

            candidate_number += 1

        # One JD per job family
        jd_text = generate_jd(
            family,
            profile
        )

        jd_records.append({

            "jd_id": f"JD_{len(jd_records) + 1:03d}",

            "job_family": family,

            "jd_text": jd_text,

            "word_count": len(jd_text.split())

        })

    # --------------------------------------------------------
    # Convert to DataFrames
    # --------------------------------------------------------

    cv_df = pd.DataFrame(cv_records)

    jd_df = pd.DataFrame(jd_records)

    # --------------------------------------------------------
    # Validate datasets
    # --------------------------------------------------------

    validate_datasets(cv_df, jd_df)

    # --------------------------------------------------------
    # Save CSV files
    # --------------------------------------------------------

    cv_df.to_csv(
        CV_OUTPUT,
        index=False
    )

    jd_df.to_csv(
        JD_OUTPUT,
        index=False
    )

    # --------------------------------------------------------
    # Display statistics
    # --------------------------------------------------------

    print("\n" + "=" * 60)

    print("DATA GENERATION SUMMARY")

    print("=" * 60)

    print("\nCV dataset shape:", cv_df.shape)

    print("JD dataset shape:", jd_df.shape)

    print("\nCV distribution:")

    print(
        cv_df["job_family"].value_counts()
    )

    print("\nJD word counts:")

    print(
        jd_df[["job_family", "word_count"]].to_string(
            index=False
        )
    )

    print("\nSaved files:")

    print(CV_OUTPUT)

    print(JD_OUTPUT)

    print("\n" + "=" * 60)

    print("DATA GENERATION COMPLETED SUCCESSFULLY")

    print("=" * 60)


# ============================================================
# 7. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
