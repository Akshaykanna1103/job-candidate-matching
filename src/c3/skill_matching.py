
from rapidfuzz import fuzz

from .skill_lexicon import normalize_skill, extract_skills


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

FUZZY_THRESHOLD = 90

MIN_FUZZY_SKILL_LENGTH = 5

JACCARD_WEIGHT = 0.5
FUZZY_WEIGHT = 0.5


# --------------------------------------------------
# 2. NORMALIZE SKILL LISTS
# --------------------------------------------------

def normalize_skill_list(skills):

    normalized = []

    for skill in skills:

        canonical = normalize_skill(skill)

        if canonical:
            normalized.append(canonical)

    return list(dict.fromkeys(normalized))


# --------------------------------------------------
# 3. JACCARD SIMILARITY
# --------------------------------------------------

def jaccard_similarity(jd_skills, cv_skills):

    jd_set = set(normalize_skill_list(jd_skills))
    cv_set = set(normalize_skill_list(cv_skills))

    if not jd_set or not cv_set:
        return 0.0

    intersection = jd_set.intersection(cv_set)
    union = jd_set.union(cv_set)

    return len(intersection) / len(union)


# --------------------------------------------------
# 4. FUZZY SKILL MATCHING
# --------------------------------------------------

def fuzzy_skill_matching(
    jd_skills,
    cv_skills,
    threshold=FUZZY_THRESHOLD,
):

    jd_list = normalize_skill_list(jd_skills)
    cv_list = normalize_skill_list(cv_skills)

    candidate_matches = []

    for jd_skill in jd_list:

        for cv_skill in cv_list:

            # Exact canonical match
            if jd_skill == cv_skill:

                score = 100.0
                match_type = "exact"

            else:

                # Avoid fuzzy matching very short skills.
                # Short terms can produce unreliable matches.

                if (
                    len(jd_skill) < MIN_FUZZY_SKILL_LENGTH
                    or len(cv_skill) < MIN_FUZZY_SKILL_LENGTH
                ):
                    continue

                score = float(
                    fuzz.ratio(jd_skill, cv_skill)
                )

                match_type = "fuzzy"

            if score >= threshold:

                candidate_matches.append({
                    "jd_skill": jd_skill,
                    "cv_skill": cv_skill,
                    "similarity": round(score, 2),
                    "match_type": match_type,
                })

    # Prefer the highest similarity.
    candidate_matches.sort(
        key=lambda item: (
            item["similarity"],
            item["jd_skill"],
        ),
        reverse=True,
    )

    selected_matches = []

    matched_jd = set()
    matched_cv = set()

    # One-to-one matching.
    for match in candidate_matches:

        jd_skill = match["jd_skill"]
        cv_skill = match["cv_skill"]

        if (
            jd_skill not in matched_jd
            and cv_skill not in matched_cv
        ):

            selected_matches.append(match)

            matched_jd.add(jd_skill)
            matched_cv.add(cv_skill)

    fuzzy_score = (
        len(selected_matches) / len(jd_list)
        if jd_list else 0.0
    )

    return {
        "fuzzy_score": fuzzy_score,
        "matched_count": len(selected_matches),
        "jd_skill_count": len(jd_list),
        "cv_skill_count": len(cv_list),
        "matches": selected_matches,

        "unmatched_jd_skills": [
            skill for skill in jd_list
            if skill not in matched_jd
        ],

        "unmatched_cv_skills": [
            skill for skill in cv_list
            if skill not in matched_cv
        ],
    }


# --------------------------------------------------
# 5. COMBINED SKILL MATCHING
# --------------------------------------------------

def combined_skill_matching(
    jd_skills,
    cv_skills,
    threshold=FUZZY_THRESHOLD,
):

    jd_list = normalize_skill_list(jd_skills)
    cv_list = normalize_skill_list(cv_skills)

    jaccard_score = jaccard_similarity(
        jd_list,
        cv_list,
    )

    fuzzy_result = fuzzy_skill_matching(
        jd_list,
        cv_list,
        threshold,
    )

    fuzzy_score = fuzzy_result["fuzzy_score"]

    combined_score = (
        JACCARD_WEIGHT * jaccard_score
        + FUZZY_WEIGHT * fuzzy_score
    )

    return {
        "jaccard_score": round(jaccard_score, 4),
        "fuzzy_score": round(fuzzy_score, 4),
        "combined_score": round(combined_score, 4),
        "matched_count": fuzzy_result["matched_count"],
        "matches": fuzzy_result["matches"],

        "unmatched_jd_skills": (
            fuzzy_result["unmatched_jd_skills"]
        ),

        "unmatched_cv_skills": (
            fuzzy_result["unmatched_cv_skills"]
        ),
    }


# --------------------------------------------------
# 6. TEXT-BASED SKILL MATCHING
# --------------------------------------------------

def match_skill_texts(jd_text, cv_text):

    jd_skills = extract_skills(jd_text)
    cv_skills = extract_skills(cv_text)

    result = combined_skill_matching(
        jd_skills,
        cv_skills,
    )

    # Preserve the existing C8 output structure.

    result["jd_skills"] = jd_skills
    result["cv_skills"] = cv_skills

    return result


# --------------------------------------------------
# 7. SECTION-AWARE SKILL MATCHING
# --------------------------------------------------

def match_skill_sections(jd_text, cv_sections):

    jd_skills = extract_skills(jd_text)

    section_skills = {}

    evidence_by_skill = {}

    all_cv_skills = []

    # Extract skills independently from each section.

    for section_name, section_text in cv_sections.items():

        extracted = extract_skills(section_text)

        section_skills[section_name] = extracted

        for skill in extracted:

            if skill not in evidence_by_skill:
                evidence_by_skill[skill] = []

            evidence_by_skill[skill].append(
                section_name
            )

            all_cv_skills.append(skill)

    # Deduplicate while preserving order.

    all_cv_skills = list(
        dict.fromkeys(all_cv_skills)
    )

    result = combined_skill_matching(
        jd_skills,
        all_cv_skills,
    )

    # Attach evidence sources to every match.

    for match in result["matches"]:

        cv_skill = match["cv_skill"]

        match["evidence_sources"] = (
            evidence_by_skill.get(cv_skill, [])
        )

    result["jd_skills"] = jd_skills

    result["cv_skills"] = all_cv_skills

    result["section_skills"] = section_skills

    result["skill_evidence"] = evidence_by_skill

    return result


# --------------------------------------------------
# 8. MAIN TEST
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 65)
    print("SKILL MATCHING VALIDATION")
    print("=" * 65)

    jd_skills = [
        "Python",
        "Machine Learning",
        "SQL",
        "scikit-learn",
        "Natural Language Processing",
        "Docker",
    ]

    cv_skills = [
        "Python",
        "ML",
        "PostgreSQL",
        "sklearn",
        "NLP",
        "Docker",
    ]

    print("\nJOB DESCRIPTION SKILLS:")
    print(jd_skills)

    print("\nCANDIDATE SKILLS:")
    print(cv_skills)

    result = combined_skill_matching(
        jd_skills,
        cv_skills,
    )

    print("\nJACCARD SCORE:")
    print(result["jaccard_score"])

    print("\nFUZZY SCORE:")
    print(result["fuzzy_score"])

    print("\nCOMBINED SCORE:")
    print(result["combined_score"])

    print("\nMATCHED SKILLS:")

    for match in result["matches"]:
        print(match)

    print("\nUNMATCHED JD SKILLS:")
    print(result["unmatched_jd_skills"])

    print("\nUNMATCHED CV SKILLS:")
    print(result["unmatched_cv_skills"])

    # Section-aware matching test

    print("\n" + "=" * 65)
    print("SECTION-AWARE MATCHING TEST")
    print("=" * 65)

    sample_jd = """
    Python, Machine Learning, SQL, Docker,
    Deep Learning and TensorFlow.
    """

    sample_sections = {
        "skills": "Python, SQL, TensorFlow",

        "experience": (
            "Worked on machine learning model development "
            "using Python and Docker."
        ),

        "projects": (
            "Developed a deep learning project "
            "using TensorFlow."
        ),

        "education": "MSc Data Science",

        "summary": (
            "Interested in machine learning "
            "and software development."
        ),
    }

    section_result = match_skill_sections(
        sample_jd,
        sample_sections,
    )

    print("\nSECTION MATCH SCORE:")
    print(section_result["combined_score"])

    print("\nMATCHED SKILLS WITH EVIDENCE:")

    for match in section_result["matches"]:
        print(match)

    print("\nUNMATCHED JD SKILLS:")
    print(section_result["unmatched_jd_skills"])

    print("\nSKILL MATCHING VALIDATION COMPLETED")
