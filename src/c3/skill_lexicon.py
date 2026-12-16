
import re


# --------------------------------------------------
# 1. SKILL LEXICON
# --------------------------------------------------

SKILL_LEXICON = {

    # Programming languages
    "python": [
        "python",
        "python3",
    ],

    "java": [
        "java",
        "core java",
    ],

    "javascript": [
        "javascript",
        "js",
        "ecmascript",
    ],

    "typescript": [
        "typescript",
    ],

    "c++": [
        "c++",
        "cpp",
    ],

    "c#": [
        "c#",
        "c sharp",
    ],

    # Machine learning and AI
    "machine learning": [
        "machine learning",
        "ml",
        "machine-learning",
    ],

    "deep learning": [
        "deep learning",
        "dl",
        "deep-learning",
    ],

    "artificial intelligence": [
        "artificial intelligence",
        "ai",
    ],

    "natural language processing": [
        "natural language processing",
        "nlp",
        "natural-language-processing",
    ],

    "computer vision": [
        "computer vision",
    ],

    "neural networks": [
        "neural networks",
        "neural network",
    ],

    "tensorflow": [
        "tensorflow",
        "tf",
    ],

    "pytorch": [
        "pytorch",
        "torch",
    ],

    "scikit-learn": [
        "scikit-learn",
        "sklearn",
        "scikit learn",
    ],

    "opencv": [
        "opencv",
        "open cv",
    ],

    "keras": [
        "keras",
    ],

    # Data science and analytics
    "data science": [
        "data science",
        "data-science",
    ],

    "data analysis": [
        "data analysis",
        "data analytics",
        "data analyst",
    ],

    "statistics": [
        "statistics",
        "statistical analysis",
    ],

    "data visualization": [
        "data visualization",
        "data visualisation",
        "data viz",
    ],

    "power bi": [
        "power bi",
        "powerbi",
    ],

    "tableau": [
        "tableau",
    ],

    "excel": [
        "excel",
        "microsoft excel",
        "ms excel",
    ],

    # Databases
    "sql": [
        "sql",
        "structured query language",
    ],

    "mysql": [
        "mysql",
        "my sql",
    ],

    "postgresql": [
        "postgresql",
        "postgres",
    ],

    "mongodb": [
        "mongodb",
        "mongo db",
    ],

    "redis": [
        "redis",
    ],

    "oracle database": [
        "oracle database",
        "oracle db",
    ],

    # Web development
    "html": [
        "html",
        "html5",
    ],

    "css": [
        "css",
        "css3",
    ],

    "react": [
        "react",
        "react.js",
        "reactjs",
    ],

    "angular": [
        "angular",
        "angular.js",
        "angularjs",
    ],

    "vue.js": [
        "vue",
        "vue.js",
        "vuejs",
    ],

    "node.js": [
        "node.js",
        "nodejs",
    ],

    "express.js": [
        "express",
        "express.js",
        "expressjs",
    ],

    "next.js": [
        "next.js",
        "nextjs",
    ],

    # Backend and APIs
    "spring boot": [
        "spring boot",
        "springboot",
    ],

    "django": [
        "django",
    ],

    "flask": [
        "flask",
    ],

    "fastapi": [
        "fastapi",
        "fast api",
    ],

    "rest api": [
        "rest api",
        "restful api",
        "rest apis",
        "restful apis",
    ],

    "graphql": [
        "graphql",
        "graph ql",
    ],

    # Cloud and DevOps
    "amazon web services": [
        "amazon web services",
        "aws",
    ],

    "microsoft azure": [
        "microsoft azure",
        "azure",
    ],

    "google cloud platform": [
        "google cloud platform",
        "gcp",
        "google cloud",
    ],

    "docker": [
        "docker",
    ],

    "kubernetes": [
        "kubernetes",
        "k8s",
    ],

    "jenkins": [
        "jenkins",
    ],

    "git": [
        "git",
    ],

    "github": [
        "github",
    ],

    "linux": [
        "linux",
    ],

    # Big data
    "apache spark": [
        "apache spark",
        "pyspark",
        "py spark",
    ],

    "apache kafka": [
        "apache kafka",
        "kafka",
    ],

    "hadoop": [
        "hadoop",
        "apache hadoop",
    ],

    # NLP and LLM-related technologies
    "large language models": [
        "large language models",
        "large language model",
        "llm",
        "llms",
    ],

    "retrieval augmented generation": [
        "retrieval augmented generation",
        "retrieval-augmented generation",
        "rag",
    ],

    "langchain": [
        "langchain",
    ],

    "vector databases": [
        "vector databases",
        "vector database",
        "vector db",
        "vector dbs",
    ],

    "faiss": [
        "faiss",
    ],

    # Software engineering
    "object oriented programming": [
        "object oriented programming",
        "object-oriented programming",
        "oop",
    ],

    "data structures and algorithms": [
        "data structures and algorithms",
        "data structures",
        "dsa",
    ],

    "software development": [
        "software development",
        "software engineering",
    ],

    "agile": [
        "agile",
        "agile methodology",
    ],

    "scrum": [
        "scrum",
    ],
}


# --------------------------------------------------
# 2. BUILD REVERSE LOOKUP
# --------------------------------------------------

def build_reverse_lexicon():

    reverse_lexicon = {}

    for canonical, variants in SKILL_LEXICON.items():

        all_variants = [canonical] + variants

        for variant in all_variants:

            normalized_variant = variant.lower().strip()
            normalized_variant = re.sub(
                r"\s+",
                " ",
                normalized_variant,
            )

            if normalized_variant in reverse_lexicon:

                existing = reverse_lexicon[
                    normalized_variant
                ]

                if existing != canonical:
                    raise ValueError(
                        f"Duplicate alias '{variant}' "
                        f"maps to both '{existing}' "
                        f"and '{canonical}'"
                    )

            reverse_lexicon[normalized_variant] = canonical

    return reverse_lexicon


REVERSE_LEXICON = build_reverse_lexicon()


# --------------------------------------------------
# 3. NORMALIZE SKILL TEXT
# --------------------------------------------------

def normalize_skill(skill):

    if not isinstance(skill, str):
        return None

    skill = skill.lower().strip()

    skill = re.sub(r"\s+", " ", skill)

    if not skill:
        return None

    return REVERSE_LEXICON.get(skill, skill)


# --------------------------------------------------
# 4. GET ALL SKILL VARIANTS
# --------------------------------------------------

def get_skill_variants(canonical_skill):

    canonical = normalize_skill(canonical_skill)

    if canonical not in SKILL_LEXICON:
        return []

    return SKILL_LEXICON[canonical]


# --------------------------------------------------
# 5. BUILD SKILL EXTRACTION PATTERNS
# --------------------------------------------------

def build_extraction_patterns():

    patterns = []

    for alias, canonical in REVERSE_LEXICON.items():

        # Require non-alphanumeric boundaries.
        # This prevents matching aliases inside
        # unrelated longer words.

        pattern = re.compile(
            r"(?<![a-z0-9])"
            + re.escape(alias)
            + r"(?![a-z0-9])",
            re.IGNORECASE,
        )

        patterns.append({
            "alias": alias,
            "canonical": canonical,
            "pattern": pattern,
        })

    # Prefer longer aliases first.
    patterns.sort(
        key=lambda item: len(item["alias"]),
        reverse=True,
    )

    return patterns


EXTRACTION_PATTERNS = build_extraction_patterns()


# --------------------------------------------------
# 6. EXTRACT KNOWN SKILLS FROM TEXT
# --------------------------------------------------

def extract_skills(text):

    if not isinstance(text, str) or not text.strip():
        return []

    text = text.lower()

    matches = []

    for item in EXTRACTION_PATTERNS:

        for match in item["pattern"].finditer(text):

            matches.append({
                "start": match.start(),
                "end": match.end(),
                "alias": item["alias"],
                "canonical": item["canonical"],
            })

    # Sort by start position.
    # At the same position, prefer longer phrases.

    matches.sort(
        key=lambda item: (
            item["start"],
            -(item["end"] - item["start"]),
        )
    )

    selected = []
    occupied_until = -1

    for match in matches:

        if match["start"] >= occupied_until:

            selected.append(match["canonical"])

            occupied_until = match["end"]

    # Remove duplicates while preserving order.

    return list(dict.fromkeys(selected))


# --------------------------------------------------
# 7. VALIDATE LEXICON
# --------------------------------------------------

def validate_lexicon():

    canonical_count = len(SKILL_LEXICON)

    alias_count = len(REVERSE_LEXICON)

    if canonical_count == 0:
        raise ValueError("Skill lexicon is empty.")

    if alias_count < canonical_count:
        raise ValueError("Invalid reverse lexicon.")

    for canonical, variants in SKILL_LEXICON.items():

        if not variants:
            raise ValueError(
                f"No variants found for {canonical}"
            )

        if canonical not in REVERSE_LEXICON:
            raise ValueError(
                f"Canonical skill missing: {canonical}"
            )

    return {
        "canonical_skills": canonical_count,
        "total_aliases_including_canonical": alias_count,
    }


# --------------------------------------------------
# 8. MAIN TEST
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 65)
    print("SKILL LEXICON VALIDATION")
    print("=" * 65)

    statistics = validate_lexicon()

    print("\nLEXICON STATISTICS:")
    print(statistics)

    test_text = """
    Experienced in Python, ML, NLP, sklearn,
    PostgreSQL, ReactJS, Node.js, AWS and Docker.

    Worked with Next.js, Apache Spark, PyTorch,
    TensorFlow, SQL and Deep Learning.
    """

    extracted = extract_skills(test_text)

    print("\nTEST TEXT:")
    print(test_text)

    print("\nEXTRACTED CANONICAL SKILLS:")

    for skill in extracted:
        print("-", skill)

    print("\nNORMALIZATION TESTS:")

    test_skills = [
        "ML",
        "sklearn",
        "JS",
        "Postgres",
        "NLP",
        "Node.js",
        "AWS",
        "DL",
    ]

    for skill in test_skills:
        print(f"{skill} -> {normalize_skill(skill)}")

    print("\nAMBIGUOUS ALIAS TESTS:")

    ambiguous_tests = [
        "py",
        "cv",
        "next",
        "ts",
        "spark",
    ]

    for skill in ambiguous_tests:
        print(f"{skill} -> {normalize_skill(skill)}")

    print("\nSKILL LEXICON VALIDATION PASSED")
