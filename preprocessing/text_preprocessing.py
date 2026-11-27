"""NLP preprocessing, normalization, and structured entity extraction.

Handles both canonical skills (with synonyms) and unseen/open-vocabulary
skills and job requirements without requiring manual retraining or code edits.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any

# Canonical skill -> known aliases / synonyms (lowercase)
SKILL_SYNONYMS: dict[str, list[str]] = {
    # Programming & Data Science
    "python": ["python", "python3", "python 3", "py"],
    "sql": ["sql", "mysql", "postgresql", "postgres", "tsql", "t-sql", "pl/sql", "sqlite"],
    "r programming": ["r programming", "r language", "rstudio", "r studio", "r-lang"],
    "java": ["java", "java 8", "java 11", "java 17", "core java"],
    "c++": ["c++", "cpp"],
    "c#": ["c#", "csharp", "c-sharp"],
    "javascript": ["javascript", "js", "ecmascript", "es6"],
    "typescript": ["typescript", "ts"],
    "go": ["golang", "go programming"],
    "scala": ["scala"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "tensorflow": ["tensorflow", "tf", "keras"],
    "pytorch": ["pytorch", "torch"],
    "machine learning": ["machine learning", "ml", "predictive modeling", "supervised learning", "unsupervised learning"],
    "deep learning": ["deep learning", "dl", "neural networks", "cnn", "rnn", "transformers"],
    "nlp": ["nlp", "natural language processing", "text mining", "text analytics", "llm", "large language models"],
    "computer vision": ["computer vision", "opencv", "image processing", "object detection"],
    "statistics": ["statistics", "statistical analysis", "hypothesis testing", "a/b testing", "experimentation", "probability"],
    "data analysis": ["data analysis", "data analytics", "exploratory data analysis", "eda", "business intelligence"],
    "data visualization": ["data visualization", "matplotlib", "seaborn", "plotly", "ggplot2"],
    "power bi": ["power bi", "powerbi"],
    "tableau": ["tableau"],
    "excel": ["excel", "microsoft excel", "ms excel", "vlookup", "pivot tables"],
    "spark": ["spark", "apache spark", "pyspark"],
    "airflow": ["airflow", "apache airflow"],
    "etl": ["etl", "elt", "data pipeline", "data pipelines", "data warehousing"],
    # Web & Backend
    "react": ["react", "reactjs", "react.js"],
    "angular": ["angular", "angularjs"],
    "vue": ["vue", "vuejs", "vue.js"],
    "node.js": ["node.js", "nodejs", "node js", "express.js", "expressjs"],
    "fastapi": ["fastapi"],
    "django": ["django"],
    "flask": ["flask"],
    "spring boot": ["spring boot", "springboot", "spring framework"],
    "rest api": ["rest api", "restful api", "rest apis", "api development", "microservices"],
    "graphql": ["graphql"],
    "html": ["html", "html5"],
    "css": ["css", "css3", "tailwind", "tailwindcss"],
    # Cloud, DevOps & Security
    "aws": ["aws", "amazon web services", "ec2", "s3", "lambda", "sagemaker"],
    "azure": ["azure", "microsoft azure"],
    "gcp": ["gcp", "google cloud", "google cloud platform", "bigquery"],
    "docker": ["docker", "containerization", "containers"],
    "kubernetes": ["kubernetes", "k8s"],
    "terraform": ["terraform", "infrastructure as code", "iac"],
    "ci/cd": ["ci/cd", "cicd", "github actions", "jenkins", "gitlab ci"],
    "linux": ["linux", "ubuntu", "bash", "shell scripting"],
    "git": ["git", "github", "gitlab", "version control"],
    "cybersecurity": ["cybersecurity", "information security", "infosec", "application security"],
    "network security": ["network security", "firewalls", "ids/ips", "vpn"],
    "siem": ["siem", "splunk", "qradar", "log analysis", "incident response"],
    "penetration testing": ["penetration testing", "pentesting", "vulnerability assessment", "owasp"],
    # Product, Design & Business
    "product management": ["product management", "product roadmap", "product strategy", "prd", "backlog management"],
    "agile": ["agile", "agile methodology"],
    "scrum": ["scrum", "kanban", "sprint planning"],
    "jira": ["jira", "confluence"],
    "figma": ["figma", "wireframing", "prototyping"],
    "ui/ux design": ["ui/ux", "ux design", "ui design", "user experience", "user interface", "design systems"],
    "user research": ["user research", "usability testing", "customer discovery", "interviews"],
    # Finance & Accounting
    "financial modeling": ["financial modeling", "valuation", "dcf", "financial analysis"],
    "accounting": ["accounting", "bookkeeping", "general ledger", "reconciliation", "accounts payable", "accounts receivable"],
    "gaap": ["gaap", "ifrs", "financial reporting", "auditing"],
    "budgeting": ["budgeting", "forecasting", "variance analysis", "fp&a"],
    # Marketing, Sales & HR & Operations
    "digital marketing": ["digital marketing", "performance marketing", "paid media", "campaign management"],
    "seo": ["seo", "search engine optimization", "sem", "ppc", "google ads"],
    "google analytics": ["google analytics", "ga4", "web analytics"],
    "content strategy": ["content strategy", "copywriting", "brand messaging", "social media marketing"],
    "salesforce": ["salesforce", "crm", "hubspot"],
    "recruitment": ["recruitment", "talent acquisition", "sourcing", "interviewing", "candidate screening"],
    "hris": ["hris", "workday", "bamboohr", "payroll", "employee relations"],
    "operations management": ["operations management", "process improvement", "sop", "vendor management"],
    "supply chain": ["supply chain", "logistics", "inventory management", "procurement"],
    "six sigma": ["six sigma", "lean", "lean six sigma", "kaizen"],
    # Soft Skills
    "communication": ["communication", "written communication", "verbal communication", "interpersonal skills"],
    "leadership": ["leadership", "team leadership", "people management", "cross-functional leadership"],
    "teamwork": ["teamwork", "collaboration", "cross-functional collaboration"],
    "problem solving": ["problem solving", "problem-solving", "analytical thinking", "troubleshooting"],
    "stakeholder management": ["stakeholder management", "client management", "executive communication"],
    "project management": ["project management", "pmp", "program management", "delivery management"],
    "mentoring": ["mentoring", "coaching", "training"],
    "presentation": ["presentation", "public speaking", "storytelling"],
    "time management": ["time management", "prioritization", "multitasking"],
}

SOFT_SKILLS: set[str] = {
    "communication",
    "leadership",
    "teamwork",
    "problem solving",
    "stakeholder management",
    "project management",
    "mentoring",
    "presentation",
    "time management",
}

EDUCATION_LEVELS: dict[str, int] = {
    "diploma": 1,
    "associate": 1,
    "certificate": 1,
    "bachelor": 2,
    "bachelors": 2,
    "b.tech": 2,
    "btech": 2,
    "b.e": 2,
    "be": 2,
    "b.sc": 2,
    "bsc": 2,
    "bs": 2,
    "ba": 2,
    "bba": 2,
    "b.com": 2,
    "bcom": 2,
    "undergraduate": 2,
    "master": 3,
    "masters": 3,
    "m.tech": 3,
    "mtech": 3,
    "m.sc": 3,
    "msc": 3,
    "ms": 3,
    "mba": 3,
    "m.ca": 3,
    "mca": 3,
    "postgraduate": 3,
    "phd": 4,
    "ph.d": 4,
    "doctorate": 4,
    "doctoral": 4,
}

EDUCATION_FIELDS: dict[str, list[str]] = {
    "computer science & engineering": [
        "computer science", "cs", "software engineering", "information technology",
        "computer engineering", "artificial intelligence", "data science", "machine learning",
    ],
    "mathematics & statistics": [
        "mathematics", "statistics", "applied math", "quantitative", "physics", "econometrics",
    ],
    "business & finance": [
        "business administration", "mba", "finance", "accounting", "commerce", "economics", "bba", "b.com",
    ],
    "marketing & design": [
        "marketing", "communications", "media", "design", "hci", "human-computer interaction", "graphic design",
    ],
    "human resources & management": [
        "human resources", "hr", "psychology", "organizational behavior", "management",
    ],
    "engineering & operations": [
        "industrial engineering", "mechanical engineering", "electrical engineering", "operations", "supply chain",
    ],
}

EDUCATION_LEVEL_NAMES: dict[int, str] = {
    0: "Not specified",
    1: "Diploma / Associate",
    2: "Bachelor's Degree",
    3: "Master's / MBA",
    4: "PhD / Doctorate",
}

MANDATORY_CUES = (
    "must have", "mandatory", "required", "minimum", "essential",
    "prerequisite", "requirements", "must possess", "at least",
)
PREFERRED_CUES = (
    "preferred", "nice to have", "bonus", "plus", "desirable", "optional", "good to have",
)

STOPWORDS: set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
    "will", "with", "we", "you", "your", "our", "this", "they", "their", "role",
    "candidate", "looking", "seeking", "join", "team", "work", "working", "strong",
    "excellent", "good", "ability", "experience", "years", "year", "skills", "skill",
    "knowledge", "understanding", "familiarity", "proficiency", "including", "using",
    "related", "field", "degree", "equivalent", "plus", "preferred", "required",
    "mandatory", "must", "minimum", "least", "etc", "well", "within", "across",
}

# Build reverse lookup and single combined compiled regex for fast canonical matching
_ALIAS_TO_CANONICAL: dict[str, str] = {}
for _canon, _aliases in SKILL_SYNONYMS.items():
    for _alias in _aliases:
        _ALIAS_TO_CANONICAL[_alias] = _canon

_SORTED_ALIASES = sorted(_ALIAS_TO_CANONICAL.keys(), key=len, reverse=True)
_COMBINED_SKILL_PATTERN: re.Pattern[str] = re.compile(
    r"(?<![a-z0-9])(" + "|".join(re.escape(a) for a in _SORTED_ALIASES) + r")(?![a-z0-9])",
    re.IGNORECASE,
)

# Combined education regexes for fast extraction
_EDU_TERMS_COMPLEX = [t for t in EDUCATION_LEVELS if t not in {"be", "ba", "bs", "ms"}]
_COMBINED_EDU_PATTERN: re.Pattern[str] = re.compile(
    r"(?<![a-z0-9])("
    + "|".join(re.escape(t) for t in sorted(_EDU_TERMS_COMPLEX, key=len, reverse=True))
    + r")(?![a-z0-9])",
    re.IGNORECASE,
)
_SHORT_EDU_PATTERN: re.Pattern[str] = re.compile(
    r"(?:\b(be|ba|bs|ms)\s+(?:in|of)\b|\b(be|ba|bs|ms)\.)",
    re.IGNORECASE,
)
_EDU_FIELD_LOOKUP: dict[str, str] = {}
for _fname, _kws in EDUCATION_FIELDS.items():
    for _kw in _kws:
        _EDU_FIELD_LOOKUP[_kw] = _fname
_COMBINED_EDU_FIELD_PATTERN: re.Pattern[str] = re.compile(
    r"(?<![a-z0-9])("
    + "|".join(re.escape(k) for k in sorted(_EDU_FIELD_LOOKUP.keys(), key=len, reverse=True))
    + r")(?![a-z0-9])",
    re.IGNORECASE,
)


@dataclass
class ExtractedProfile:
    """Structured NLP representation of a resume or job description."""

    raw_text: str
    cleaned_text: str
    tokens: list[str]
    canonical_skills: set[str] = field(default_factory=set)
    soft_skills: set[str] = field(default_factory=set)
    technical_skills: set[str] = field(default_factory=set)
    unseen_skills: set[str] = field(default_factory=set)
    mandatory_skills: set[str] = field(default_factory=set)
    mandatory_unseen_skills: set[str] = field(default_factory=set)
    preferred_skills: set[str] = field(default_factory=set)
    experience_years: float | None = None
    experience_explicitly_fresher: bool = False
    education_level: int | None = None
    education_fields: set[str] = field(default_factory=set)
    word_count: int = 0
    is_sparse: bool = False


def clean_text(text: Any) -> str:
    """Normalize unicode, remove contact clutter, and clean whitespace."""
    if text is None or (isinstance(text, float) and str(text) == "nan"):
        return ""
    if not isinstance(text, str):
        text = str(text)
    text = unicodedata.normalize("NFKC", text)
    # Remove emails, URLs, and phone-like sequences so PII does not pollute TF-IDF
    text = re.sub(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\+?\d[\d\s\-()]{7,}\d", " ", text)
    # Normalize dash variants
    text = text.replace("–", "-").replace("—", "-").replace("•", "\n- ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_for_tfidf(text: str) -> str:
    """Lowercase and clean text for vectorization while keeping key tech tokens."""
    cleaned = clean_text(text).lower()
    # Preserve +, #, ., /, - inside tokens like c++, c#, node.js, ci/cd, scikit-learn
    cleaned = re.sub(r"[^a-z0-9+#./\-\s]", " ", cleaned)
    cleaned = re.sub(r"(?<!\w)[./-]+|[./-]+(?!\w)", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Tokenize cleaned text preserving technical terms."""
    norm = normalize_for_tfidf(text)
    raw_tokens = re.findall(r"[a-z0-9]+(?:[+#./-][a-z0-9]+)*|[a-z0-9]\+\+|[a-z0-9]#", norm)
    if remove_stopwords:
        return [t for t in raw_tokens if t not in STOPWORDS and len(t) > 1]
    return [t for t in raw_tokens if len(t) > 1]


def tokenize_without_stopwords(text: str) -> list[str]:
    """Picklable top-level tokenizer for scikit-learn TfidfVectorizer."""
    return tokenize(text, remove_stopwords=True)


def extract_canonical_skills(text: str) -> set[str]:
    """Extract canonical skills via synonym-aware boundary matching."""
    if not text:
        return set()
    low = clean_text(text).lower()
    return {
        _ALIAS_TO_CANONICAL[m.group(1).lower()]
        for m in _COMBINED_SKILL_PATTERN.finditer(low)
        if m.group(1).lower() in _ALIAS_TO_CANONICAL
    }


def _clean_skill_phrase(phrase: str) -> str:
    phrase = phrase.strip(" .,:;()-[]•\t\n").lower()
    phrase = re.sub(
        r"^(?:strong\s+)?(?:proficiency\s+in|experience\s+(?:with|in)|knowledge\s+of|familiarity\s+with|expertise\s+in|hands-on\s+with|proficient\s+(?:in|with)|skills?\s+in)\s+",
        "",
        phrase,
    )
    phrase = re.sub(r"\s+", " ", phrase)
    return phrase.strip()


def extract_unseen_skill_candidates(text: str, known_canonical: set[str]) -> set[str]:
    """Extract domain/tool terms not in the fixed taxonomy.

    Looks at structured skill lists, requirement clauses, and capitalized/technical
    tokens so unseen skills (e.g., Polars, LangGraph, Workday, dbt, Rust) are
    captured without hardcoding or retraining.
    """
    if not text:
        return set()

    candidates: set[str] = set()
    cleaned = clean_text(text)

    # 1. Extract comma/slash-separated items after explicit skill/requirement headers
    header_patterns = [
        r"(?:skills|technologies|tools|stack|requirements|qualifications|proficiencies|competencies)\s*[:\-]\s*([^\n]+)",
        r"(?:experience with|proficiency in|knowledge of|familiarity with|expertise in|hands-on with|proficient in|proficient with|must have|must possess|must know)\s+([^\n.;]+)",
    ]
    for pat in header_patterns:
        for match in re.finditer(pat, cleaned, flags=re.IGNORECASE):
            chunk = match.group(1)
            # Split by comma, 'and', 'or', '/'
            parts = re.split(r",|\band\b|\bor\b|\|", chunk, flags=re.IGNORECASE)
            for part in parts:
                p = _clean_skill_phrase(part)
                words = p.split()
                if 1 <= len(words) <= 3 and len(p) >= 2:
                    if not all(w in STOPWORDS for w in words):
                        # Exclude pure year/degree mentions
                        if not re.search(r"\b(years?|yrs?|bachelor|master|phd|degree)\b", p):
                            candidates.add(p)

    # 2. Extract capitalized/PascalCase/Acronym technical tokens from raw text (e.g., Rust, dbt, LangGraph, SAP)
    for token in re.findall(r"(?<![A-Za-z0-9/])[A-Z][A-Za-z0-9+#.\-]{1,24}(?![A-Za-z0-9/])", cleaned):
        low_tok = token.lower().strip(".")
        if (
            low_tok not in STOPWORDS
            and low_tok not in EDUCATION_LEVELS
            and len(low_tok) >= 2
            and not low_tok.isdigit()
        ):
            # Keep if it looks like a proper noun/tool (all caps acronym, CamelCase, or contains symbols/digits)
            if (
                token.isupper() and 2 <= len(token) <= 8
            ) or re.search(r"[a-z][A-Z]|[+#0-9]", token):
                candidates.add(low_tok)

    # Filter out candidates already mapped to a canonical skill
    filtered: set[str] = set()
    for cand in candidates:
        if cand in _ALIAS_TO_CANONICAL:
            continue
        # Also skip if candidate contains a canonical alias already captured
        cand_canon = extract_canonical_skills(cand)
        if cand_canon and cand_canon.issubset(known_canonical) and len(cand.split()) <= 3:
            continue
        # Remove overly generic single words
        if cand in {
            "experience", "ability", "strong", "work", "team", "role", "senior",
            "junior", "lead", "summary", "education", "projects", "company",
            "present", "responsibilities", "duties", "candidate", "position",
            "india", "usa", "remote", "hybrid", "full-time", "internship",
        }:
            continue
        filtered.add(cand)
    return filtered


def extract_experience_years(text: str, is_job_description: bool = False) -> tuple[float | None, bool]:
    """Extract years of experience from resume or job description.

    Returns (years, explicitly_fresher_flag).
    Returns (None, False) when experience information is missing rather than guessing 0.
    """
    if not text:
        return None, False

    low = clean_text(text).lower()

    # Explicit fresher / entry-level checks
    fresher_patterns = [
        r"\bfresher\b",
        r"\bentry[\s\-]level\b",
        r"\bno prior experience\b",
        r"\b0[\s\-]+1\s*(?:years?|yrs?)\b",
        r"\b0\s*(?:years?|yrs?)\b",
    ]
    explicitly_fresher = any(re.search(p, low) for p in fresher_patterns)

    found_years: list[float] = []

    # 1. Ranges like "3-5 years", "2 to 4 yrs"
    for m in re.finditer(r"\b(\d+(?:\.\d+)?)\s*(?:-|to)\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b", low):
        low_val = float(m.group(1))
        high_val = float(m.group(2))
        if 0 <= low_val <= 40 and low_val <= high_val <= 45:
            # For JD, minimum required is low_val; for resume, midpoint/upper bound
            found_years.append(low_val if is_job_description else round((low_val + high_val) / 2, 1))

    # 2. Single values like "5+ years of experience", "at least 3 yrs", "2.5 years"
    single_patterns = [
        r"(?:at least|minimum|min\.?|over|more than|around|approx\.?)?\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s*(?:of)?\s*(?:relevant|work|industry|professional|hands-on|total|experience)?",
        r"experience\s*[:\-]\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)",
    ]
    for pat in single_patterns:
        for m in re.finditer(pat, low):
            val = float(m.group(1))
            if 0 <= val <= 40:
                found_years.append(val)

    # 3. Months like "18 months of experience" -> 1.5 years (only if years not already found or to capture internships)
    for m in re.finditer(r"\b(\d+)\s*\+?\s*months?\s+(?:of\s+)?(?:experience|internship|intern|work)\b", low):
        months = float(m.group(1))
        if 1 <= months <= 120:
            found_years.append(round(months / 12.0, 2))

    # 4. Date ranges on resumes like "2019 - 2024" or "2021 - Present"
    if not is_job_description and not found_years:
        intervals: list[tuple[int, int]] = []
        current_year = 2026
        for m in re.finditer(r"\b(19\d{2}|20[0-2]\d)\s*(?:-|to)\s*(present|current|now|19\d{2}|20[0-2]\d)\b", low):
            start_y = int(m.group(1))
            end_raw = m.group(2)
            end_y = current_year if end_raw in {"present", "current", "now"} else int(end_raw)
            if 1990 <= start_y <= end_y <= current_year:
                # Ignore likely degree spans if near education keywords
                ctx = low[max(0, m.start() - 45):min(len(low), m.end() + 45)]
                if not re.search(r"\b(b\.?tech|b\.?sc|bachelor|master|m\.?tech|mba|phd|university|college|school)\b", ctx):
                    intervals.append((start_y, end_y))
        if intervals:
            # Merge overlapping intervals so concurrent roles aren't double-counted
            intervals.sort()
            merged: list[list[int]] = [[intervals[0][0], intervals[0][1]]]
            for s, e in intervals[1:]:
                if s <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], e)
                else:
                    merged.append([s, e])
            total_span = sum(max(0.5, float(e - s)) for s, e in merged)
            found_years.append(round(min(total_span, 40.0), 1))

    if found_years:
        if is_job_description:
            return min(found_years), explicitly_fresher
        return max(found_years), explicitly_fresher

    if explicitly_fresher:
        return 0.0, True

    return None, False


def extract_education(text: str) -> tuple[int | None, set[str]]:
    """Extract highest qualification level (1-4 or None) and education fields."""
    if not text:
        return None, set()

    low = clean_text(text).lower()
    # Normalize dotted degree abbreviations like b.a., b.s., m.s., b.tech., m.sc. -> ba, bs, ms, btech, msc
    norm_edu = re.sub(r"\b([bm])\.([a-z]{1,6})\.?", r"\1\2", low)
    levels: list[int] = [
        EDUCATION_LEVELS[m.group(1).lower()]
        for m in _COMBINED_EDU_PATTERN.finditer(norm_edu)
        if m.group(1).lower() in EDUCATION_LEVELS
    ]
    for m in _SHORT_EDU_PATTERN.finditer(norm_edu):
        tok = (m.group(1) or m.group(2) or "").lower()
        if tok in EDUCATION_LEVELS:
            levels.append(EDUCATION_LEVELS[tok])
    # Catch standalone "ba", "bs", "ms" followed by "in" or comma/period
    for m in re.finditer(r"\b(ba|bs|be|ms)\b(?=\s+(?:in|of)\b|[.,;])", norm_edu):
        levels.append(EDUCATION_LEVELS[m.group(1)])

    fields: set[str] = {
        _EDU_FIELD_LOOKUP[m.group(1).lower()]
        for m in _COMBINED_EDU_FIELD_PATTERN.finditer(low)
        if m.group(1).lower() in _EDU_FIELD_LOOKUP
    }

    highest = max(levels) if levels else None
    return highest, fields


def extract_jd_requirements(jd_text: str) -> tuple[set[str], set[str], set[str]]:
    """Separate JD skills into mandatory canonical, mandatory unseen, and preferred."""
    if not jd_text:
        return set(), set(), set()

    cleaned = clean_text(jd_text)
    lines = re.split(r"[\n.;]+", cleaned)

    mandatory_canonical: set[str] = set()
    mandatory_unseen: set[str] = set()
    preferred: set[str] = set()

    in_mandatory_section = False
    in_preferred_section = False

    for line in lines:
        s = line.strip()
        if not s:
            continue
        low = s.lower()

        has_mandatory_cue = any(cue in low for cue in MANDATORY_CUES)
        has_preferred_cue = any(cue in low for cue in PREFERRED_CUES)

        if has_preferred_cue and not has_mandatory_cue:
            in_preferred_section = True
            in_mandatory_section = False
        elif has_mandatory_cue:
            in_mandatory_section = True
            in_preferred_section = False

        line_canon = extract_canonical_skills(s)
        line_unseen = extract_unseen_skill_candidates(s, line_canon)

        if has_preferred_cue or (in_preferred_section and not has_mandatory_cue):
            preferred.update(line_canon)
        elif has_mandatory_cue or in_mandatory_section:
            mandatory_canonical.update(line_canon)
            mandatory_unseen.update(line_unseen)

    # Fallback: if JD had no explicit mandatory markers, treat technical skills in the JD as core requirements
    if not mandatory_canonical:
        all_canon = extract_canonical_skills(cleaned)
        mandatory_canonical = {sk for sk in all_canon if sk not in SOFT_SKILLS} - preferred

    return mandatory_canonical, mandatory_unseen, preferred


def fuzzy_skill_in_text(skill: str, text_low: str, text_tokens: set[str]) -> bool:
    """Check whether an unseen skill appears in text directly or via near-exact variant."""
    norm_skill = _clean_skill_phrase(skill)
    if not norm_skill:
        return False

    # Direct boundary match
    if re.search(rf"(?<![a-z0-9]){re.escape(norm_skill)}(?![a-z0-9])", text_low):
        return True

    # Punctuation-stripped match (e.g., "lang-graph" vs "langgraph", "powerbi" vs "power bi")
    compact_skill = re.sub(r"[\s.\-_/]+", "", norm_skill)
    compact_text = re.sub(r"[\s.\-_/]+", "", text_low)
    if len(compact_skill) >= 4 and compact_skill in compact_text:
        return True

    # Single-token high similarity fallback for minor spelling variants (threshold >= 0.90)
    if " " not in norm_skill and len(norm_skill) >= 5:
        for tok in text_tokens:
            if len(tok) >= 5 and SequenceMatcher(None, norm_skill, tok).ratio() >= 0.90:
                return True

    return False


def parse_profile(text: str, is_job_description: bool = False) -> ExtractedProfile:
    """Parse a resume or job description into structured NLP entities."""
    cleaned = clean_text(text)
    tokens = tokenize(cleaned, remove_stopwords=True)
    canon = extract_canonical_skills(cleaned)
    soft = {s for s in canon if s in SOFT_SKILLS}
    tech = {s for s in canon if s not in SOFT_SKILLS}
    unseen = extract_unseen_skill_candidates(cleaned, canon)
    exp_years, fresher = extract_experience_years(cleaned, is_job_description=is_job_description)
    edu_level, edu_fields = extract_education(cleaned)

    mandatory_canon: set[str] = set()
    mandatory_unseen: set[str] = set()
    preferred: set[str] = set()
    if is_job_description:
        mandatory_canon, mandatory_unseen, preferred = extract_jd_requirements(cleaned)

    word_count = len(cleaned.split())
    return ExtractedProfile(
        raw_text=text or "",
        cleaned_text=cleaned,
        tokens=tokens,
        canonical_skills=canon,
        soft_skills=soft,
        technical_skills=tech,
        unseen_skills=unseen,
        mandatory_skills=mandatory_canon,
        mandatory_unseen_skills=mandatory_unseen,
        preferred_skills=preferred,
        experience_years=exp_years,
        experience_explicitly_fresher=fresher,
        education_level=edu_level,
        education_fields=edu_fields,
        word_count=word_count,
        is_sparse=word_count < 25,
    )
