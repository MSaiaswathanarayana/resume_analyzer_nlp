"""
skills_db.py
------------
A curated skill taxonomy used for dictionary-based entity extraction.

Why a dictionary and not a trained NER model?
  - The dataset has NO token-level skill annotations, so supervised NER is
    not trainable here without hand-labelling thousands of spans.
  - Skills are a closed-ish vocabulary with heavy surface-form variation
    ("Node.js" / "NodeJS" / "node js"). Gazetteer + alias matching gives
    high precision, which is what a screening tool needs.
  - It is auditable: a recruiter can see exactly why a skill fired.

Trade-off accepted: recall is limited to what's in this file. The
`skills_db` is therefore treated as a living artifact, not a constant.

Structure:  canonical_skill -> (category, [surface aliases])
Matching is done on word boundaries against the *normalised* (cased) text.
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

# ----------------------------------------------------------------------
# canonical : (bucket, aliases)
# ----------------------------------------------------------------------
SKILL_TAXONOMY: Dict[str, Tuple[str, List[str]]] = {
    # ---------------- Programming ----------------
    "Python": ("programming", ["python"]),
    "Java": ("programming", ["java"]),
    "JavaScript": ("programming", ["javascript", "java script", "js", "es6"]),
    "TypeScript": ("programming", ["typescript"]),
    "C++": ("programming", ["c++", "cpp"]),
    "C#": ("programming", ["c#", "c sharp", "csharp"]),
    "C": ("programming", ["ansi c"]),
    "R": ("programming", ["r programming", "r language"]),
    "SQL": ("programming", ["sql", "t-sql", "pl/sql", "plsql", "tsql"]),
    "PHP": ("programming", ["php"]),
    "Ruby": ("programming", ["ruby", "ruby on rails", "rails"]),
    "Go": ("programming", ["golang"]),
    "Scala": ("programming", ["scala"]),
    "Swift": ("programming", ["swift"]),
    "Kotlin": ("programming", ["kotlin"]),
    "MATLAB": ("programming", ["matlab"]),
    "Perl": ("programming", ["perl"]),
    "Shell Scripting": ("programming", ["bash", "shell script", "shell scripting", "powershell"]),
    "VBA": ("programming", ["vba", "visual basic"]),
    "HTML": ("programming", ["html", "html5"]),
    "CSS": ("programming", ["css", "css3", "sass", "scss", "less"]),

    # ---------------- Data / ML ----------------
    "Machine Learning": ("data_ml", ["machine learning", "ml models", "supervised learning"]),
    "Deep Learning": ("data_ml", ["deep learning", "neural network", "neural networks"]),
    "NLP": ("data_ml", ["nlp", "natural language processing", "text mining"]),
    "Computer Vision": ("data_ml", ["computer vision", "image processing", "opencv"]),
    "TensorFlow": ("data_ml", ["tensorflow", "keras"]),
    "PyTorch": ("data_ml", ["pytorch", "torch"]),
    "Scikit-learn": ("data_ml", ["scikit-learn", "scikit learn", "sklearn"]),
    "Pandas": ("data_ml", ["pandas"]),
    "NumPy": ("data_ml", ["numpy"]),
    "Data Analysis": ("data_ml", ["data analysis", "data analytics", "data analyst"]),
    "Data Visualization": ("data_ml", ["data visualization", "data visualisation", "dashboarding"]),
    "Statistics": ("data_ml", ["statistics", "statistical analysis", "regression analysis", "hypothesis testing"]),
    "Big Data": ("data_ml", ["big data", "hadoop", "spark", "pyspark", "hive", "kafka"]),
    "ETL": ("data_ml", ["etl", "data pipeline", "data warehousing", "informatica", "ssis"]),
    "A/B Testing": ("data_ml", ["a/b testing", "ab testing", "experimentation"]),

    # ---------------- Databases ----------------
    "MySQL": ("database", ["mysql"]),
    "PostgreSQL": ("database", ["postgresql", "postgres"]),
    "MongoDB": ("database", ["mongodb", "mongo"]),
    "Oracle": ("database", ["oracle database", "oracle db", "oracle 11g"]),
    "SQL Server": ("database", ["sql server", "mssql"]),
    "Redis": ("database", ["redis"]),
    "Elasticsearch": ("database", ["elasticsearch", "elastic search"]),

    # ---------------- Cloud / DevOps ----------------
    "AWS": ("cloud_devops", ["aws", "amazon web services", "ec2", "s3 bucket", "lambda function"]),
    "Azure": ("cloud_devops", ["azure", "microsoft azure"]),
    "GCP": ("cloud_devops", ["gcp", "google cloud"]),
    "Docker": ("cloud_devops", ["docker", "containerization"]),
    "Kubernetes": ("cloud_devops", ["kubernetes", "k8s"]),
    "CI/CD": ("cloud_devops", ["ci/cd", "continuous integration", "jenkins", "github actions"]),
    "Terraform": ("cloud_devops", ["terraform", "infrastructure as code"]),
    "Linux": ("cloud_devops", ["linux", "unix", "ubuntu", "red hat", "centos"]),
    "Git": ("cloud_devops", ["git", "github", "gitlab", "version control", "svn"]),

    # ---------------- Web / Frameworks ----------------
    "React": ("web", ["react", "react.js", "reactjs"]),
    "Angular": ("web", ["angular", "angularjs"]),
    "Vue": ("web", ["vue", "vue.js", "vuejs"]),
    "Node.js": ("web", ["node.js", "nodejs", "node js"]),
    "Django": ("web", ["django"]),
    "Flask": ("web", ["flask"]),
    "Spring": ("web", ["spring boot", "spring framework"]),
    ".NET": ("web", [".net", "asp.net", "dotnet"]),
    "REST API": ("web", ["rest api", "restful", "api development", "microservices"]),
    "WordPress": ("web", ["wordpress"]),

    # ---------------- Business / Finance ----------------
    "Financial Analysis": ("finance", ["financial analysis", "financial modeling", "financial modelling", "valuation"]),
    "Accounting": ("finance", ["accounting", "bookkeeping", "general ledger", "accounts payable", "accounts receivable"]),
    "GAAP": ("finance", ["gaap", "ifrs"]),
    "Auditing": ("finance", ["auditing", "internal audit", "audit"]),
    "Budgeting": ("finance", ["budgeting", "budget management", "forecasting", "p&l"]),
    "Tax Preparation": ("finance", ["tax preparation", "tax returns", "taxation"]),
    "QuickBooks": ("finance", ["quickbooks"]),
    "SAP": ("finance", ["sap", "erp"]),
    "Payroll": ("finance", ["payroll", "payroll processing"]),
    "Risk Management": ("finance", ["risk management", "risk assessment", "compliance"]),
    "Underwriting": ("finance", ["underwriting", "loan processing", "credit analysis"]),

    # ---------------- Sales / Marketing ----------------
    "Salesforce": ("sales_marketing", ["salesforce", "crm"]),
    "Lead Generation": ("sales_marketing", ["lead generation", "prospecting", "cold calling"]),
    "Account Management": ("sales_marketing", ["account management", "client relations", "key accounts"]),
    "Negotiation": ("sales_marketing", ["negotiation", "contract negotiation"]),
    "Digital Marketing": ("sales_marketing", ["digital marketing", "online marketing"]),
    "SEO": ("sales_marketing", ["seo", "search engine optimization", "sem"]),
    "Social Media": ("sales_marketing", ["social media", "facebook", "instagram", "twitter"]),
    "Google Analytics": ("sales_marketing", ["google analytics", "google ads", "adwords"]),
    "Content Marketing": ("sales_marketing", ["content marketing", "copywriting", "content strategy"]),
    "Market Research": ("sales_marketing", ["market research", "competitive analysis", "market analysis"]),
    "Public Relations": ("sales_marketing", ["public relations", "media relations", "press release"]),
    "Brand Management": ("sales_marketing", ["brand management", "branding", "brand strategy"]),
    "Event Planning": ("sales_marketing", ["event planning", "event management", "event coordination"]),

    # ---------------- HR ----------------
    "Recruiting": ("hr", ["recruiting", "recruitment", "talent acquisition", "sourcing candidates"]),
    "Onboarding": ("hr", ["onboarding", "new hire orientation"]),
    "Employee Relations": ("hr", ["employee relations", "employee engagement"]),
    "Performance Management": ("hr", ["performance management", "performance reviews", "appraisal"]),
    "HRIS": ("hr", ["hris", "workday", "peoplesoft", "adp"]),
    "Benefits Administration": ("hr", ["benefits administration", "compensation and benefits"]),
    "Training & Development": ("hr", ["training and development", "learning and development", "employee training"]),
    "Labor Law": ("hr", ["labor law", "employment law", "fmla", "eeoc"]),

    # ---------------- Design / Creative ----------------
    "Adobe Photoshop": ("design", ["photoshop"]),
    "Adobe Illustrator": ("design", ["illustrator"]),
    "Adobe InDesign": ("design", ["indesign"]),
    "Figma": ("design", ["figma", "sketch app"]),
    "UI/UX": ("design", ["ui/ux", "user experience", "user interface", "ux design", "wireframe"]),
    "Graphic Design": ("design", ["graphic design", "visual design", "layout design"]),
    "Video Editing": ("design", ["video editing", "premiere pro", "after effects", "final cut"]),
    "AutoCAD": ("design", ["autocad", "auto cad"]),
    "SolidWorks": ("design", ["solidworks", "solid works"]),
    "3D Modeling": ("design", ["3d modeling", "3d modelling", "rendering", "blender", "maya"]),

    # ---------------- Healthcare ----------------
    "Patient Care": ("healthcare", ["patient care", "patient assessment", "bedside manner"]),
    "EMR/EHR": ("healthcare", ["emr", "ehr", "epic systems", "cerner", "electronic medical records"]),
    "Medical Coding": ("healthcare", ["medical coding", "icd-10", "icd 10", "cpt coding", "medical billing"]),
    "Phlebotomy": ("healthcare", ["phlebotomy", "venipuncture"]),
    "CPR Certified": ("healthcare", ["cpr", "bls", "acls", "first aid"]),
    "HIPAA": ("healthcare", ["hipaa"]),
    "Clinical Research": ("healthcare", ["clinical research", "clinical trials"]),
    "Pharmacology": ("healthcare", ["pharmacology", "medication administration"]),

    # ---------------- Engineering / Construction ----------------
    "Project Management": ("engineering", ["project management", "pmp", "project planning"]),
    "Agile/Scrum": ("engineering", ["agile", "scrum", "kanban", "sprint planning", "jira"]),
    "Lean Six Sigma": ("engineering", ["six sigma", "lean manufacturing", "kaizen", "5s"]),
    "Quality Assurance": ("engineering", ["quality assurance", "quality control", "qa testing", "iso 9001"]),
    "CAD": ("engineering", ["cad", "computer aided design"]),
    "Blueprint Reading": ("engineering", ["blueprint reading", "blueprints", "schematics"]),
    "OSHA": ("engineering", ["osha", "safety compliance", "workplace safety"]),
    "Structural Analysis": ("engineering", ["structural analysis", "structural design", "load calculations"]),
    "Preventive Maintenance": ("engineering", ["preventive maintenance", "troubleshooting", "equipment repair"]),
    "Supply Chain": ("engineering", ["supply chain", "logistics", "inventory management", "procurement"]),

    # ---------------- Legal ----------------
    "Legal Research": ("legal", ["legal research", "westlaw", "lexisnexis", "lexis nexis"]),
    "Litigation": ("legal", ["litigation", "trial preparation", "depositions"]),
    "Contract Law": ("legal", ["contract law", "contract drafting", "contract review"]),
    "Case Management": ("legal", ["case management", "docketing", "legal documentation"]),

    # ---------------- Hospitality / Culinary ----------------
    "Food Safety": ("hospitality", ["food safety", "servsafe", "haccp", "sanitation"]),
    "Menu Planning": ("hospitality", ["menu planning", "menu development", "recipe development"]),
    "Culinary Arts": ("hospitality", ["culinary", "food preparation", "line cook", "sous chef"]),
    "Cost Control": ("hospitality", ["cost control", "food cost", "portion control"]),
    "Customer Service": ("hospitality", ["customer service", "guest relations", "client service"]),

    # ---------------- Aviation ----------------
    "Flight Operations": ("aviation", ["flight operations", "flight planning", "dispatch"]),
    "FAA Regulations": ("aviation", ["faa", "far 121", "airworthiness"]),
    "Aircraft Maintenance": ("aviation", ["aircraft maintenance", "a&p license", "avionics"]),

    # ---------------- Tools / Soft ----------------
    "Microsoft Excel": ("tools", ["excel", "microsoft excel", "pivot table", "vlookup"]),
    "Microsoft Office": ("tools", ["microsoft office", "ms office", "powerpoint", "ms word"]),
    "Tableau": ("tools", ["tableau"]),
    "Power BI": ("tools", ["power bi", "powerbi"]),
    "Leadership": ("soft", ["leadership", "team leadership", "team management", "supervision"]),
    "Communication": ("soft", ["communication skills", "verbal communication", "written communication"]),
    "Problem Solving": ("soft", ["problem solving", "problem-solving", "critical thinking"]),
    "Time Management": ("soft", ["time management", "prioritization", "multitasking", "multi-tasking"]),
    "Teamwork": ("soft", ["teamwork", "collaboration", "cross-functional"]),
    "Bilingual": ("soft", ["bilingual", "fluent in spanish", "fluent in french"]),
}


# ----------------------------------------------------------------------
# Build alias -> canonical lookup + one compiled mega-regex
# ----------------------------------------------------------------------
def _build_index():
    alias_to_canon: Dict[str, str] = {}
    for canon, (_bucket, aliases) in SKILL_TAXONOMY.items():
        # A 1-char canonical ("C", "R") is far too ambiguous to match bare --
        # it fires inside "R&D", "Plan C", bullet letters. Those skills must
        # rely on their explicit multi-word aliases only.
        if len(canon) > 2:
            alias_to_canon[canon.lower()] = canon
        for a in aliases:
            alias_to_canon[a.lower()] = canon

    # Longest-first so "machine learning" wins over "learning" and
    # "microsoft excel" wins over "excel".
    ordered = sorted(alias_to_canon, key=len, reverse=True)
    pattern = "|".join(re.escape(a) for a in ordered)

    # NOTE: the alternation MUST be wrapped in a non-capturing group.
    # `(?<!x)a|b|c(?!y)` binds the lookbehind to `a` and the lookahead to `c`
    # only -- alternation has the lowest precedence in regex. Without the
    # group, "Excel" matches inside "Excellent" and "c" inside "background".
    # \b is unusable here because '+' and '#' are non-word chars, so "C++"
    # would never match. Explicit alnum lookarounds handle both cases.
    regex = re.compile(
        rf"(?<![A-Za-z0-9])(?:{pattern})(?![A-Za-z0-9])", re.IGNORECASE
    )
    return alias_to_canon, regex


ALIAS_TO_CANON, SKILL_REGEX = _build_index()

CANON_TO_BUCKET = {c: b for c, (b, _) in SKILL_TAXONOMY.items()}

ALL_SKILLS = sorted(SKILL_TAXONOMY.keys())
ALL_BUCKETS = sorted({b for b, _ in SKILL_TAXONOMY.values()})


def extract_skills(text: str) -> Dict[str, int]:
    """
    Return {canonical_skill: mention_count} found in `text`.
    Matching is case-insensitive and alias-aware.
    """
    if not isinstance(text, str) or not text:
        return {}
    counts: Dict[str, int] = {}
    for match in SKILL_REGEX.finditer(text):
        canon = ALIAS_TO_CANON.get(match.group(0).lower())
        if canon:
            counts[canon] = counts.get(canon, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def group_by_bucket(skills) -> Dict[str, List[str]]:
    """Group a list/dict of canonical skills into their taxonomy buckets."""
    out: Dict[str, List[str]] = {}
    for s in skills:
        out.setdefault(CANON_TO_BUCKET.get(s, "other"), []).append(s)
    return {k: sorted(v) for k, v in sorted(out.items())}


if __name__ == "__main__":
    demo = (
        "Built ETL pipelines in Python and PySpark on AWS. Strong SQL, "
        "scikit-learn and Deep Learning background. Used Tableau and Excel "
        "for reporting. Node.js and C++ exposure. Excellent problem solving."
    )
    found = extract_skills(demo)
    print(f"{len(SKILL_TAXONOMY)} canonical skills, {len(ALIAS_TO_CANON)} aliases")
    print("FOUND:", found)
    print("BUCKETS:", group_by_bucket(found))
