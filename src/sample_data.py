import json
from pathlib import Path

from src.config import EVAL_BENCHMARK_PATH, JOBS_DIR, RESUMES_DIR


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def write_text_pdf(lines: list[str], out_path: Path) -> None:
    """
    Write a valid single-page or multi-page PDF-1.4 file with selectable Helvetica
    text streams so pypdf extracts clean text without requiring external binaries.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines_per_page = 48
    pages_lines = [
        lines[i : i + lines_per_page] for i in range(0, max(1, len(lines)), lines_per_page)
    ]

    objects: list[bytes] = []
    # Obj 1: Catalog, Obj 2: Pages, Obj 3: Font Helvetica
    # Pages start at obj 4 (each page = 2 objects: Page + Content)
    page_obj_ids = []
    content_streams = []
    next_id = 4
    for page_lines in pages_lines:
        page_id = next_id
        content_id = next_id + 1
        page_obj_ids.append((page_id, content_id))
        next_id += 2

        stream_cmds = ["BT", "/F1 10 Tf", "50 760 Td", "14 TL"]
        for idx, line in enumerate(page_lines):
            safe = _escape_pdf_text(line.encode("latin-1", "replace").decode("latin-1"))
            if idx == 0:
                stream_cmds.append(f"({safe}) Tj")
            else:
                stream_cmds.append(f"T* ({safe}) Tj")
        stream_cmds.append("ET")
        content_streams.append("\n".join(stream_cmds).encode("latin-1"))

    kids_str = " ".join(f"{pid} 0 R" for pid, _ in page_obj_ids)
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids_str}] /Count {len(page_obj_ids)} >>\nendobj\n".encode(
            "latin-1"
        )
    )
    objects.append(
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    )

    for (page_id, content_id), stream_bytes in zip(page_obj_ids, content_streams):
        page_obj = (
            f"{page_id} 0 obj\n"
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>\n"
            f"endobj\n"
        ).encode("latin-1")
        content_obj = (
            f"{content_id} 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin-1")
            + stream_bytes
            + b"\nendstream\nendobj\n"
        )
        objects.append(page_obj)
        objects.append(content_obj)

    header = b"%PDF-1.4\n"
    offsets = [0]
    body = bytearray(header)
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)

    xref_pos = len(body)
    xref_lines = [f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("latin-1")]
    for off in offsets[1:]:
        xref_lines.append(f"{off:010d} 00000 n \n".encode("latin-1"))
    trailer = (
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n"
    ).encode("latin-1")

    with open(out_path, "wb") as f:
        f.write(body)
        for ln in xref_lines:
            f.write(ln)
        f.write(trailer)


SAMPLE_RESUMES = {
    "ananya_sharma_ml_nlp.pdf": [
        "Ananya Sharma",
        "ananya.sharma@example.com | +1-415-555-0142 | github.com/ananyasharma",
        "",
        "SUMMARY",
        "Senior Machine Learning Engineer with 5+ years of experience building NLP pipelines,",
        "transformer fine-tuning workflows, semantic search services, and production FastAPI APIs.",
        "",
        "EXPERIENCE",
        "Senior NLP Engineer, FinSight AI (2022 - Present)",
        "- Built retrieval-augmented generation (RAG) assistants using Hugging Face, LangChain, and FAISS.",
        "- Fine-tuned BERT and sentence-transformers embeddings in PyTorch, improving search MRR by 18%.",
        "- Deployed low-latency FastAPI inference microservices with Docker and Kubernetes on AWS.",
        "Machine Learning Engineer, DataPulse Labs (2020 - 2022)",
        "- Trained XGBoost and Scikit-learn classification models on PostgreSQL transaction pipelines.",
        "- Automated feature extraction and CI/CD model validation with MLflow and Git.",
        "",
        "SKILLS",
        "Python, PyTorch, Hugging Face, Transformers, NLP, RAG, LangChain, FAISS, FastAPI,",
        "Scikit-learn, Pandas, NumPy, PostgreSQL, SQL, Docker, Kubernetes, AWS, Git, MLflow",
        "",
        "EDUCATION",
        "M.S. in Computer Science, University of Illinois (2018 - 2020)",
    ],
    "rohan_patel_data_scientist.pdf": [
        "Rohan Patel",
        "rohan.patel@example.com | +1-312-555-0198 | linkedin.com/in/rohanpatel",
        "",
        "SUMMARY",
        "Data Scientist with 4 years of experience in tabular predictive modeling, fraud analytics,",
        "SQL feature engineering, and gradient boosting pipelines.",
        "",
        "EXPERIENCE",
        "Data Scientist, PayGuard Corp (2021 - Present)",
        "- Engineered SQL window-function features on PostgreSQL for card fraud detection.",
        "- Built XGBoost, Random Forest, and Logistic Regression classifiers in Scikit-learn.",
        "- Handled severe class imbalance with SMOTE and calibrated thresholds for precision/recall.",
        "Junior Data Analyst, RetailMetrics (2020 - 2021)",
        "- Built Python, Pandas, and NumPy reporting scripts and REST APIs for inventory forecasting.",
        "",
        "SKILLS",
        "Python, SQL, PostgreSQL, Scikit-learn, XGBoost, Random Forest, Logistic Regression,",
        "Pandas, NumPy, FastAPI, Docker, Git, REST APIs, Linux",
        "",
        "EDUCATION",
        "B.Tech in Data Science and Engineering (2016 - 2020)",
    ],
    "maya_lin_backend_mlops.pdf": [
        "Maya Lin",
        "maya.lin@example.com | +1-206-555-0115 | github.com/mayalin",
        "",
        "SUMMARY",
        "Backend & MLOps Engineer with 6 years of experience scaling Python FastAPI services,",
        "distributed task queues, Kubernetes clusters, and cloud infrastructure.",
        "",
        "EXPERIENCE",
        "Staff Backend Engineer, CloudScale Systems (2021 - Present)",
        "- Architected high-throughput FastAPI REST APIs backed by PostgreSQL and Redis.",
        "- Managed Kubernetes deployments, Docker containers, CI/CD pipelines, and AWS EKS.",
        "Platform Engineer, StreamOps (2019 - 2021)",
        "- Built Airflow data ingestion DAGs and PySpark batch ETL pipelines on Linux.",
        "- Integrated MLflow model registry with automated canary rollouts.",
        "",
        "SKILLS",
        "Python, FastAPI, REST APIs, PostgreSQL, SQL, Redis, Docker, Kubernetes, AWS,",
        "CI/CD, Airflow, Spark, MLflow, Linux, Git",
        "",
        "EDUCATION",
        "B.S. in Software Engineering, University of Washington (2015 - 2019)",
    ],
    "carlos_mendez_nlp_research.pdf": [
        "Carlos Mendez",
        "carlos.mendez@example.com | +1-617-555-0164",
        "",
        "SUMMARY",
        "NLP Engineer with 3 years of experience in text classification, embeddings,",
        "Chroma vector databases, and conversational AI prototyping.",
        "",
        "EXPERIENCE",
        "NLP Engineer, DocuMind Inc (2022 - Present)",
        "- Developed document chunking and semantic search workflows with Hugging Face and Chroma.",
        "- Fine-tuned TensorFlow and PyTorch transformer models for entity extraction.",
        "- Built evaluation benchmarks using Scikit-learn metrics and Pandas.",
        "Research Intern, Language Tech Lab (2021 - 2022)",
        "- Implemented Python NLP preprocessing and TF-IDF baselines for academic paper retrieval.",
        "",
        "SKILLS",
        "Python, NLP, Transformers, Hugging Face, PyTorch, TensorFlow, Chroma, RAG,",
        "LangChain, Scikit-learn, Pandas, NumPy, Git",
        "",
        "EDUCATION",
        "M.S. in Computational Linguistics (2020 - 2022)",
    ],
    "priya_nair_fullstack.pdf": [
        "Priya Nair",
        "priya.nair@example.com | +1-408-555-0177",
        "",
        "SUMMARY",
        "Full-Stack Software Engineer with 3+ years of experience building React, TypeScript,",
        "and Python REST APIs for SaaS analytics dashboards.",
        "",
        "EXPERIENCE",
        "Software Engineer, MetricFlow (2022 - Present)",
        "- Built frontend analytics interfaces in React and TypeScript.",
        "- Implemented backend endpoints in FastAPI with PostgreSQL and Docker.",
        "Associate Developer, WebCraft (2021 - 2022)",
        "- Maintained SQL queries, Git workflows, and automated CI/CD checks.",
        "",
        "SKILLS",
        "Python, React, TypeScript, FastAPI, REST APIs, PostgreSQL, SQL, Docker, Git, CI/CD",
        "",
        "EDUCATION",
        "B.S. in Computer Science (2017 - 2021)",
    ],
    "david_kim_junior_ml.pdf": [
        "David Kim",
        "david.kim@example.com | +1-646-555-0133",
        "",
        "SUMMARY",
        "Entry-level Machine Learning Developer with 1.5 years of experience in Python,",
        "Scikit-learn modeling, and academic NLP projects.",
        "",
        "EXPERIENCE",
        "Junior ML Engineer, StartUp Labs (2024 - Present)",
        "- Built sentiment analysis prototypes with Hugging Face Transformers and PyTorch.",
        "- Created Pandas data cleaning scripts and baseline Logistic Regression models.",
        "",
        "SKILLS",
        "Python, PyTorch, Hugging Face, Transformers, NLP, Scikit-learn, Pandas, NumPy, Git",
        "",
        "EDUCATION",
        "B.S. in Applied Mathematics (2020 - 2024)",
    ],
}

SAMPLE_JOBS = {
    "senior_nlp_rag_engineer.txt": (
        "Senior NLP & RAG Engineer\n\n"
        "About the Role:\n"
        "We are hiring a Senior NLP Engineer to build semantic search, document parsing, "
        "and retrieval-augmented generation (RAG) microservices in production.\n\n"
        "Required Qualifications:\n"
        "- 4+ years of hands-on experience in Python and production NLP systems.\n"
        "- Strong expertise with Hugging Face Transformers, PyTorch, and embedding models.\n"
        "- Experience designing RAG pipelines with LangChain and vector stores such as FAISS or Chroma.\n"
        "- Proven experience deploying ML APIs with FastAPI and Docker.\n\n"
        "Preferred Qualifications:\n"
        "- Kubernetes, AWS, SQL, and CI/CD experience.\n"
    ),
    "ml_fraud_data_scientist.txt": (
        "Machine Learning Data Scientist - Risk & Fraud\n\n"
        "About the Role:\n"
        "Join our Risk ML team to build tabular fraud detection models, SQL feature pipelines, "
        "and calibrated scoring services.\n\n"
        "Required Qualifications:\n"
        "- 3+ years of industry experience in Python, SQL, and PostgreSQL.\n"
        "- Deep proficiency in Scikit-learn, XGBoost, Random Forest, and Pandas/NumPy.\n"
        "- Experience handling imbalanced datasets and deploying scoring endpoints via FastAPI.\n\n"
        "Preferred Qualifications:\n"
        "- Docker, MLflow, and REST APIs.\n"
    ),
    "backend_mlops_platform.txt": (
        "Senior Backend & MLOps Platform Engineer\n\n"
        "About the Role:\n"
        "Scale our core inference platform, API gateway, and automated ML deployment pipelines.\n\n"
        "Required Qualifications:\n"
        "- 4+ years of backend engineering experience with Python and FastAPI REST APIs.\n"
        "- Production mastery of Docker, Kubernetes, AWS, PostgreSQL, and Redis.\n"
        "- Experience with CI/CD automation, Linux, and MLflow or Airflow.\n\n"
        "Preferred Qualifications:\n"
        "- Spark and GitOps experience.\n"
    ),
}

# Ground-truth relevance scores (0=poor, 1=partial, 2=strong, 3=ideal) for ranking evaluation
EVAL_BENCHMARK = [
    {
        "job_id": "senior_nlp_rag_engineer",
        "job_file": "senior_nlp_rag_engineer.txt",
        "relevance_grades": {
            "ananya_sharma_ml_nlp.pdf": 3,
            "carlos_mendez_nlp_research.pdf": 2,
            "david_kim_junior_ml.pdf": 1,
            "maya_lin_backend_mlops.pdf": 1,
            "rohan_patel_data_scientist.pdf": 0,
            "priya_nair_fullstack.pdf": 0,
        },
    },
    {
        "job_id": "ml_fraud_data_scientist",
        "job_file": "ml_fraud_data_scientist.txt",
        "relevance_grades": {
            "rohan_patel_data_scientist.pdf": 3,
            "ananya_sharma_ml_nlp.pdf": 2,
            "maya_lin_backend_mlops.pdf": 1,
            "david_kim_junior_ml.pdf": 1,
            "priya_nair_fullstack.pdf": 0,
            "carlos_mendez_nlp_research.pdf": 0,
        },
    },
    {
        "job_id": "backend_mlops_platform",
        "job_file": "backend_mlops_platform.txt",
        "relevance_grades": {
            "maya_lin_backend_mlops.pdf": 3,
            "ananya_sharma_ml_nlp.pdf": 2,
            "priya_nair_fullstack.pdf": 1,
            "rohan_patel_data_scientist.pdf": 1,
            "carlos_mendez_nlp_research.pdf": 0,
            "david_kim_junior_ml.pdf": 0,
        },
    },
]


def generate_sample_assets() -> dict:
    RESUMES_DIR.mkdir(parents=True, exist_ok=True)
    JOBS_DIR.mkdir(parents=True, exist_ok=True)

    for fname, lines in SAMPLE_RESUMES.items():
        write_text_pdf(lines, RESUMES_DIR / fname)

    for fname, text in SAMPLE_JOBS.items():
        (JOBS_DIR / fname).write_text(text, encoding="utf-8")

    EVAL_BENCHMARK_PATH.write_text(json.dumps(EVAL_BENCHMARK, indent=2), encoding="utf-8")
    return {
        "resumes": len(SAMPLE_RESUMES),
        "jobs": len(SAMPLE_JOBS),
        "benchmark_queries": len(EVAL_BENCHMARK),
    }


if __name__ == "__main__":
    stats = generate_sample_assets()
    print(f"Generated sample assets: {stats}")
