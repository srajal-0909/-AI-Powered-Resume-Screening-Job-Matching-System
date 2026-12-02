from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESUMES_DIR = DATA_DIR / "resumes"
JOBS_DIR = DATA_DIR / "jobs"
EVAL_BENCHMARK_PATH = DATA_DIR / "eval_benchmark.json"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Hybrid ranking weights (sum to 1.0)
WEIGHT_SEMANTIC = 0.45
WEIGHT_SKILLS = 0.35
WEIGHT_EXPERIENCE = 0.10
WEIGHT_TFIDF = 0.10

# Canonical skill taxonomy with common aliases / abbreviations
SKILL_TAXONOMY: dict[str, list[str]] = {
    "Python": ["python", "py"],
    "SQL": ["sql", "t-sql", "pl/sql"],
    "PostgreSQL": ["postgresql", "postgres"],
    "PyTorch": ["pytorch", "torch"],
    "TensorFlow": ["tensorflow", "tf"],
    "Scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "Hugging Face": ["hugging face", "huggingface", "transformers"],
    "NLP": ["nlp", "natural language processing", "text mining"],
    "LangChain": ["langchain"],
    "FAISS": ["faiss"],
    "Chroma": ["chromadb", "chroma"],
    "RAG": ["rag", "retrieval-augmented generation", "retrieval augmented generation"],
    "FastAPI": ["fastapi"],
    "Docker": ["docker", "containers"],
    "Kubernetes": ["kubernetes", "k8s"],
    "AWS": ["aws", "amazon web services", "sagemaker", "ec2", "s3"],
    "GCP": ["gcp", "google cloud", "bigquery", "vertex ai"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "XGBoost": ["xgboost"],
    "Random Forest": ["random forest"],
    "Logistic Regression": ["logistic regression"],
    "Git": ["git", "github", "gitlab"],
    "CI/CD": ["ci/cd", "github actions", "jenkins"],
    "MLflow": ["mlflow"],
    "Spark": ["spark", "pyspark"],
    "Airflow": ["airflow", "apache airflow"],
    "React": ["react", "reactjs"],
    "TypeScript": ["typescript"],
    "REST APIs": ["rest api", "rest apis", "restful"],
    "Redis": ["redis"],
    "Linux": ["linux", "bash"],
}

# Transferable skill groups for near-miss recommendations
ADJACENT_SKILLS: dict[str, list[str]] = {
    "TensorFlow": ["PyTorch"],
    "PyTorch": ["TensorFlow"],
    "Kubernetes": ["Docker"],
    "Docker": ["Kubernetes"],
    "GCP": ["AWS"],
    "AWS": ["GCP"],
    "FAISS": ["Chroma"],
    "Chroma": ["FAISS"],
    "PostgreSQL": ["SQL"],
}
