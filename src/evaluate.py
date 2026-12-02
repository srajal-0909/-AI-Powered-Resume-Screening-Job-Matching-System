import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import ndcg_score

from src.config import EVAL_BENCHMARK_PATH, FIGURES_DIR, JOBS_DIR, REPORTS_DIR, RESUMES_DIR
from src.extractor import parse_job_description, parse_resume_text
from src.matcher import ResumeJobMatcher
from src.pdf_parser import extract_text_from_pdf


def _evaluate_method(
    ranked_filenames_by_job: dict[str, list[str]],
    scores_by_job: dict[str, dict[str, float]],
    benchmark: list[dict],
    method_name: str,
) -> dict:
    ndcg3_list = []
    ndcg6_list = []
    mrr_list = []
    prec2_list = []
    spearman_list = []

    for item in benchmark:
        job_id = item["job_id"]
        grades_map = item["relevance_grades"]
        all_files = list(grades_map.keys())

        y_true = np.array([[grades_map[f] for f in all_files]], dtype=float)
        y_score = np.array([[scores_by_job[job_id][f] for f in all_files]], dtype=float)

        ndcg3_list.append(float(ndcg_score(y_true, y_score, k=3)))
        ndcg6_list.append(float(ndcg_score(y_true, y_score, k=6)))

        ranked = ranked_filenames_by_job[job_id]
        rr = 0.0
        for rank, fname in enumerate(ranked, start=1):
            if grades_map[fname] >= 2:
                rr = 1.0 / rank
                break
        mrr_list.append(rr)
        prec2_list.append(sum(1 for f in ranked[:2] if grades_map[f] >= 2) / 2.0)

        rho, _ = spearmanr(y_true.ravel(), y_score.ravel())
        spearman_list.append(0.0 if np.isnan(rho) else float(rho))

    return {
        "method": method_name,
        "ndcg@3": round(float(np.mean(ndcg3_list)), 4),
        "ndcg@6": round(float(np.mean(ndcg6_list)), 4),
        "mrr": round(float(np.mean(mrr_list)), 4),
        "precision@2": round(float(np.mean(prec2_list)), 4),
        "spearman_rho": round(float(np.mean(spearman_list)), 4),
    }


def plot_ranking_evaluation(
    eval_df: pd.DataFrame,
    out_path: Path = FIGURES_DIR / "ranking_evaluation.png",
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    metrics = ["ndcg@3", "ndcg@6", "mrr", "precision@2", "spearman_rho"]
    labels = ["NDCG@3", "NDCG@6", "MRR", "Precision@2", "Spearman rho"]

    x = np.arange(len(metrics))
    width = 0.24
    fig, ax = plt.subplots(figsize=(9.2, 4.8))

    for i, row in eval_df.iterrows():
        vals = [row[m] for m in metrics]
        bars = ax.bar(x + (i - 1) * width, vals, width=width, label=row["method"])
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Candidate Ranking Evaluation Across 3 Jobs")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_candidate_breakdown(
    rankings_df: pd.DataFrame,
    job_id: str = "senior_nlp_rag_engineer",
    out_path: Path = FIGURES_DIR / "candidate_score_breakdown.png",
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub = rankings_df[rankings_df["job_id"] == job_id].sort_values("overall_score", ascending=True)

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    names = sub["candidate_name"]
    ax.barh(names, sub["overall_score"], color="#2c5f8a")
    for idx, val in enumerate(sub["overall_score"]):
        ax.text(val + 1.0, idx, f"{val:.1f}", va="center", fontsize=8.5)

    ax.set_xlim(0, 105)
    ax.set_xlabel("Hybrid Match Score (0-100)")
    ax.set_title(f"Candidate Ranking: {sub['job_title'].iloc[0]}")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def run_evaluation(
    resumes_dir: Path = RESUMES_DIR,
    jobs_dir: Path = JOBS_DIR,
    benchmark_path: Path = EVAL_BENCHMARK_PATH,
    reports_dir: Path = REPORTS_DIR,
) -> dict:
    reports_dir.mkdir(parents=True, exist_ok=True)
    resumes = [
        parse_resume_text(extract_text_from_pdf(p), filename=p.name)
        for p in sorted(resumes_dir.glob("*.pdf"))
    ]
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    matcher = ResumeJobMatcher(local_files_only=True)

    all_rows = []
    method_rankings: dict[str, dict[str, list[str]]] = {
        "TF-IDF Only": {},
        "Semantic Embeddings (MiniLM)": {},
        "Hybrid Matcher": {},
    }
    method_scores: dict[str, dict[str, dict[str, float]]] = {
        "TF-IDF Only": {},
        "Semantic Embeddings (MiniLM)": {},
        "Hybrid Matcher": {},
    }

    for item in benchmark:
        job_id = item["job_id"]
        jd_text = (jobs_dir / item["job_file"]).read_text(encoding="utf-8")
        job = parse_job_description(jd_text, job_id=job_id)
        ranked = matcher.rank_candidates(resumes, job)

        method_rankings["Hybrid Matcher"][job_id] = [r.filename for r in ranked]
        method_scores["Hybrid Matcher"][job_id] = {r.filename: r.overall_score for r in ranked}

        sem_sorted = sorted(ranked, key=lambda r: r.semantic_similarity, reverse=True)
        method_rankings["Semantic Embeddings (MiniLM)"][job_id] = [r.filename for r in sem_sorted]
        method_scores["Semantic Embeddings (MiniLM)"][job_id] = {
            r.filename: r.semantic_similarity for r in ranked
        }

        tfidf_sorted = sorted(ranked, key=lambda r: r.tfidf_similarity, reverse=True)
        method_rankings["TF-IDF Only"][job_id] = [r.filename for r in tfidf_sorted]
        method_scores["TF-IDF Only"][job_id] = {r.filename: r.tfidf_similarity for r in ranked}

        for r in ranked:
            all_rows.append(
                {
                    "job_id": job_id,
                    "job_title": job.title,
                    "rank": r.rank,
                    "filename": r.filename,
                    "candidate_name": r.candidate_name,
                    "years_experience": r.years_experience,
                    "overall_score": r.overall_score,
                    "semantic_similarity": r.semantic_similarity,
                    "skill_match_score": r.skill_match_score,
                    "experience_match_score": r.experience_match_score,
                    "tfidf_similarity": r.tfidf_similarity,
                    "matched_skills": ", ".join(r.matched_skills),
                    "missing_required_skills": ", ".join(r.missing_required_skills),
                    "missing_preferred_skills": ", ".join(r.missing_preferred_skills),
                    "recommendations": " | ".join(r.recommendations),
                    "ground_truth_grade": item["relevance_grades"].get(r.filename, 0),
                }
            )

    eval_rows = [
        _evaluate_method(method_rankings[m], method_scores[m], benchmark, m)
        for m in ["TF-IDF Only", "Semantic Embeddings (MiniLM)", "Hybrid Matcher"]
    ]
    eval_df = pd.DataFrame(eval_rows)
    rankings_df = pd.DataFrame(all_rows)

    eval_df.to_csv(reports_dir / "ranking_evaluation.csv", index=False)
    rankings_df.to_csv(reports_dir / "candidate_rankings.csv", index=False)
    plot_ranking_evaluation(eval_df, out_path=FIGURES_DIR / "ranking_evaluation.png")
    plot_candidate_breakdown(rankings_df, out_path=FIGURES_DIR / "candidate_score_breakdown.png")

    summary = {
        "num_resumes": len(resumes),
        "num_jobs": len(benchmark),
        "ranking_methods": eval_rows,
    }
    with open(reports_dir / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Ranking Evaluation:")
    print(eval_df.to_string(index=False))
    return summary


if __name__ == "__main__":
    run_evaluation()
