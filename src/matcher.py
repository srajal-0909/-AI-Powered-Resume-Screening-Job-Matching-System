from dataclasses import asdict, dataclass

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import (
    ADJACENT_SKILLS,
    EMBEDDING_MODEL_NAME,
    WEIGHT_EXPERIENCE,
    WEIGHT_SEMANTIC,
    WEIGHT_SKILLS,
    WEIGHT_TFIDF,
)
from src.extractor import ParsedJob, ParsedResume


@dataclass
class MatchResult:
    rank: int
    filename: str
    candidate_name: str
    years_experience: float
    overall_score: float
    semantic_similarity: float
    experience_semantic_similarity: float
    tfidf_similarity: float
    skill_match_score: float
    experience_match_score: float
    matched_skills: list[str]
    missing_required_skills: list[str]
    missing_preferred_skills: list[str]
    transferable_skills: dict[str, list[str]]
    recommendations: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


def _generate_recommendations(
    resume: ParsedResume,
    job: ParsedJob,
    missing_req: list[str],
    missing_pref: list[str],
    transferable: dict[str, list[str]],
    exp_sem_sim: float,
    skill_score: float,
) -> list[str]:
    recs: list[str] = []

    if missing_req:
        direct_gaps = [s for s in missing_req if s not in transferable]
        adj_gaps = [s for s in missing_req if s in transferable]
        if direct_gaps:
            recs.append(
                f"Address missing required skills: {', '.join(direct_gaps)} "
                "(add verified projects, coursework, or production examples if applicable)."
            )
        if adj_gaps:
            pairs = [f"{s} (transferable from {', '.join(transferable[s])})" for s in adj_gaps]
            recs.append(
                f"Highlight transferable expertise toward required skills: {'; '.join(pairs)}."
            )

    if missing_pref:
        recs.append(
            f"Consider gaining or emphasizing preferred skills: {', '.join(missing_pref)}."
        )

    if job.min_years_experience > 0 and resume.years_experience < job.min_years_experience:
        gap = round(job.min_years_experience - resume.years_experience, 1)
        recs.append(
            f"Experience is {resume.years_experience:.1f} yrs vs. {job.min_years_experience:.1f}+ yrs "
            f"requested ({gap:.1f} yr gap); emphasize scope, ownership, and measurable impact."
        )

    if skill_score >= 0.6 and exp_sem_sim < 0.45:
        recs.append(
            "Skills appear in the skills list but are underrepresented in experience bullets; "
            "weave concrete outcomes using those tools into work history."
        )

    if not recs:
        recs.append(
            "Strong alignment across required skills, experience span, and role responsibilities; "
            "tailor summary metrics to mirror the role's primary KPIs."
        )
    return recs


class ResumeJobMatcher:
    """
    Hybrid resume-to-job matcher combining Hugging Face sentence-transformer
    embeddings, Scikit-learn TF-IDF similarity, weighted skill coverage, and
    experience alignment.
    """

    def __init__(
        self,
        embedding_model_name: str = EMBEDDING_MODEL_NAME,
        local_files_only: bool = False,
    ) -> None:
        self.embedding_model_name = embedding_model_name
        self.embedder = SentenceTransformer(
            embedding_model_name, local_files_only=local_files_only
        )

    def _encode(self, texts: list[str]) -> np.ndarray:
        return self.embedder.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def _compute_tfidf_scores(self, resume_texts: list[str], job_text: str) -> list[float]:
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        matrix = vectorizer.fit_transform([job_text] + resume_texts)
        sims = cosine_similarity(matrix[0:1], matrix[1:]).ravel()
        return [float(max(0.0, s)) for s in sims]

    def rank_candidates(
        self,
        resumes: list[ParsedResume],
        job: ParsedJob,
    ) -> list[MatchResult]:
        if not resumes:
            return []

        job_vec = self._encode([job.raw_text])[0]
        full_texts = [r.raw_text for r in resumes]
        exp_texts = [
            (r.sections.get("summary", "") + "\n" + r.sections.get("experience", "")).strip()
            or r.raw_text
            for r in resumes
        ]

        full_vecs = self._encode(full_texts)
        exp_vecs = self._encode(exp_texts)
        tfidf_scores = self._compute_tfidf_scores(full_texts, job.raw_text)

        results: list[MatchResult] = []
        for idx, resume in enumerate(resumes):
            full_sim = float(np.clip(np.dot(full_vecs[idx], job_vec), 0.0, 1.0))
            exp_sim = float(np.clip(np.dot(exp_vecs[idx], job_vec), 0.0, 1.0))
            semantic_sim = 0.4 * full_sim + 0.6 * exp_sim
            tfidf_sim = float(np.clip(tfidf_scores[idx], 0.0, 1.0))

            cand_skills = set(resume.skills)
            matched = sorted(cand_skills & set(job.all_skills))
            missing_req = [s for s in job.required_skills if s not in cand_skills]
            missing_pref = [s for s in job.preferred_skills if s not in cand_skills]

            total_weight = 2.0 * len(job.required_skills) + 1.0 * len(job.preferred_skills)
            if total_weight > 0:
                matched_weight = 2.0 * sum(
                    1 for s in job.required_skills if s in cand_skills
                ) + 1.0 * sum(1 for s in job.preferred_skills if s in cand_skills)
                skill_score = matched_weight / total_weight
            else:
                skill_score = semantic_sim

            if job.min_years_experience > 0:
                exp_score = min(1.0, resume.years_experience / job.min_years_experience)
            else:
                exp_score = 1.0

            transferable: dict[str, list[str]] = {}
            for missing in missing_req + missing_pref:
                adj = [a for a in ADJACENT_SKILLS.get(missing, []) if a in cand_skills]
                if adj:
                    transferable[missing] = adj

            overall = 100.0 * (
                WEIGHT_SEMANTIC * semantic_sim
                + WEIGHT_SKILLS * skill_score
                + WEIGHT_EXPERIENCE * exp_score
                + WEIGHT_TFIDF * tfidf_sim
            )

            recs = _generate_recommendations(
                resume=resume,
                job=job,
                missing_req=missing_req,
                missing_pref=missing_pref,
                transferable=transferable,
                exp_sem_sim=exp_sim,
                skill_score=skill_score,
            )

            results.append(
                MatchResult(
                    rank=0,
                    filename=resume.filename,
                    candidate_name=resume.name,
                    years_experience=resume.years_experience,
                    overall_score=round(overall, 2),
                    semantic_similarity=round(semantic_sim, 4),
                    experience_semantic_similarity=round(exp_sim, 4),
                    tfidf_similarity=round(tfidf_sim, 4),
                    skill_match_score=round(skill_score, 4),
                    experience_match_score=round(exp_score, 4),
                    matched_skills=matched,
                    missing_required_skills=missing_req,
                    missing_preferred_skills=missing_pref,
                    transferable_skills=transferable,
                    recommendations=recs,
                )
            )

        results.sort(key=lambda r: (r.overall_score, r.skill_match_score), reverse=True)
        for rank_idx, item in enumerate(results, start=1):
            item.rank = rank_idx
        return results
