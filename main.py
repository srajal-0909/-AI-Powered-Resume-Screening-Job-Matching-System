import argparse
from pathlib import Path

import uvicorn

from src.config import JOBS_DIR, RESUMES_DIR
from src.evaluate import run_evaluation
from src.extractor import parse_job_description, parse_resume_text
from src.matcher import ResumeJobMatcher
from src.pdf_parser import extract_text_from_pdf
from src.sample_data import generate_sample_assets


def cmd_match(job_path: Path, resumes_dir: Path) -> None:
    resumes = [
        parse_resume_text(extract_text_from_pdf(p), filename=p.name)
        for p in sorted(resumes_dir.glob("*.pdf"))
    ]
    job = parse_job_description(job_path.read_text(encoding="utf-8"), job_id=job_path.stem)
    matcher = ResumeJobMatcher(local_files_only=True)
    ranked = matcher.rank_candidates(resumes, job)

    print(f"\nJob: {job.title} (min_years={job.min_years_experience})")
    print(f"Required skills : {job.required_skills}")
    print(f"Preferred skills: {job.preferred_skills}\n")
    for r in ranked:
        print(
            f"#{r.rank} {r.candidate_name:<16} | Score={r.overall_score:5.1f} | "
            f"Sem={r.semantic_similarity:.3f} | Skill={r.skill_match_score:.2f} | "
            f"Exp={r.years_experience:.1f}y"
        )
        if r.missing_required_skills:
            print(f"   Missing Required : {', '.join(r.missing_required_skills)}")
        print(f"   Recommendation   : {r.recommendations[0]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Resume Screening & Job Matching CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init-data", help="Generate sample PDF resumes and job descriptions.")
    sub.add_parser("evaluate", help="Run ranking evaluation across benchmark jobs.")
    match_p = sub.add_parser("match", help="Rank PDF resumes against a job description file.")
    match_p.add_argument(
        "--job",
        type=Path,
        default=JOBS_DIR / "senior_nlp_rag_engineer.txt",
    )
    match_p.add_argument("--resumes-dir", type=Path, default=RESUMES_DIR)

    serve_p = sub.add_parser("serve", help="Run the FastAPI server.")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()
    if args.command == "init-data":
        print(generate_sample_assets())
    elif args.command == "evaluate":
        run_evaluation()
    elif args.command == "match":
        cmd_match(args.job, args.resumes_dir)
    elif args.command == "serve":
        uvicorn.run("src.api:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
