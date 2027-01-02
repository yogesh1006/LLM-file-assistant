"""Milestone 2, Part B. Rank resumes for a job and show the supporting passages."""
import argparse
from collections import defaultdict
import json
import math
import re

from resume_rag import YEARS, open_index

# Seed terms let a missing skill still count in the denominator. The index and
# --skill extend this list without changing the code.
SKILLS = ("Python", "Machine Learning", "Java", "JavaScript", "TypeScript", "React",
          "SQL", "PostgreSQL", "Docker", "Kubernetes", "AWS", "FastAPI", "Django",
          "C++", "C#", "Go", "Rust", "PyTorch", "TensorFlow", "NLP", "CI/CD")
YEAR_LINK = r"\s+(?:(?:of|hands-on|professional|commercial|experience|working|work|developing|programming|coding|with|using|in)\s+)*"


def skill_pattern(skill):
    return r"(?<![\w+#])" + re.escape(skill) + r"(?![\w+#])"


def mentions(text, skill):
    return bool(re.search(skill_pattern(skill), text, re.I))


def unique(values):
    return list({s.casefold(): s for s in values}.values())


def required_skills(description, supplied, vocabulary=SKILLS):
    """Explicit clauses avoid turning a preferred skill into an eligibility rule."""
    terms = list(supplied)
    for clause in re.finditer(r"\bmust[ -]haves?\s*:\s*([^\n;]+)", description, re.I):
        value = re.split(r"\.(?:\s|$)", clause[1], maxsplit=1)[0]
        terms.extend(re.split(r",|\s+and\s+", value, flags=re.I))
    # Also recognize plain JD phrases such as "5+ years of Python experience".
    # Skip preferred clauses and leave ambiguous prose to explicit CLI filters.
    for clause in re.split(r"[;\n]|\.(?:\s|$)|,", description):
        if re.search(r"\b(prefer(?:red|ably)?|optional|bonus|nice[ -]to[ -]have)\b", clause, re.I):
            continue
        for skill in vocabulary:
            match = re.search(YEARS + YEAR_LINK + skill_pattern(skill), clause, re.I)
            if match:
                terms.append(f"{match[1]} years {skill}")
    rules = {}
    for term in terms:
        term = term.strip().strip(".")
        if not term:
            raise ValueError("Each must-have needs a skill, for example '5+ years Python'.")
        duration = re.fullmatch(YEARS + YEAR_LINK + r"(.+)", term, re.I)
        skill = re.sub(r"\s+experience$", "", duration[2].strip(), flags=re.I) if duration else term
        key = skill.casefold()
        years = float(duration[1]) if duration else 0
        rules[key] = (skill, max(years, rules.get(key, ("", 0))[1]))
    return list(rules.values())


def meets_duration(text, skill, minimum):
    """Require a duration attached to this skill in the same statement."""
    token = skill_pattern(skill)
    patterns = [YEARS + YEAR_LINK + token,
                token + r"(?:\s*[:(\-]\s*|\s+for\s+|\s+experience\s*[:(]\s*)" + YEARS]
    for line in text.splitlines():
        for pattern in patterns:
            if any(float(m[1]) >= minimum for m in re.finditer(pattern, line, re.I)):
                return True
    return False


def rank_profile(rows, desired, rules, min_years=None):
    # Each row is (cosine distance, section, passage, profile metadata).
    rows = sorted(rows, key=lambda row: (row[0], row[1], row[2]))
    meta = rows[0][3]
    evidence = []
    if min_years is not None:
        # Include the passage behind the numeric metadata filter in the result.
        for row in rows:
            durations = re.findall(YEARS, row[2], re.I)
            if row[1] in {"Experience", "Summary"} and any(float(n) >= min_years for n in durations):
                evidence.append(row)
                break
    for skill, years in rules:
        proof = next((row for row in rows if
                      (meets_duration(row[2], skill, years) if years else mentions(row[2], skill))), None)
        if proof is None:
            return None
        evidence.append(proof)
    matched = [skill for skill in desired if any(mentions(row[2], skill) for row in rows)]
    similarity = min(1.0, max(0.0, 1 - rows[0][0]))
    score = similarity
    if desired:
        score = 0.7 * similarity + 0.3 * len(matched) / len(desired)
    # Show the semantic hit, explicit requirement evidence and keyword evidence.
    evidence.insert(0, rows[0])
    for skill in matched:
        if not any(mentions(row[2], skill) for row in evidence):
            evidence.append(next(row for row in rows if mentions(row[2], skill)))
    excerpts = list(dict.fromkeys(f"{row[1]}: {row[2]}" for row in evidence))
    reasoning = f"The closest section was {rows[0][1]} (cosine similarity {similarity:.2f})."
    if desired:
        reasoning += f" The resume mentions {len(matched)} of {len(desired)} requested skills."
    if rules:
        labels = [f"{y:g}+ years {s}" if y else s for s, y in rules]
        reasoning += " Required criteria found in the excerpts: " + ", ".join(labels) + "."
    return {"candidate_name": meta["candidate_name"], "resume_path": meta["resume_path"],
            "match_score": round(score * 100), "matched_skills": matched,
            "relevant_excerpts": excerpts, "reasoning": reasoning}, score


def search_profiles(collection, description, min_years=None):
    """Retrieve every eligible passage and group evidence by resume."""
    count = len(collection.get(include=[])["ids"])
    if not count:
        return {}, list(SKILLS)
    filters = {"filter": {"experience_years": {"$gte": min_years}}} if min_years is not None else {}
    # For this small assignment search every section. Cutting to K chunks too early
    # could hide candidates before keyword scoring or eligibility checks.
    hits = collection.similarity_search_with_score(description, k=count, **filters)
    profiles = defaultdict(list)
    vocab = list(SKILLS)
    for doc, distance in hits:
        meta = doc.metadata
        profiles[meta["resume_path"]].append((distance, meta["section"], doc.page_content, meta))
        vocab.extend(json.loads(meta["skills"]))
    return profiles, vocab


def match_jobs(description, *, collection=None, top_k=10, skills=(), must_have=(), min_years=None):
    if not description.strip() or top_k < 1:
        raise ValueError("Supply a job description and a positive top K.")
    if min_years is not None and (not math.isfinite(min_years) or min_years < 0):
        raise ValueError("Minimum experience must be a nonnegative number.")
    collection = open_index() if collection is None else collection
    result = {"job_description": description, "top_matches": []}
    profiles, vocab = search_profiles(collection, description, min_years)
    if not profiles:
        return result
    vocab = unique(vocab + list(skills))
    rules = required_skills(description, must_have, vocab)
    desired = unique([s for s in vocab if mentions(description, s)]
                     + list(skills) + [s for s, _ in rules])
    ranked = []
    for rows in profiles.values():
        match = rank_profile(rows, desired, rules, min_years)
        if match is not None:
            ranked.append(match)
    ranked.sort(key=lambda item: (-item[1], item[0]["resume_path"]))
    result["top_matches"] = [item[0] for item in ranked[:top_k]]
    return result


def generate_explanations(result, *, model=None):
    """Generate each explanation using only the excerpts selected by the ranker."""
    from rag_answers import MATCH_PROMPT, answer_chain

    if not result["top_matches"]:
        return
    chain = answer_chain(MATCH_PROMPT, model)
    for match in result["top_matches"]:
        evidence = {"passages": match["relevant_excerpts"], "matched_skills": match["matched_skills"]}
        answer = chain.invoke({"question": result["job_description"],
                               "context": json.dumps(evidence, ensure_ascii=False)}).strip()
        if answer:
            match["reasoning"] = answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("description", help="Job description, in quotes")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--skill", action="append", default=[], help="Additional critical skill to score")
    parser.add_argument("--must-have", action="append", default=[], help="Required skill, e.g. '5+ years Python'")
    parser.add_argument("--min-years", type=float, help="Minimum documented general experience")
    parser.add_argument("--generate", action="store_true", help="Send retrieved passages to your configured LLM for explanations")
    args = parser.parse_args()
    try:
        result = match_jobs(args.description, top_k=args.top_k, skills=args.skill,
                            must_have=args.must_have, min_years=args.min_years)
        if args.generate:
            generate_explanations(result)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
