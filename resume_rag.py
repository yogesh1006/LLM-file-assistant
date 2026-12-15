"""Preview, index and ask questions about local resumes with LangChain."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from fs_tools import FileTools, READABLE

ROOT = Path(__file__).resolve().parent
INDEX = ROOT / "output" / "resume_index"
# Change this when the chunk format, metadata rules or embedding model changes.
INDEX_VERSION = "minilm-l6-v2-sections-recursive-600-100-v2"
SPLITTER = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
HEADINGS = {
    "name": "Name", "role": "Role", "title": "Role", "summary": "Summary",
    "profile": "Summary", "professional summary": "Summary",
    "skills": "Skills", "technical skills": "Skills", "core skills": "Skills",
    "experience": "Experience", "professional experience": "Experience",
    "work experience": "Experience", "employment history": "Experience",
    "education": "Education", "projects": "Projects", "certifications": "Certifications",
    "portfolio": "Contact", "contact": "Contact", "contact information": "Contact",
}
YEARS = r"(?<![\w.])(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b"


def split_sections(text):
    """Recognize both 'Skills: Python' and a heading followed by several lines."""
    sections = {}
    current = "Header"
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        title, colon, rest = line.lstrip("# ").partition(":")
        heading = HEADINGS.get(title.strip().casefold())
        if heading:
            current = heading
            line = rest.strip() if colon else ""
        if line:
            sections.setdefault(current, []).append(line)
    return sections


def chunks(text):
    """Split within a single section so its label applies to every resulting chunk."""
    yield from SPLITTER.split_text(text)


def prepare_resume(path, text):
    sections = split_sections(text)
    header = sections.get("Header", [])
    names = sections.get("Name", header[:1])
    skills = []
    for line in sections.get("Skills", []):
        for item in re.split(r"[,;|•]", line):
            skill = item.strip(" -\t")
            if skill and skill.casefold() not in {s.casefold() for s in skills}:
                skills.append(skill)
    experience = "\n".join(sections.get("Experience", []) + sections.get("Summary", []))
    years = [float(value) for value in re.findall(YEARS, experience, re.I)]
    profile = {
        "candidate_name": names[0] if names else Path(path).stem,
        "resume_path": path, "skills": skills, "experience_years": max(years, default=None),
        "education": " ".join(sections.get("Education", [])),
    }
    passages = []
    for section, lines in sections.items():
        if section in {"Name", "Contact"}:
            continue
        if section == "Header":
            lines = lines if "Name" in sections else lines[1:]
            section = "Summary"
        for passage in chunks("\n".join(lines)):
            if passage:
                passages.append({"section": section, "text": passage})
    if not passages:
        raise ValueError(f"No searchable resume sections in {path}")
    return {"profile": profile, "chunks": passages}


def load_resume(files, path):
    result = files.read_file(path)
    if not result["success"]:
        raise ValueError(f"{path}: {result['error']}")
    return prepare_resume(Path(result["filepath"]).as_posix(), result["content"])


class LocalMiniLM(Embeddings):
    """Expose Chroma's local ONNX model through LangChain's embeddings interface."""

    def __init__(self):
        self.model = DefaultEmbeddingFunction()

    def embed_documents(self, texts):
        return [vector.tolist() for vector in self.model(texts)]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def vector_store(database, name, *, create):
    return Chroma(
        persist_directory=str(database),
        collection_name=name,
        embedding_function=LocalMiniLM(),
        collection_configuration={"hnsw": {"space": "cosine"}},
        create_collection_if_not_exists=create,
    )


def index_resumes(workspace=ROOT, database=INDEX):
    files = FileTools(workspace)
    listing = files.list_files("resumes")
    if listing and "error" in listing[0]:
        raise ValueError(listing[0]["error"])
    resumes = [load_resume(files, row["filepath"]) for row in listing
               if row["extension"] in READABLE]
    # A complete snapshot keeps a reader on the previous index until all writes succeed.
    digest = hashlib.sha256(json.dumps([INDEX_VERSION, resumes], sort_keys=True).encode()).hexdigest()
    database = Path(database)
    name = "resumes-" + digest[:32]
    store = vector_store(database, name, create=True)
    expected = sum(len(resume["chunks"]) for resume in resumes)
    if len(store.get(include=[])["ids"]) != expected:
        for resume in resumes:
            profile = resume["profile"]
            metadata = {key: value for key, value in profile.items() if value is not None}
            metadata["skills"] = json.dumps(profile["skills"], ensure_ascii=False)
            passages = resume["chunks"]
            for start in range(0, len(passages), 64):
                batch = passages[start:start + 64]
                documents = [
                    Document(page_content=passage["text"], metadata=dict(metadata, section=passage["section"]),
                             id=f"{profile['resume_path']}#{i}")
                    for i, passage in enumerate(batch, start=start)
                ]
                store.add_documents(documents)
    if len(store.get(include=[])["ids"]) != expected:
        raise RuntimeError("Incomplete index. Run the index command again.")
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=database, delete=False) as handle:
        handle.write(name)
    os.replace(handle.name, database / "active.txt")
    return {"resumes": len(resumes), "chunks": expected, "index": str(database)}


def open_index(database=INDEX):
    pointer = Path(database) / "active.txt"
    if not pointer.is_file():
        raise ValueError("Build the index first with python resume_rag.py index")
    return vector_store(database, pointer.read_text(encoding="utf-8").strip(), create=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("preview").add_argument("resume", help="Workspace-relative resume path")
    commands.add_parser("index")
    ask = commands.add_parser("ask", help="Answer a question using retrieved resume passages")
    ask.add_argument("question")
    ask.add_argument("--resume", help="Restrict evidence to this indexed resume path")
    ask.add_argument("--top-k", type=int, default=4, help="Maximum number of retrieved passages")
    ask.add_argument("--preview-prompt", action="store_true", help="Print the prompt locally and skip generation")
    args = parser.parse_args()
    try:
        if args.command == "preview":
            result = load_resume(FileTools(ROOT), args.resume)
        elif args.command == "index":
            result = index_resumes()
        else:
            from rag_answers import ask_question

            result = ask_question(open_index(), args.question, resume=args.resume,
                                  top_k=args.top_k, preview=args.preview_prompt)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
