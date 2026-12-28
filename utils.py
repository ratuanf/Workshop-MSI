"""Functions for the paper assessment. The notebook builds the main ones step by step; app.py uses this file."""
import json
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

import chromadb
import docx
import pdfplumber
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

from config import (API_KEY, BASE_URL, EMBED_MODEL, LABELS, MAX_TOKENS, MODEL, NSV_THRESHOLD, REASONING, RETRIES, SAMPLES,
                    SCORE_MAX, SCORE_MIN, SYSTEM_PROMPT, TEMPERATURE, WEIGHTS)

ROOT = Path(__file__).parent
DATA = ROOT / "data"


def read_pages(path):
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        with pdfplumber.open(path) as pdf:
            return [page.extract_text() or "" for page in pdf.pages]
    if path.suffix.lower() == ".docx":
        pages = [[]]
        for p in docx.Document(path).paragraphs:
            if 'w:type="page"' in p._p.xml:
                pages.append([])
            if p.text.strip():
                pages[-1].append(p.text.strip())
        return ["\n".join(page) for page in pages]
    raise ValueError("Use a .pdf or .docx file")


def read_paper(path):
    pages = read_pages(path)
    if len(" ".join(pages).split()) < 100:
        raise ValueError("The file has almost no text. It may be a scanned PDF.")

    cover = re.search(r"TAHUN \d{4}\s+(.+?)\s+Disusun oleh:\s*\n(.+)\nNomor pegawai: (\S+)\n(.+)", pages[0], re.S)
    if not cover:
        return {"title": "", "text": "\n".join(pages), "masked": False}

    title, name, number, unit = (" ".join(x.split()) for x in cover.groups())
    unit = unit.split(" BANK ")[0]
    text = "\n".join(pages[1:])
    for value, tag in ((name, "[NAME]"), (number, "[EMPLOYEE_ID]"), (unit, "[UNIT]")):
        text = text.replace(value, tag)
    return {"title": title, "text": text, "masked": True}


def find_theme(position):
    for path in (DATA / "themes").glob("*.pdf"):
        if position.upper() in path.name:
            return "\n".join(read_pages(path))
    raise FileNotFoundError(f"No theme rules for {position} in data/themes")


def list_positions():
    return sorted(p.stem.replace("SKJ_", "").replace("_", " ") for p in (DATA / "references").glob("SKJ_*.pdf")
                  if any(p.stem[4:].replace("_", " ").upper() in t.name for t in (DATA / "themes").glob("*.pdf")))


def load_chunks():
    chunks = []
    for path in sorted((DATA / "references").glob("*.pdf")):
        doc_type = path.stem.split("_")[0].lower()
        position = path.stem[4:].replace("_", " ") if doc_type == "skj" else "all"
        for part in re.split(r"\n(?=\d{1,2}\.\d? [A-Z])", "\n".join(read_pages(path)))[1:]:
            chunks.append({"text": part.strip(), "source": path.name, "doc_type": doc_type, "position": position})
    return chunks


def load_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL)


def build_index(embedder):
    chunks = load_chunks()
    client = chromadb.PersistentClient(path=str(ROOT / "chroma_db"))
    if "references" in [c.name for c in client.list_collections()]:
        client.delete_collection("references")
    collection = client.create_collection("references", configuration={"hnsw": {"space": "cosine"}})
    collection.add(
        ids=[str(i) for i in range(len(chunks))],
        embeddings=embedder.encode(["passage: " + c["text"] for c in chunks], normalize_embeddings=True).tolist(),
        documents=[c["text"] for c in chunks],
        metadatas=[{k: c[k] for k in ("source", "doc_type", "position")} for c in chunks],
    )
    return collection


def retrieve(collection, embedder, query, k, where):
    q = embedder.encode("query: " + query, normalize_embeddings=True).tolist()
    r = collection.query(query_embeddings=[q], n_results=k, where=where)
    return [{"text": t, **m, "score": 1 - d} for t, m, d in zip(r["documents"][0], r["metadatas"][0], r["distances"][0])]


def get_context(collection, embedder, title, position):
    return (
        retrieve(collection, embedder, f"tugas utama, kompetensi manajerial dan teknis {position}", 4,
                 {"$and": [{"doc_type": "skj"}, {"position": position}]})
        + retrieve(collection, embedder, title or position, 3, {"doc_type": "renstra"})
        + retrieve(collection, embedder, "deskripsi rentang skor, ketajaman analisis, dan sistematika", 4, {"doc_type": "form"})
    )


def build_prompt(paper, position, theme, context):
    references = "\n\n".join(f"[{c['source']}]\n{c['text']}" for c in context)
    return (f"## Jabatan yang dituju\n{position}\n\n"
            f"## Ketentuan tema\n{theme}\n\n"
            f"## Konteks jabatan dan pedoman penilaian\n{references}\n\n"
            f"## Makalah\n<makalah>\nJudul: {paper['title']}\n{paper['text']}\n</makalah>\n\n"
            "Nilai makalah di atas sesuai aturan.")


class Criterion(BaseModel):
    evidence: str = Field(min_length=1)
    justification: str = Field(min_length=1)
    score: int = Field(ge=SCORE_MIN, le=SCORE_MAX)


class Assessment(BaseModel):
    summary: str = Field(min_length=1)
    title: Criterion
    content: Criterion
    structure: Criterion
    analysis: Criterion
    language: Criterion


def connect_llm():
    if not (API_KEY and BASE_URL and MODEL):
        raise RuntimeError("The LLM settings are empty. Copy .env.example to .env and fill in your API key.")
    return OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=120, max_retries=4)


def ask_llm(llm, prompt):
    response = llm.chat.completions.create(
        model=MODEL,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        extra_body={"reasoning": REASONING} if "openrouter" in BASE_URL else None,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content or ""


def assess_once(llm, prompt):
    for _ in range(RETRIES + 1):
        answer = re.search(r"\{.*\}", ask_llm(llm, prompt), re.S)
        try:
            return Assessment.model_validate_json(answer.group() if answer else "").model_dump()
        except ValidationError:
            continue
    return None


def assess_samples(llm, prompt, n=SAMPLES):
    with ThreadPoolExecutor(n) as pool:
        return [run for run in pool.map(lambda _: assess_once(llm, prompt), range(n)) if run]


def normalize(text):
    return re.sub(r"[\W_]+", " ", text.lower()).strip()


def evidence_found(evidence, paper):
    source = normalize(f"Judul: {paper['title']} {paper['text']}")
    parts = [normalize(part) for part in re.split(r"\.\.\.|\n", evidence)]
    return len(" ".join(parts).split()) >= 3 and all(part in source for part in parts)


def final_score(scores):
    return round(sum(scores[k] * w for k, w in WEIGHTS.items()) / sum(WEIGHTS.values()), 1)


def combine(runs, paper):
    result = {"criteria": {}, "valid_samples": len(runs)}
    for k in WEIGHTS:
        scores = [run[k]["score"] for run in runs]
        std = stdev(scores) if len(scores) > 1 else 0.0
        result["criteria"][k] = {"score": round(mean(scores), 1), "samples": scores, "std": round(std, 1),
                                 "nsv": round(std / (SCORE_MAX - SCORE_MIN), 3)}

    # show the text of the run whose scores are closest to the mean
    best = min(runs, key=lambda run: sum((run[k]["score"] - result["criteria"][k]["score"]) ** 2 for k in WEIGHTS))
    for k, c in result["criteria"].items():
        c.update(justification=best[k]["justification"], evidence=best[k]["evidence"],
                 evidence_found=evidence_found(best[k]["evidence"], paper), review=c["nsv"] > NSV_THRESHOLD)

    result["summary"] = best["summary"]
    result["final_score"] = final_score({k: c["score"] for k, c in result["criteria"].items()})
    result["wau"] = round(sum(c["nsv"] * WEIGHTS[k] for k, c in result["criteria"].items()) / sum(WEIGHTS.values()), 3)
    result["review"] = result["wau"] > NSV_THRESHOLD
    return result


def add_details(result, path, position, paper, context):
    return result | {"paper": Path(path).name, "position": position, "model": MODEL, "total_samples": SAMPLES,
                     "masked": paper["masked"], "sources": sorted({c["source"] for c in context})}


def assess_paper(path, position, llm, collection, embedder, progress=lambda step, message: None):
    progress("extraction", "Reading the paper and masking the identity...")
    paper = read_paper(path)
    if not paper["masked"]:
        progress("extraction", "Cover page not recognised: the identity is not masked.")

    progress("context", "Searching the reference documents in ChromaDB...")
    context = get_context(collection, embedder, paper["title"], position)
    prompt = build_prompt(paper, position, find_theme(position), context)
    progress("context", f"{len(context)} reference chunks found.")

    progress("sampling", f"Assessing the paper {SAMPLES} times with {MODEL}...")
    runs = assess_samples(llm, prompt)
    progress("sampling", f"{len(runs)} of {SAMPLES} answers are valid.")
    if not runs:
        raise RuntimeError("The LLM gave no valid answer. The paper needs a manual assessment.")

    progress("uncertainty", "Calculating NSV and WAU...")
    result = combine(runs, paper)
    progress("result", f"Final score: {result['final_score']}")
    return add_details(result, path, position, paper, context)


def review_reasons(result):
    unstable = [LABELS[k] for k, c in result["criteria"].items() if c["review"]]
    missing = [LABELS[k] for k, c in result["criteria"].items() if not c["evidence_found"]]
    reasons = []
    if result["review"] or unstable:
        reasons.append("scores differ between samples" + (f" ({', '.join(unstable)})" if unstable else ""))
    if missing:
        reasons.append(f"evidence not found in the paper ({', '.join(missing)})")
    return reasons


def connect_db():
    db = sqlite3.connect(ROOT / "assessments.db")
    db.row_factory = sqlite3.Row
    db.executescript("""
        CREATE TABLE IF NOT EXISTS assessments (
            id INTEGER PRIMARY KEY, created_at TEXT, paper TEXT, position TEXT, model TEXT,
            final_score REAL, wau REAL, result TEXT);
        CREATE TABLE IF NOT EXISTS decisions (
            id INTEGER PRIMARY KEY, assessment_id INTEGER REFERENCES assessments(id), decided_at TEXT,
            member TEXT, final_score REAL, scores TEXT, reason TEXT);
    """)
    return db


def save_assessment(result):
    with connect_db() as db:
        return db.execute(
            "INSERT INTO assessments (created_at, paper, position, model, final_score, wau, result) VALUES (?,?,?,?,?,?,?)",
            (datetime.now().isoformat(timespec="seconds"), result["paper"], result["position"], result["model"],
             result["final_score"], result["wau"], json.dumps(result, ensure_ascii=False))).lastrowid


def save_decision(assessment_id, member, scores, reason):
    result = load_assessment(assessment_id)["result"]
    changed = [LABELS[k] for k, c in result["criteria"].items() if round(c["score"]) != scores[k]]
    if not member.strip():
        raise ValueError("Enter the name of the committee member.")
    if changed and not reason.strip():
        raise ValueError(f"Scores changed for {', '.join(changed)}. Write a reason.")
    final = final_score(scores) if changed else result["final_score"]
    with connect_db() as db:
        db.execute("INSERT INTO decisions (assessment_id, decided_at, member, final_score, scores, reason) "
                   "VALUES (?,?,?,?,?,?)",
                   (assessment_id, datetime.now().isoformat(timespec="seconds"), member.strip(), final,
                    json.dumps(scores), reason.strip()))
    return final


def list_assessments():
    with connect_db() as db:
        return [dict(row) for row in db.execute("""
            SELECT a.id, a.created_at, a.paper, a.position, a.final_score, a.wau,
                   (SELECT final_score FROM decisions d WHERE d.assessment_id = a.id ORDER BY d.id DESC LIMIT 1) AS committee_score
            FROM assessments a ORDER BY a.id DESC""")]


def load_assessment(assessment_id):
    with connect_db() as db:
        row = dict(db.execute("SELECT * FROM assessments WHERE id = ?", (assessment_id,)).fetchone())
        decision = db.execute("SELECT * FROM decisions WHERE assessment_id = ? ORDER BY id DESC LIMIT 1",
                              (assessment_id,)).fetchone()
    return row | {"result": json.loads(row["result"]), "decision": dict(decision) if decision else None}
