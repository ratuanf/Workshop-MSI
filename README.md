# Week 12 Workshop: AI-Assisted Paper Assessment

Two candidates at Bank Arunika (fictional) apply for the position of Kepala Unit Kredit. An LLM gives each paper a first score with evidence. The committee makes the final decision.

All data is fictional. The documents are in Indonesian; the code and the interface are in English.

## 1. Contents

| Path | Content |
|---|---|
| `paper-assessment.ipynb` | The workshop notebook. It builds the assessment step by step. |
| `app.py` | The committee interface (Streamlit). |
| `.streamlit/` | Theme and style of the interface. |
| `utils.py` | The functions. The main ones are the same as in the notebook. |
| `.env.example` | Template for the API settings. |
| `config.py` | Number of samples, criteria, weights and the rules for the LLM. |
| `data/references/` | Assessment form, 3 competency standards (SKJ), strategic plan (Renstra). |
| `data/themes/` | Theme rules for the position. |
| `data/papers/` | The two papers: K-01 (PDF) and K-02 (DOCX). |
| `data/committee_scores.csv` | Scores from two human raters, for comparison. |
| `pyproject.toml`, `uv.lock` | Python packages, for uv. |
| `requirements.txt` | The same packages, for pip. |

`chroma_db/` and `assessments.db` are created when you run the notebook or the app.

## 2. Setup

### 2.1 API key

The LLM is called through an OpenAI-compatible API. You can use any provider and model that supports it.

1. Copy `.env.example` to `.env`.
2. Fill in the values from your provider:

   | Variable | Value |
   |---|---|
   | `LLM_API_KEY` | Your API key |
   | `LLM_BASE_URL` | The address of the OpenAI-compatible API |
   | `LLM_MODEL` | The model name, as written by the provider |

Never share `.env` or commit it to Git.

The papers are sent to the provider. They are fictional, so this is fine for the workshop. Do not upload real staff documents.

### 2.2 Python packages

Use Python 3.12. Choose **one** option and run the commands inside the project folder.

**With uv**
```bash
uv sync
```

**With pip, on Windows**
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**With pip, on macOS or Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 3. Run

### 3.1 Notebook

Open `paper-assessment.ipynb` in VS Code, select the kernel `.venv` and run the cells from top to bottom. Each paper is assessed 3 times, so the notebook calls the LLM 6 times.

### 3.2 Interface

```bash
uv run streamlit run app.py
```

Without uv, activate `.venv` first and run `streamlit run app.py`.

Open [http://localhost:8501](http://localhost:8501).

- **Evaluation History** shows the results saved by the notebook. Open one to record the committee decision.
- **New Evaluation** assesses a new upload with the same steps and settings.

## 4. How a paper is scored

1. The name, employee ID and unit on the cover page are masked.
2. The references for the position are retrieved from ChromaDB. The theme rules go into the prompt in full.
3. The LLM scores five criteria from 40 to 100, with evidence and a justification.
4. Code checks that the evidence appears in the paper.
5. Final score = (title + content + structure + 2 × analysis + language) / 6.
6. The assessment runs 3 times. NSV = standard deviation / 60 for each criterion. WAU = the weighted mean of the NSV values. Above 0.10 needs a review.
7. The committee approves or changes the scores. A change needs a reason.

## 5. Settings

Change them in `config.py`, then restart the notebook kernel or the app.

| Setting | Value | Meaning |
|---|---|---|
| `SAMPLES` | 3 | Assessments per paper |
| `TEMPERATURE` | 0.7 | Above 0, so the samples can differ and show the uncertainty |
| `MAX_TOKENS` | 6000 | Upper limit for one answer, including the model's reasoning |
| `NSV_THRESHOLD` | 0.10 | Limit for NSV and WAU |

## 6. Troubleshooting

| Problem | What to do |
|---|---|
| `The LLM settings are empty` | Fill in `.env` (section 2.1), then restart the kernel or the app. |
| Error 401 or 403 | The API key is wrong or not active. |
| Error 402 | The credit balance is too low. Add credit or use another model. |
| Error 404 | The model name does not exist at this provider. Check `LLM_MODEL`. |
| Error 429 | The model is busy or the limit of the API key is reached. Wait, or use another model. |
| `uv` is not recognised | Restart the terminal or VS Code after installing uv. |
| The kernel `.venv` does not appear | Open the project folder itself in VS Code, check that the installation finished, then reload. |
| `The file has almost no text` | The PDF is a scan. Use a PDF with real text or a DOCX. |
| `The cover page was not recognised` | The cover must follow the format of the sample papers. Without it, the identity is not masked. |
| Scores differ between runs | Normal. That is why each paper is assessed 3 times. |
