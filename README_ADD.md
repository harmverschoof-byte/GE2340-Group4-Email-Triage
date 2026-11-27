## Evaluation, app and figures (Role 3)

| Folder / file | What it does |
|---|---|
| `eval/urgency_postprocess.py` | Recomputes urgency in code from the extracted deadline (0–2 days high, 3–5 medium, 6+ low), applied to every method before scoring |
| `eval/finish_test.sh` | One command: majority baseline + urgency rule on all methods + evaluate.py on test + figures |
| `eval/make_figures.py`, `eval/render_figures.js` | Charts for the report and slides (PNG in `figures/`) |
| `robustness/` | 15 synthetic trap emails (prompt injection, phishing, tricky dates, …) with gold labels |
| `app/app.py` | Streamlit prototype: one card per to-do, most urgent first, with the evidence sentence |
| `examples/` | 3 fake emails to try the app without real data |

Try the app with the fake examples:

```
pip install streamlit
streamlit run app/app.py -- --labels examples/labels_harm.jsonl --inputs examples/inputs_demo.jsonl
```
