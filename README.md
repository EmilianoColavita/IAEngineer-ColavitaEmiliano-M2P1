# Nubbix Assist

Asistente de conocimiento interno de Nubbix (RAG): responde preguntas de los empleados a partir de la
documentación oficial de HR, IT y Finance, y **cita los fragmentos que usó** para responder.

> Proyecto Integrador del Módulo 2 del curso AI Engineer. **En construcción**: este README se completa
> al cierre con el setup, la comparación de chunking y los resultados de evals.

## Setup

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # completar OPENAI_API_KEY
python scripts/hello_embeddings.py   # prueba de humo
```

## Corpus

`data/corpus/` contiene los tres documentos provistos, sin modificar: `hr_policies.md`,
`it_manual.md` y `finance_processes.md`.
