.PHONY: install pipeline api app test

install:
	pip install -r requirements.txt

pipeline:
	python pipeline.py

api:
	uvicorn api.main:app --reload --port 8000

app:
	streamlit run app/streamlit_app.py

test:
	pytest tests/ -v
