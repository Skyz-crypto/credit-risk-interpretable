.PHONY: install pipeline train api app test

install:
	pip install -r requirements.txt

pipeline:
	python pipeline.py

train:
	python pipeline.py --config config/give_me_some_credit.yaml

# api and app need the models from `make train`
api:
	uvicorn api.main:app --reload --port 8000

app:
	streamlit run app/streamlit_app.py

test:
	pytest tests/ -v
