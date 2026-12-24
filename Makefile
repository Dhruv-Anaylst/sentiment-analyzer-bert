.PHONY: setup train predict report test
setup:
	python -m pip install -r requirements.txt
train:
	python train.py
predict:
	python predict.py --text "The headphones are comfortable."
report:
	python -m src.report
test:
	python -m pytest -q
