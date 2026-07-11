.PHONY: data train eval

data:
	python scripts/01_extract_to_jsonl.py
	python scripts/02_filter_and_lint.py

train:
	python scripts/03_train_model.py --config configs/unsloth_config.yaml

eval:
	python scripts/04_evaluate_json.py