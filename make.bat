@echo off
if "%1"=="data" (
    echo Running data pipeline...
    python scripts\01_extract_to_jsonl.py
    python scripts\02_filter_and_lint.py
) else if "%1"=="train" (
    echo Starting training...
    python scripts\03_train_model.py
) else if "%1"=="eval" (
    echo Running evaluation...
    python scripts\04_evaluate_json.py
) else (
    echo Unknown command.
    echo Available commands:
    echo   make data   - Extract and filter the dataset
    echo   make train  - Train the model
    echo   make eval   - Evaluate the model
)
