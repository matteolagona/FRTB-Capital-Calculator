.PHONY: install data test notebooks clean

install:
	pip install -e ".[dev]"

data:
	python -m frtb_sbm.data

test:
	pytest tests/ -v

notebooks:
	jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache htmlcov .coverage
