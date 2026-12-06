.PHONY: install test load

install:
	python3 -m venv venv && . venv/bin/activate && pip install -r requirements.txt

test:
	python -m pytest -q

load:
	python -m pipeline.load $(ARGS)

clean:
	python -m pipeline.clean $(ARGS)

# Try first: make enrich ARGS="--limit 20"
enrich:
	python -m pipeline.enrich $(ARGS)

report:
	python -m pipeline.report $(ARGS)

golden-draft:
	python -m pipeline.golden draft $(ARGS)

golden-final:
	python -m pipeline.golden finalize $(ARGS)
