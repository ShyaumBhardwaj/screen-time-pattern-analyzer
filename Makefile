.PHONY: install demo run schedule dashboard test lint clean

install:
	pip install -e ".[dev,dashboard]"

demo:            ## synthetic data -> full pipeline -> trained model
	screentime demo

run:             ## one ETL + feature + scoring run (what cron calls)
	screentime run

schedule:        ## keep running every 15 minutes
	screentime schedule --every 15m

dashboard:
	screentime dashboard

test:
	pytest

lint:
	ruff check .

clean:
	rm -rf data .pytest_cache .ruff_cache
