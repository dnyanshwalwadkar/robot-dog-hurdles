# One command to set up, then one to try each thing.   make setup && make find
PY = .venv/bin/python
setup:            ## install everything into .venv
	python3 -m venv .venv && .venv/bin/pip install -q -U pip && .venv/bin/pip install -r requirements.txt pytest
test:             ## the automatic checks, under a minute
	$(PY) -m pytest -q
find:             ## the robot looks for a red ball
	$(PY) -m robodog.vision.find_object "red ball"
watch:            ## live 3D window
	$(PY) -m robodog.walk.watch --course mixed --level 0.7
results:          ## rebuild guides/RESULTS.md from the test files
	$(PY) -m robodog.tools.results
.PHONY: setup test find watch results
