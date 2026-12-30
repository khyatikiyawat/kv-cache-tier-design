# Reproduce Table I, Figs. 1-3 and the Sec. III-V analyses. See README.md for setup.
#   make traces       download the 8 public traces and check their sha256
#   make all JOBS=8   every result and figure below, from the raw traces
#   make plots        redraw the three figures from the CSVs in results/ (offline)
#   make test         unit tests on synthetic streams (offline)
# JOBS sets worker processes. TRACES=a,b limits a run to some traces (configs/traces.toml) and
# writes to partial/ instead of results/ and figures/. PY selects the Python interpreter.

PY ?= python
JOBS ?= 8
TRACES ?=
export PYTHONPATH := $(CURDIR)/src
SEL = $(if $(TRACES),--traces $(TRACES),)

.PHONY: all traces prepare table1 fig1 fig2 tau fig3 doubling plots test clean

all: table1 fig1 fig2 tau fig3 doubling

traces:
	bash scripts/fetch_traces.sh

# Parse the traces and compute stack distances once, before the experiments share them.
prepare:
	$(PY) experiments/prepare.py $(SEL) --jobs $(JOBS)

table1 tau doubling: prepare
	$(PY) experiments/$@.py $(SEL) --jobs $(JOBS)

# Each figure is computed and then drawn from the CSV it just wrote.
fig1 fig2: prepare
	$(PY) experiments/$@.py $(SEL) --jobs $(JOBS)
	$(PY) experiments/plot.py $@ $(SEL)

# Fig. 3 replays BL coder alone, so it does not wait for the other traces.
fig3:
	$(PY) experiments/fig3.py $(SEL) --jobs $(JOBS)
	$(PY) experiments/plot.py fig3 $(SEL)

# Never simulates. If the same command also computes figures, wait for them.
plots: $(filter all fig1 fig2 fig3,$(MAKECMDGOALS))
	$(PY) experiments/plot.py $(SEL)

test:
	$(PY) -m pytest -q

clean:
	rm -rf data/cache partial
