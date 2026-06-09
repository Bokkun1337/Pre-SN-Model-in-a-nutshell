CXX ?= clang++
CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra -pedantic
PYTHON ?= $(shell if [ -x .venv/bin/python3 ]; then echo .venv/bin/python3; else echo python3; fi)
CONFIG ?= inlist_presn_example
CONFIG_V5 ?= inlist_presn_v5_example

.PHONY: all clean analyze_cpp run_cpp run_py run_v5 run_v5_cpp export_cpp_assets

all: presn_three_zone_extended_cpp three_zone_presn_neutrino_v5_cpp

presn_three_zone_extended_cpp: presn_three_zone_extended.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

three_zone_presn_neutrino_v5_cpp: three_zone_presn_neutrino_v5.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

export_cpp_assets:
	$(PYTHON) export_cpp_assets.py

run_cpp: presn_three_zone_extended_cpp
	./presn_three_zone_extended_cpp --config $(CONFIG)

run_py:
	$(PYTHON) presn_three_zone_extended.py --config $(CONFIG) --no-show

run_v5:
	$(PYTHON) run_three_zone_presn_neutrino_v5.py --config $(CONFIG_V5)

run_v5_cpp: three_zone_presn_neutrino_v5_cpp
	./three_zone_presn_neutrino_v5_cpp --config $(CONFIG_V5)

analyze_cpp: presn_three_zone_extended_cpp
	$(PYTHON) analyze_presn_cpp.py --run-cpp --config $(CONFIG)

clean:
	rm -f presn_three_zone_extended_cpp three_zone_presn_neutrino_v5_cpp
	rm -f presn_three_zone_extended_cpp.csv three_zone_presn_neutrino_v5_cpp.csv
	rm -f presn_three_zone_extended_cpp_result.txt presn_three_zone_extended_cpp_summary.png
	rm -rf outputs/*
	mkdir -p outputs
	touch outputs/.gitkeep
