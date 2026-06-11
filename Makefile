CXX ?= clang++
CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra -pedantic
CPP_INCLUDE_FLAGS ?= -Iinclude
PYTHON ?= $(shell if [ -x .venv/bin/python3 ]; then echo .venv/bin/python3; else echo python3; fi)
CONFIG ?= inlist_presn_example
CONFIG_V5 ?= inlist_presn_v5_example
CONFIG_V5_2 ?= inlist_presn_v5_2_example
CONFIG_V5_2_TRIAL ?= inlist_presn_v5_2_trial_dynamic_example
PRESN_V5_2_SRCS := $(wildcard src/presn_v5_2/*.cpp)

.PHONY: all clean analyze_cpp analyze_v5_2_csv run_cpp run_py run_v5 run_v5_cpp run_v5_2_cpp run_v5_2_trial export_cpp_assets

all: presn_three_zone_extended_cpp three_zone_presn_neutrino_v5_cpp three_zone_presn_neutrino_v5_2_cpp

presn_three_zone_extended_cpp: presn_three_zone_extended.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

three_zone_presn_neutrino_v5_cpp: three_zone_presn_neutrino_v5.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

three_zone_presn_neutrino_v5_2_cpp: $(PRESN_V5_2_SRCS)
	$(CXX) $(CXXFLAGS) $(CPP_INCLUDE_FLAGS) $^ -o $@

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

run_v5_2_cpp: three_zone_presn_neutrino_v5_2_cpp
	./three_zone_presn_neutrino_v5_2_cpp --config $(CONFIG_V5_2)

run_v5_2_trial: three_zone_presn_neutrino_v5_2_cpp
	./three_zone_presn_neutrino_v5_2_cpp --config $(CONFIG_V5_2_TRIAL)

analyze_cpp: presn_three_zone_extended_cpp
	$(PYTHON) analyze_presn_cpp.py --run-cpp --config $(CONFIG)

analyze_v5_2_csv:
	$(PYTHON) analyze_presn_v5_2_csv.py --csv outputs/v5_2_trial_dynamic.csv

clean:
	rm -f presn_three_zone_extended_cpp three_zone_presn_neutrino_v5_cpp three_zone_presn_neutrino_v5_2_cpp
	rm -f presn_three_zone_extended_cpp.csv three_zone_presn_neutrino_v5_cpp.csv
	rm -f presn_three_zone_extended_cpp_result.txt presn_three_zone_extended_cpp_summary.png
	rm -rf outputs/*
	mkdir -p outputs
	touch outputs/.gitkeep
