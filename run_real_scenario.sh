cmake -B build && cmake --build build
./build/teleop_sim --scenario nominal --real
./build/teleop_sim --scenario stall --real
./build/teleop_sim --scenario nan --real
./build/teleop_sim --scenario unreachable --real
python tools/plot_run.py logs/nominal_real.csv --out plots/
python tools/plot_run.py logs/stall_real.csv --out plots/
python tools/plot_run.py logs/nan_real.csv --out plots/
python tools/plot_run.py logs/unreachable_real.csv --out plots/
