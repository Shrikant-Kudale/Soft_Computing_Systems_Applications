# Day-09 — Daily Use Case: Smart Home HVAC & Inverter Air Conditioner

**Date:** 2026-01-09  |  **Sprint:** Soft-Computing-Systems-Daily-Applications

## Concept
An inverter AC varies compressor speed instead of switching on/off. A fuzzy controller reads temperature, humidity and occupancy to command compressor RPM and fan speed, and a thermal simulation shows comfort over a day.

## Mathematical Formulation
$$
HI\approx T+0.05\,(RH-50)
$$

$$
C\,\dot T_{in}=k(T_{out}-T_{in})+q_{occ}-\eta\,u_{rpm}
$$

$$
u_{rpm}=\mathrm{FIS}(T,RH,N_{occ})
$$

## Algorithm Walkthrough
1. Compute a simple comfort (heat) index.
2. Load hvac_rules.json.
3. Simulate hourly room thermal dynamics.
4. Apply fuzzy control every step.
5. Report energy use and comfort violations.

## Everyday Real-World Use Cases
- Inverter split ACs
- Smart thermostats
- Server-room cooling
- Greenhouse climate control

## Files in this folder
- `README.md`
- `metadata.json`
- `hvac_rules.json`
- `weather_day.csv`
- `comfort_index.py`
- `hvac_controller.py`

## Run
```bash
cd Day-09
python comfort_index.py
```
Requires `numpy` (matplotlib optional).
