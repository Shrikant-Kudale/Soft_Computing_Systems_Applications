# Day-21 — Daily Use Case: Automated University Timetable & Shift Scheduling with GA

**Date:** 2026-01-21  |  **Sprint:** Soft-Computing-Systems-Daily-Applications

## Concept
Timetabling assigns sessions to (slot, room) pairs avoiding clashes. A GA with penalty-based fitness handles room, faculty and group clashes, capacity and fatigue; a second GA schedules employee shifts.

## Mathematical Formulation
$$
F=\sum_k\lambda_kV_k(x)
$$

$$
V_{room}=\sum_{i<j}\mathbb 1[s_i=s_j\wedge r_i=r_j]
$$

$$
V_{fatigue}=\sum_f\mathbb 1[\text{>2 consecutive periods}]
$$

## Algorithm Walkthrough
1. Load sessions and rooms.
2. Encode each session as slot*R+room.
3. Count constraint violations.
4. Evolve with uniform crossover, reset mutation, elitism.
5. Run the shift scheduler with coverage and rest rules.

## Everyday Real-World Use Cases
- University timetables
- Hospital rostering
- Retail staff scheduling
- Exam scheduling

## Files in this folder
- `README.md`
- `metadata.json`
- `rooms.csv`
- `sessions.csv`
- `shift_scheduler.py`
- `timetable_ga.py`

## Run
```bash
cd Day-21
python shift_scheduler.py
```
Requires `numpy` (matplotlib optional).
