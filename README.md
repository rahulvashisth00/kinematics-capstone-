# Lab 5: State-Space Modeling and LQR Control of a Robotic Joint

**Name:** Govind  **Roll No:** 2501630016

DC-motor-driven robotic joint modelled in state space (states: angle, velocity, current),
controlled with LQR and compared against a PID controller.

## Run
```
pip install -r requirements.txt
python lqr_lab.py
```
This prints A, B, controllability rank, K, closed-loop eigenvalues and PID/LQR metrics,
and saves the figures (`fig_*.png`).

## Results
- Q = diag(100, 1, 0.1), R = 1, K = [10.00, 1.44, 1.36]
- Closed-loop poles: -9.17, -12.46 ± 10.83j (stable)
- 1 rad step: 0% overshoot, ~0.5 s settling, 10 V peak
