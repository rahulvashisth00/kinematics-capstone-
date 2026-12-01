"""Lab 5: State-space modelling and LQR control of a DC-motor robotic joint.
Govind | Roll No. 2501630016
Only numpy, scipy, matplotlib required."""
import numpy as np, scipy.linalg as la
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------- Q1: plant ----------
J, b, Kt, Ke, Rm, Lm = 0.02, 0.01, 0.5, 0.5, 2.0, 0.1
A = np.array([[0, 1, 0],
              [0, -b/J, Kt/J],
              [0, -Ke/Lm, -Rm/Lm]])
B = np.array([[0], [0], [1/Lm]])
C = np.array([[1, 0, 0]]); D = np.zeros((1, 1))
n = 3
print("A=\n", A, "\nB=\n", B)
print("Open-loop eigenvalues:", np.linalg.eigvals(A))

# ---------- Q2: controllability ----------
Wc = np.hstack([B, A@B, A@A@B])
print("Controllability matrix:\n", Wc, "\nrank =", np.linalg.matrix_rank(Wc), " det =", np.linalg.det(Wc))
Wo = np.vstack([C, C@A, C@A@A]); print("Observability rank =", np.linalg.matrix_rank(Wo))

# ---------- Q3: LQR ----------
def lqr(A, B, Q, R):
    P = la.solve_continuous_are(A, B, Q, R)
    K = np.linalg.solve(R, B.T@P)
    return K, P
Q = np.diag([100.0, 1.0, 0.1]); R = np.array([[1.0]])
K, P = lqr(A, B, Q, R)
print("Q=", np.diag(Q), "R=", R, "\nK=", K)

# ---------- Q4: eigenvalues ----------
Acl = A - B@K
ev = np.linalg.eigvals(Acl); print("Closed-loop eigenvalues:", ev)

# ---------- simulation helpers ----------
dt, T = 1e-4, 3.0
t = np.arange(0, T, dt)
Vmax = 12.0
def sim(ctrl, r=1.0, dist=None, sat=True):
    x = np.zeros(n); xs, us = [], []
    st = {}
    for k, tk in enumerate(t):
        u = ctrl(x, r, tk, st)
        if sat: u = np.clip(u, -Vmax, Vmax)
        tau_d = dist(tk) if dist else 0.0
        dx = A@x + B.flatten()*u + np.array([0, -tau_d/J, 0])
        x = x + dt*dx
        xs.append(x.copy()); us.append(u)
    return np.array(xs), np.array(us)

def lqr_ctrl(Kg):
    return lambda x, r, tk, st: float(-(Kg@(x - np.array([r, 0, 0])))[0])

# PID on the angle with filtered derivative
Kp, Ki, Kd, N = 8.0, 0.5, 0.8, 100.0
def pid_ctrl(x, r, tk, st):
    e = r - x[0]
    st.setdefault("I", 0.0); st.setdefault("d", 0.0); st.setdefault("ep", e)
    st["d"] += dt*N*((e - st["ep"])/dt - st["d"]); st["ep"] = e
    u_raw = Kp*e + st["I"] + Kd*st["d"]
    u_sat = np.clip(u_raw, -Vmax, Vmax)
    st["I"] += dt*(Ki*e + (u_sat-u_raw)/0.05)  # back-calculation anti-windup
    return u_raw

def metrics(x, u, r=1.0):
    th = x[:, 0]
    os_ = max(0, (th.max()-r)/r*100)
    i10, i90 = np.argmax(th >= .1*r), np.argmax(th >= .9*r)
    tr = (t[i90]-t[i10]) if th.max() >= .9*r else np.nan
    out = np.where(np.abs(th-r) > .02*r)[0]
    ts = t[out[-1]+1] if len(out) and out[-1]+1 < len(t) else (0.0 if not len(out) else np.nan)
    ess = abs(r-th[-1])
    return dict(OS=os_, tr=tr, ts=ts, ess=ess, umax=np.abs(u).max(), E=np.sum(u**2)*dt)

xl, ul = sim(lqr_ctrl(K)); xp, up = sim(pid_ctrl)
ml, mp = metrics(xl, ul), metrics(xp, up)
print("LQR:", ml); print("PID:", mp)

# ---------- Q/R trade-off study ----------
cases = {"Cheap control (R=10)": (Q, np.array([[10.0]])),
         "Nominal (R=1)": (Q, np.array([[1.0]])),
         "Aggressive (R=0.05)": (Q, np.array([[0.05]]))}
tr_res = {}
for name, (Qc, Rc) in cases.items():
    Kc, _ = lqr(A, B, Qc, Rc)
    xc, uc = sim(lqr_ctrl(Kc), sat=False)
    tr_res[name] = (Kc, np.linalg.eigvals(A-B@Kc), xc, uc, metrics(xc, uc))
    print(name, "K=", Kc, "eig=", tr_res[name][1], tr_res[name][4])

# ---------- disturbance test (load torque 0.5 N.m from t=1.5 s) ----------
dist = lambda tk: 0.5 if tk >= 1.5 else 0.0
xld, uld = sim(lqr_ctrl(K), dist=dist); xpd, upd = sim(pid_ctrl, dist=dist)
print("Disturbance final err LQR/PID:", 1-xld[-1,0], 1-xpd[-1,0])

# ---------- plots ----------
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": .3})
# 1 pole map
fig, ax = plt.subplots(figsize=(5.2, 3.6))
ol = np.linalg.eigvals(A)
ax.scatter(ol.real, ol.imag, marker="x", s=70, c="tab:red", label="Open-loop")
ax.scatter(ev.real, ev.imag, marker="o", s=50, c="tab:blue", label="LQR closed-loop")
ax.axvline(0, c="k", lw=.8); ax.set_xscale("symlog", linthresh=1); ax.set_xlabel("Real"); ax.set_ylabel("Imag")
ax.set_title("Pole locations"); ax.legend(); fig.tight_layout(); fig.savefig("fig_poles.png", dpi=200); plt.close()
# 2 LQR states
fig, axs = plt.subplots(4, 1, figsize=(6, 7), sharex=True)
for i, (lab) in enumerate(["θ (rad)", "ω (rad/s)", "i (A)"]):
    axs[i].plot(t, xl[:, i]); axs[i].set_ylabel(lab)
axs[0].axhline(1, c="r", ls="--", lw=.8); axs[0].set_title("LQR step response (θ_ref = 1 rad)")
axs[3].plot(t, ul, c="tab:green"); axs[3].set_ylabel("u (V)"); axs[3].set_xlabel("Time (s)")
for a in axs: a.set_xlim(0, 1.5)
fig.tight_layout(); fig.savefig("fig_lqr_states.png", dpi=200); plt.close()
# 3 LQR vs PID
fig, axs = plt.subplots(2, 1, figsize=(6, 5), sharex=True)
axs[0].plot(t, xl[:, 0], label="LQR"); axs[0].plot(t, xp[:, 0], "--", label="PID"); axs[0].axhline(1, c="k", lw=.6, ls=":")
axs[0].set_ylabel("θ (rad)"); axs[0].legend(); axs[0].set_title("LQR vs PID: step response and control effort")
axs[1].plot(t, ul, label="LQR"); axs[1].plot(t, up, "--", label="PID"); axs[1].set_ylabel("u (V)"); axs[1].set_xlabel("Time (s)")
for a in axs: a.set_xlim(0, 1.5)
fig.tight_layout(); fig.savefig("fig_compare.png", dpi=200); plt.close()
# 4 tradeoff
fig, axs = plt.subplots(2, 1, figsize=(6, 5), sharex=True)
for name, v in tr_res.items():
    axs[0].plot(t, v[2][:, 0], label=name); axs[1].plot(t, v[3], label=name)
axs[0].set_ylabel("θ (rad)"); axs[0].legend(fontsize=8); axs[0].set_title("Effect of R on response and control effort (no saturation)")
axs[1].set_ylabel("u (V)"); axs[1].set_xlabel("Time (s)")
for a in axs: a.set_xlim(0, 1.0)
fig.tight_layout(); fig.savefig("fig_tradeoff.png", dpi=200); plt.close()
# 5 disturbance
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot(t, xld[:, 0], label="LQR"); ax.plot(t, xpd[:, 0], "--", label="PID")
ax.axvline(1.5, c="gray", ls=":"); ax.set_xlabel("Time (s)"); ax.set_ylabel("θ (rad)")
ax.set_title("Load-torque disturbance (0.5 N·m at t = 1.5 s)"); ax.legend(); ax.set_xlim(1.0, 3.0)
fig.tight_layout(); fig.savefig("fig_dist.png", dpi=200); plt.close()

import json
json.dump(dict(K=K.tolist(), ev=[complex(e).__str__() for e in ev], ol=[str(e) for e in ol],
  ml=ml, mp=mp, Wc_rank=int(np.linalg.matrix_rank(Wc)), detWc=float(np.linalg.det(Wc)),
  tr={k:(v[0].tolist(), [str(e) for e in v[1]], v[4]) for k,v in tr_res.items()},
  dist=[float(1-xld[-1,0]), float(1-xpd[-1,0])]), open("results.json","w"), indent=1, default=float)
