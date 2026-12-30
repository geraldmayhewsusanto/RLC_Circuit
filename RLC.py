import os
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Global circuit constants
f = 20.0
omega = 2 * np.pi * f
T = 1.0 / f
V_led = 2.0
I_max = 0.020
r_int = 0.1

def simulate_circuit(Vm=5.0, L=0.4, C=22e-6, Rd=24.0, Rp=130.0, Rk=130.0, n_cycles=10):
    R_s = r_int + (Rd + r_int if Rd > 0 else 0.0) + r_int
    r_C = r_int
    R_p_eff = (Rp + r_int) if Rp is not None else np.inf
    R_branch = Rk + r_int
    R_load_eq = R_branch / 3.0

    G_c = 1.0 / r_C
    G_p = 0.0 if np.isinf(R_p_eff) else 1.0 / R_p_eff
    G_l = 1.0 / R_load_eq

    def solve_vab(i_L, v_C):
        v_ab_off = (i_L + v_C * G_c) / (G_c + G_p)
        if v_ab_off <= V_led:
            return v_ab_off, 0.0
        v_ab = (i_L + v_C * G_c + V_led * G_l) / (G_c + G_p + G_l)
        i_load = (v_ab - V_led) * G_l
        return v_ab, i_load

    def ode(t, x):
        i_L, v_C = x
        v_s = Vm * np.sin(omega * t)
        v_ab, i_load = solve_vab(i_L, v_C)
        i_C = (v_ab - v_C) * G_c
        return [(v_s - R_s * i_L - v_ab) / L, i_C / C]

    t_end = n_cycles * T
    n_pts = n_cycles * 1000
    t_eval = np.linspace(0, t_end, n_pts + 1)
    sol = solve_ivp(ode, [0, t_end], [0.0, 0.0], method='RK45',
                    t_eval=t_eval, rtol=1e-9, atol=1e-11)

    t, i_L, v_C = sol.t, sol.y[0], sol.y[1]
    v_ab = np.empty_like(t)
    i_load = np.empty_like(t)
    for k in range(len(t)):
        v_ab[k], i_load[k] = solve_vab(i_L[k], v_C[k])
    i_led = i_load / 3.0
    v_s = Vm * np.sin(omega * t)

    # Steady state: last 2 cycles
    mask = t >= (n_cycles - 2) * T
    t_ss = (t[mask] - (n_cycles - 2) * T) * 1e3  # ms
    v_ab_ss, i_led_ss, i_L_ss, v_s_ss = v_ab[mask], i_led[mask], i_L[mask], v_s[mask]

    p_in = np.mean(v_s_ss * i_L_ss)
    p_led = np.mean(3.0 * V_led * i_led_ss)
    metrics = {
        'fc': 1.0 / (2 * np.pi * np.sqrt(L * C)),
        'Z0': np.sqrt(L / C),
        'Vab_min': np.min(v_ab_ss),
        'Vab_max': np.max(v_ab_ss),
        'Vab_avg': np.mean(v_ab_ss),
        'Iled_pk_mA': np.max(i_led_ss) * 1e3,
        'Iled_avg_mA': np.mean(i_led_ss) * 1e3,
        'Iled_rms_mA': np.sqrt(np.mean(i_led_ss**2)) * 1e3,
        'I_L_pk_mA': np.max(np.abs(i_L_ss)) * 1e3,
        'duty_pct': np.mean(i_led_ss > 1e-6) * 100.0,
        'P_in_mW': p_in * 1e3,
        'P_led_mW': p_led * 1e3,
        'eff_pct': (p_led / p_in * 100.0) if p_in > 0 else 0.0,
    }
    return t_ss, v_s_ss, v_ab_ss, i_led_ss * 1e3, i_L_ss * 1e3, metrics

def simulate_direct(Vm=5.0, Rk=220.0, n_cycles=2):
    t = np.linspace(0, n_cycles * T, n_cycles * 1000 + 1)
    v_s = Vm * np.sin(omega * t)
    R_branch = Rk + r_int
    R_load_eq = R_branch / 3.0
    # Including EMF internal resistance r_int = 0.1
    i_load = np.where(v_s > V_led, (v_s - V_led) / (R_load_eq + r_int), 0.0)
    v_ab = v_s - r_int * i_load
    i_led = i_load / 3.0
    p_in = np.mean(v_s * i_load)
    p_led = np.mean(3.0 * V_led * i_led)
    metrics = {
        'Vab_min': np.min(v_ab), 'Vab_max': np.max(v_ab), 'Vab_avg': np.mean(v_ab),
        'Iled_pk_mA': np.max(i_led) * 1e3, 'Iled_avg_mA': np.mean(i_led) * 1e3,
        'Iled_rms_mA': np.sqrt(np.mean(i_led**2)) * 1e3,
        'duty_pct': np.mean(i_led > 1e-6) * 100.0,
        'P_in_mW': p_in * 1e3, 'P_led_mW': p_led * 1e3,
        'eff_pct': (p_led / p_in * 100.0) if p_in > 0 else 0.0,
    }
    return t * 1e3, v_s, v_ab, i_led * 1e3, i_load * 1e3, metrics

def simulate_rk4_check(Vm=5.0, L=0.4, C=22e-6, Rd=24.0, Rp=130.0, Rk=130.0, dt=1e-5, n_cycles=10):
    R_s = r_int + (Rd + r_int) + r_int
    r_C = r_int
    R_p_eff = Rp + r_int
    R_load_eq = (Rk + r_int) / 3.0
    G_c, G_p, G_l = 1.0 / r_C, 1.0 / R_p_eff, 1.0 / R_load_eq

    def solve_vab(i_L, v_C):
        v_ab_off = (i_L + v_C * G_c) / (G_c + G_p)
        if v_ab_off <= V_led:
            return v_ab_off, 0.0
        v_ab = (i_L + v_C * G_c + V_led * G_l) / (G_c + G_p + G_l)
        return v_ab, (v_ab - V_led) * G_l

    def f_ode(t, i_L, v_C):
        v_s = Vm * np.sin(omega * t)
        v_ab, _ = solve_vab(i_L, v_C)
        return (v_s - R_s * i_L - v_ab) / L, ((v_ab - v_C) * G_c) / C

    N = int(round(n_cycles * T / dt))
    i_L, v_C = 0.0, 0.0
    i_led_max_ss = 0.0
    v_ab_min_ss = 1e9
    v_ab_max_ss = -1e9
    start_ss = int(round((n_cycles - 2) * T / dt))
    for k in range(N):
        t = k * dt
        k1i, k1v = f_ode(t, i_L, v_C)
        k2i, k2v = f_ode(t + 0.5*dt, i_L + 0.5*dt*k1i, v_C + 0.5*dt*k1v)
        k3i, k3v = f_ode(t + 0.5*dt, i_L + 0.5*dt*k2i, v_C + 0.5*dt*k2v)
        k4i, k4v = f_ode(t + dt, i_L + dt*k3i, v_C + dt*k3v)
        i_L += (dt / 6.0) * (k1i + 2*k2i + 2*k3i + k4i)
        v_C += (dt / 6.0) * (k1v + 2*k2v + 2*k3v + k4v)
        if k >= start_ss:
            v_ab, i_load = solve_vab(i_L, v_C)
            i_led_max_ss = max(i_led_max_ss, (i_load / 3.0) * 1e3)
            v_ab_min_ss = min(v_ab_min_ss, v_ab)
            v_ab_max_ss = max(v_ab_max_ss, v_ab)
    return i_led_max_ss, v_ab_min_ss, v_ab_max_ss

t_dir, vs_dir, vab_dir, iled_dir, iload_dir, m_dir = simulate_direct(Vm=5.0, Rk=220.0)
_, _, _, _, _, m_dir_rms = simulate_direct(Vm=5.0*np.sqrt(2), Rk=220.0)
t_ser, vs_ser, vab_ser, iled_ser, iL_ser, m_ser = simulate_circuit(Vm=5.0, Rd=36.0, Rp=None, Rk=220.0)
t_prop, vs_prop, vab_prop, iled_prop, iL_prop, m_prop = simulate_circuit(Vm=5.0, Rd=24.0, Rp=130.0, Rk=130.0)
t_rms, vs_rms, vab_rms, iled_rms, iL_rms, m_rms = simulate_circuit(Vm=5.0*np.sqrt(2), Rd=24.0, Rp=130.0, Rk=130.0)

rk4_ipk, rk4_vmin, rk4_vmax = simulate_rk4_check(Vm=5.0, Rd=24.0, Rp=130.0, Rk=130.0)

def calc_thd(sig):
    y = sig[:1000]  # exact 1 period (50 ms)
    Y = np.abs(np.fft.rfft(y)) / len(y) * 2
    # fundamental is bin 1 (20 Hz)
    fund = Y[1]
    harm = np.sqrt(np.sum(Y[2:25]**2))
    return (harm / fund) * 100.0, Y[:10]

thd_dir, spec_dir = calc_thd(iload_dir)
thd_prop, spec_prop = calc_thd(iL_prop)

print("=== NUMERICAL SUMMARY ===")
print("1. Direct AC (Rk=220, Vm=5V):", m_dir, f"THD_i={thd_dir:.2f}%")
print("1b. Direct AC (Rk=220, Vrms=5V):", m_dir_rms)
print("2. Series-only RLC (Rd=36, L=400mH, C=22uF, Rk=220, Vm=5V):", m_ser)
print("3. Proposed Shunt-Damped RLC (Rd=24, L=400mH, C=22uF, Rp=130, Rk=130, Vm=5V):", m_prop, f"THD_i={thd_prop:.2f}%")
print("4. Proposed Sensitivity (Vrms=5V / Vm=7.071V):", m_rms)
print(f"5. Numerical verification (RK45 vs fixed-step RK4 dt=10us): "
      f"Ipk err = {abs(m_prop['Iled_pk_mA'] - rk4_ipk):.5f} mA, "
      f"Vmax err = {abs(m_prop['Vab_max'] - rk4_vmax):.5f} V, "
      f"Vmin err = {abs(m_prop['Vab_min'] - rk4_vmin):.5f} V")


# FIGURE 1: Circuit Topology Diagram (Clean Schematic)
fig, ax = plt.subplots(figsize=(8.8, 3.25), dpi=300)
ax.set_xlim(0, 12.8)
ax.set_ylim(0.15, 4.75)
ax.axis('off')

def draw_resistor_h(ax, x0, x1, y, label="", sublabel="", dy=0.14):
    xm = (x0 + x1) / 2
    w = 0.72
    xs = [x0, xm - w/2]
    ys = [y, y]
    n_zig = 6
    for i in range(n_zig):
        xs.append(xm - w/2 + (i + 0.5) * w / n_zig)
        ys.append(y + (dy if i % 2 == 0 else -dy))
    xs.extend([xm + w/2, x1])
    ys.extend([y, y])
    ax.plot(xs, ys, 'k-', lw=1.4)
    if label:
        ax.text(xm, y + 0.24, label, ha='center', va='bottom', fontsize=8.5, fontweight='bold')
    if sublabel:
        ax.text(xm, y - 0.22, sublabel, ha='center', va='top', fontsize=7.0, color='#444')

def draw_resistor_v(ax, x, y0, y1, label="", dx=0.13):
    ym = (y0 + y1) / 2
    h = 0.75
    ys = [y0, ym - h/2]
    xs = [x, x]
    n_zig = 6
    for i in range(n_zig):
        ys.append(ym - h/2 + (i + 0.5) * h / n_zig)
        xs.append(x + (dx if i % 2 == 0 else -dx))
    ys.extend([ym + h/2, y1])
    xs.extend([x, x])
    ax.plot(xs, ys, 'k-', lw=1.4)
    if label:
        ax.text(x + 0.22, ym, label, ha='left', va='center', fontsize=8.2, fontweight='bold')

def draw_inductor_h(ax, x0, x1, y, label="", sublabel=""):
    xm = (x0 + x1) / 2
    w = 0.92
    ax.plot([x0, xm - w/2], [y, y], 'k-', lw=1.4)
    ax.plot([xm + w/2, x1], [y, y], 'k-', lw=1.4)
    n_bumps = 4
    bw = w / n_bumps
    for i in range(n_bumps):
        cx = xm - w/2 + (i + 0.5) * bw
        arc = patches.Arc((cx, y), bw, 0.30, angle=0, theta1=0, theta2=180, lw=1.4, color='k')
        ax.add_patch(arc)
    if label:
        ax.text(xm, y + 0.24, label, ha='center', va='bottom', fontsize=8.5, fontweight='bold')
    if sublabel:
        ax.text(xm, y - 0.16, sublabel, ha='center', va='top', fontsize=7.0, color='#444')

def draw_capacitor_v(ax, x, y0, y1, label=""):
    ym = (y0 + y1) / 2
    gap = 0.12
    pw = 0.26
    ax.plot([x, x], [y0, ym - gap/2], 'k-', lw=1.4)
    ax.plot([x, x], [ym + gap/2, y1], 'k-', lw=1.4)
    ax.plot([x - pw, x + pw], [ym - gap/2, ym - gap/2], 'k-', lw=1.8)
    ax.plot([x - pw, x + pw], [ym + gap/2, ym + gap/2], 'k-', lw=1.8)
    if label:
        ax.text(x - 0.32, ym, label, ha='right', va='center', fontsize=8.2, fontweight='bold')

def draw_led_h(ax, x0, x1, y, label=""):
    xm = (x0 + x1) / 2
    ax.plot([x0, xm - 0.18], [y, y], 'k-', lw=1.4)
    ax.plot([xm + 0.18, x1], [y, y], 'k-', lw=1.4)
    tri = patches.Polygon([[xm - 0.18, y + 0.16], [xm - 0.18, y - 0.16], [xm + 0.18, y]],
                          closed=True, facecolor='#2e7d32', edgecolor='k', lw=1.2)
    ax.add_patch(tri)
    ax.plot([xm + 0.18, xm + 0.18], [y - 0.16, y + 0.16], 'k-', lw=1.6)
    # Emit arrows
    ax.annotate('', xy=(xm + 0.26, y + 0.34), xytext=(xm + 0.05, y + 0.16),
                arrowprops=dict(arrowstyle='->', color='#2e7d32', lw=1.0))
    ax.annotate('', xy=(xm + 0.40, y + 0.28), xytext=(xm + 0.19, y + 0.10),
                arrowprops=dict(arrowstyle='->', color='#2e7d32', lw=1.0))
    if label:
        ax.text(xm, y - 0.24, label, ha='center', va='top', fontsize=7.5, color='#1b5e20', fontweight='bold')

circ = patches.Circle((1.15, 2.25), 0.42, facecolor='#f5f8ff', edgecolor='#1565c0', lw=1.6)
ax.add_patch(circ)
sx = np.linspace(0.90, 1.40, 60)
sy = 2.25 + 0.14 * np.sin((sx - 0.90) / 0.50 * 2 * np.pi)
ax.plot(sx, sy, color='#1565c0', lw=1.5)
ax.text(0.62, 2.25, "AC Hydro\n5 V, 20 Hz\n($r_s=0.1\\,\\Omega$)", ha='right', va='center', fontsize=7.4, color='#0d47a1', fontweight='bold')

ax.plot([1.15, 1.15, 2.0], [2.67, 3.70, 3.70], 'k-', lw=1.4)
ax.plot([1.15, 1.15, 7.6], [1.83, 0.70, 0.70], 'k-', lw=1.4)

rect = patches.FancyBboxPatch((1.95, 0.42), 5.20, 3.82, boxstyle="round,pad=0.08",
                              linestyle='--', facecolor='#fafbfd', edgecolor='#37474f', lw=1.2, zorder=0)
ax.add_patch(rect)
ax.text(4.55, 4.38, "Basic RLC Conditioning / Rectifier Block", ha='center', va='bottom',
        fontsize=8.6, fontweight='bold', color='#263238')

draw_resistor_h(ax, 2.0, 3.35, 3.70, label="$R_d = 24\\,\\Omega$", sublabel="($r=0.1\\,\\Omega$)")
draw_inductor_h(ax, 3.35, 4.90, 3.70, label="$L = 400\\,\\mathrm{mH}$", sublabel="($r_L=0.1\\,\\Omega$)")
ax.plot([4.90, 7.6], [3.70, 3.70], 'k-', lw=1.4)

draw_capacitor_v(ax, 5.25, 0.70, 3.70, label="$C=22\\,\\mu\\mathrm{F}$\n($r_C=0.1\\,\\Omega$)")
draw_resistor_v(ax, 5.95, 0.70, 3.70, label="$R_p=130\\,\\Omega$\n($r=0.1\\,\\Omega$)")
ax.plot([5.25, 5.95], [3.70, 3.70], 'ko', ms=3.5)
ax.plot([5.25, 5.95], [0.70, 0.70], 'ko', ms=3.5)

ax.plot(7.6, 3.70, 'ko', ms=5, mfc='white', mew=1.5)
ax.plot(7.6, 0.70, 'ko', ms=5, mfc='white', mew=1.5)
ax.text(7.6, 3.88, "$a$", ha='center', va='bottom', fontsize=10, fontweight='bold', color='#b71c1c')
ax.text(7.6, 0.50, "$b$", ha='center', va='top', fontsize=10, fontweight='bold', color='#b71c1c')
ax.annotate('', xy=(7.6, 3.50), xytext=(7.6, 0.90),
            arrowprops=dict(arrowstyle='<->', color='#b71c1c', lw=1.0, ls=':'))
ax.text(7.74, 2.20, "$v_{ab}(t)$", ha='left', va='center', fontsize=8.5, color='#b71c1c', fontweight='bold')

ys_led = [3.70, 2.45, 1.25]
ax.plot([7.6, 8.6], [3.70, 3.70], 'k-', lw=1.4)
ax.plot([8.6, 8.6], [1.25, 3.70], 'k-', lw=1.4)
ax.plot([12.15, 12.15], [0.70, 3.70], 'k-', lw=1.4)
ax.plot([7.6, 12.15], [0.70, 0.70], 'k-', lw=1.4)

for idx, y_b in enumerate(ys_led, 1):
    draw_resistor_h(ax, 8.6, 10.30, y_b, label=f"$R_{idx}=130\\,\\Omega$", dy=0.11)
    draw_led_h(ax, 10.30, 12.15, y_b, label=f"LED {idx} (2V, 20mA)")
    ax.plot(8.6, y_b, 'ko', ms=3)
    ax.plot(12.15, y_b, 'ko', ms=3)

plt.tight_layout(pad=0.2)
fig1_path = os.path.join(OUT_DIR, "fig1_topology.png")
plt.savefig(fig1_path, dpi=300, bbox_inches='tight')
plt.close()



#FIGURE 2: Waveforms + Current + Harmonic Spectrum
plt.rcParams.update({'font.size': 8.5, 'axes.titlesize': 9.2, 'axes.labelsize': 8.5})
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.05), dpi=300)

# Panel (a): Voltage waveforms
ax = axes[0]
ax.plot(t_prop, vs_prop, '--', color='#90a4ae', lw=1.1, label='$v_s(t)$ Source (5V pk)')
ax.plot(t_ser, vab_ser, ':', color='#e65100', lw=1.3, label='$v_{ab}$ Series RLC (unclamped)')
ax.plot(t_prop, vab_prop, '-', color='#1565c0', lw=1.7, label='$v_{ab}$ Proposed RLC')
ax.axhline(2.0, color='#2e7d32', ls='-.', lw=1.0, label='LED $V_{on}=2$ V')
ax.axhline(-5.0, color='#c62828', ls=':', lw=0.9, alpha=0.8)
ax.text(98, -5.25, 'Typ. $-5$ V rev. limit', ha='right', va='top', fontsize=6.8, color='#c62828')
ax.set_title('(a) Steady-State Terminal Voltage $v_{ab}(t)$', fontweight='bold')
ax.set_xlabel('Time (ms)')
ax.set_ylabel('Voltage (V)')
ax.set_xlim(0, 100)
ax.set_ylim(-8.2, 8.0)
ax.grid(True, alpha=0.28)
ax.legend(loc='upper right', fontsize=6.5, ncol=1, framealpha=0.94)

# Panel (b): Rectified LED branch current
ax = axes[1]
ax.plot(t_prop, iled_prop, '-', color='#2e7d32', lw=1.8, label=f"Proposed ($V_m=5$ V): {m_prop['Iled_pk_mA']:.2f} mA pk")
ax.plot(t_rms, iled_rms, '--', color='#00838f', lw=1.3, label=f"Sens. ($V_{{rms}}=5$ V): {m_rms['Iled_pk_mA']:.2f} mA pk")
ax.fill_between(t_prop, 0, iled_prop, color='#2e7d32', alpha=0.14)
ax.axhline(20.0, color='#c62828', ls='--', lw=1.3, label='Max Safe Limit (20 mA)')
ax.set_title('(b) Unidirectional LED Current $i_{\\mathrm{LED}}(t)$', fontweight='bold')
ax.set_xlabel('Time (ms)')
ax.set_ylabel('Current per LED (mA)')
ax.set_xlim(0, 100)
ax.set_ylim(-1.0, 22.8)
ax.grid(True, alpha=0.28)
ax.legend(loc='upper right', fontsize=6.7, framealpha=0.92)

ax = axes[2]
harm_idx = np.arange(1, 8)
freqs = harm_idx * 20
w = 5.5
ax.bar(freqs - w/2, spec_dir[1:8], width=w, color='#ef6c00', alpha=0.85, label=f'Direct AC (THD={thd_dir:.1f}%)')
ax.bar(freqs + w/2, spec_prop[1:8], width=w, color='#1565c0', alpha=0.90, label=f'Proposed RLC (THD={thd_prop:.1f}%)')
ax.set_title('(c) Generator Current Harmonics (FFT)', fontweight='bold')
ax.set_xlabel('Frequency (Hz)')
ax.set_ylabel('Magnitude (mA)')
ax.set_xticks(freqs)
ax.grid(True, axis='y', alpha=0.28)
ax.legend(loc='upper right', fontsize=6.8, framealpha=0.92)

plt.tight_layout(pad=0.6)
fig2_path = os.path.join(OUT_DIR, "fig2_waveforms.png")
plt.savefig(fig2_path, dpi=300, bbox_inches='tight')
plt.close()

print("Saved:", fig1_path)
print("Saved:", fig2_path)