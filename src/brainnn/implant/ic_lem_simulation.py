#!/usr/bin/env python3
"""
IC-LEM: In Silico Closed-Loop Emotional Modulation Simulation
==============================================================
"Beyond the Pill" makalesinde önerilen Closed-Loop Neural Implant teorisini
test etmek için tasarlanmış simülasyon.

The simulation now lives in separate modules; this file is the command-line
entry point and keeps the original 2-D field helpers.

    field.py       electrode field, activating function, current steering, TI
    sensing.py     LFP proxy, stimulation artifact, causal band power
    control.py     on/off, dual-threshold and PI controllers; open-loop comparators
    circuit.py     BLA-mPFC spiking circuit (Brian2): build, run a condition, analyse
    experiment.py  calibration and the paired closed-loop vs open-loop comparison

The full experiment is scripts/run_iclem.py.  Running this file does a short
demonstration: sham versus the on/off controller on one seed.
"""

import argparse
from pathlib import Path

import numpy as np

# ══════════════════════════════════════════════════════════════════════════════
#  GLOBAL PARAMETRELER
# ══════════════════════════════════════════════════════════════════════════════

# Elektrot geometri
N_ELECTRODES     = 4               # Phased array elektrot sayısı
GRID_SIZE        = 100             # E-alan hesaplama ızgara boyutu (100x100)
TISSUE_SIGMA     = 0.3             # Doku iletkenliği (S/m)

# ══════════════════════════════════════════════════════════════════════════════
#  KATMAN 2 — HARDWARE: Phased Array Elektrot ve E-Alan Modeli
# ══════════════════════════════════════════════════════════════════════════════

def compute_single_electrode_field(grid_size, sigma, electrode_pos, current=1.0):
    """
    Tek bir nokta kaynağından (monopolar elektrot) oluşan elektrik alan potansiyelini
    hacimsel iletken modeli ile hesaplar.

    V(r) = I / (4 * pi * sigma * r)

    Parametreler:
        grid_size  : Izgara boyutu (grid_size x grid_size)
        sigma      : Doku iletkenliği (S/m)
        electrode_pos : (x, y) elektrot pozisyonu (mm)
        current    : Uygulanan akım (mA)

    Dönüş:
        V : 2D potansiyel matrisi (mV)
    """
    x = np.linspace(-5, 5, grid_size)  # mm
    y = np.linspace(-5, 5, grid_size)
    X, Y = np.meshgrid(x, y)

    ex, ey = electrode_pos
    r = np.sqrt((X - ex)**2 + (Y - ey)**2)
    r = np.maximum(r, 0.05)  # Singülariteyi önle (50 µm minimum)

    # mA / (S/m * mm) = V; mV için 1e3 ile çarp
    V = 1e3 * current / (4 * np.pi * sigma * r)
    return X, Y, V


def compute_phased_array_field(grid_size, sigma, electrode_positions, currents, phases):
    """
    Birden fazla elektrottan gelen akımların süperpozisyonuyla oluşan
    'phased array' girişim desenini hesaplar.

    Her elektrottan gelen potansiyel faz-kaydırılmış olarak toplanır:
    V_total = Σ I_k * cos(φ_k) / (4πσr_k)

    Kuazi-statik rejimde (DBS frekansları) fazlar elektrotlar arasında fiziksel
    bir gecikmeden kaynaklanamaz; cos(φ) burada yalnızca işaretli bir genlik
    ağırlığıdır.

    Parametreler:
        electrode_positions : [(x1,y1), (x2,y2), ...] pozisyon listesi
        currents            : Her elektrotun akım genliği
        phases              : Her elektrotun faz açısı (radyan)
    """
    x = np.linspace(-5, 5, grid_size)
    y = np.linspace(-5, 5, grid_size)
    X, Y = np.meshgrid(x, y)
    V_total = np.zeros_like(X)

    for (ex, ey), I, phi in zip(electrode_positions, currents, phases):
        r = np.sqrt((X - ex)**2 + (Y - ey)**2)
        r = np.maximum(r, 0.05)
        # Faz-ağırlıklı potansiyel katkısı (mV)
        V_total += 1e3 * I * np.cos(phi) / (4 * np.pi * sigma * r)

    return X, Y, V_total


def compute_interference_pattern(grid_size, sigma, target_pos=(0.0, 0.0)):
    """
    4 elektrotun faz açılarını, hedef noktada (BLA basolateral çekirdek)
    yapıcı girişim oluşturacak şekilde hesaplar.

    Not: bu dizilim hedefte odak OLUŞTURMAZ. Eşit akımlı dört kaynak, merkezde
    neredeyse düz bir potansiyel verir (bkz. plot_electrode_comparison, panel c).
    """
    # Elektrot pozisyonları — kare dizilim, hedefin etrafında
    electrode_positions = [
        (-3.0, -3.0),  # Sol-alt
        ( 3.0, -3.0),  # Sağ-alt
        (-3.0,  3.0),  # Sol-üst
        ( 3.0,  3.0),  # Sağ-üst
    ]

    # Faz gecikmesiyle odaklama burada YAPILMIYOR. 130 Hz'de doku kuazi-statiktir
    # (dalga boyu elektrot aralığından kat kat büyük), dolayısıyla elektrotlar
    # arasında anlamlı bir yayılma gecikmesi yoktur ve katkılar aynı fazda toplanır.
    # Önceki sürüm mesafeye bağlı bir faz hesaplıyordu; dört elektrot hedefe eşit
    # uzaklıkta olduğu için hepsi aynı fazı alıyor ve alan yalnızca işaret
    # değiştiriyordu. Gerçek odaklama akım yönlendirme (genlik ağırlıkları) veya
    # temporal interference (kHz taşıyıcılar) gerektirir; ikisi de henüz yok.
    phases = [0.0] * len(electrode_positions)

    currents = [1.0, 1.0, 1.0, 1.0]  # Eşit akım genliği

    X, Y, V = compute_phased_array_field(
        grid_size, sigma, electrode_positions, currents, phases
    )
    return X, Y, V, electrode_positions


def plot_electrode_comparison(out_dir):
    """
    Klasik tek elektrot vs. phased array elektrik alan karşılaştırması.

    The figure is written to ``out_dir`` (never the current directory).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_dir) / "iclem_electrode_comparison.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # (a) Tek silindirik elektrot
    X, Y, V_single = compute_single_electrode_field(
        GRID_SIZE, TISSUE_SIGMA, (0, 0), current=1.0
    )
    im1 = axes[0].pcolormesh(X, Y, V_single, shading='auto', cmap='hot')
    axes[0].set_title('Monopolar Elektrot (hedefte)', fontsize=11)
    axes[0].set_xlabel('x (mm)')
    axes[0].set_ylabel('y (mm)')
    axes[0].set_aspect('equal')
    plt.colorbar(im1, ax=axes[0], label='Potansiyel (mV)')
    axes[0].plot(0, 0, 'w+', markersize=15, markeredgewidth=2, label='Elektrot')
    axes[0].legend(loc='upper right', fontsize=8)

    # (b) Phased array — odaklanmış
    X, Y, V_phased, epos = compute_interference_pattern(GRID_SIZE, TISSUE_SIGMA)
    im2 = axes[1].pcolormesh(X, Y, V_phased, shading='auto', cmap='hot')
    axes[1].set_title('4 Elektrotlu Dizi (eşit akım)', fontsize=11)
    axes[1].set_xlabel('x (mm)')
    axes[1].set_ylabel('y (mm)')
    axes[1].set_aspect('equal')
    plt.colorbar(im2, ax=axes[1], label='Potansiyel (mV)')
    # Elektrot pozisyonlarını göster
    for (ex, ey) in epos:
        axes[1].plot(ex, ey, 'c^', markersize=10, markeredgewidth=1.5,
                     markeredgecolor='white')
    axes[1].plot(0, 0, 'r*', markersize=15, label='Hedef (BLA)')
    axes[1].legend(loc='upper right', fontsize=8)

    # (c) Spasyal seçicilik profili — kesit karşılaştırması
    mid = GRID_SIZE // 2
    # Mutlak maksimuma göre normalize et (işaretli maksimuma bölmek profili ters çevirir)
    profile_single = V_single[mid, :] / np.max(np.abs(V_single[mid, :]))
    profile_phased = V_phased[mid, :] / np.max(np.abs(V_phased[mid, :]))
    x_axis = np.linspace(-5, 5, GRID_SIZE)
    # Seçicilik ölçüsü: kesit boyunca en düşük / en yüksek potansiyel (1 = hiç seçicilik yok)
    flat_single = np.min(np.abs(profile_single))
    flat_phased = np.min(np.abs(profile_phased))

    axes[2].plot(x_axis, profile_single, 'r-', linewidth=2, label='Monopolar')
    axes[2].plot(x_axis, profile_phased, 'b-', linewidth=2, label='4 Elektrotlu Dizi')
    axes[2].axvline(0, color='gray', linestyle='--', alpha=0.5, label='Hedef')
    axes[2].set_title('Spasyal Seçicilik Profili\n(y=0 kesiti, normalize)', fontsize=11)
    axes[2].set_xlabel('x (mm)')
    axes[2].set_ylabel('Normalize Potansiyel')
    axes[2].legend(fontsize=9)
    axes[2].set_xlim(-5, 5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[HARDWARE] Elektrot karşılaştırma grafiği → {out_path}")
    print(f"  Kesit boyunca min/maks potansiyel (1 = seçicilik yok): "
          f"monopolar {flat_single:.2f}, dizi {flat_phased:.2f}")

# ══════════════════════════════════════════════════════════════════════════════
#  ANA ÇALIŞMA AKIŞI
# ══════════════════════════════════════════════════════════════════════════════

def main(argv=None):
    """Short demonstration: calibrate on one sham seed, then sham vs on/off control."""
    from dataclasses import replace

    from . import circuit as C
    from . import experiment as E

    ap = argparse.ArgumentParser(description="IC-LEM short demonstration")
    ap.add_argument("--duration", type=float, default=11.0, help="seconds, including 1 s warm-up")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot-dir", type=Path, default=None,
                    help="if given, write the 2-D electrode field figure there")
    args = ap.parse_args(argv)

    if args.plot_dir is not None:
        plot_electrode_comparison(args.plot_dir)

    cal = E.calibrate([1000], args.duration)
    band = tuple(cal["target_band_hz"])
    p = replace(C.CircuitParams(), artifact_gain=cal["artifact_gain"], **E.PATHOLOGICAL)
    i_max = E.max_amplitude(p, args.seed)
    print(f"target band {band[0]:.2f}-{band[1]:.2f} Hz, full amplitude {i_max / 1000:.2f} mA")
    for name, ctrl in (("sham", None),
                       ("onoff", E.make_controller("onoff", cal, i_max, p.control_tick_ms / 1000.0))):
        m = C.analyse(C.run_condition(p, args.seed, args.duration, ctrl), band)
        print(f"  {name:6s} PN {m['pn_rate_hz']:.2f} Hz  in band {m['time_in_band']:.0%}  "
              f"above {m['time_above_band']:.0%}  below {m['time_below_band']:.0%}  "
              f"duty {m['duty']:.0%}  energy {m['energy_uj_per_s']:.0f} uJ/s")
    print("One seed and a short run: see scripts/run_iclem.py for the experiment with controls.")


if __name__ == '__main__':
    main()
