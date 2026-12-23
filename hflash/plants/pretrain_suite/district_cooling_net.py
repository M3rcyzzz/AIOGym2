"""Composable multi-zone district cooling network (2/4/6 zones -> 7/13/19 MVs, 7/11/15 ODE states).

Clean-room MIT first-principles hydronic + thermal energy storage (TES) district cooling plant
designed for scalable multivariable supervisory control (`split='train'`, `heldout=False`):
  - Shared primary chilled-water pump & chiller header (`u_pump`) supplying Z parallel thermal zones
    through a coupled hydraulic pressure curve: opening any zone valve drops shared supply header
    pressure `P_hdr` and directly reduces chilled-water flow authority in all other zones.
  - Shared central supply/return headers (`T_sup`, `T_ret`) with exact flow-weighted enthalpy mixing
    and central pump power limit (`W_pump` overload safety trip).
  - Shared central thermal-energy-storage (TES) tank (`E_tes`) coupled to every zone's local charge/
    discharge valve (`u_tes_i`), creating cross-zone thermal budget trade-offs across minutes.
  - Composable topology builder `build_district_cooling_net(n_zones)` instantiating:
      * `district_cooling_2z` (Z=2 ->  7 MVs, 10 CVs,  7 states)
      * `district_cooling_4z` (Z=4 -> 13 MVs, 16 CVs, 11 states)
      * `district_cooling_6z` (Z=6 -> 19 MVs, 22 CVs, 15 states)

Units: degC, bar, kW, %, kg/s, model time in minutes (`time_unit=60.0`), `dt=20.0` s.
100% clean-room MIT implementation from open building-hydronics energy/mass balances (VDI 6007 / EN 442).
"""
from __future__ import annotations

from hflash.engine.expr import clamp, maximum, sqrt
from hflash.engine.solver import Plant

INF = float("inf")


def build_district_cooling_net(n_zones: int, name: str | None = None) -> Plant:
    """Build a composable Z-zone district cooling network with `3*Z + 1` MVs and `3 + 2*Z` states."""
    Z = int(n_zones)
    if Z < 2 or Z > 6:
        raise ValueError(f"district_cooling_net supports 2..6 zones (<=20 states), got {Z}")
    plant_name = name or f"district_cooling_{Z}z"
    P = Plant(plant_name, dt=20.0, time_unit=60.0, substeps=4, refresh=True)

    # ---- Manipulated variables (3*Z + 1: shared pump + per-zone chilled water, air fan, TES valve)
    u_pump = P.mv("u_pump", 0.25, 1.00, 0.08, 0.62, unit="frac")  # shared central pump & chiller speed
    u_chw = []
    u_air = []
    u_tes = []
    for i in range(Z):
        k = i + 1
        u_chw.append(P.mv(f"u_chw_{k}", 0.12, 1.00, 0.09, 0.55, unit="frac"))
        u_air.append(P.mv(f"u_air_{k}", 0.18, 1.00, 0.09, 0.58, unit="frac"))
        u_tes.append(P.mv(f"u_tes_{k}", -0.90, 0.90, 0.14, 0.00, unit="frac"))

    # ---- Loads / disturbances (2: ambient temperature [measured] & solar/occupancy load factor)
    T_amb = P.load("T_amb", 32.0, 24.0, 41.0, measured=True, unit="degC")   # outdoor dry-bulb temp, degC
    q_occ = P.load("q_occ", 1.00, 0.65, 1.40, unit="1")                  # building occupancy/solar load mult

    # ---- Equipment & heat-transfer parameters (2)
    cop_f = P.param("cop_f", 1.00, 0.80, 1.18)                 # chiller effectiveness multiplier
    ua_f = P.param("ua_f", 1.00, 0.80, 1.18)                   # coil fouling conductance factor

    # ---- Shared states (3: central supply temp, central return temp, shared TES charge %)
    T_sup = P.state("T_sup", 7.2, lo=1.0, hi=22.0, scale=2.0)
    T_ret = P.state("T_ret", 13.0, lo=4.0, hi=30.0, scale=2.5)
    E_tes = P.state("E_tes", 52.0, lo=0.0, hi=100.0, scale=15.0)

    # ---- Per-zone states (2*Z: zone coil water temp & zone air temp)
    T_coil = []
    T_zone = []
    for i in range(Z):
        k = i + 1
        # Mild heterogeneity across zones (different orientation/gain profiles)
        T_coil.append(P.state(f"T_coil_{k}", 12.2 + 0.35 * (i % 3), lo=3.0, hi=32.0, scale=2.5))
        T_zone.append(P.state(f"T_zone_{k}", 22.8 + 0.25 * (i % 2), lo=14.0, hi=36.0, scale=2.0))

    # ---- Shared hydraulic pressure & pump power bottleneck
    g_sum = u_chw[0]
    for i in range(1, Z):
        g_sum = g_sum + u_chw[i]
    g_avg = g_sum / float(Z)
    # Shared supply-return header differential pressure (bar): drops when other zones open wide
    P_hdr = (4.8 * u_pump * u_pump) / (0.38 + 0.32 * g_avg * g_avg)
    sqrt_p = sqrt(maximum(P_hdr, 0.05))
    # Shared central pump electrical power (kW per zone normalized scale)
    W_pump = 32.0 * (u_pump * u_pump * u_pump) * (0.45 + 0.55 * g_avg) / (0.85 + 0.15 * cop_f)

    # Zone flows & enthalpy-weighted return header mixing
    flows = []
    f_tot = None
    fh_sum = None
    tes_sum = None
    for i in range(Z):
        fi = 1.85 * u_chw[i] * sqrt_p
        flows.append(fi)
        f_tot = fi if f_tot is None else (f_tot + fi)
        fhi = fi * T_coil[i]
        fh_sum = fhi if fh_sum is None else (fh_sum + fhi)
        tes_sum = u_tes[i] if tes_sum is None else (tes_sum + u_tes[i])
    assert f_tot is not None and fh_sum is not None and tes_sum is not None
    T_mix_ret = fh_sum / maximum(f_tot, 0.20)

    # ---- Central header & TES ODEs (thermal & enthalpy balances, strictly stable)
    # Chiller cools return header proportional to pump/chiller speed & COP, penalized by high T_amb
    q_chill = cop_f * (14.5 * float(Z) * u_pump + 1.8 * float(Z) * (T_ret - T_sup)) * (1.0 - 0.012 * (T_amb - 32.0))
    c_sup = 6.5 * float(Z)
    c_ret = 7.5 * float(Z)
    P.der(T_sup, (f_tot * (T_ret - T_sup) - q_chill + 0.35 * float(Z) * (T_amb - T_sup)) / c_sup)
    P.der(T_ret, (f_tot * (T_mix_ret - T_ret) + 0.25 * float(Z) * (T_amb - T_ret)) / c_ret)
    # Shared TES state: discharging (+u_tes) cools zone & drains E_tes; gentle ambient drift keeps stability
    P.der(E_tes, -3.2 * (tes_sum / float(Z)) - 0.045 * (E_tes - 52.0))

    # ---- Per-zone coil & room thermal ODEs (with inter-zone thermal coupling)
    tes_avail = clamp(0.35 + 0.012 * E_tes, 0.25, 1.55)
    q_tes_effs = []
    for i in range(Z):
        # Asymmetric zone external heat loads (kW equivalent)
        load_bias = 1.0 + 0.08 * ((i % 3) - 1)
        q_ext_i = q_occ * load_bias * (6.2 + 0.25 * (T_amb - 22.0))
        # Air-side sensible heat transfer between zone air and cooling coil
        q_air_i = ua_f * 1.45 * u_air[i] * (T_zone[i] - T_coil[i])
        # Local TES exchange cools coil/zone when discharging (+u_tes) and warms when charging (-u_tes)
        q_tes_i = 5.2 * u_tes[i] * tes_avail
        q_tes_effs.append(q_tes_i)

        # Inter-zone conductive heat exchange with cyclic neighbor zones
        t_left = T_zone[(i - 1) % Z]
        t_right = T_zone[(i + 1) % Z]
        q_adj_i = 0.22 * (t_left + t_right - 2.0 * T_zone[i])

        # Coil water energy balance
        P.der(T_coil[i], (flows[i] * (T_sup - T_coil[i]) + 0.55 * q_air_i - 0.35 * q_tes_i) / 4.2)
        # Zone air thermal balance
        P.der(T_zone[i], (q_ext_i - q_air_i - 0.50 * q_tes_i + q_adj_i + 0.35 * (T_amb - T_zone[i])) / 7.8)

    # ---- Measured outputs: tracked CVs (`3*Z + 1`, full-rank paired with MVs) + 3 shared safety zone CVs
    P.out("P_hdr", P_hdr, range=(0.50, 7.50), band=0.45, track=True, target=(1.50, 4.80), lo=0.80, hi=6.20, trip=(0.35, 8.80), unit="bar")
    for i in range(Z):
        k = i + 1
        P.out(f"T_zone_{k}", T_zone[i], range=(16.0, 34.0), band=0.80, track=True, target=(20.0, 26.5), lo=18.5, hi=28.5, trip=(14.5, 34.5), unit="degC")
        P.out(f"T_coil_{k}", T_coil[i], range=(4.0, 26.0), band=1.00, track=True, target=(8.0, 19.5), lo=5.5, hi=21.5, trip=(2.5, 27.5), unit="degC")
        # Net local TES thermal dispatch readout (kW equiv), directly controllable via u_tes_k
        q_tes_meas = q_tes_effs[i] + 0.12 * (T_coil[i] - 12.0)
        P.out(f"Q_tes_{k}", q_tes_meas, range=(-6.5, 6.5), band=0.80, track=True, target=(-3.0, 3.0), lo=-5.5, hi=5.5, unit="kW")

    # Shared bottleneck zone CVs with real physical shutdown trips
    P.out("T_sup", T_sup, range=(2.0, 19.0), band=0.80, lo=4.0, hi=14.0, trip=(2.2, 18.0), unit="degC")
    P.out("E_tes", E_tes, range=(5.0, 96.0), band=6.0, lo=15.0, hi=88.0, trip=(4.0, 97.5), unit="%")
    P.out("W_pump", W_pump, range=(0.0, 32.0), band=2.5, lo=0.0, hi=22.0, trip=(-INF, 28.0), unit="kW")
    P.out("T_amb_m", T_amb, range=(20.0, 45.0), band=3.0, dv=True, unit="degC")
    return P


def district_cooling_2z() -> Plant:
    """2-zone composable district cooling network (7 MVs, 10 CVs, 7 states)."""
    return build_district_cooling_net(2, name="district_cooling_2z")


def district_cooling_4z() -> Plant:
    """4-zone composable district cooling network (13 MVs, 16 CVs, 11 states)."""
    return build_district_cooling_net(4, name="district_cooling_4z")


def district_cooling_6z() -> Plant:
    """6-zone composable district cooling network (19 MVs, 22 CVs, 15 states)."""
    return build_district_cooling_net(6, name="district_cooling_6z")
