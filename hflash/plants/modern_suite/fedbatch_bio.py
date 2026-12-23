"""Semi-continuous / fed-batch aerobic bioreactor with Haldane substrate inhibition,
dissolved oxygen transfer, time-varying broth volume, and cooling jacket dynamics.

Combines Haldane/Andrews inhibitory growth kinetics (Andrews 1968) with aerobic fed-batch
volume, oxygen transfer, metabolic heat, and jacket energy balances (Birol, Undey & Cinar
2002; Henson & Seborg 1997).

Key dynamic features:
  - Time-varying broth volume V(t) with slow hydrostatic-head harvest draw (tau_V ~ 17 h):
    sustained feed excursions accumulate/deplete liquid volume, directly altering dilution
    rate F/V, broth thermal inertia V*rho*cp, wetted jacket area A_j(V), and volumetric
    oxygen transfer kLa(Q_air, V) — yielding genuine time-varying process gains.
  - Haldane substrate inhibition (peak specific growth at S* = sqrt(Ks * Ki) ~ 2.45 g/L):
    overfeeding drives substrate across the optimum into inhibitory slowdown and washout.
  - Coupled dissolved oxygen (DO) and exothermic metabolic heat with bell-shaped thermal
    activation/denaturation kinetics.
  - Safety interlocks (`trip=`) on hypoxia (low DO), hyperthermia/thermal kill (high T),
    and tank overflow/run-dry (volume V).

Units: L, g/L (X, S, P), mg/L (DO), K, kJ, model time in hours (`time_unit=3600.0`), `dt=300.0` s.
100% clean-room MIT implementation from published open literature equations.
"""
from hflash.engine.expr import exp, maximum, relu, sqrt
from hflash.engine.solver import Plant

INF = float('inf')

R_GAS = 8.314462618e-3   # kJ / (mol K)
RHO_CP = 4.18            # broth & water volumetric heat capacity, kJ / (L K)

# Vessel geometry & nominal volume
V_NOM = 500.0            # nominal broth volume, L
V_JACKET = 85.0          # cooling jacket liquid volume, L
T_FEED = 295.15          # substrate feed temperature, K (22 degC)
T_REF = 303.15           # reference optimal fermentation temperature, K (30 degC)

# Biokinetics (Andrews 1968 Haldane + Birol et al. 2002 thermal deactivation)
K_S = 0.60               # Monod substrate half-saturation, g/L
K_I = 10.0               # Haldane substrate inhibition constant, g/L (peak at S* = 2.45 g/L)
K_O = 0.35               # dissolved oxygen half-saturation, mg/L
Y_XS = 0.50              # biomass yield on substrate, g X / g S
M_S = 0.015              # substrate maintenance coefficient, g S / (g X h)
ALPHA_P = 0.38           # growth-associated product yield, g P / g X
BETA_P = 0.018           # non-growth product rate, g P / (g X h)
Y_OX = 0.30              # oxygen uptake yield on biomass, g O2 / g X
M_O = 0.010              # oxygen maintenance uptake, g O2 / (g X h)
K_D0 = 0.020             # nominal cell death rate at T_REF, 1/h
E_GROWTH = 42.0          # growth activation energy, kJ/mol
E_DENAT = 195.0          # thermal enzyme denaturation energy, kJ/mol
T_DENAT = 310.65         # denaturation onset temperature, K (37.5 degC)
E_DEATH = 110.0          # cell death activation energy, kJ/mol

# Oxygen transfer & thermodynamics (Thornton's rule ~14.4 kJ / g O2)
KLA_NOM = 330.0          # nominal volumetric oxygen transfer coeff, 1/h
Q_AIR_NOM = 120.0        # nominal sparging airflow, L/min
C_STAR_REF = 7.55        # O2 saturation at 30 degC, mg/L
DH_O2 = 14.4             # metabolic heat per g O2 consumed, kJ / g O2
Q_AGIT = 3600.0          # mechanical impeller agitation power, kJ/h (1.0 kW)
UA_J_NOM = 1480.0        # nominal jacket heat transfer coeff at V_NOM, kJ/(h K)


def fedbatch_bio():
    """Fed-batch / semi-continuous aerobic bioreactor: substrate concentration, dissolved
    oxygen, and broth temperature controlled by feed rate, aeration airflow, and jacket
    cooling water flow."""
    P = Plant('fedbatch_bio', dt=300.0, time_unit=3600.0, substeps=4, refresh=True)

    # ---- Manipulated variables (3)
    F_feed = P.mv('F_feed', 10.0, 140.0, 6.0, 60.0, unit='L/h')         # substrate feed rate, L/h
    Q_air = P.mv('Q_air', 25.0, 280.0, 15.0, Q_AIR_NOM, unit='L/min')     # sparged air flow, L/min
    F_cw = P.mv('F_cw', 25.0, 650.0, 35.0, 250.0, unit='L/h')           # cooling water flow, L/h

    # ---- Loads / disturbances (3)
    S_f = P.load('S_f', 50.0, 38.0, 62.0, measured=True, unit='g/L')    # feed glucose conc, g/L
    F_harv = P.load('F_harv', 60.0, 42.0, 78.0, unit='L/h')             # base harvest draw rate, L/h
    T_cw = P.load('T_cw', 288.15, 282.15, 294.15, unit='K')           # cooling water inlet temp, K

    # ---- Parameters (3)
    mu_max = P.param('mu_max', 0.45, 0.36, 0.54)            # max specific growth rate, 1/h
    kla_fac = P.param('kla_fac', 1.0, 0.72, 1.20)           # mass transfer broth viscosity factor
    ua_fac = P.param('ua_fac', 1.0, 0.72, 1.12)             # jacket heat transfer fouling factor

    # ---- States (7 ODE states)
    V = P.state('V', V_NOM, lo=80.0, hi=1050.0, scale=100.0)
    X = P.state('X', 20.0, lo=1e-4, hi=80.0, scale=5.0)
    S = P.state('S', 0.35, lo=1e-5, hi=40.0, scale=0.5)
    Pr = P.state('P', 10.5, lo=0.0, hi=50.0, scale=3.0)
    C = P.state('DO', 4.3, lo=1e-5, hi=12.0, scale=1.0)
    T = P.state('T', T_REF, lo=280.0, hi=335.0, scale=5.0)
    Tj = P.state('Tj', 296.5, lo=278.0, hi=330.0, scale=5.0)

    # ---- Time-varying volume balance (hydrostatic-head assisted harvest outflow)
    V_safe = maximum(V, 80.0)
    F_out = F_harv * sqrt(V_safe / V_NOM)
    P.der(V, F_feed - F_out)
    D_dil = F_feed / V_safe                                 # instantaneous feed dilution rate, 1/h

    # ---- Kinetics: Haldane substrate inhibition * O2 Monod * thermal activation/denaturation
    Sp = relu(S)
    Cp = relu(C)
    f_S = Sp / (K_S + Sp + (Sp * Sp) / K_I)
    f_O = Cp / (K_O + Cp)
    arr_g = exp(-(E_GROWTH / R_GAS) * (1.0 / T - 1.0 / T_REF))
    denat = 1.0 + 0.12 * exp(-(E_DENAT / R_GAS) * (1.0 / T - 1.0 / T_DENAT))
    f_T = arr_g / denat
    mu = (mu_max * f_T * f_S * f_O).held
    k_d = K_D0 * exp(-(E_DEATH / R_GAS) * (1.0 / T - 1.0 / T_REF))

    # ---- Component mass balances (exact for dV/dt != 0)
    q_s = mu / Y_XS + M_S
    q_p = ALPHA_P * mu + BETA_P
    q_o = Y_OX * mu + M_O                                   # g O2 / (g X h)

    P.der(X, (mu - k_d - D_dil) * X)
    P.der(S, D_dil * (S_f - S) - q_s * X)
    P.der(Pr, q_p * X - D_dil * Pr)

    # ---- Dissolved oxygen balance (kLa depends on airflow & broth volume; C* on T)
    kla = kla_fac * KLA_NOM * ((Q_air / Q_AIR_NOM) * (V_NOM / V_safe)) ** 0.65
    C_star = C_STAR_REF * exp(-0.022 * (T - T_REF))
    OUR = 1000.0 * q_o * X                                  # mg O2 / (L h)
    P.der(C, kla * (C_star - C) - OUR - D_dil * C)

    # ---- Thermal balance (metabolic heat + agitation vs wetted jacket cooling)
    Q_met = DH_O2 * (q_o * X * V_safe)                      # kJ/h
    area_frac = 0.30 + 0.70 * (V_safe / V_NOM)              # wetted jacket fraction scales with V
    UA_j = ua_fac * UA_J_NOM * area_frac * (F_cw / 250.0) ** 0.25
    Q_cool = UA_j * (T - Tj)
    P.der(T, D_dil * (T_FEED - T) + (Q_met + Q_AGIT - Q_cool) / (V_safe * RHO_CP))
    P.der(Tj, (F_cw / V_JACKET) * (T_cw - Tj) + Q_cool / (V_JACKET * RHO_CP))

    # ---- Outputs & safety interlocks
    T_C = T - 273.15
    P.out('S', S, range=(0.05, 4.5), band=0.05, track=True, target=(0.20, 1.50),
          lo=0.08, hi=2.80, unit='g/L')
    P.out('DO', C, range=(0.5, 7.5), band=0.15, track=True, target=(2.5, 5.5),
          lo=1.5, hi=7.0, trip=(0.40, INF), unit='mg/L')
    P.out('T_C', T_C, range=(22.0, 40.0), band=0.3, track=True, target=(27.5, 33.5),
          lo=24.0, hi=36.0, trip=(18.0, 41.0), unit='degC')
    P.out('V', V, range=(200.0, 950.0), band=15.0, lo=280.0, hi=850.0, trip=(150.0, 960.0), unit='L')
    P.out('X', X, range=(2.0, 40.0), band=0.5, lo=5.0, unit='g/L')
    P.out('P', Pr, range=(1.0, 25.0), band=0.3, unit='g/L')
    P.out('S_f', S_f, range=(35.0, 65.0), band=1.0, dv=True, unit='g/L')
    return P
