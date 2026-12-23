"""Semiconductor Rapid Thermal Processing (RTP) wafer chamber (6 MVs, 10 ODE states).

Clean-room MIT radiative-conductive thermal model of a 300 mm single-wafer Rapid Thermal
Processing chamber with 5 concentric tungsten-halogen lamp rings, a quartz window, cooled
chamber walls, and inert purge gas following Norman (1992) and Ebert, Emami-Naeini &
Kosut (1995).

Key dynamic features for multivariable supervisory control:
  - Strong Stefan-Boltzmann T^4 radiative nonlinearity causing operating-point-dependent
    gain shifts across anneal temperatures (700-1200 K).
  - Dense 5x5 optical view-factor MIMO coupling across concentric wafer zones coupled with
    radial silicon thermal conduction and purge-gas convective cooling.
  - Safety shutdown interlocks (`trip=`) on wafer peak overtemperature (dopant/melt budget)
    and radial temperature gradient (crystallographic slip-dislocation limit).

Units: K, W, s, model time in seconds (`time_unit=1.0`), `dt=1.0` s.
100% clean-room MIT implementation from published open literature radiative equations.
"""
from hflash.engine.expr import maximum
from hflash.engine.solver import Plant

INF = float('inf')

# Stefan-Boltzmann constant (W / (m2 K^4)) and 300mm silicon wafer thermal geometry
SIGMA = 5.670374419e-8
A_RING = (0.0056, 0.0112, 0.0148, 0.0176, 0.0215)     # 5 concentric ring areas (total ~0.0707 m2)
C_RING = (9.5, 19.0, 25.0, 29.8, 36.4)                # ring thermal mass (rho*cp*th*A), J/K
EPS_W_NOM = 0.68                                      # silicon wafer effective emissivity
K_COND_NOM = 1.65                                     # inter-ring radial thermal conductance, W/K
H_GAS_NOM = 18.0                                      # convective gas cooling coeff at nom flow, W/(m2 K)

# Dense 5x5 lamp-zone to wafer-ring optical view-factor gain matrix (W absorbed at u_l = 1.0)
LAMP_POWER = (250.0, 1080.0, 1820.0, 2380.0, 3480.0)
VF_MAT = (
    (0.58, 0.24, 0.10, 0.05, 0.03),
    (0.18, 0.48, 0.20, 0.09, 0.05),
    (0.06, 0.18, 0.46, 0.20, 0.10),
    (0.03, 0.08, 0.19, 0.46, 0.24),
    (0.02, 0.04, 0.09, 0.22, 0.63),
)

# Quartz window and cooled chamber wall thermal parameters
C_QUARTZ = 420.0         # quartz window thermal mass, J/K
A_QUARTZ = 0.095         # quartz effective radiating area, m2
EPS_Q = 0.72             # quartz IR emissivity
C_WALL = 1800.0          # chamber liner thermal mass, J/K
UA_WALL = 52.0           # chamber wall cooling conductance, W/K
TAU_LAMP = 1.6           # halogen filament thermal lag, s


def semicon_rtp():
    """6-MV 300 mm semiconductor RTP wafer thermal uniformity chamber."""
    P = Plant('semicon_rtp', dt=1.0, time_unit=1.0, substeps=4, refresh=True)

    # ---- Manipulated variables (6)
    u_l = [
        P.mv(f'u_lamp{i + 1}', 0.05, 1.00, 0.10, 0.55, unit='frac')
        for i in range(5)
    ]
    F_gas = P.mv('F_gas', 0.15, 1.60, 0.15, 0.60, unit='slm')         # N2/Ar purge gas flow, slm scaled

    # ---- Loads / disturbances (2)
    T_cool = P.load('T_cool', 300.0, 288.0, 318.0, measured=True, unit='K')  # chamber coolant temp, K
    eps_fac = P.load('eps_w', 1.00, 0.80, 1.20, unit='1')                    # wafer backside emissivity shift

    # ---- Equipment parameters (3)
    k_rad = P.param('k_rad', 1.0, 0.85, 1.15)             # lamp optical efficiency factor
    h_conv = P.param('h_conv', 1.0, 0.75, 1.25)           # gas convective heat transfer factor
    k_cond = P.param('k_cond', 1.0, 0.80, 1.20)           # silicon radial conductivity factor

    # ---- States (10 ODE states)
    Tw = [
        P.state(f'T_w{i + 1}', 920.0, lo=320.0, hi=1400.0, scale=40.0)
        for i in range(5)
    ]
    T_q = P.state('T_q', 540.0, lo=290.0, hi=1050.0, scale=25.0)
    T_ch = P.state('T_ch', 345.0, lo=285.0, hi=620.0, scale=15.0)
    # 3 grouped halogen lamp filament power lag states (inner, mid, outer)
    Pl1 = P.state('P_l_in', 0.55, lo=0.0, hi=1.1, scale=0.2)
    Pl2 = P.state('P_l_mid', 0.55, lo=0.0, hi=1.1, scale=0.2)
    Pl3 = P.state('P_l_out', 0.55, lo=0.0, hi=1.1, scale=0.2)

    # Filament thermal lags (coupled with direct zone commands)
    P.der(Pl1, (0.5 * (u_l[0] + u_l[1]) - Pl1) / TAU_LAMP)
    P.der(Pl2, (0.5 * (u_l[2] + u_l[3]) - Pl2) / TAU_LAMP)
    P.der(Pl3, (u_l[4] - Pl3) / TAU_LAMP)

    # Effective zone lamp powers (70% direct per-zone + 30% thermal filament inertia)
    p_eff = [
        LAMP_POWER[0] * (0.70 * u_l[0] + 0.30 * Pl1),
        LAMP_POWER[1] * (0.70 * u_l[1] + 0.30 * Pl1),
        LAMP_POWER[2] * (0.70 * u_l[2] + 0.30 * Pl2),
        LAMP_POWER[3] * (0.70 * u_l[3] + 0.30 * Pl2),
        LAMP_POWER[4] * (0.70 * u_l[4] + 0.30 * Pl3),
    ]

    eps_eff = EPS_W_NOM * eps_fac
    h_g = h_conv * H_GAS_NOM * (maximum(F_gas, 0.05) / 0.60) ** 0.55
    Tq4 = (T_q / 1000.0) ** 4
    Tch4 = (T_ch / 1000.0) ** 4
    T_gas = 0.65 * T_ch + 0.35 * T_cool
    rad_scale = SIGMA * 1.0e12  # W / m2 per (T/1000)^4

    Q_w_to_q = 0.0
    Q_w_to_ch = 0.0
    for i in range(5):
        # Optical lamp absorption via view factors
        q_lamp = 0.0
        for j in range(5):
            q_lamp = q_lamp + VF_MAT[i][j] * p_eff[j]
        q_abs = k_rad * eps_eff * q_lamp

        # T^4 radiative loss (top side -> quartz window, bottom side -> chamber liner)
        Ti4 = (Tw[i] / 1000.0) ** 4
        q_rq = (rad_scale * eps_eff * A_RING[i] * (Ti4 - Tq4)).held
        q_rc = (rad_scale * eps_eff * A_RING[i] * (Ti4 - Tch4)).held
        Q_w_to_q = Q_w_to_q + q_rq
        Q_w_to_ch = Q_w_to_ch + q_rc

        # Convective purge gas cooling (stronger at outer wafer edge)
        edge_fac = 1.0 + 0.14 * float(i)
        q_conv = h_g * edge_fac * A_RING[i] * (Tw[i] - T_gas)

        # Inter-ring radial silicon conduction
        q_cond = 0.0
        if i > 0:
            q_cond = q_cond + k_cond * K_COND_NOM * (Tw[i - 1] - Tw[i])
        if i < 4:
            q_cond = q_cond + k_cond * K_COND_NOM * (Tw[i + 1] - Tw[i])

        P.der(Tw[i], (q_abs - q_rq - q_rc - q_conv + q_cond) / C_RING[i])

    # Quartz window receives small lamp IR fraction + wafer radiation; radiates & convects to chamber
    P_tot_lamp = p_eff[0] + p_eff[1] + p_eff[2] + p_eff[3] + p_eff[4]
    q_q_to_ch = rad_scale * EPS_Q * A_QUARTZ * (Tq4 - Tch4) + (4.5 + 3.0 * F_gas) * (T_q - T_ch)
    P.der(T_q, (0.08 * P_tot_lamp + Q_w_to_q - q_q_to_ch) / C_QUARTZ)

    # Chamber wall thermal balance with water cooling
    q_wall_cool = UA_WALL * (T_ch - T_cool)
    P.der(T_ch, (0.12 * P_tot_lamp + Q_w_to_ch + q_q_to_ch - q_wall_cool) / C_WALL)

    # Center-to-edge radial gradient (key crystallographic slip stress metric)
    dT_rad = Tw[0] - Tw[4]
    T_w_mean = 0.20 * (Tw[0] + Tw[1] + Tw[2] + Tw[3] + Tw[4])

    # ---- Outputs & safety interlocks (8 non-dv CVs + 1 DV = 9 outputs)
    P.out('T_w1', Tw[0], range=(620.0, 1280.0), band=3.0, track=True, target=(780.0, 1100.0),
          lo=680.0, hi=1210.0, trip=(500.0, 1275.0), unit='K')
    P.out('T_w2', Tw[1], range=(620.0, 1280.0), band=3.0, track=True, target=(780.0, 1100.0),
          lo=680.0, hi=1210.0, trip=(500.0, 1275.0), unit='K')
    P.out('T_w3', Tw[2], range=(620.0, 1280.0), band=3.0, track=True, target=(780.0, 1100.0),
          lo=680.0, hi=1210.0, trip=(500.0, 1275.0), unit='K')
    P.out('T_w4', Tw[3], range=(620.0, 1280.0), band=3.0, track=True, target=(780.0, 1100.0),
          lo=680.0, hi=1210.0, trip=(500.0, 1275.0), unit='K')
    P.out('T_w5', Tw[4], range=(620.0, 1280.0), band=3.0, track=True, target=(780.0, 1100.0),
          lo=680.0, hi=1210.0, trip=(500.0, 1275.0), unit='K')
    P.out('T_q', T_q, range=(350.0, 880.0), band=4.0, track=True, target=(460.0, 720.0),
          lo=380.0, hi=820.0, trip=(310.0, 900.0), unit='K')
    P.out('dT_rad', dT_rad, range=(-90.0, 90.0), band=2.5, lo=-38.0, hi=38.0, trip=(-72.0, 72.0), unit='K')
    P.out('T_w_mean', T_w_mean, range=(620.0, 1280.0), band=3.0, unit='K')
    P.out('T_cool', T_cool, range=(285.0, 322.0), band=0.5, dv=True, unit='K')
    return P
