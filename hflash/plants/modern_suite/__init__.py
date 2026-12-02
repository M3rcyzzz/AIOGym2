"""MIT-licensed mechanistic plants module (8 families: 3 training + 5 evaluation, clean-room MIT).

Eight first-principles ODE plants targeting critical industrial dynamics regimes:
  1. fccu              — Fluid Catalytic Cracking Unit (thermal recycle, high condition number, afterburn/dP trips)
  2. multidelay_col    — 3x3 coupled distillation column with long unequal transport delays (5..47 steps)
  3. fedbatch_bio      — Semi-continuous / fed-batch aerobic bioreactor (time-varying volume, Haldane inhibition, DO)
  4. dc_chiller        — Data center direct-to-chip CDU & chiller plant (boundary parking, nonlinear Gordon-Ng COP)
  5. pem_elec          — PEM water electrolyzer stack (fast pressure / slow thermal coupling, membrane dP trip)
  6. heat_rxn          — Heat-integrated FEHE + exothermic consecutive CSTR (positive thermal feedback, gain reversal)
  7. headbox           — Pressurized paper machine headbox & basis weight (ultra-fast pressure, wire delay)
  8. interacting_tanks — Nonlinear series-parallel 4-tank network (pump curves, supply sag, mass conservation)

All plants compile cleanly into `hflash.engine.solver.Plant` tables with zero external
proprietary code and verified open-literature citations in root `CITATIONS.bib`.
"""
from hflash.plants.modern_suite.dc_chiller import dc_chiller
from hflash.plants.modern_suite.fccu import fccu
from hflash.plants.modern_suite.fedbatch_bio import fedbatch_bio
from hflash.plants.modern_suite.headbox import headbox
from hflash.plants.modern_suite.heat_rxn import heat_rxn
from hflash.plants.modern_suite.interacting_tanks import interacting_tanks
from hflash.plants.modern_suite.multidelay_col import multidelay_col
from hflash.plants.modern_suite.pem_elec import pem_elec

MODERN_PLANTS = {
    'fccu': fccu,
    'multidelay_col': multidelay_col,
    'fedbatch_bio': fedbatch_bio,
    'dc_chiller': dc_chiller,
    'pem_elec': pem_elec,
    'heat_rxn': heat_rxn,
    'headbox': headbox,
    'interacting_tanks': interacting_tanks,
}

MODERN_META = {
    'fccu': {
        'domain': 'refining',
        'regime_tags': [
            'thermal_recycle',
            'high_condition_number',
            'mimo_coupling',
            'safety_interlock',
            'nonlinear_kinetics',
        ],
        'license': 'MIT',
        'heldout_recommended': True,
        'citations': [
            'hovd1993fccu',
            'mcfarlane1993fccu',
            'grosdidier1993fccu',
            'lee1985fccu',
            'weekman1970cracking',
        ],
        'description': (
            'Fluid Catalytic Cracking Unit coupling endothermic riser cracking, '
            'regenerator coke combustion, dilute-phase CO afterburning, and '
            'slide-valve differential-pressure catalyst circulation.'
        ),
    },
    'multidelay_col': {
        'domain': 'petrochemical',
        'regime_tags': [
            'long_unequal_delay',
            'mimo_decoupling',
            'throughput_variable_delay',
            'high_purity_nonlinearity',
            'safety_interlock',
        ],
        'license': 'MIT',
        'heldout_recommended': False,
        'citations': [
            'ogunnaike1979multidelay',
            'ogunnaike1983column',
            'vinante1972decoupling',
        ],
        'description': (
            '3x3 coupled distillation column based on the Ogunnaike-Ray multi-delay '
            'structure with mass-conservative advection pipes spanning 5 to 47 decision '
            'steps, throughput-dependent dead times, and asymmetric purity pinch.'
        ),
    },
    'fedbatch_bio': {
        'domain': 'bioprocess',
        'regime_tags': [
            'time_varying_volume',
            'time_varying_gain',
            'substrate_inhibition',
            'gain_reversal',
            'safety_interlock',
        ],
        'license': 'MIT',
        'heldout_recommended': True,
        'citations': [
            'andrews1968inhibition',
            'birol2002fedbatch',
        ],
        'description': (
            'Semi-continuous / fed-batch aerobic bioreactor with time-varying broth '
            'volume, Haldane substrate inhibition, dissolved oxygen mass transfer, '
            'and thermal activation/denaturation jacket dynamics.'
        ),
    },
    'dc_chiller': {
        'domain': 'data_center',
        'regime_tags': [
            'boundary_parking',
            'nonlinear_cop',
            'energy_thermal_tradeoff',
            'fast_load_steps',
            'safety_interlock',
        ],
        'license': 'MIT',
        'heldout_recommended': True,
        'citations': [
            'gordon1995chiller',
            'gordon2000cool',
        ],
        'description': (
            'Data center direct-to-chip liquid cooling CDU and chiller plant with '
            'Gordon-Ng nonlinear COP, waterside free-cooling economizer boundary '
            'parking, compute load bursts, and chip junction overtemperature trips.'
        ),
    },
    'pem_elec': {
        'domain': 'clean_energy',
        'regime_tags': [
            'multi_timescale',
            'fast_pressure_slow_thermal',
            'electrochemical_nonlinear',
            'safety_interlock',
        ],
        'license': 'MIT',
        'heldout_recommended': True,
        'citations': [
            'gorgun2006pem',
            'yigit2016pem',
        ],
        'description': (
            '50 kW PEM water electrolyzer stack coupling Nernst/Butler-Volmer/Nafion '
            'electrochemistry, fast cathode/anode gas pressures, slow stack thermal '
            'inertia, and trans-membrane differential-pressure safety trips.'
        ),
    },
    'heat_rxn': {
        'domain': 'chemical_reactor',
        'regime_tags': [
            'positive_thermal_feedback',
            'multi_steady_state',
            'gain_reversal',
            'thermal_runaway',
            'safety_interlock',
        ],
        'license': 'MIT',
        'heldout_recommended': False,
        'citations': [
            'tyreus1993fehe',
        ],
        'description': (
            'Heat-integrated Feed-Effluent Heat Exchanger (FEHE) with cold bypass, '
            'trim preheater, and exothermic consecutive CSTR exhibiting strong '
            'positive energy feedback, product-yield gain reversal, and runaway trips.'
        ),
    },
    'headbox': {
        'domain': 'pulp_and_paper',
        'regime_tags': [
            'multi_timescale',
            'fast_pressure_slow_level',
            'long_transport_delay',
            'mimo_coupling',
            'safety_interlock',
        ],
        'license': 'MIT',
        'heldout_recommended': True,
        'citations': [
            'astrom1967paper',
            'ying1992headbox',
        ],
        'description': (
            'Pressurized air-cushioned paper machine headbox coupling ultra-fast '
            'polytropic air-pad pressure, slow stock level, fiber consistency, and a '
            '21-step wire-to-reel basis weight transport delay.'
        ),
    },
    'interacting_tanks': {
        'domain': 'hydraulics',
        'regime_tags': [
            'mass_conservation',
            'inventory_chain',
            'pump_curve_coupling',
            'valve_saturation',
            'safety_interlock',
        ],
        'license': 'MIT',
        'heldout_recommended': False,
        'citations': [
            'aske2009inventory',
            'johansson2000quadruple',
        ],
        'description': (
            'Nonlinear series-parallel four-tank hydraulic network with quadratic pump '
            'curves, supply header pressure sag and droop, bidirectional equalizing '
            'lines, exact mass conservation, and overflow/run-dry safety trips.'
        ),
    },
}

__all__ = [
    'MODERN_META',
    'MODERN_PLANTS',
    'dc_chiller',
    'fccu',
    'fedbatch_bio',
    'headbox',
    'heat_rxn',
    'interacting_tanks',
    'multidelay_col',
    'pem_elec',
]
