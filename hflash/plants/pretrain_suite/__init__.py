"""MIT-licensed pretraining mechanistic suite (10 multi-scale industrial ODE families, clean-room MIT).

Ten first-principles ODE plants explicitly designed for large-scale GPU pretraining
(`split='train'`, `heldout=False`, `nx <= 20`, `substeps=4`) covering 4–16 MV plantwide
topologies and cross-industry nonlinear regimes while remaining 100% disjoint from all 20
evaluation plants (`mech-heldout` + `mech-industrial`):

  1. plantwide_rxn_col     — 8-MV reactor-separator-gas-recycle-stripper plantwide process
  2. plantwide_rxn_utility — 12-MV reactor-separator-two-column complex + shared steam/cooling utility
  3. plantwide_dual_train  — 16-MV twin-train petrochemical complex + shared recycle/column/utilities
  4. semicon_rtp           — 6-MV 300mm semiconductor RTP chamber (T^4 radiation, radial slip trip)
  5. hrsg_steam_net        — 5-MV dual-pressure HRSG steam drums, attemperator spray & shrink-swell
  6. cryo_heatpump         — 4-MV low-temperature cryogenic heat pump / chiller (superheat floodback trip)
  7. petlyuk_dwcol         — 5-MV ternary Petlyuk Dividing-Wall Column (high-RGA & purity pinch)
  8. polymer_extruder      — 4-MV twin-screw reactive extruder (shear-thinning viscosity & die pressure)
  9. rotary_kiln           — 4-MV counter-current rotary calcining kiln (advection lag & flame radiation)
 10. microgrid_bess_hx     — 5-MV hybrid BESS + CHP + thermal bus (AC frequency + integrating SOC)

All plants compile cleanly into `hflash.engine.solver.Plant` tables with zero external
proprietary code and verified open-literature citations in root `CITATIONS.bib`.
"""
from hflash.plants.pretrain_suite.cryo_heatpump import cryo_heatpump
from hflash.plants.pretrain_suite.district_cooling_net import (
    build_district_cooling_net,
    district_cooling_2z,
    district_cooling_4z,
    district_cooling_6z,
)
from hflash.plants.pretrain_suite.exothermic_cstr_direct import exothermic_cstr_direct
from hflash.plants.pretrain_suite.hrsg_steam_net import hrsg_steam_net
from hflash.plants.pretrain_suite.microgrid_bess_hx import microgrid_bess_hx
from hflash.plants.pretrain_suite.mixing_tank_cascade import mixing_tank_cascade
from hflash.plants.pretrain_suite.petlyuk_dwcol import petlyuk_dwcol
from hflash.plants.pretrain_suite.plantwide_dual_train import plantwide_dual_train
from hflash.plants.pretrain_suite.plantwide_rxn_col import plantwide_rxn_col
from hflash.plants.pretrain_suite.plantwide_rxn_utility import plantwide_rxn_utility
from hflash.plants.pretrain_suite.polymer_extruder import polymer_extruder
from hflash.plants.pretrain_suite.rotary_kiln import rotary_kiln
from hflash.plants.pretrain_suite.semicon_rtp import semicon_rtp
from hflash.plants.pretrain_suite.transport_inventory_net import transport_inventory_net

PRETRAIN_PLANTS = {
    'plantwide_rxn_col': plantwide_rxn_col,
    'plantwide_rxn_utility': plantwide_rxn_utility,
    'plantwide_dual_train': plantwide_dual_train,
    'semicon_rtp': semicon_rtp,
    'hrsg_steam_net': hrsg_steam_net,
    'cryo_heatpump': cryo_heatpump,
    'petlyuk_dwcol': petlyuk_dwcol,
    'polymer_extruder': polymer_extruder,
    'rotary_kiln': rotary_kiln,
    'microgrid_bess_hx': microgrid_bess_hx,
    'exothermic_cstr_direct': exothermic_cstr_direct,
    'mixing_tank_cascade': mixing_tank_cascade,
    'district_cooling_2z': district_cooling_2z,
    'district_cooling_4z': district_cooling_4z,
    'district_cooling_6z': district_cooling_6z,
    'transport_inventory_net': transport_inventory_net,
}

MECH_PRETRAIN_FAMILIES: tuple[str, ...] = tuple(PRETRAIN_PLANTS.keys())

PRETRAIN_META = {
    'plantwide_rxn_col': {
        'domain': 'chemical_plant',
        'regime_tags': [
            'plantwide',
            'many_mv',
            'recycle_loop',
            'exothermic',
            'safety_interlock',
        ],
        'license': 'MIT',
        'heldout_recommended': False,
        'citations': [
            'luyben1998plantwide',
            'larsson2001plantwide',
        ],
        'description': (
            '8-MV plantwide exothermic reactor, flash separator with gas recycle and '
            'inert purge, and product distillation/stripper column.'
        ),
    },
    'plantwide_rxn_utility': {
        'domain': 'chemical_plant',
        'regime_tags': [
            'plantwide',
            'many_mv',
            'large_scale',
            'recycle_loop',
            'utility_coupling',
            'exothermic',
            'safety_interlock',
        ],
        'license': 'MIT',
        'heldout_recommended': False,
        'citations': [
            'luyben1998plantwide',
            'larsson2001plantwide',
            'ordys1994power',
        ],
        'description': (
            '12-MV coupled reactor-separator-two-column complex sharing a site steam header '
            'and cooling-water basin across all four unit operations.'
        ),
    },
    'plantwide_dual_train': {
        'domain': 'chemical_plant',
        'regime_tags': [
            'plantwide',
            'many_mv',
            'large_scale',
            'recycle_loop',
            'utility_coupling',
            'exothermic',
            'safety_interlock',
        ],
        'license': 'MIT',
        'heldout_recommended': False,
        'citations': [
            'luyben1998plantwide',
            'larsson2001plantwide',
            'ordys1994power',
        ],
        'description': (
            '16-MV asymmetric dual-train petrochemical complex coupled via a shared gas-recycle '
            'header, common finishing column, and site steam/cooling utility island.'
        ),
    },
    'semicon_rtp': {
        'domain': 'semiconductor',
        'regime_tags': [
            'many_mv',
            'radiative_t4',
            'mimo_coupling',
            'fast_dynamics',
            'safety_interlock',
        ],
        'license': 'MIT',
        'heldout_recommended': False,
        'citations': [
            'norman1992rtp',
            'ebert1995rtp',
        ],
        'description': (
            '6-MV 300 mm semiconductor Rapid Thermal Processing wafer chamber with dense '
            'optical view-factor coupling, T^4 radiation, and slip-gradient trips.'
        ),
    },
    'hrsg_steam_net': {
        'domain': 'power_steam',
        'regime_tags': [
            'rhp_zero',
            'shrink_and_swell',
            'multi_pressure_steam',
            'mimo_coupling',
            'safety_interlock',
        ],
        'license': 'MIT',
        'heldout_recommended': False,
        'citations': [
            'ordys1994power',
            'flynn2003thermal',
        ],
        'description': (
            '5-MV dual-pressure Heat Recovery Steam Generator with HP drum shrink-and-swell, '
            'inter-stage attemperator spray superheater, and HP-to-LP letdown header.'
        ),
    },
    'cryo_heatpump': {
        'domain': 'cryogenics',
        'regime_tags': [
            'nonlinear_cop',
            'multi_timescale',
            'mimo_coupling',
            'two_phase',
            'safety_interlock',
        ],
        'license': 'MIT',
        'heldout_recommended': False,
        'citations': [
            'rasmussen2005vapor',
            'larsen2007refrig',
        ],
        'description': (
            '4-MV low-temperature industrial vapor-compression heat pump / brine chiller '
            'with fast refrigerant pressures, nonlinear COP, and suction superheat trips.'
        ),
    },
    'petlyuk_dwcol': {
        'domain': 'petrochemical',
        'regime_tags': [
            'distillation',
            'high_rga',
            'high_purity_nonlinearity',
            'mimo_coupling',
            'safety_interlock',
        ],
        'license': 'MIT',
        'heldout_recommended': False,
        'citations': [
            'halvorsen1999petlyuk',
            'ling2009dwc',
        ],
        'description': (
            '5-MV thermally coupled ternary Petlyuk Dividing-Wall Column with bidirectional '
            'liquid/vapor split coupling, high-RGA conditioning, and purity pinch.'
        ),
    },
    'polymer_extruder': {
        'domain': 'polymerization',
        'regime_tags': [
            'shear_thinning',
            'viscous_heating',
            'nonlinear_kinetics',
            'mimo_coupling',
            'safety_interlock',
        ],
        'license': 'MIT',
        'heldout_recommended': False,
        'citations': [
            'costin1982extruder',
            'tadmor2006polymer',
        ],
        'description': (
            '4-MV twin-screw reactive polymer extruder coupling shear-thinning rheology, '
            'viscous dissipation, chain scission molecular weight, and die overpressure trips.'
        ),
    },
    'rotary_kiln': {
        'domain': 'materials_calcination',
        'regime_tags': [
            'transport_lag',
            'radiative_t4',
            'nonlinear_kinetics',
            'mimo_coupling',
            'safety_interlock',
        ],
        'license': 'MIT',
        'heldout_recommended': False,
        'citations': [
            'spang1972kiln',
            'stadler2011kiln',
        ],
        'description': (
            '4-MV counter-current rotary calcining kiln with speed-modulated solid bed '
            'transport lag, endothermic calcination, flame radiation, and O2 safety trips.'
        ),
    },
    'microgrid_bess_hx': {
        'domain': 'clean_energy',
        'regime_tags': [
            'multi_timescale',
            'integrating_level',
            'cogeneration',
            'fast_dynamics',
            'safety_interlock',
        ],
        'license': 'MIT',
        'heldout_recommended': False,
        'citations': [
            'kundur1994power',
            'lasseter2011microgrid',
        ],
        'description': (
            '5-MV hybrid industrial microgrid coupling fast AC frequency inertia, '
            'integrating Li-ion BESS state-of-charge, CHP turbine, and thermal storage.'
        ),
    },
    'exothermic_cstr_direct': {
        'domain': 'chemical_reactor',
        'regime_tags': [
            'exothermic',
            'open_loop_unstable',
            'integrating_level',
            'safety_interlock',
        ],
        'license': 'MIT',
        'heldout_recommended': False,
        'citations': [
            'seborg_pdc',
            'bequette1998process',
        ],
        'description': (
            '4-MV open-loop unstable exothermic Arrhenius CSTR actuated directly by jacket coolant '
            'flow without an inner temperature loop, with thermal runaway/extinction and level trips.'
        ),
    },
    'mixing_tank_cascade': {
        'domain': 'hydraulics',
        'regime_tags': [
            'integrating_level',
            'cascade_saturation',
            'constraint_conflict',
            'safety_interlock',
        ],
        'license': 'MIT',
        'heldout_recommended': False,
        'citations': [
            'seborg_pdc',
            'bequette1998process',
        ],
        'description': (
            '4-MV coupled thermal-concentration-inventory mixing vessel with header-pressure-limited '
            'inner flow loops creating hard-constraint vs tracking trade-offs and level trips.'
        ),
    },
    'district_cooling_2z': {
        'domain': 'hvac_building',
        'regime_tags': [
            'composable_network',
            'shared_header_bottleneck',
            'thermal_storage',
            'mimo_coupling',
            'safety_interlock',
        ],
        'license': 'MIT',
        'heldout_recommended': False,
        'citations': [
            'vdi6007_ibpsa',
            'en442_modelica',
        ],
        'description': (
            '7-MV 2-zone composable district cooling network with shared primary pump header, '
            'central supply/return mixing, shared TES thermal storage, and pump power trips.'
        ),
    },
    'district_cooling_4z': {
        'domain': 'hvac_building',
        'regime_tags': [
            'composable_network',
            'many_mv',
            'shared_header_bottleneck',
            'thermal_storage',
            'safety_interlock',
        ],
        'license': 'MIT',
        'heldout_recommended': False,
        'citations': [
            'vdi6007_ibpsa',
            'en442_modelica',
        ],
        'description': (
            '13-MV 4-zone composable district cooling network with shared hydraulic header '
            'bottleneck, central TES thermal coupling, and pump overload interlocks.'
        ),
    },
    'district_cooling_6z': {
        'domain': 'hvac_building',
        'regime_tags': [
            'composable_network',
            'many_mv',
            'shared_header_bottleneck',
            'thermal_storage',
            'safety_interlock',
        ],
        'license': 'MIT',
        'heldout_recommended': False,
        'citations': [
            'vdi6007_ibpsa',
            'en442_modelica',
        ],
        'description': (
            '19-MV 6-zone composable district cooling network filling large-scale MIMO slots '
            'with shared supply/return headers, central TES tank, and pump power constraints.'
        ),
    },
    'transport_inventory_net': {
        'domain': 'hydraulics',
        'regime_tags': [
            'composable_network',
            'transport_lag',
            'recycle_loop',
            'shared_header_bottleneck',
            'safety_interlock',
        ],
        'license': 'MIT',
        'heldout_recommended': False,
        'citations': [
            'seborg_pdc',
            'larsson2003rsr',
        ],
        'description': (
            '8-MV multi-stage coupled transport, inventory, recycle, and 3-stage plug-flow advection '
            'delay delivery network with shared upstream feed curtailment and tank/quality trips.'
        ),
    },
}

__all__ = [
    'MECH_PRETRAIN_FAMILIES',
    'PRETRAIN_META',
    'PRETRAIN_PLANTS',
    'build_district_cooling_net',
    'cryo_heatpump',
    'district_cooling_2z',
    'district_cooling_4z',
    'district_cooling_6z',
    'exothermic_cstr_direct',
    'hrsg_steam_net',
    'microgrid_bess_hx',
    'mixing_tank_cascade',
    'petlyuk_dwcol',
    'plantwide_dual_train',
    'plantwide_rxn_col',
    'plantwide_rxn_utility',
    'polymer_extruder',
    'rotary_kiln',
    'semicon_rtp',
    'transport_inventory_net',
]
