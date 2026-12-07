"""Fluid characterisation and PVT with a cubic equation of state, for building black-oil tables from lab data.

Not used by the simulator itself (it reads black-oil tables), so a change here cannot change a simulation result.

    eos           Peng-Robinson (1978) with Peneloux volume shift; flash, stability, bubble point, LBC viscosity
    characterize  lab composition -> EOS fluid: C6+ correlations, gamma split of a plus fraction, lumping, BIPs
    experiments   CME, differential liberation, separator test, gravity grading, black-oil tables through a
                  separator train
Coefficients and component data are in fluids/data/*.csv.
"""
