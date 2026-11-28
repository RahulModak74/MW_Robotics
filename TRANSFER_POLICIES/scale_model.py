#!/usr/bin/env python3
"""scale_model.py - build the dynamically similar copy of a MuJoCo G1 model (the "ideal" new robot of the same shape).

Every constant with units is scaled: length L -> s L, mass -> ms m, time -> sqrt(s) t, so
force -> ms F (gravity unchanged), torque -> ms s tau, inertia -> ms s^2 I, stiffness kp -> ms s kp, damping kd -> ms s sqrt(s) kd.
"""
import numpy as np


def scaled_model(m, s, ms):
    """returns a scaled copy of MjModel m (m is not modified)."""
    import mujoco, copy
    m = copy.deepcopy(m)
    rt = np.sqrt(s)
    m.body_pos[:] *= s; m.body_ipos[:] *= s; m.body_mass[:] *= ms; m.body_inertia[:] *= ms * s * s
    m.jnt_pos[:] *= s; m.jnt_margin[:] *= s
    m.geom_pos[:] *= s; m.geom_size[:] *= s; m.geom_margin[:] *= s; m.geom_gap[:] *= s; m.geom_rbound[:] *= s; m.geom_aabb[:] *= s
    m.site_pos[:] *= s; m.site_size[:] *= s
    for ref in (m.geom_solref, m.jnt_solref, m.dof_solref, m.pair_solref if m.npair else None):
        if ref is not None and len(ref):
            pos = ref[:, 0] > 0; ref[pos, 0] *= rt                     # contact / limit time constants
    for imp in (m.geom_solimp, m.jnt_solimp, m.dof_solimp, m.pair_solimp if m.npair else None):
        if imp is not None and len(imp):
            imp[:, 2] *= s                                              # transition width (a length)
    if m.npair:
        m.pair_margin[:] *= s; m.pair_gap[:] *= s
    m.dof_armature[:] *= ms * s * s; m.dof_damping[:] *= ms * s * rt; m.dof_frictionloss[:] *= ms * s
    m.actuator_gainprm[:, 0] *= ms * s; m.actuator_biasprm[:, 1] *= ms * s; m.actuator_biasprm[:, 2] *= ms * s * rt
    m.actuator_forcerange[:] *= ms * s; m.jnt_actfrcrange[:] *= ms * s
    m.opt.timestep *= rt
    sub = m.body_mass.copy()
    for b in range(m.nbody - 1, 0, -1):
        sub[m.body_parentid[b]] += sub[b]
    m.body_subtreemass[:] = sub
    mujoco.mj_setConst(m, mujoco.MjData(m))
    return m
