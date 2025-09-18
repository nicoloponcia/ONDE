import numpy as np


def get_lb(scales,names_list):
    lb = np.array([scales[name]['min'] for name in names_list])
    return lb

def get_ub(scales,names_list):
    ub = np.array([scales[name]['max'] for name in names_list])
    return ub

def unscale_vec(scales,var_scaled, names_list):
    lb = get_lb(scales,names_list)
    ub = get_ub(scales,names_list)
    return 0.5 * (var_scaled + 1) * (ub - lb) + lb

def scale_vec(scales,var_unscaled, names_list):
    lb = get_lb(scales,names_list)
    ub = get_ub(scales,names_list)
    return 2 * (var_unscaled - lb) / (ub - lb) - 1

def unscale_jac(scales,jac_scaled, num_name, den_name):
    # lam_p = lam_s * d(n_s)/d(n_p) * (d(d_p)/d(d_s))
    # d(n_s)/d(n_p) = 2 / (ub_n - lb_n)
    # -> lam_p = lam_s * (ub_d - lb_d) / (ub_n - lb_n)
    lb_num = get_lb(scales,[num_name])
    ub_num = get_ub(scales,[num_name])
    lb_den = get_lb(scales,[den_name])
    ub_den = get_ub(scales,[den_name])
    return jac_scaled * (ub_den - lb_den) / (ub_num - lb_num)