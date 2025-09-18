import casadi as ca
from src.OCP.utils import get_lb, get_ub




def get_helpers(ocp):
    cx = ca.SX.sym('cx')
    cy = ca.SX.sym('cy')
    xx = ca.SX.sym('xx')
    xy = ca.SX.sym('xy')
    normal_x = ca.SX.sym('normal_x')
    normal_y = ca.SX.sym('normal_y')
    normal = ca.vertcat(normal_x, normal_y)
    vec = ca.vertcat(xx - cx, xy - cy)
    norm_dist = ca.dot(normal, vec)
    get_norm_dist = ca.Function('get_norm_dist', [cx, cy, xx, xy, normal_x, normal_y], [norm_dist])


    X = ca.SX.sym('X', ocp.nx)  # State vector
    u = X[2]
    v = X[3]
    yaw = X[4]
    heading_col = ca.SX.sym('heading_col')
    kappa_col = ca.SX.sym('kappa_col')
    norm_dist = ca.SX.sym('norm_dist')
    v_proj = u * ca.cos(heading_col - yaw) + v * ca.sin(heading_col - yaw)
    sf = (1.0 - norm_dist * kappa_col) / (v_proj + 1e-6)  # Avoid division by zero
    get_sf = ca.Function('get_sf', [X, norm_dist, heading_col, kappa_col], [sf])


    ds = ca.SX.sym("ds")
    sf = ca.SX.sym("sf")
    fj = ca.SX.sym("fj", ocp.nx)
    xp = ca.SX.sym("xp", ocp.nx)
    col_dyn = ds * sf * fj - xp
    get_col_dyn = ca.Function('get_col_dyn', [ds, sf, fj, xp], [col_dyn])


    Xk = ca.SX.sym('Xk', ocp.nx)  # State at start of interval
    Xc = ca.SX.sym('Xc', ocp.nx, ocp.coll_degree)  # Collocation points

    xp = ca.SX.zeros(ocp.nx, ocp.coll_degree)
    for k in range(ocp.coll_degree):
        xp[:,k] = ocp.C[0,k] * Xk  # First collocation point is just the state at the start of the interval
        for j in range(ocp.coll_degree):
            xp[:,k] += ocp.C[j+1,k] * Xc[:,j]  
    get_xp = ca.Function('get_xp', [Xk, Xc], [xp])  # Function to compute collocation point
    
    
    var_scaled = ca.SX.sym('var_scaled')  # Scaled variables
    lb = ca.SX.sym('lb')
    ub = ca.SX.sym('ub')
    ca_unscale_vec = ca.Function('unscale_vec', [var_scaled, lb, ub], [0.5 * (var_scaled + 1) * (ub - lb) + lb])



    # unscale state variables
    lbx = get_lb(ocp.scales, ocp.tags_x)  # Lower bounds for state variables
    ubx = get_ub(ocp.scales, ocp.tags_x)  # Upper bounds for state variables
    X_n = ca.SX.sym('X_n', ocp.nx)  # State at start of interval
    X   = ca_unscale_vec(X_n, lbx, ubx)  # Scale state variables
    unscale_x = ca.Function('unscale_x', [X_n], [X])  # Function to unscale state variables


    # unscale control inputs
    lbu = get_lb(ocp.scales, ocp.tags_u)  # Lower bounds for control inputs
    ubu = get_ub(ocp.scales, ocp.tags_u)  # Upper bounds for control inputs
    U_n = ca.SX.sym('U_n', ocp.nu-2)  # Control input
    U   = ca_unscale_vec(U_n, lbu, ubu)  # Scale control inputs
    unscale_u = ca.Function('unscale_u', [U_n], [U])  # Function to unscale control inputs


    # Xk = ca.SX.sym('Xk', nx)  # State at start of interval
    # Xc = ca.SX.sym('Xc', nx, degree)  # Collocation point
    # D = ca.SX.sym('D', 1, 4)  # D matrix
    # Xk_end = D[0]*Xk
    # for r in range(degree):
    #     Xk_end += D[r+1]*Xc[:,r]
    # get_Xk_end = ca.Function('get_Xk_end', [Xk, Xc, D], [Xk_end])  # Function to compute end state at node k



    ds = ca.SX.sym('ds')  # Distance between collocation points
    sf = ca.SX.sym('sf', ocp.coll_degree)  # Scaling factor
    Dt = 0
    for j in range(ocp.coll_degree):
        Dt += ocp.B[j] * ds * sf[j]
    get_Dt = ca.Function('get_Dt', [ds, sf], [Dt])  # Function to compute Dt


    U = ca.SX.sym('U', ocp.nu_real)  # Control input
    U2 = U ** 2
    get_U2 = ca.Function('get_U2', [U], [U2])  # Function to compute U2


    U_n = ca.SX.sym('U_n', ocp.nu_real)  # Control input
    U_prev_n = ca.SX.sym('U_prev_n', ocp.nu_real)  # Previous control input
    u = ca.SX.sym('u')  # Time step
    ds = ca.SX.sym('ds')  # Distance between collocation points
    U_delta_n = (U_n - U_prev_n)*u/ds  # approximation for /dt, small error but huge performance gain
    U2_delta_n = U_delta_n**2
    get_U2_delta = ca.Function('get_U2_delta', [U_n, U_prev_n,u,ds], [U2_delta_n])  # Function to compute squared control input difference


    U_n = ca.SX.sym('U', ocp.nu_real)  # Control input
    complementarity_pedals = (U_n[0])*(U_n[1])  # If FxT is close to zero, then FxB must be zero
    get_complementarity = ca.Function('get_complementarity', [U_n], [complementarity_pedals])  # Function to compute complementarity condition for pedals


    U = ca.SX.sym('U', ocp.nu_real)  # Control input
    X = ca.SX.sym('X', ocp.nx)  # State vector
    EnginePower = U[0] * X[2]
    get_EnginePower = ca.Function('get_EnginePower', [U, X], [EnginePower])  # Function to compute engine power


    U0_n = ca.SX.sym('U0_n', ocp.nu_real)  # Initial control input
    U1_n = ca.SX.sym('U1_n', ocp.nu_real)  # Final
    U2_n = ca.SX.sym('U2_n', ocp.nu_real)  # Final control input
    control_jerk = U2_n - 2*U1_n + U0_n  # Control jerk
    get_control_jerk = ca.Function('get_control_jerk', [U0_n, U1_n, U2_n], [control_jerk])  # Function to compute control jerk


    # TODO must properly switch to using XC instead of X
    xp = ca.SX.sym('xp', ocp.nx, ocp.coll_degree)  # Collocation points
    X = ca.SX.sym('X', ocp.nx)  # State vector
    ds = ca.SX.sym('ds')  # Distance between collocation points
    xp_end = xp[:, -1]  # Last collocation point is just the state at the end of the interval
    du_ds = xp_end[2] / ds
    dv_ds = xp_end[3] / ds
    u = X[2]
    v = X[3]
    r = X[5]
    du_dt = du_ds * X[2]  # u_k
    dv_dt = dv_ds * X[2]  # v_k
    ax_prev = (du_dt - v * r)
    ay_prev = (dv_dt + u * r)
    get_ax_prev_xp = ca.Function('get_ax_prev_xp', [xp, X, ds], [ax_prev])  # Function to compute previous longitudinal acceleration
    get_ay_prev_xp = ca.Function('get_ay_prev_xp', [xp, X, ds], [ay_prev])  # Function to compute previous lateral acceleration


    xp = ca.SX.sym('xp', ocp.nx, ocp.coll_degree)  # Collocation points
    Xc = ca.SX.sym('X', ocp.nx, ocp.coll_degree)  # State vector
    ds = ca.SX.sym('ds')  # Distance between collocation points
    ax_prev = []
    ay_prev = []
    for j in range(ocp.coll_degree):
        xp_end = xp[:, j]  # Last collocation point is just the state at the end of the interval
        du_ds = xp_end[2] / ds
        dv_ds = xp_end[3] / ds
        u = Xc[2,j]
        v = Xc[3,j]
        r = Xc[5,j]
        du_dt = du_ds * Xc[2,j]  # u_k
        dv_dt = dv_ds * Xc[2,j]  # v_k
        ax_prev.append(du_dt - v * r)
        ay_prev.append(dv_dt + u * r)
    ax_prev = ca.horzcat(*ax_prev)  # Longitudinal acceleration at collocation points
    ay_prev = ca.horzcat(*ay_prev)  # Lateral acceleration at collocation points
    get_ax_prev_xp_col = ca.Function('get_ax_prev_xp_col', [xp, Xc, ds], [ax_prev])  # Function to compute previous longitudinal acceleration for all collocation points
    get_ay_prev_xp_col = ca.Function('get_ay_prev_xp_col', [xp, Xc, ds], [ay_prev])  # Function to compute previous lateral acceleration for all collocation points
    

    return get_norm_dist, get_sf, get_col_dyn, get_xp, unscale_x, unscale_u, get_Dt, get_U2, get_complementarity, get_EnginePower, get_control_jerk, get_ax_prev_xp, get_ay_prev_xp, get_ax_prev_xp_col, get_ay_prev_xp_col, get_U2_delta
