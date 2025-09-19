import numpy as np
import casadi as ca
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection




def plot_sparsity(ocp):
    if ocp.verbose:
        print("Analyzing sparsity...")

    # Jacobian of constraints
    jac_g = ca.jacobian(ocp.prob['g'], ocp.prob['x'])
    jac_g_func = ca.Function('jac_g_func', [ocp.prob['x']], [jac_g])
    jac_g_sparsity = jac_g.sparsity()

    plt.figure(figsize=(10, 5))
    plt.spy(jac_g_sparsity, markersize=1)
    plt.title("Jacobian Sparsity (∂g/∂x)")
    plt.xlabel("Decision Variables")
    plt.ylabel("Constraints")
    plt.grid(True)
    plt.tight_layout()
    plt.show(block=False)

    # Hessian of the Lagrangian
    lam = ca.SX.sym('lam', ocp.prob['g'].shape[0])
    hess_lag = ca.hessian(ocp.prob['f'] + ca.dot(lam, ocp.prob['g']), ocp.prob['x'])[0]
    hess_func = ca.Function('hess_func', [ocp.prob['x'], lam], [hess_lag])
    hess_sparsity = hess_lag.sparsity()

    plt.figure(figsize=(6, 6))
    plt.spy(hess_sparsity, markersize=1)
    plt.title("Hessian Sparsity of Lagrangian (∂²L/∂x²)")
    plt.xlabel("Decision Variables")
    plt.ylabel("Decision Variables")
    plt.grid(True)
    plt.tight_layout()
    plt.show(block=False)

    # Print stats
    print(f"\n--- Sparsity Statistics ---")
    print(f"Number of decision variables: {ocp.prob['x'].shape[0]}")
    print(f"Number of constraints: {ocp.prob['g'].shape[0]}")
    print(f"Jacobian nonzeros: {jac_g_sparsity.nnz()}")
    print(f"Hessian nonzeros: {hess_sparsity.nnz()}")
    
    
    

def plot_map(ocp, track, z_ch=None, z_ch_name=''):
    

    if z_ch is not None:
        points = np.array([ocp.sol['x']['x'], ocp.sol['x']['y']]).T.reshape(-1, 1, 2)  # shape (N, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)  # shape (N-1, 2, 2)
        # Create LineCollection
        lc = LineCollection(segments, cmap='coolwarm', norm=plt.Normalize(vmin=np.min(z_ch), vmax=np.max(z_ch)))
        lc.set_array(z_ch)
        lc.set_linewidth(4)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(track.inner_X, track.inner_Y, 'k--x', label='Track Inner')
    ax.plot(track.outer_X, track.outer_Y, 'k--*', label='Track Outer')
    ax.plot(track.center_X, track.center_Y, 'k-o', label='Track Centerline')
    for i in range(len(track.inner_X)):
        xs = [track.inner_X[i], track.center_X[i], track.outer_X[i]]
        ys = [track.inner_Y[i], track.center_Y[i], track.outer_Y[i]]
        ax.plot(xs, ys, color='gray', linewidth=1)
        
    if z_ch is None:
        ax.plot(ocp.sol['x']['x'], ocp.sol['x']['y'], 'r-', label='Optimal Path')
    else:
        line = ax.add_collection(lc)
        fig.colorbar(line, ax=ax, label=z_ch_name)
    ax.set_xlabel('X [m]')
    ax.set_ylabel('Y [m]')
    ax.set_title(f'Optimal Lap Trajectory (Time: {ocp.sol['aux']['tgrid'][-1]:.2f} s)')
    ax.axis('equal')
    ax.grid(True)
    ax.legend()
    # # save figure to png
    # # fig.savefig("optimal_lap_trajectory.png")
    plt.show(block=False)
    
    
def plot_norm_dist(ocp,track):
    left_dist = [track.left_w_col_vals[k][j] for k in range(len(track.left_w_col_vals)) for j in range(len(track.left_w_col_vals[k]))]
    right_dist = [track.right_w_col_vals[k][j] for k in range(len(track.right_w_col_vals)) for j in range(len(track.right_w_col_vals[k]))]
    plt.figure(figsize=(10,6))
    min_len = min(len(ocp.sol['aux']['norm_dist']), len(left_dist), len(right_dist))
    plt.plot(ocp.sol['aux']['norm_dist'][:min_len], 'k--', label='normal distance to centerline')
    plt.plot(-np.array(left_dist[:min_len]), 'g--', label='left bound')
    plt.plot(np.array(right_dist[:min_len]), 'b--', label='right bound')
    plt.xlabel('time [s]')
    plt.ylabel('Distance from Centerline [m]')
    plt.grid(True)
    plt.legend()
    plt.show(block=False)
    
    
def plot_states(ocp):
    rows, cols = int(np.sqrt(ocp.nx)) + 1, int(np.sqrt(ocp.nx)) + 1
    _, axs = plt.subplots(rows, cols, figsize=(12, 10))
    for i in range(ocp.nx):
        ax = axs[i // cols, i % cols]
        ax.plot(ocp.sol['aux']['tgrid'], ocp.sol['x'][ocp.dae.x()[i]], label=ocp.dae.x()[i])
        ax.set_xlabel('Time [s]')
        ax.grid(True)
        ax.legend()
    plt.tight_layout()
    plt.show(block=False)


def plot_controls(ocp):
    rows, cols = int(np.sqrt(ocp.nu_real)) + 1, int(np.sqrt(ocp.nu_real)) + 1
    _, axs = plt.subplots(rows, cols, figsize=(12, 10))
    for i in range(ocp.nu_real):
        ax = axs[i // cols, i % cols]
        ax.plot(ocp.sol['aux']['tgrid'][0:-1], ocp.sol['u'][ocp.dae.u()[i]], label=ocp.dae.u()[i])
        ax.set_xlabel('Time [s]')
        ax.grid(True)
        ax.legend()
    plt.tight_layout()
    plt.show(block=False)
    
    
def plot_channels(ocp, ch_vec, b_one_axis=False):
    
    if b_one_axis:
        _,axs = plt.subplots(1, 1, figsize=(10, 6))
    else:
        rows, cols = int(np.sqrt(len(ch_vec))) + 1, int(np.sqrt(len(ch_vec))) + 1
        _, axs = plt.subplots(rows, cols, figsize=(12, 10))
        
    for i, ch in enumerate(ch_vec):
        if b_one_axis:
            ax = axs
        else:
            ax = axs[i // cols, i % cols]
        
        ch_type, ch_key = ch.split('.', 1)

        if ch_type == 'y':
            tgrid = ocp.sol['aux']['tgrid'][0:-1]
        elif ch_type == 'x':
            tgrid = ocp.sol['aux']['tgrid']
        elif ch_type == 'u':
            tgrid = ocp.sol['aux']['tgrid'][0:-1]
        # ch is like 'x.x', 'y.Fx11', etc.
        
        ax.plot(tgrid, ocp.sol[ch_type][ch_key], label=ch)
        
    ax.set_xlabel('Time [s]')
    ax.grid(True)
    ax.legend()
    plt.tight_layout()
    plt.show(block=False)
    


def plot_ax(ocp,x1,ch1, ch1_ylabel='',title=''):
    plt.figure(figsize=(10,6))
    ax = plt.gca()
    ax.plot(x1, ch1, 'b-')
    ax.set_xlabel('Time [s]')
    ax.set_ylabel(ch1_ylabel)
    ax.legend()
    plt.title(title)
    plt.grid(True)
    plt.show(block=False)


def plot_two_ax(ocp,x1,ch1,x2,ch2, ch1_ylabel='', ch2_ylabel='',title=''):
    plt.figure(figsize=(10,6))
    ax1 = plt.gca()
    ax2 = ax1.twinx()
    ax1.plot(x1, ch1, 'b-')
    ax2.plot(x2, ch2, 'r--')
    ax1.set_xlabel('Time [s]')
    ax1.set_ylabel(ch1_ylabel)
    ax2.set_ylabel(ch2_ylabel)
    ax2.tick_params(axis='y', labelcolor='r')
    # Combine legends
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='best')
    plt.title(title)
    plt.grid(True)
    plt.show(block=False)