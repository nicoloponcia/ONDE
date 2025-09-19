## TODO
# - refactor in functions
# - understand graph compacting
# - generate code
# - decent warm start
# understand how ADopt works on raw code/functions

# - even with simple pendulum, try integrating MB constraints in
# opt constraints. constraints costates are lambdas, use ca.jacobian
# for phi_q, then assemble EoMs in sort of redundant coordinate set (6DoFs per body)



import os
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))  # adjust levels
if project_root not in sys.path:
    sys.path.insert(0, project_root)
    
import matplotlib.pyplot as plt



from src.VehicleModels.TrackProcessors.track_dataclass import *
from src.OCP.utils import *
from src.OCP.ca_functions import *
from src.OCP.OCP_obj import OCP
from src.OCP.post_process import *
from PyCommon.Plotting import Themes


# graphical setup
theme = Themes.ThemeHandler('light')


# ---- LOAD TRACK ----
track_name = "mugello.xml"
samples_no = None
data_path = os.path.abspath(f"./data/tracks/{track_name}")
track = TrackData(data_path,samples_no)
# track = TrackData('TestCircle',samples_no)

# ---- SETUP OCP ----
ocp = OCP()

# ---- LOAD SETTINGS ----
ocp.set_scales('./data/OCP/scales/F1_2026_base.yaml',track)
ocp.set_config('./data/OCP/configs/F1_2026_base.yaml')
ocp.set_dae()

# --- COLLLOCATION SETUP ---
ocp.coll_setup()  # Collocation setup

# --- SYMBOLIC VARIABLES ---
ocp.set_tags(tags_x=['x_x', 'x_y', 'x_vx', 'x_vy', 'x_yaw', 'x_r'],
             tags_u=['u_FxT', 'u_FxB', 'u_steer'])  # Set variable tags for scaling


ocp.set_helpers()  # Set helper functions with scaling


# ---- interpolate track ----
track.set_nodes()
track.set_coll(ocp)


# ---- ASSEMBLE VARIABLES ----
ocp.assemble_w(track)

# ---- MAP FUNCTIONS ----
ocp.map_functions(track)

# ---- ASSEMBLE CONSTRAINTS ----
ocp.assemble_g(track)

# ---- SET OBJECTIVE ----
ocp.set_J()

# # ========== SOLVE ==========
ocp.solve(track)


# # ========== PLOT ==========

plot_map(ocp, track, ocp.sol['SLS']['g_EnginePower'])
plot_norm_dist(ocp,track)
plot_states(ocp)
plot_controls(ocp)


plot_channels(ocp, ['y.Fx11', 'y.Fx12', 'y.Fx21', 'y.Fx22'],b_one_axis=True)  # Longitudinal forces
plot_channels(ocp, ['y.Fy11', 'y.Fy12', 'y.Fy21', 'y.Fy22'],b_one_axis=True)  # Lateral forces
plot_channels(ocp, ['y.Fz11', 'y.Fz12', 'y.Fz21', 'y.Fz22'],b_one_axis=True)  # Vertical forces
plot_channels(ocp, ['y.ax', 'y.ay'],b_one_axis=True)  # Accelerations
plot_channels(ocp, ['y.alpha11', 'y.alpha12', 'y.alpha21', 'y.alpha22'],b_one_axis=True)  # Slip angles
plot_two_ax(ocp,ocp.sol['aux']['tgrid'][0:-1],ocp.sol['aux']['EnginePower'],ocp.sol['aux']['tgrid'][0:-1],ocp.sol['SLS']['g_EnginePower'], 'Engine Power [W]', 'Lagrange Multiplier [-]','Engine Power and Lagrange Multiplier Over Time')
plot_ax(ocp,ocp.sol['aux']['tgrid_col'],ocp.sol['aux']['sf'], 'Scaling Factor [-]','Time-Distance Scaling Factor Over Time')
plot_ax(ocp,ocp.sol['aux']['tgrid'][0:-1],ocp.sol['aux']['complementarity_pedals'], 'Complementarity Condition [-]','Complementarity Condition for Pedals Over Time')


# # ========== SPARSITY ANALYSIS ==========
# plot_sparsity(ocp)






plt.show()