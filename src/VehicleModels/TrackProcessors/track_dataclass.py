
from dataclasses import dataclass
from src.VehicleModels.TrackProcessors.track_parsers import *
from src.VehicleModels.TrackProcessors.track_editors import *

from scipy.interpolate import make_interp_spline


@dataclass
class TrackData:
    
    def __init__(self, name, data_path,samples_no=None):
        self.name = name
        self.data_path = data_path
        self.initialize(samples_no)
    
    
    def initialize(self,samples_no=None):
        
        if self.data_path.endswith('.xml'):
            self.inner_X, self.inner_Y, self.outer_X, self.outer_Y = extract_xml(self.data_path,samples_no)
            # mirror convention
            self.inner_X = -self.inner_X
            self.outer_X = -self.outer_X
        elif self.data_path.endswith('.kmz'):
            self.inner_X, self.inner_Y, self.outer_X, self.outer_Y = extract_kmz(self.data_path,samples_no)
        elif self.data_path == 'TestStraight':
            self.inner_X, self.inner_Y, self.outer_X, self.outer_Y = create_test_straight(samples_no)
        elif self.data_path == 'TestCircle':
            self.inner_X, self.inner_Y, self.outer_X, self.outer_Y = create_test_circle(samples_no)


        # Align track to origin and heading
        self.inner_X, self.inner_Y, self.outer_X, self.outer_Y, self.theta = align_track_to_origin_and_heading(self.inner_X, self.inner_Y, self.outer_X, self.outer_Y)


        # Compute centerline and width
        self.center_X = 0.5 * (self.inner_X + self.outer_X)
        self.center_Y = 0.5 * (self.inner_Y + self.outer_Y)

        self.inner_X, self.inner_Y, self.outer_X, self.outer_Y = resample_boundaries_orthogonal_to_centerline(self.center_X, self.center_Y, self.inner_X, self.inner_Y, self.outer_X, self.outer_Y)

        self.left_widths = np.sqrt((self.inner_X - self.center_X)**2 + (self.inner_Y - self.center_Y)**2)
        self.right_widths = np.sqrt((self.outer_X - self.center_X)**2 + (self.outer_Y - self.center_Y)**2)
        self.heading = np.arctan2(np.diff(self.center_Y, prepend=self.center_Y[0]), np.diff(self.center_X, prepend=self.center_X[0]))
        self.heading = np.unwrap(self.heading)  # Unwrap to avoid discontinuities
        self.length = np.sum(np.sqrt(np.diff(self.center_X)**2 + np.diff(self.center_Y)**2))


        # --- SETTINGS ---
        self.N = int(np.ceil(self.length / 3))
        print(f"Number of control intervals (N): {self.N}")

        # Arc-length parameter (s in [0, 1])
        self.arc_s = np.linspace(0, 1, len(self.center_X))
        self.s_vals = np.linspace(0, 1, self.N+1)

        # curvature [1/m]
        self.kappa = compute_curvature(self.center_X, self.center_Y)

        # Spline interpolants for centerline and width
        self.interp_cx = make_interp_spline(self.arc_s, self.center_X, k=3)
        self.interp_cy = make_interp_spline(self.arc_s, self.center_Y, k=3)
        self.interp_left_width = make_interp_spline(self.arc_s, self.left_widths, k=3)
        self.interp_right_width = make_interp_spline(self.arc_s, self.right_widths, k=3)
        self.interp_kappa = make_interp_spline(self.arc_s, self.kappa, k=3)
        self.interp_heading = make_interp_spline(self.arc_s, self.heading, k=3)


        # Distance between collocation points
        self.ds = np.zeros(len(self.s_vals)-1)
        for i in range(len(self.s_vals)-1):
            x_i =  np.interp(self.s_vals[i], self.arc_s, self.center_X)
            y_i =  np.interp(self.s_vals[i], self.arc_s, self.center_Y)
            x_next = np.interp(self.s_vals[i+1], self.arc_s, self.center_X)
            y_next = np.interp(self.s_vals[i+1], self.arc_s, self.center_Y)
            dx = x_next - x_i
            dy = y_next - y_i
            self.ds[i] = np.sqrt(dx**2 + dy**2)


    def interpolate_OCP(self,ocp):
        self.cx_vals = np.array([float(self.interp_cx(s)) for s in self.s_vals]).tolist()
        self.cy_vals = np.array([float(self.interp_cy(s)) for s in self.s_vals]).tolist()
        self.heading_vals = np.array([float(self.interp_heading(s)) for s in self.s_vals]).tolist()
        self.kappa_vals = np.array([float(self.interp_kappa(s)) for s in self.s_vals]).tolist()
        self.left_width_vals = np.array([float(self.interp_left_width(s)) for s in self.s_vals]).tolist()
        self.right_width_vals = np.array([float(self.interp_right_width(s)) for s in self.s_vals]).tolist()

        tau = ocp.tau
        degree = ocp.coll_degree
        N = self.N
        self.cx_col_vals = np.array([float(self.interp_cx(s + 1/N*tau[j+1])) for s in self.s_vals for j in range(degree)]).reshape(N+1, degree).tolist()
        self.cy_col_vals = np.array([float(self.interp_cy(s + 1/N*tau[j+1])) for s in self.s_vals for j in range(degree)]).reshape(N+1, degree).tolist()
        self.heading_col_vals = np.array([float(self.interp_heading(s + 1/N*tau[j+1])) for s in self.s_vals for j in range(degree)]).reshape(N+1, degree).tolist()
        self.kappa_col_vals = np.array([float(self.interp_kappa(s + 1/N*tau[j+1])) for s in self.s_vals for j in range(degree)]).reshape(N+1, degree).tolist()
        self.left_w_col_vals = np.array([float(self.interp_left_width(s + 1/N*tau[j+1])) for s in self.s_vals for j in range(degree)]).reshape(N+1, degree).tolist()
        self.right_w_col_vals = np.array([float(self.interp_right_width(s + 1/N*tau[j+1])) for s in self.s_vals for j in range(degree)]).reshape(N+1, degree).tolist()



