import casadi as ca
from omegaconf import OmegaConf
from src.OCP.ca_functions import *

from src.VehicleModels.Casadi.DaeObjects import *
from src.DB.db_ocp_handler import db_ocp


class OCP:
    def __init__(self):
        
        # ========== NLP SETUP ==========
        self.w, self.w0, self.lbw, self.ubw = [], [], [], []
        self.g, self.lbg, self.ubg = [], [], []
        self.equality = []
        self.tags_g = []
        
        # settings
        self.b_match_final_vx = True

        self.sol = {
            'x': {},
            'u': {},
            'y': {},
            'p': {},
            'aux': {},
            'lam_g': {},
            'SLS': {}
        }


        self.X_n, self.Xc_n, self.U_n, self.vx_n, self.p_n_vec = [], [], [], [], []
        self.SLS = {}
        
    def set_scales(self,scale_path,track):
        self.scales = OmegaConf.load(scale_path)
        self.scales['x_x']['max'] = float(track.outer_X.max() + 10)
        self.scales['x_y']['max'] = float(track.outer_Y.max() + 10)
        self.scales['x_x']['min'] = float(track.inner_X.min() - 10)
        self.scales['x_y']['min'] = float(track.inner_Y.min() - 10)
        
    def set_config(self,config_path):
        self.config = OmegaConf.load(config_path)


    def set_dae(self,car):
        match self.config.dae.model:
            case 'base':
                self.dae, self.nu_alg_loop = get_dae_base(self.car_path)  # Get the DAE model
                
        if self.config.general.verbose:
            self.dae.disp(True)  # Display the DAE structure
        self.nx = len(self.dae.x())
        self.nu = len(self.dae.u())
        self.nu_real = self.nu - self.nu_alg_loop  # number of real control variables


    def coll_setup(self):
        self.coll_degree = self.config.coll_setup.degree
        self.nodes = self.config.coll_setup.nodes
        collocation_points = ca.collocation_points(self.coll_degree, self.nodes)
        self.C, self.D, self.B = ca.collocation_coeff(collocation_points)
        self.tau = [0] + collocation_points  # Add the initial point at 0
        
    
    def set_tags(self):
        tags_x = [f'x_{state}' for state in self.dae.x()]
        tags_u = [f'u_{ctrl}' for ctrl in self.dae.u()[0:self.nu_real]]

        self.tags_x = tags_x
        self.tags_u = tags_u
        
    def set_helpers(self):
        self.get_norm_dist,self.get_sf, self.get_col_dyn, self.get_xp, \
        self.unscale_x, self.unscale_u, \
        self.get_Dt, self.get_U2, self.get_complementarity, \
        self.get_EnginePower, self.get_control_jerk, \
        self.get_ax_prev_xp, self.get_ay_prev_xp, self.get_ax_prev_xp_col, self.get_ay_prev_xp_col, \
        self.get_U2_delta = get_helpers(self)

                
    def assemble_w(self,track):
        # promote md to decision variable initial
        # # md = ca.SX.sym('md_n1')  # Model data for node k
        # # self.p_n_vec = ca.horzcat(self.p_n_vec,md)  # Append to decision variables
        # # self.w += [md]  # Append to decision variables
        # # self.lbw += [0.4]  # Lower bound for model data
        # # self.ubw += [0.6]  # Upper bound for model data
        # # self.w0 += [0.5]  # Initial guess for model data (e.g., 0.5 for a normalized value)


        # lift initial state
        Xk_n = ca.SX.sym('X0_n', self.nx)  # Initial state at node 0
        self.w += [Xk_n]
        x0 = np.array([0,0,20,0,0,0])
        x0_n = self.scale_vec(x0, self.tags_x)
        self.lbw += self.scale_vec(np.array([0, -track.left_width_vals[0], 10 , 0, 0, 0]), self.tags_x).tolist()  # Lower bounds for state variables
        self.ubw += self.scale_vec(np.array([0,  track.right_width_vals[0], 130, 0, 0, 0]), self.tags_x).tolist()  # Upper bounds for state variables
        self.w0  += x0_n.T.tolist()
        self.X_n = ca.horzcat(self.X_n,Xk_n)  # Append initial state to the list of states



        for k in range(track.N):

            ### ------ DECISION VARIABLES ------
            
            ### append control variables
            Uk_n = ca.SX.sym(f'U_{k}', self.nu_real)
            self.w += [Uk_n]
            self.lbw += [0, -1, -1] # NOTE DEFINE pedals limits always symmetric
            self.ubw += [1,  0,  1]
            self.w0  += self.scale_vec(np.array([0 ,0,  0]), self.tags_u).tolist()  # Initial guess for control inputs)
            self.U_n = ca.horzcat(self.U_n, Uk_n)  # Append control input to the list of control inputs

            ### ---   Collocation variables

            for j in range(self.coll_degree):
                Xck_n = ca.SX.sym(f'Xc_{k}_{j}', self.nx)  # Collocation points at node k
                self.w += [Xck_n]
                self.lbw += [-1]*self.nx  # Lower bounds for collocation points
                self.ubw += [1]*self.nx  # Upper bounds for collocation points
                self.w0  += self.scale_vec(np.array([track.cx_col_vals[k][j], track.cy_col_vals[k][j], x0[2], x0[3], track.heading_col_vals[k][j], x0[2]*track.kappa_col_vals[k][j]]), self.tags_x).tolist() # Initial guess: [x, y, vx, vy, yaw]
                self.Xc_n = ca.horzcat(self.Xc_n, Xck_n)  # Append collocation point to the list of collocation points

            

            ### end states
            Xk_n = ca.SX.sym(f'X_{k}', self.nx)
            self.w += [Xk_n]
            self.lbw += [-1]*self.nx  # Lower bounds for state variables
            self.ubw += [1]*self.nx  # Upper bounds for state variables
            self.w0  += self.scale_vec(np.array([track.cx_vals[k+1], track.cy_vals[k+1], x0[2], x0[3], track.heading_vals[k+1], x0[2]*track.kappa_vals[k+1]]), self.tags_x).tolist()
            self.X_n = ca.horzcat(self.X_n, Xk_n)  # Append state at end of interval to the list of states


            # parameters
            # # md = ca.SX.sym(f'md_{k}')  # Model data for node k
            # # self.p_n_vec = ca.horzcat(self.p_n_vec,md)  # Append to decision variables
            # # self.w += [md]  # Append to decision variables
            # # self.lbw += [0.4]  # Lower bound for model data
            # # self.ubw += [0.6]  # Upper bound for model data
            # # self.w0 += [0.5]  # Initial guess for model data (e.g., 0.5 for a normalized value)

            if self.b_match_final_vx:
                vxk_n = ca.SX.sym(f'vx_{k}')  # propagate initial velocity to end state
                self.w += [vxk_n]
                self.lbw += [-1]  
                self.ubw += [1]
                self.w0 += self.scale_vec(x0[2],['x_u']).tolist()
                self.vx_n = ca.horzcat(self.vx_n, vxk_n)  # Append control input to the list of control inputs


        self.X = self.unscale_x.map(track.N+1)(self.X_n)
        self.Xc = self.unscale_x.map(track.N)(self.Xc_n)  # Unscale collocation points
        self.U = self.unscale_u.map(track.N)(self.U_n)  # Unscale control inputs
        
        
        
    def map_functions(self,track):
        
        # Extract dynamics from DAE
        if self.p_n_vec == []:
            self.f = self.dae.create('f', ['x', 'u'], ['ode'])
            self.y = self.dae.create('y', ['x', 'u'], ['y'])
        else:
            self.f = self.dae.create('f', ['x', 'u','p'], ['ode'])
            self.y = self.dae.create('y', ['x', 'u','p'], ['y'])
        
        
        ## derived variables
        self.xp = self.get_xp.map(track.N)(self.X[:,0:-1], self.Xc)


        self.ay_prev = self.get_ay_prev_xp.map(track.N)(self.xp, self.X[:,0:-1], track.ds)  # Compute previous lateral acceleration at collocation points
        self.ax_prev = self.get_ax_prev_xp.map(track.N)(self.xp, self.X[:,0:-1], track.ds)  # Compute previous longitudinal acceleration at collocation points
        self.ay_prev_col = self.get_ay_prev_xp_col.map(track.N)(self.xp, self.Xc, track.ds)
        self.ax_prev_col = self.get_ax_prev_xp_col.map(track.N)(self.xp, self.Xc, track.ds)


        Ufull = ca.vertcat(self.U, self.ax_prev, self.ay_prev)  # Full control vector including previous accelerations


        # D_repeat = ca.repmat(ca.MX(D), N, 1)
        # X_end = get_Xk_end.map(N)(X_n[:,0:N], Xc_n[:,0], D_repeat)  # End states at all nodes
        self.X_end_n = self.Xc_n[:,2::self.coll_degree]  # NOTE ok only for radau collocation

        U_up = ca.horzcat(*[ca.repmat(self.U[:,k],1,self.coll_degree) for k in range(track.N)])
        U_full_up = ca.vertcat(U_up, self.ax_prev_col, self.ay_prev_col)


        if self.p_n_vec == []:
            self.fj = self.f.map(track.N*self.coll_degree)(self.Xc,U_full_up)
            self.yj = self.y.map(track.N*self.coll_degree)(self.Xc,U_full_up)  # Outputs at collocation points
            self.y  = self.y.map(track.N)(self.X[:,0:-1],Ufull)  # Outputs at nodes
        else:
            p_n_up = ca.horzcat(*[ca.repmat(self.p_n_vec[k],1,self.coll_degree) for k in range(track.N)])
            self.fj = self.f.map(track.N*self.coll_degree)(self.Xc,U_full_up,p_n_up)
            self.yj = self.y.map(track.N*self.coll_degree)(self.Xc,U_full_up,p_n_up)  # Outputs at collocation points
            self.y  = self.y.map(track.N)(self.X[:,0:-1],Ufull,self.p_n_vec[0:-1])  # Outputs at nodes



        cx_col = np.array(track.cx_col_vals).flatten()[0:-3]
        cy_col = np.array(track.cy_col_vals).flatten()[0:-3]
        heading_col = np.array(track.heading_col_vals).flatten()[0:-3]
        kappa_col = np.array(track.kappa_col_vals).flatten()[0:-3]

        self.norm_dist = self.get_norm_dist.map(track.N*self.coll_degree)(cx_col, cy_col, self.Xc[0,:], self.Xc[1,:], -ca.sin(heading_col), ca.cos(heading_col))

        self.sf = self.get_sf.map(track.N*self.coll_degree)(self.Xc, self.norm_dist, heading_col, kappa_col)  # Time-distance scaling factor (dt/ds)

        ds_up = ca.horzcat(*[ca.repmat(track.ds[k],1,self.coll_degree) for k in range(track.N)])  # Repeat ds for each collocation point
        self.col_dyn = self.get_col_dyn.map(track.N*self.coll_degree)(ds_up, self.sf, self.fj, self.xp)  # Collocation dynamics



        self.Dt = self.get_Dt.map(track.N)(track.ds, ca.reshape(self.sf, (track.N, self.coll_degree)).T)
        self.Dt = ca.horzcat(0, self.Dt)  # Concatenate time for each collocation interval
        self.T_end = ca.sum2(self.Dt)  # Total time of the trajectory


        self.U2 = self.get_U2.map(track.N)(self.U_n)
        self.U2_total = ca.sum2(self.U2)  # Total control effort

        # U2_delta = get_U2_delta.map(N-1)(U_n[:,1:], U_n[:,0:-1],Dt[2:])  # Squared control input difference
        self.U2_delta = self.get_U2_delta.map(track.N-1)(self.U_n[:,1:], self.U_n[:,0:-1],self.X[2,2:],track.ds[1:])  # Squared control input difference
        self.U2_delta_total = ca.sum2(self.U2_delta)  # Total squared control input difference


        self.complementarity_pedals = self.get_complementarity.map(track.N)(self.U_n)  # Complementarity condition for pedals

        self.EnginePower = self.get_EnginePower.map(track.N)(self.U, self.X[:,0:-1])  # Engine power at each node

        self.control_jerk = self.get_control_jerk.map(track.N-2)(self.U_n[:,0:-self.nu_alg_loop], self.U_n[:,1:-1], self.U_n[:,2:])
        self.control_jerk_total = ca.sum2(self.control_jerk)  # Total control jerk
        


    def assemble_g(self,track):

        for k in range(track.N):
            
            # end state equality
            self.g += [- self.X_end_n[:,k] + self.X_n[:,k+1]]
            self.lbg += [0.0]*self.nx  # Lower bounds for end state equality
            self.ubg += [0.0]*self.nx  # Upper bounds for end state equality
            self.equality += [True]*self.nx  # Equality constraint
            for name in self.dae.x():
                self.tags_g += [f'g_end_state_{name}']

            # repeat parameter
            if self.p_n_vec != []:
                self.g.append(self.p_n_vec[k+1] - self.p_n_vec[k])  # Model data continuity
                self.lbg += [0.0]  # Lower bound for model data continuity
                self.ubg += [0.0]  # Upper bound for model data continuity
                self.equality += [True]  # Equality constraint for model data continuity
                self.tags_g += [f'g_p_md']  # Tag for model data continuity constraint
            
            if self.b_match_final_vx:
                if k == 0:
                    self.g.append(self.vx_n[k] - self.X_n[2,k]) # propagate initial velocity to end state
                    self.lbg += [0.0]
                    self.ubg += [0.0]
                    self.equality += [True]
                else:
                    self.g.append(self.vx_n[k] - self.vx_n[k-1])
                    self.lbg += [0.0]  # Lower bound for velocity continuity
                    self.ubg += [0.0]  # Upper bound for velocity continuity
                    self.equality += [True]  # Equality constraint for velocity continuity
                self.tags_g += [f'g_vx_eq']  # Tag for velocity continuity constraint



            for j in range(self.coll_degree):
                # collocation dynamics
                self.g.append(self.scale_vec(self.col_dyn[:,k*self.coll_degree+j],['g_col_dyn']))  # TODO check if scale_vec can be map
                self.lbg += [0.0]*self.nx  # Lower bounds for collocation dynamics
                self.ubg += [0.0]*self.nx  # Upper bounds for collocation dynamics
                self.equality += [True]*self.nx  # Not an equality constraint
                for name in self.dae.x():
                    self.tags_g += [f'g_col_dyn_{name}']

                # track constraints
                self.g.append(self.scale_vec(self.norm_dist[:,k*self.coll_degree+j], ['g_norm_dist']))
                self.lbg += self.scale_vec(-track.left_w_col_vals[k][j], ['g_norm_dist']).tolist()  # Lower bound for normal distance to track edge
                self.ubg += self.scale_vec(track.right_w_col_vals[k][j], ['g_norm_dist']).tolist()  # Upper bound for normal distance to track edge
                self.equality += [False]
                self.tags_g += [f'g_norm_dist']  # Tag for normal distance to track edge constraint


            self.g.append(self.scale_vec(self.EnginePower[k], ['g_EnginePower']))  # Engine power constraint
            self.lbg += [-1]
            self.ubg += [ 1]
            self.equality += [False]
            self.tags_g += [f'g_EnginePower']  # Tag for engine power constraint

            # NOTE constraining control derivative not compatible with fatrop, moved to regularization
            # NOTE complementarity constraint already implicitly satisfied by the solver if tight convergence


        # final velocity = initial velocity
        if self.b_match_final_vx:
            final_err = self.X_n[2,-1] - self.vx_n[-1]
            self.g.append(self.scale_vec(final_err, ['g_final_vx']))  # Final velocity must equal initial velocity
            self.lbg += [0.0]  # Lower bound for final velocity
            self.ubg += [0.0]  # Upper bound for final velocity
            self.equality += [True]  # Equality constraint
            self.tags_g += [f'g_final_vx']  # Tag for final velocity constraint
            
        
    
    def set_J(self):
        rs = [1e-4, 1e-4, 0]
        rd = [0, 0, 1e-6]  # Regularization terms for control derivatives
        rj = [0, 0, 0]  # Regularization weights for control jerk


        self.J = self.scale_vec(self.T_end, ['T_end'])  # Objective function: minimize total time
        self.J += ca.sum1(rs * self.U2_total)
        self.J += ca.sum1(rd * self.U2_delta_total)  # Regularization term for control input difference
        self.J += ca.sum1(rj * self.control_jerk_total)  # Regularization term for control jerk


    def solve(self,track):
        w = ca.vertcat(*self.w)
        g = ca.vertcat(*self.g)
        
        self.prob = {'f': self.J, 'x': w, 'g': g}

        if self.config.general.verbose:
            print(f"prob ready")

        self.solver = ca.nlpsol('solver', 'fatrop', self.prob, {
            # 'ipopt.print_level': 5,
            'print_time': self.config.solver.print_time,
            'structure_detection': "auto",
            # 'debug': True,
            'equality': self.equality,
            'fatrop.tol': self.config.solver.tol,
            'fatrop.max_iter': self.config.solver.max_iter,
            'expand': self.config.solver.expand,
            # 'post_expand': True,
            # 'jit': True,
            # "jit_options": {
            #     "compiler": "gcc",
            #     "flags": ["-O3"]
            # },
            # "compiler": "shell",
        })
        # solver.print_options()  # Print solver options
        
        if self.config.general.verbose:
            print(f"solver ready")

        traj = ca.Function('traj', [w], [self.X, self.U, self.y,
                                         self.Dt, self.sf, self.U2,
                                         self.ax_prev, self.ay_prev,
                                         self.complementarity_pedals, self.EnginePower,
                                         self.ay_prev_col, self.ax_prev_col, self.norm_dist])


        sol = self.solver(x0=self.w0, lbx=self.lbw, ubx=self.ubw, lbg=self.lbg, ubg=self.ubg)
        
        sol_x, sol_u, sol_y, \
        self.sol['aux']['Dt'], self.sol['aux']['sf'], self.sol['aux']['U2'], \
        self.sol['aux']['ax_prev'], self.sol['aux']['ay_prev'], \
        self.sol['aux']['complementarity_pedals'], self.sol['aux']['EnginePower'], \
        self.sol['aux']['ay_prev_col'], self.sol['aux']['ax_prev_col'], self.sol['aux']['norm_dist'] = traj(sol['x'])

        sol_x, sol_u, sol_y = sol_x.full(), sol_u.full(), sol_y.full()
        self.sol['aux']['Dt'], self.sol['aux']['sf'], self.sol['aux']['U2'] = self.sol['aux']['Dt'].full()[0], self.sol['aux']['sf'].full()[0], self.sol['aux']['U2'].full()[0]
        self.sol['aux']['ax_prev'], self.sol['aux']['ay_prev'] = self.sol['aux']['ax_prev'].full()[0], self.sol['aux']['ay_prev'].full()[0]
        self.sol['aux']['complementarity_pedals'], self.sol['aux']['EnginePower'] = self.sol['aux']['complementarity_pedals'].full()[0], self.sol['aux']['EnginePower'].full()[0]
        self.sol['aux']['ay_prev_col'], self.sol['aux']['ax_prev_col'], self.sol['aux']['norm_dist'] = self.sol['aux']['ay_prev_col'].full()[0], self.sol['aux']['ax_prev_col'].full()[0], self.sol['aux']['norm_dist'].full()[0]

        lam_g = sol['lam_g'].full().flatten()

        self.sol['aux']['tgrid'] = self.sol['aux']['Dt'].cumsum()  # Cumulative sum to get time grid

        self.sol['aux']['tgrid_col'] = np.array([self.sol['aux']['tgrid'][k] + self.sol['aux']['Dt'][k] * self.tau[j+1] for k in range(track.N) for j in range(self.coll_degree)]).reshape(track.N, self.coll_degree).flatten()


        x_names = self.dae.x()
        u_names = self.dae.u()
        u_names = u_names[0:self.nu_real]  # Only real control variables
        y_names = self.dae.y()
        g_names = [key for key in self.scales.keys() if key.startswith("g_")]
        
        for i, name in enumerate(x_names):
            self.sol['x'][name] = sol_x[i]
            
        for i, name in enumerate(u_names):
            self.sol['u'][name] = sol_u[i]

        for i, name in enumerate(y_names):
            self.sol['y'][name] = sol_y[i]
            
        for i, name in enumerate(g_names):
            g_idxs = [i for i, tag in enumerate(self.tags_g) if name in tag]
            self.sol['lam_g'][name] = lam_g[g_idxs]
            
            SLS = -self.unscale_jac(self.sol['lam_g'][name] , name, 'T_end')  # Unscale engine power constraints
            self.sol['SLS'][name] = SLS
            
            
            
        # get metadata
        self.lap_time = self.sol['aux']['tgrid'][-1]
        self.converged = self.solver.stats()['success']
    
    
    
    


    def get_lb(self,names_list):
        lb = np.array([self.scales[name]['min'] for name in names_list])
        return lb

    def get_ub(self,names_list):
        ub = np.array([self.scales[name]['max'] for name in names_list])
        return ub

    def unscale_vec(self,var_scaled, names_list):
        lb = self.get_lb(names_list)
        ub = self.get_ub(names_list)
        return 0.5 * (var_scaled + 1) * (ub - lb) + lb

    def scale_vec(self,var_unscaled, names_list):
        
        if names_list == ["g_col_dyn"]:
            x_names = self.dae.x()
            names_list = [f'g_col_dyn_{name}' for name in x_names]

        lb = self.get_lb(names_list)
        ub = self.get_ub(names_list)
        return 2 * (var_unscaled - lb) / (ub - lb) - 1

    def unscale_jac(self,jac_scaled, num_name, den_name):
        # lam_p = lam_s * d(n_s)/d(n_p) * (d(d_p)/d(d_s))
        # d(n_s)/d(n_p) = 2 / (ub_n - lb_n)
        # -> lam_p = lam_s * (ub_d - lb_d) / (ub_n - lb_n)
        lb_num = self.get_lb([num_name])
        ub_num = self.get_ub([num_name])
        lb_den = self.get_lb([den_name])
        ub_den = self.get_ub([den_name])
        return jac_scaled * (ub_den - lb_den) / (ub_num - lb_num)
    
    
    
    def initialize(self,car_name,scales_name,config_name,track):
        self.car_name = car_name
        self.scales_name = scales_name
        self.config_name = config_name
        self.scales_path = f'./data/OCP/scales/{scales_name}.yaml'
        self.config_path = f'./data/OCP/configs/{config_name}.yaml'
        self.car_path = f'./data/cars/{car_name}.yaml'
        self.set_scales(self.scales_path,track)
        self.set_config(self.config_path)
        self.set_dae(self.car_path)

        # --- COLLLOCATION SETUP ---
        self.coll_setup()  # Collocation setup

        # --- SYMBOLIC VARIABLES ---
        self.set_tags()  # Set variable tags for scaling

        self.set_helpers()  # Set helper functions with scaling
        
        
    def run(self,track):
        # ---- ASSEMBLE VARIABLES ----
        self.assemble_w(track)

        # ---- MAP FUNCTIONS ----
        self.map_functions(track)

        # ---- ASSEMBLE CONSTRAINTS ----
        self.assemble_g(track)

        # ---- SET OBJECTIVE ----
        self.set_J()

        # # ========== SOLVE ==========
        self.solve(track)
        
        
        # ---- DB ----
        if self.config.db.save:
            db = db_ocp()
            db.send_sim(self,track)
            db.inspect_db()
        
        
        
        
        
    def push_to_db(self):
        a=1