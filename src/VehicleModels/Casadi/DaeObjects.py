import casadi as ca
import numpy as np
from omegaconf import OmegaConf


def get_dae_base(car_name='F1_2026_base'):
    dae = ca.DaeBuilder('DT_base')

    # Define states (with start values as initial guesses if needed)
    x    = dae.add('x', 'output')      # start=0
    y    = dae.add('y', 'output')      # start=0
    u    = dae.add('u')      # start=10
    v    = dae.add('v')      # start=0
    yaw  = dae.add('yaw')    # start=0
    r    = dae.add('r')      # start=0
    
    # Inputs
    Fx_T  = dae.add('Fx_T', 'input')    # longitudinal force input
    Fx_B  = dae.add('Fx_B', 'input')    # longitudinal force input
    delta = dae.add('delta', 'input')   # steering angle
    ax_prev = dae.add('ax_prev', 'input')  # previous ax for continuity
    ay_prev = dae.add('ay_prev', 'input')  # previous ay for continuity
    nu_alg_loop = 2  # number of algebraic variables in the control loop
    
    car = OmegaConf.load(f'data/cars/{car_name}.yaml')
    
    a   = car.chassis.WB * (1 - car.chassis.md)
    b   = car.chassis.WB * car.chassis.md
    AB  = car.aero.COPx/car.chassis.WB - car.aero.CDA/car.aero.CLA*car.aero.COPz/car.chassis.WB

    
    dae.eq(dae.der(yaw), r)  # yaw rate
    dae.eq(dae.der(x), u * ca.cos(yaw) - v * ca.sin(yaw))
    dae.eq(dae.der(y), u * ca.sin(yaw) + v * ca.cos(yaw))

    # Aerodynamics
    FL   = 0.5 * car.aero.rho * car.aero.CLA * u**2
    FD   = 0.5 * car.aero.rho * car.aero.CDA * u**2
    FL_f = FL * AB
    FL_r = FL * (1 - AB)

    # Vertical forces
    sigmaX = car.chassis.m * car.chassis.h * ax_prev / 2 / (a + b)
    sigmaY = car.chassis.m * car.chassis.h * ay_prev
    Fz11 = (car.chassis.m*car.constants.g*b/2/(a+b) - sigmaX - sigmaY*car.chassis.MB/car.chassis.tf + FL_f/2)
    Fz12 = (car.chassis.m*car.constants.g*b/2/(a+b) - sigmaX + sigmaY*car.chassis.MB/car.chassis.tf + FL_f/2)
    Fz21 = (car.chassis.m*car.constants.g*a/2/(a+b) + sigmaX - sigmaY*(1-car.chassis.MB)/car.chassis.tr + FL_r/2)
    Fz22 = (car.chassis.m*car.constants.g*a/2/(a+b) + sigmaX + sigmaY*(1-car.chassis.MB)/car.chassis.tr + FL_r/2)
    Fz11 = ca.fmax(Fz11, 0.1)  # Ensure non-negative vertical forces
    Fz12 = ca.fmax(Fz12, 0.1)  # Ensure non-negative vertical forces
    Fz21 = ca.fmax(Fz21, 0.1)  # Ensure non-negative vertical forces
    Fz22 = ca.fmax(Fz22, 0.1)  # Ensure non-negative vertical forces
    
    # Longitudinal Forces
    Fx11 = Fx_B * car.chassis.BB / 2
    Fx12 = Fx_B * car.chassis.BB / 2
    Fx21 = Fx_T / 2 + Fx_B * (1-car.chassis.BB) / 2
    Fx22 = Fx_T / 2 + Fx_B * (1-car.chassis.BB) / 2

    # Front tires
    v11 = v + r*a
    u11 = u - r*car.chassis.tf/2
    alpha11 = ca.tan(v11 / ca.fmax(u11, 0.1)) - delta
    D11 = car.tires.FyF.mu * Fz11 * (car.tires.FyF.D0 + (Fz11 - car.tires.FyF.fz0) * car.tires.FyF.kd)
    Fy11 = -D11 * ca.sin(car.tires.FyF.C * ca.atan(car.tires.FyF.B * alpha11 - car.tires.FyF.E * (car.tires.FyF.B * alpha11 - ca.atan(car.tires.FyF.B * alpha11))))

    v12 = v + r*a
    u12 = u + r*car.chassis.tf/2
    alpha12 = ca.tan(v12 / ca.fmax(u12, 0.1)) - delta
    D12 = car.tires.FyF.mu * Fz12 * (car.tires.FyF.D0 + (Fz12 - car.tires.FyF.fz0) * car.tires.FyF.kd)
    Fy12 = -D12 * ca.sin(car.tires.FyF.C * ca.atan(car.tires.FyF.B * alpha12 - car.tires.FyF.E * (car.tires.FyF.B * alpha12 - ca.atan(car.tires.FyF.B * alpha12))))

    # Rear tires
    v21 = v - r*b
    u21 = u - r*car.chassis.tr/2
    alpha21 = ca.tan(v21 / ca.fmax(u21, 0.1))
    D21 = car.tires.FyR.mu * Fz21 * (car.tires.FyR.D0 + (Fz21 - car.tires.FyR.fz0) * car.tires.FyR.kd)
    Fy21 = -D21 * ca.sin(car.tires.FyR.C * ca.atan(car.tires.FyR.B * alpha21 - car.tires.FyR.E * (car.tires.FyR.B * alpha21 - ca.atan(car.tires.FyR.B * alpha21))))

    v22 = v - r*b
    u22 = u + r*car.chassis.tr/2
    alpha22 = ca.tan(v22 / ca.fmax(u22, 0.1))
    D22 = car.tires.FyR.mu * Fz22 * (car.tires.FyR.D0 + (Fz22 - car.tires.FyR.fz0) * car.tires.FyR.kd)
    Fy22 = -D22 * ca.sin(car.tires.FyR.C * ca.atan(car.tires.FyR.B * alpha22 - car.tires.FyR.E * (car.tires.FyR.B * alpha22 - ca.atan(car.tires.FyR.B * alpha22))))

    # Force balance
    X1 = Fx11*ca.cos(delta) + Fx12*ca.cos(delta) - Fy11*ca.sin(delta) - Fy12*ca.sin(delta)
    X2 = Fx21 + Fx22
    Y1 = Fy11*ca.cos(delta) + Fy12*ca.cos(delta) + Fx11*ca.sin(delta) + Fx12*ca.sin(delta)
    Y2 = Fy21 + Fy22
    delta_X1 = (Fx12*ca.cos(delta) - Fx11*ca.cos(delta) - Fy12*ca.sin(delta) + Fy11*ca.sin(delta)) / 2
    delta_X2 = (Fx22 - Fx21) / 2



    dae.eq(dae.der(u), (X1 + X2 - FD)/car.chassis.m + v * r)
    dae.eq(dae.der(v), (Y1 + Y2)/car.chassis.m - u * r)
    dae.eq(dae.der(r), (Y1*a - Y2*b + delta_X1*car.chassis.tf + delta_X2*car.chassis.tr) / car.chassis.Jz)
    
    
    
    # derived outputs
    # Derived quantities
    du = dae.der(u)
    dv = dae.der(v)
    # Kinematics
    ax = du - v * r  # longitudinal acceleration
    ay = dv + u * r  # lateral acceleration
    
    # Outputs
    
    dae.add_y('Fx11', Fx11)  # Add x to outputs
    dae.add_y('Fx12', Fx12)  # Add y to outputs
    dae.add_y('Fx21', Fx21)  # Add y to outputs
    dae.add_y('Fx22', Fx22)  # Add y to outputs
    dae.add_y('Fy11', Fy11)  # Add y to outputs
    dae.add_y('Fy12', Fy12)  # Add y to outputs
    dae.add_y('Fy21', Fy21)  # Add y to outputs
    dae.add_y('Fy22', Fy22)  # Add y to outputs
    dae.add_y('Fz11', Fz11)  # Add y to outputs
    dae.add_y('Fz12', Fz12)  # Add y to outputs
    dae.add_y('Fz21', Fz21)  # Add y to outputs
    dae.add_y('Fz22', Fz22)  # Add y to outputs
    
    dae.add_y('ax', ax)  # Add y to outputs
    dae.add_y('ay', ay)  # Add y to outputs
    
    dae.add_y('alpha11', alpha11)  # Add y to outputs
    dae.add_y('alpha12', alpha12)  # Add y to outputs
    dae.add_y('alpha21', alpha21)  # Add y to outputs
    dae.add_y('alpha22', alpha22)  # Add y to outputs
    
    
    dae.add_y('y_md', car.chassis.md)  # Add md to outputs    
    
    return dae, nu_alg_loop



# def get_dae_TV():
#     dae = ca.DaeBuilder('DT_test')

#     # Define states (with start values as initial guesses if needed)
#     x    = dae.add('x', 'output')      # start=0
#     y    = dae.add('y', 'output')      # start=0
#     u    = dae.add('u')      # start=10
#     v    = dae.add('v')      # start=0
#     yaw  = dae.add('yaw')    # start=0
#     r    = dae.add('r')      # start=0
    
#     # Inputs
#     Fx_FL  = dae.add('Fx_FL', 'input')    # longitudinal force input
#     Fx_FR  = dae.add('Fx_FR', 'input')    # longitudinal force input
#     Fx_RL  = dae.add('Fx_RL', 'input')    # longitudinal force input
#     Fx_RR  = dae.add('Fx_RR', 'input')    # longitudinal force input
#     delta = dae.add('delta', 'input')   # steering angle
#     ax_prev = dae.add('ax_prev', 'input')  # previous ax for continuity
#     ay_prev = dae.add('ay_prev', 'input')  # previous ay for continuity

#     # Constants
#     m   = 700
#     Jz  = 700
#     tf  = 1.653
#     tr  = 1.637
#     # md  = 0.5
#     md = dae.add_p('md')
#     WB  = 3.6
#     a   = WB * (1 - md)
#     b   = WB * md
#     h   = 0.35
#     g   = 9.81
    
#     BB = 0.5

#     MB     = 0.5
    
#     B_f    = 11.8
#     C_f    = 1.8
#     D0_f   = 1.8
#     E_f    = 0.1
#     mu_f   = 1
#     fz0_f  = 2000
#     kdy_f  = -0.0001
     
#     B_r    = 11.8
#     C_r    = 1.8
#     D0_r   = 1.8
#     E_r    = 0.1
#     mu_r   = 1
#     fz0_r  = 2000
#     kdy_r  = -0.0001

#     rho    = 1.225
#     CLA    = 5.25
#     CDA    = 1.20
#     COPx   = 1.77
#     COPz   = 0.38
#     AB     = COPx/WB - CDA/CLA*COPz/WB


    
#     dae.eq(dae.der(yaw), r)  # yaw rate
#     dae.eq(dae.der(x), u * ca.cos(yaw) - v * ca.sin(yaw))
#     dae.eq(dae.der(y), u * ca.sin(yaw) + v * ca.cos(yaw))

#     # Aerodynamics
#     FL   = 0.5 * rho * CLA * u**2
#     FD   = 0.5 * rho * CDA * u**2
#     FL_f = FL * AB
#     FL_r = FL * (1 - AB)

#     # Vertical forces
#     sigmaX = m*h*ax_prev/2/(a+b)
#     # sigmaX = 0
#     sigmaY = m*h*ay_prev
#     # sigmaY = 0
#     Fz11 = (m*g*b/2/(a+b) - sigmaX - sigmaY*MB/tf + FL_f/2)
#     Fz12 = (m*g*b/2/(a+b) - sigmaX + sigmaY*MB/tf + FL_f/2)
#     Fz21 = (m*g*a/2/(a+b) + sigmaX - sigmaY*(1-MB)/tr + FL_r/2)
#     Fz22 = (m*g*a/2/(a+b) + sigmaX + sigmaY*(1-MB)/tr + FL_r/2)
#     Fz11 = ca.fmax(Fz11, 0.1)  # Ensure non-negative vertical forces
#     Fz12 = ca.fmax(Fz12, 0.1)  # Ensure non-negative vertical forces
#     Fz21 = ca.fmax(Fz21, 0.1)  # Ensure non-negative vertical forces
#     Fz22 = ca.fmax(Fz22, 0.1)  # Ensure non-negative vertical forces
    
#     # Longitudinal Forces
#     # Fx11 = Fx_B * BB / 2
#     Fx11 = Fx_FL
#     Fx12 = Fx_FR
#     Fx21 = Fx_RL
#     Fx22 = Fx_RR

#     # Front tires
#     v11 = v + r*a
#     u11 = u - r*tf/2
#     alpha11 = ca.tan(v11 / ca.fmax(u11, 0.1)) - delta
#     D11 = mu_f * Fz11 * (D0_f + (Fz11 - fz0_f) * kdy_f)
#     Fy11 = -D11 * ca.sin(C_f * ca.atan(B_f * alpha11 - E_f * (B_f * alpha11 - ca.atan(B_f * alpha11))))

#     v12 = v + r*a
#     u12 = u + r*tf/2
#     alpha12 = ca.tan(v12 / ca.fmax(u12, 0.1)) - delta
#     D12 = mu_f * Fz12 * (D0_f + (Fz12 - fz0_f) * kdy_f)
#     Fy12 = -D12 * ca.sin(C_f * ca.atan(B_f * alpha12 - E_f * (B_f * alpha12 - ca.atan(B_f * alpha12))))

#     # Rear tires
#     v21 = v - r*b
#     u21 = u - r*tr/2
#     alpha21 = ca.tan(v21 / ca.fmax(u21, 0.1))
#     D21 = mu_r * Fz21 * (D0_r + (Fz21 - fz0_r) * kdy_r)
#     Fy21 = -D21 * ca.sin(C_r * ca.atan(B_r * alpha21 - E_r * (B_r * alpha21 - ca.atan(B_r * alpha21))))

#     v22 = v - r*b
#     u22 = u + r*tr/2
#     alpha22 = ca.tan(v22 / ca.fmax(u22, 0.1))
#     D22 = mu_r * Fz22 * (D0_r + (Fz22 - fz0_r) * kdy_r)
#     Fy22 = -D22 * ca.sin(C_r * ca.atan(B_r * alpha22 - E_r * (B_r * alpha22 - ca.atan(B_r * alpha22))))

#     # Force balance
#     X1 = Fx11*ca.cos(delta) + Fx12*ca.cos(delta) - Fy11*ca.sin(delta) - Fy12*ca.sin(delta)
#     X2 = Fx21 + Fx22
#     Y1 = Fy11*ca.cos(delta) + Fy12*ca.cos(delta) + Fx11*ca.sin(delta) + Fx12*ca.sin(delta)
#     Y2 = Fy21 + Fy22
#     delta_X1 = (Fx12*ca.cos(delta) - Fx11*ca.cos(delta) - Fy12*ca.sin(delta) + Fy11*ca.sin(delta)) / 2
#     delta_X2 = (Fx22 - Fx21) / 2



#     dae.eq(dae.der(u), (X1 + X2 - FD)/m + v * r)
#     dae.eq(dae.der(v), (Y1 + Y2)/m - u * r)
#     dae.eq(dae.der(r), (Y1*a - Y2*b + delta_X1*tf + delta_X2*tr) / Jz)
    
    
    
#     # derived outputs
#     # Derived quantities
#     du = dae.der(u)
#     dv = dae.der(v)
#     # Kinematics
#     ax = du - v * r  # longitudinal acceleration
#     ay = dv + u * r  # lateral acceleration
    
#     # Outputs
    
#     dae.add_y('Fx11', Fx11)  # Add x to outputs
#     dae.add_y('Fx12', Fx12)  # Add y to outputs
#     dae.add_y('Fx21', Fx21)  # Add y to outputs
#     dae.add_y('Fx22', Fx22)  # Add y to outputs
#     dae.add_y('Fy11', Fy11)  # Add y to outputs
#     dae.add_y('Fy12', Fy12)  # Add y to outputs
#     dae.add_y('Fy21', Fy21)  # Add y to outputs
#     dae.add_y('Fy22', Fy22)  # Add y to outputs
#     dae.add_y('Fz11', Fz11)  # Add y to outputs
#     dae.add_y('Fz12', Fz12)  # Add y to outputs
#     dae.add_y('Fz21', Fz21)  # Add y to outputs
#     dae.add_y('Fz22', Fz22)  # Add y to outputs
    
#     dae.add_y('ax', ax)  # Add y to outputs
#     dae.add_y('ay', ay)  # Add y to outputs
    
#     dae.add_y('alpha11', alpha11)  # Add y to outputs
#     dae.add_y('alpha12', alpha12)  # Add y to outputs
#     dae.add_y('alpha21', alpha21)  # Add y to outputs
#     dae.add_y('alpha22', alpha22)  # Add y to outputs
    
    
#     dae.add_y('y_md', md)  # Add md to outputs

#     return dae

# def get_dae_driveline():
#     dae = ca.DaeBuilder('DT_test')

#     # Define states (with start values as initial guesses if needed)
#     x    = dae.add('x', 'output')      # start=0
#     y    = dae.add('y', 'output')      # start=0
#     u    = dae.add('u')      # start=10
#     v    = dae.add('v')      # start=0
#     yaw  = dae.add('yaw')    # start=0
#     r    = dae.add('r')      # start=0
#     w_fl = dae.add('w_fl')
#     w_fr = dae.add('w_fr')
#     w_rl = dae.add('w_rl')
#     w_rr = dae.add('w_rr')
#     # Fx11 = dae.add('Fx11')
#     # Fx12 = dae.add('Fx12')
#     # Fx21 = dae.add('Fx21')
#     # Fx22 = dae.add('Fx22')
#     # Fy11 = dae.add('Fy11')
#     # Fy12 = dae.add('Fy12')
#     # Fy21 = dae.add('Fy21')
#     # Fy22 = dae.add('Fy22')

#     # Inputs
#     thr  = dae.add('thr', 'input')    # longitudinal force input
#     brk  = dae.add('brk', 'input')    # longitudinal force input
#     delta = dae.add('delta', 'input')   # steering angle
#     ax_prev = dae.add('ax_prev', 'input')  # previous ax for continuity
#     ay_prev = dae.add('ay_prev', 'input')  # previous ay for continuity

#     # Constants
#     m   = 700
#     Jz  = 700
#     tf  = 1.653
#     tr  = 1.637
#     md  = 0.5
#     # md = dae.add_p('md')
#     WB  = 3.6
#     a   = WB * (1 - md)
#     b   = WB * md
#     h   = 0.35
#     g   = 9.81
    
#     BB = 0.5

#     MB     = 0.5
    
#     rTire_fl = 0.36
#     rTire_fr = 0.36
#     rTire_rl = 0.3968
#     rTire_rr = 0.3968

#     # TODO check correct value
#     Jy_wheel_f = 0.324*10
#     Jy_wheel_r = 0.345*10
    
#     # lambdax_f = 0.01
#     # lambdax_r = 0.01
#     # lambday_f = 0.3
#     # lambday_r = 0.3
#     # lambdax_f = 1
#     # lambdax_r = 1
#     # lambday_f = 1
#     # lambday_r = 1

#     B_f    = 11.8
#     C_f    = 1.8
#     D0_f   = 1.8
#     E_f    = 0.1
#     mu_f   = 1
#     fz0_f  = 2000
#     kdy_f  = -0.0001
     
#     B_r    = 11.8
#     C_r    = 1.8
#     D0_r   = 1.8
#     E_r    = 0.1
#     mu_r   = 1
#     fz0_r  = 2000
#     kdy_r  = -0.0001

#     rho    = 1.225
#     CLA    = 5.25
#     CDA    = 1.20
#     COPx   = 1.77
#     COPz   = 0.38
#     AB     = COPx/WB - CDA/CLA*COPz/WB


#     # differential data
#     ro     = 0.05 # friction outer radius
#     ri     = 0.03 # friction inner radius
#     n      = 4 # number of friction elements
#     mu_c   = 0.5 # friction coefficient
#     theta_ramp = 45*np.pi/180 # ramp angle
#     Y_c    = 2/3*( (ro**3-ri**3) / (ro**2-ri**2) ) * n * mu_c # clutch torque gain
#     r_ramp = 0.05 # ramp pinion radius
#     N_a    = 1/2 / np.tan(theta_ramp) / r_ramp # normal friction force gain
#     C_max_gain = Y_c * N_a # Cmax = c_max_gain * Cm
#     k_smooth = 0.1 # clutch locking regularization
    

#     # gearbox and engine data
#     gear_ratios = [2.846, 2.176, 1.773, 1.444, 1.207, 1.045]
#     rpm_vec = [0, 800, 1600, 2400, 3200, 4000, 4800, 5600, 6400, 7200, 8000, 8800, 9600, 10400]
#     tm_vec =  [0, 197, 272,  342,  405,  459,  505,  551,  574,  557,  534,  501,  449,  380]
#     # tm_vec =  [0, 400, 540,  680,  810,  920,  1010,  1100,  1150,  1160,  1060,  1000,  900,  760]
#     Tm_spline = ca.interpolant('Tm', 'bspline', [rpm_vec], tm_vec)

#     final_ratio = 3.7
    
    
    
    
#     # --- MODEL
    
#     dae.eq(dae.der(yaw), r)  # yaw rate
#     dae.eq(dae.der(x), u * ca.cos(yaw) - v * ca.sin(yaw))
#     dae.eq(dae.der(y), u * ca.sin(yaw) + v * ca.cos(yaw))

#     # Aerodynamics
#     FL   = 0.5 * rho * CLA * u**2
#     FD   = 0.5 * rho * CDA * u**2
#     FL_f = FL * AB
#     FL_r = FL * (1 - AB)

#     # Vertical forces
#     sigmaX = m*h*ax_prev/2/(a+b)
#     # sigmaX = 0
#     sigmaY = m*h*ay_prev
#     # sigmaY = 0
#     Fz11 = (m*g*b/2/(a+b) - sigmaX - sigmaY*MB/tf + FL_f/2)
#     Fz12 = (m*g*b/2/(a+b) - sigmaX + sigmaY*MB/tf + FL_f/2)
#     Fz21 = (m*g*a/2/(a+b) + sigmaX - sigmaY*(1-MB)/tr + FL_r/2)
#     Fz22 = (m*g*a/2/(a+b) + sigmaX + sigmaY*(1-MB)/tr + FL_r/2)
#     Fz11 = ca.fmax(Fz11, 0.1)  # Ensure non-negative vertical forces
#     Fz12 = ca.fmax(Fz12, 0.1)  # Ensure non-negative vertical forces
#     Fz21 = ca.fmax(Fz21, 0.1)  # Ensure non-negative vertical forces
#     Fz22 = ca.fmax(Fz22, 0.1)  # Ensure non-negative vertical forces


#     # Front tires
#     v11 = v + r*a
#     u11 = u - r*tf/2
#     alpha11 = ca.tan(v11 / ca.fmax(u11, 0.1)) - delta
#     u11_l = ca.cos(delta)*u11 + ca.sin(delta)*v11
#     sr11 = (w_fl*rTire_fl-u11_l)/u11_l
#     D11 = mu_f * Fz11 * (D0_f + (Fz11 - fz0_f) * kdy_f)
#     Fy11_ss = -D11 * ca.sin(C_f * ca.atan(B_f * alpha11 - E_f * (B_f * alpha11 - ca.atan(B_f * alpha11))))
#     Fx11_ss =  D11 * ca.sin(C_f * ca.atan(B_f * sr11 - E_f * (B_f * sr11 - ca.atan(B_f * sr11))))

#     v12 = v + r*a
#     u12 = u + r*tf/2
#     alpha12 = ca.tan(v12 / ca.fmax(u12, 0.1)) - delta
#     u12_l = ca.cos(delta)*u12 + ca.sin(delta)*v12
#     sr12 = (w_fr*rTire_fr-u12_l)/u12_l
#     D12 = mu_f * Fz12 * (D0_f + (Fz12 - fz0_f) * kdy_f)
#     Fy12_ss = -D12 * ca.sin(C_f * ca.atan(B_f * alpha12 - E_f * (B_f * alpha12 - ca.atan(B_f * alpha12))))
#     Fx12_ss =  D12 * ca.sin(C_f * ca.atan(B_f * sr12 - E_f * (B_f * sr12 - ca.atan(B_f * sr12))))

#     # Rear tires
#     v21 = v - r*b
#     u21 = u - r*tr/2
#     alpha21 = ca.tan(v21 / ca.fmax(u21, 0.1))
#     sr21 = (w_rl*rTire_rl-u21)/u21
#     D21 = mu_r * Fz21 * (D0_r + (Fz21 - fz0_r) * kdy_r)
#     Fy21_ss = -D21 * ca.sin(C_r * ca.atan(B_r * alpha21 - E_r * (B_r * alpha21 - ca.atan(B_r * alpha21))))
#     Fx21_ss =  D21 * ca.sin(C_r * ca.atan(B_r * sr21 - E_r * (B_r * sr21 - ca.atan(B_r * sr21))))

#     v22 = v - r*b
#     u22 = u + r*tr/2
#     alpha22 = ca.tan(v22 / ca.fmax(u22, 0.1))
#     sr22 = (w_rr*rTire_rr-u22)/u22
#     D22 = mu_r * Fz22 * (D0_r + (Fz22 - fz0_r) * kdy_r)
#     Fy22_ss = -D22 * ca.sin(C_r * ca.atan(B_r * alpha22 - E_r * (B_r * alpha22 - ca.atan(B_r * alpha22))))
#     Fx22_ss =  D22 * ca.sin(C_r * ca.atan(B_r * sr22 - E_r * (B_r * sr22 - ca.atan(B_r * sr22))))

#     # when relaxation disabled
#     Fx11 = Fx11_ss
#     Fx12 = Fx12_ss
#     Fx21 = Fx21_ss
#     Fx22 = Fx22_ss
#     Fy11 = Fy11_ss
#     Fy12 = Fy12_ss
#     Fy21 = Fy21_ss
#     Fy22 = Fy22_ss
    
#     # dae.eq(dae.der(Fx11), (u11_l/lambdax_f)*(Fx11_ss-Fx11))
#     # dae.eq(dae.der(Fx12), (u12_l/lambdax_f)*(Fx12_ss-Fx12))
#     # dae.eq(dae.der(Fx21), (u21  /lambdax_r)*(Fx21_ss-Fx21))
#     # dae.eq(dae.der(Fx22), (u22  /lambdax_r)*(Fx22_ss-Fx22))
    
#     # dae.eq(dae.der(Fy11), (u11_l/lambday_f)*(Fy11_ss-Fy11))
#     # dae.eq(dae.der(Fy12), (u12_l/lambday_f)*(Fy12_ss-Fy12))
#     # dae.eq(dae.der(Fy21), (u21  /lambday_r)*(Fy21_ss-Fy21))
#     # dae.eq(dae.der(Fy22), (u22  /lambday_r)*(Fy22_ss-Fy22))


#     # Force balance
#     X1 = Fx11*ca.cos(delta) + Fx12*ca.cos(delta) - Fy11*ca.sin(delta) - Fy12*ca.sin(delta)
#     X2 = Fx21 + Fx22
#     Y1 = Fy11*ca.cos(delta) + Fy12*ca.cos(delta) + Fx11*ca.sin(delta) + Fx12*ca.sin(delta)
#     Y2 = Fy21 + Fy22
#     delta_X1 = (Fx12*ca.cos(delta) - Fx11*ca.cos(delta) - Fy12*ca.sin(delta) + Fy11*ca.sin(delta)) / 2
#     delta_X2 = (Fx22 - Fx21) / 2



#     dae.eq(dae.der(u), (X1 + X2 - FD)/m + v * r)
#     dae.eq(dae.der(v), (Y1 + Y2)/m - u * r)
#     dae.eq(dae.der(r), (Y1*a - Y2*b + delta_X1*tf + delta_X2*tr) / Jz)


#     # differential kinematics
#     w_c = (w_rl + w_rr) / 2


#     # -- engine dynamics

#     # HARD gearbox
#     # Tm_vec = ca.MX.zeros(6)
#     # for i, gear_ratio in enumerate(gear_ratios):
#     #     _dt_ratio = gear_ratio * final_ratio
#     #     _w_m = w_r * _dt_ratio
#     #     _rpm_m = _w_m * 30 / ca.pi
#     #     _Tm = Tm_spline(_rpm_m)
#     #     Tm_vec[i] = _Tm
#     # # Tm_max = ca.mmax(Tm_vec)
#     # # p = 50
#     # # Tm_max = (ca.sum1(Tm_vec**p))**(1/p)
#     # k = 1
#     # weights = ca.exp(k * Tm_vec)
#     # Tm_max = ca.sum1(Tm_vec * weights) / ca.sum1(weights)

#     # indices = ca.MX(range(6))  # [0,1,2,3,4,5]
#     # is_max = ca.if_else(Tm_vec == Tm_max, 1, 0)
#     # gear = ca.mtimes(indices.T,is_max) + 1 # python indexing
#     # gear_ratio = ca.mtimes(ca.DM(gear_ratios).T, is_max)
    
    
#     # dt_ratio = gear_ratio * final_ratio
#     # w_m = w_r * dt_ratio
#     # rpm_m = w_m * 30 / ca.pi
#     # Tm = Tm_spline(rpm_m)



#     # smooth regularization for shift dynamics
#     gear_ratio_vec = ca.MX.zeros(6)
#     Tm_vec = ca.MX.zeros(6)
#     gear_vec = ca.MX.zeros(6)
#     for i, gear_ratio in enumerate(gear_ratios):
#         gear_ratio_vec[i] = gear_ratio
#         _dt_ratio = gear_ratio_vec[i] * final_ratio
#         _w_m = w_c * _dt_ratio
#         _rpm_m = _w_m * 30 / ca.pi
#         Tm_vec[i] = Tm_spline(_rpm_m)
#         gear_vec[i] = i+1
#     k = 1
#     weights = ca.exp(k * Tm_vec)
#     # Tm_max = ca.sum1(Tm_vec * weights) / ca.sum1(weights)
#     Tm_max = ca.mmax(Tm_vec)
#     gear = ca.sum1(gear_vec * weights) / ca.sum1(weights)
#     gear_ratio = ca.sum1(gear_ratio_vec * weights) / ca.sum1(weights)
    
#     dt_ratio = gear_ratio * final_ratio
#     w_m = w_c * dt_ratio
#     rpm_m = w_m * 30 / ca.pi
#     Tm = Tm_spline(rpm_m)


#     Tm = Tm_max*thr
#     Td = Tm * dt_ratio
    
#     Pm = Tm * w_m


#     # differential torque distribution
#     C_max = C_max_gain * Td
#     C_bias = C_max * ca.tanh(k_smooth * (w_rl - w_rr)) # smooth bias
#     Tw_L = Td/2 - C_bias/2
#     Tw_R = Td/2 + C_bias/2


#     Tw_B = brk * -12000
#     Tw11 = Tw_B * BB / 2 * ca.sign(w_fl)
#     Tw12 = Tw_B * BB / 2 * ca.sign(w_fr)
#     Tw21 = Tw_L /2  + Tw_B * (1-BB) / 2 * ca.sign(w_rl)
#     Tw22 = Tw_R /2  + Tw_B * (1-BB) / 2 * ca.sign(w_rr)



#     dae.eq(dae.der(w_fl), (Tw11 - rTire_fl*Fx11) / Jy_wheel_f)
#     dae.eq(dae.der(w_fr), (Tw12 - rTire_fr*Fx12) / Jy_wheel_f)
#     dae.eq(dae.der(w_rl), (Tw21 - rTire_rl*Fx21) / Jy_wheel_r)
#     dae.eq(dae.der(w_rr), (Tw22 - rTire_rr*Fx22) / Jy_wheel_r)


#     # derived outputs
#     # Derived quantities
#     du = dae.der(u)
#     dv = dae.der(v)
#     # Kinematics
#     ax = du - v * r  # longitudinal acceleration
#     ay = dv + u * r  # lateral acceleration
    
#     # Outputs
    
#     dae.add_y('y_Fx11', Fx11)  # Add x to outputs
#     dae.add_y('y_Fx12', Fx12)  # Add y to outputs
#     dae.add_y('y_Fx21', Fx21)  # Add y to outputs
#     dae.add_y('y_Fx22', Fx22)  # Add y to outputs
#     dae.add_y('y_Fy11', Fy11)  # Add y to outputs
#     dae.add_y('y_Fy12', Fy12)  # Add y to outputs
#     dae.add_y('y_Fy21', Fy21)  # Add y to outputs
#     dae.add_y('y_Fy22', Fy22)  # Add y to outputs
#     dae.add_y('y_Fz11', Fz11)  # Add y to outputs
#     dae.add_y('y_Fz12', Fz12)  # Add y to outputs
#     dae.add_y('y_Fz21', Fz21)  # Add y to outputs
#     dae.add_y('y_Fz22', Fz22)  # Add y to outputs
    
#     dae.add_y('ax', ax)  # Add y to outputs
#     dae.add_y('ay', ay)  # Add y to outputs
    
#     dae.add_y('alpha11', alpha11)  # Add y to outputs
#     dae.add_y('alpha12', alpha12)  # Add y to outputs
#     dae.add_y('alpha21', alpha21)  # Add y to outputs
#     dae.add_y('alpha22', alpha22)  # Add y to outputs

#     dae.add_y('sr11',sr11)
#     dae.add_y('sr12',sr12)
#     dae.add_y('sr21',sr21)
#     dae.add_y('sr22',sr22)

#     dae.add_y('y_Fx11_ss', Fx11_ss)  # Add x to outputs
#     dae.add_y('y_Fx12_ss', Fx12_ss)  # Add y to outputs
#     dae.add_y('y_Fx21_ss', Fx21_ss)  # Add y to outputs
#     dae.add_y('y_Fx22_ss', Fx22_ss)  # Add y to outputs
#     dae.add_y('y_Fy11_ss', Fy11_ss)  # Add y to outputs
#     dae.add_y('y_Fy12_ss', Fy12_ss)  # Add y to outputs
#     dae.add_y('y_Fy21_ss', Fy21_ss)  # Add y to outputs
#     dae.add_y('y_Fy22_ss', Fy22_ss)  # Add y to outputs

#     dae.add_y('Tm', Tm)
#     dae.add_y('Tm_max', Tm_max)
#     dae.add_y('rpm_m', rpm_m)
#     dae.add_y('gear_int', gear)
#     dae.add_y('Pm', Pm)
    
#     # differential
#     dae.add_y('C_bias', C_bias)
#     dae.add_y('C_max', C_max)
#     dae.add_y('Tw_L', Tw_L)
#     dae.add_y('Tw_R', Tw_R)
#     dae.add_y('Td', Td)

#     dae.add_y('y_md', md)  # Add md to outputs

#     return dae
