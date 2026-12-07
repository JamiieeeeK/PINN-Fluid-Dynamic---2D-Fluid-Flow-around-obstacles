import torch
import numpy as np

import os
os.environ["DDE_BACKEND"] = "pytorch"  #set backend to pytorch
import deepxde as dde
#change to 6.0, 4.0, add obstacles 
eventBox = dde.geometry.Rectangle([0.0, 0.0], [8.0, 4.0])  # [xMin, yMin], [xMax, yMax] 8*4 rectangle box where fluid enter

obstacle = "rectangle"
if obstacle == "circle":
    block = dde.geometry.Disk([3.0, 2.0], 0.5)  # 0.5 radius at (2,2)
elif obstacle == "rectangle":
    block = dde.geometry.Rectangle([2.0,1.5], [4.0, 2.5])
geom = dde.geometry.CSGDifference(eventBox, block)


def ResidualLoss(x :torch.Tensor, y : torch.Tensor) -> list[torch.Tensor]: #for training how fluid behave inside the box
    # x-input: [x_coord, y_coord] x N points ; y-output: [u_x, v_y, pressure]
    nu = 0.02 #Kinematic viscosity of fluid    
    u = y[:, 0:1]  #velocity along x
    v = y[:, 1:2]
    p = y[:, 2:3]  #the pressure at xy

    #1st partial derivatives
    du_dx = dde.grad.jacobian(y, x, i = 0, j = 0)  # y[i] = u, x[0] = x
    du_dy = dde.grad.jacobian(y, x, i = 0, j = 1)
    dv_dx = dde.grad.jacobian(y, x, i = 1, j = 0)
    dv_dy = dde.grad.jacobian(y, x, i = 1, j = 1)

    dp_dx = dde.grad.jacobian(y, x, i = 2, j = 0)
    dp_dy = dde.grad.jacobian(y, x, i = 2, j = 1)

    #2nd partial derivatives
    du_dxx = dde.grad.hessian(y, x, component = 0, i = 0, j = 0)
    du_dyy = dde.grad.hessian(y, x, component = 0, i = 1, j = 1)
    dv_dxx = dde.grad.hessian(y, x, component = 1, i = 0, j = 0)
    dv_dyy = dde.grad.hessian(y, x, component = 1, i = 1, j = 1)


    #1: Continuity Equation - Incompressible Mass / Mass Conservation
    # upside-down triangle . u = 0
    continuityLoss = du_dx + dv_dy  #keep density constant

    
    #2: Navier-Strokes Momentum Equations - Momentum Conservation
    #Momentum Residual = Convection + Pressure Gradient - Viscous Diffusion = 0
    xMomentum = u*du_dx + v*du_dy + dp_dx - nu*(du_dxx + du_dyy)
    yMomentum = u*dv_dx + v*dv_dy + dp_dy - nu*(dv_dxx + dv_dyy)


    return [continuityLoss, xMomentum, yMomentum]

#Boundary Conditions, Neural Network, Training loop

def boundary_in(x : np.ndarray, on_boundary : bool) -> bool: #check if the x coordinate is close to 0.0
    return on_boundary and np.isclose(x[0], 0.0) 

def boundary_out(x : np.ndarray, on_boundary : bool) -> bool:
    return on_boundary and np.isclose(x[0], 8.0)

def boundary_wall_obs(x : np.ndarray, on_boundary : bool) -> bool: #any point on a boundary but not in or out
    return on_boundary and not(boundary_in(x, on_boundary) or boundary_out(x, on_boundary))

# fluid enters from the left with u = 1, v = 0
bc_inlet_u = dde.icbc.DirichletBC(geom, lambda x: 0.35 * x[:, 1:2]*(4.0-x[:, 1:2]), boundary_in, component = 0)
bc_inlet_v = dde.icbc.DirichletBC(geom, lambda x: 0.0, boundary_in, component = 1)

# let fluid to leave on the right with no air pressure
bc_outlet_p = dde.icbc.DirichletBC(geom, lambda x: 0.0, boundary_out, component = 2)

# no-slip condition on solid wall and obstacle with u = 0, v = 0
bc_solid_u = dde.icbc.DirichletBC(geom, lambda x: 0.0, boundary_wall_obs, component = 0)
bc_solid_v = dde.icbc.DirichletBC(geom, lambda x: 0.0, boundary_wall_obs, component = 1)

bcs = [bc_inlet_u, bc_inlet_v, bc_outlet_p, bc_solid_u, bc_solid_v]



def build_model() -> dde.Model:
    data = dde.data.PDE(geom, ResidualLoss, bcs, num_domain=5000, num_boundary=1200, num_test=1000) #create training dataset
    neural_network = dde.nn.FNN([2] + [50]*4 + [3], "tanh", "Glorot normal")

    model = dde.Model(data, neural_network)
    return model


if __name__ == "__main__":
    model = build_model()

    print("Training with Adam:")
    model.compile("adam", lr=1e-3) #training with adam
    losshistory, train_state = model.train(iterations=10000, display_every=1000)

    print("Fine-tuning with L-BFGS")
    model.compile("L-BFGS")
    losshistory, train_state = model.train(display_every=500)

    os.makedirs("saved_model", exist_ok=True)
    save_path = model.save("saved_model/pinn_rectangle")
    print(f"Model successfully saved to: {save_path}")




