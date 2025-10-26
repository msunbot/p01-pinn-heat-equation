import deepxde as deepxde
import numpy as np

# 1. Define the PDE (heat equation) 
def pde(x,y):
    """
    x: input (position, time)
    y: output (temperature)
    This function defines the heat equation
    """
    dy_t = dde.grad.jacobian(y, x, i=0, j=1) # derivative of u against t
    dy_xx = dde.grad.hessian(y, x, i=0, j=0) # 2nd derivative of u against x 
    return dy_t - dy_xx # Should equal 0 if physics is satisfied 

# 2. Define the domain (space x time)
geom = dde.geometry.Interval(-1, 1) # Space: -1 to 1
timedomain = dde.geometry.TimeDomain(0, 1) # Time: 0 to 1
geotime = dde.geometry.GeometryXTime(geom, timedomain)

# 3. Define boundary and initial conditions
def boundary_l(x, on_boundary):
    return on_boundary and np.isclose(x[0], -1)

def boundary_r(x, on_boundary): 
    return on_boundary and np.isclose(x[0], 1)

bc_l = dde.icbc.DirichletBC(geomtime, lambda x: 0, boundary_l)
bc_r = dde.icbc.DirichletBC(geomtime, lambda x: 0, boundary_r)

# Initial condition: u(x, 0) = sin(pi*x)
ic = dde.icbc.IC(geomtime, lambda x: np.sin(np.pi * x[:, 0:1]), lambda _, on_initial: on_initial)

# Create the problem
data = dde.data.TimePDE(
    geomtime,
    pde,
    [bc_l, bc_r, ic],
    num_domain=2540,
    num_boundary=80,
    num_initial=160,
)

# 5. Define neural network architecture
net = dde.nn.FNN([2] + [32] * 3 + [1], "tanh", "Glorot normal")

# 6. Create model and train 
model = dde.Model(data, net)
model.compile("adam", lr=1e-3)
losshistory, train_state = model.train(iterations=10000)

# 7. Visualize results
dde.saveplot(losshistory, train_state, issave=True, isplot=True)


