What I learnt and my ReadMe
## Assumption:
1. Continuum Assumption: Fluid are entering the system in a continuous, smooth stream, and there are no gap in between.
2. Incompressible flow: The density in the system remains constant, meaning volume flow rates are conserved.
3. Steady Flow Stream: Fixed flow pattern into the event box, so no time dependency
4. No External Body Force: So to focus on the interaction with the obstacle
5. Conservation Laws: Mass, Momentum, and Energy are conserved in the system
* no slip boundary condition: flyid molecules stick directly to solid surfaces rather than sliding over them

## Code Explanation:
* Event box is the box where the fluid enter and leave to demonstrate
* obstacle circle of 0.5 unit radius, is placed at (2,2) and removed from the event box to indicate fluid cannot flow through

* Within ResidualLoss
1. Continuity Equation $$\frac{\partial u}{\partial x} + \frac{\partial v}{\partial y} = 0$$
Enforces the Conversation of Mass, guarantees the fluid is incompressible, the density stays the same
2. Navier-Strokes Momentum Equations (F=ma for Fluid) $$X-Momentum: u\frac{\partial u}{\partial x} + v\frac{\partial u}{\partial y} + \frac{\partial p}{\partial x} - v(\frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial y^2}) = 0$$ $$Y-Momentum: u\frac{\partial v}{\partial x} + v\frac{\partial v}{\partial y} + \frac{\partial p}{\partial y} - v(\frac{\partial^2 v}{\partial x^2} + \frac{\partial^2 v}{\partial y^2}) = 0$$
    Enforces the Conversationof Momentum in x and y directions. 
    * It is a simplified version of the equation: no time-dependence, density, and external forces parameters taken into account. As there are no change in flow pattern; density of the fluid is normalised to 1 for simplication; no external forces as we just want to model how fluid flow around obstacle in a fixed environment.

* Within Model
1. Training dataset is build with dde.data.PDE():
    ResidualLoss and boundary conditions are passed to set constraints.
    num_domain is set to check the residual loss, num_boundary is for boundary conditions, and num_test is to varify the network
2. NeuralNetwork: [2, 50, 50, 50, 50, 3]
    Gives 2 input coordinate (x,y), 4 hiiden layers of 50 neurons, and 3 output predictions [u,v,p]
3. tanh and glorot normal
* tanh is chosen over ReLU it is smooth and infinitely differentiable everywhere on the curve, ensuring non-zero second derivatives for Navier-Stoke terms. ReLU has a sharp corner at 0 and is completely flat at negatives, which breaks the second-order calculations.
* Glorot normal is used to control and generate the initial weight of the hidden layers, using Normal distribution with mean of 0 and a variance scaled to each layer's input/output size, preventing gradients from vanishing or exploding during training with tanh activations.

#### Couette Flow
* basically, fluids are within parallel plate, and if one of them are moving, the fluid particles that near it gain velocity as well, and so they move faster than the particle that near the other plate
* no-slip cause fluid molecues to gain velocity from the moving plate, fluid layer affect and drags the layer beneath it through viscous shear stress
