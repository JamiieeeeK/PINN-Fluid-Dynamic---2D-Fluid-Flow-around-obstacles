import os
os.environ["DDE_BACKEND"] = "pytorch"

import torch
import glob
import numpy as np
import deepxde as dde
import matplotlib.pyplot as plt


def load_trained_model(shape: str = "circle") -> dde.nn.FNN:
    net = dde.nn.FNN([2] + [50]*4 + [3], "tanh", "Glorot normal")
    #model.compile("adam", lr=1e-03)

    checkpoints = glob.glob(f"saved_model/pinn_{shape}-*.pt")
    if not checkpoints:
        raise FileNotFoundError("No saved model found in 'saved_model/'.")

    latest_checkpoint = max(checkpoints, key=os.path.getctime)
    #model.restore(latest_checkpoint)

    checkpoint = torch.load(latest_checkpoint, map_location="cpu", weights_only=False)
    net.load_state_dict(checkpoint["model_state_dict"])
    net.eval()
    print(f"Loaded weights from: {latest_checkpoint}")
    return net

def predict_flow_grid(model: dde.nn.FNN, shape: str = "circle", nx: int = 160, ny : int = 80) -> dict:
    x = np.linspace(0.0, 8.0, nx)
    y = np.linspace(0.0, 4.0, ny)
    X, Y = np.meshgrid(x, y)
    xy_points = np.column_stack([X.ravel(), Y.ravel()])

    with torch.no_grad():
        xy_tensor = torch.tensor(xy_points, dtype=torch.float32)
        predictions = model(xy_tensor).cpu().numpy()

    u = predictions[:, 0].reshape(ny, nx)
    v = predictions[:, 1].reshape(ny, nx)
    p = predictions[:, 2].reshape(ny, nx)

    if shape == "circle":
        inside_obstacle = (X - 3.0)**2 + (Y - 2.0)**2 < 0.5**2
    elif shape == "rectangle":
        inside_obstacle = (X >= 2.0) & (X <= 4.0) & (Y >= 1.5) & (Y <= 2.5)
    u[inside_obstacle] = np.nan
    v[inside_obstacle] = np.nan
    p[inside_obstacle] = np.nan

    speed = np.sqrt(u**2 + v**2)

    return {"x": x, "y": y, "X": X, "Y": Y, "u": u, "v": v, "p": p, "speed": speed } #Faster lookup, clear readability


def get_flow_json(grid_data: dict, shape: str | None = None) -> dict:
    def clean_array(arr: np.ndarray) -> list:
        return np.where(np.isnan(arr), None, np.round(arr, 4)).tolist()

    if shape == "circle":
        obs_meta = {"type": "circle", "x": 3.0, "y": 2.0, "r": 0.5}
    elif shape == "rectangle":
        obs_meta = {"type": "rectangle", "x": 2.0, "y": 1.5, "width": 2.0, "height": 1.0}
    return {"x": np.round(grid_data["x"], 4).tolist(), 
            "y": np.round(grid_data["y"], 4).tolist(), 
            "u": clean_array(grid_data["u"]), 
            "v": clean_array(grid_data["v"]), 
            "p": clean_array(grid_data["p"]), 
            "speed": clean_array(grid_data["speed"]),
            "obstacle": obs_meta}


def plot_local_preview(grid_data: dict) -> None:
    active_shape = grid_data.get("shape", "circle")
    fig, ax = plt.subplots(figsize=(10,5))

    contour = ax.contourf(
        grid_data["X"], grid_data["Y"], grid_data["speed"], 
        levels=50, cmap="jet"
    )
    fig.colorbar(contour, ax=ax, label="Velocity Magnitude (m/s)")

    u_plot = np.nan_to_num(grid_data["u"], nan=0.0)
    v_plot = np.nan_to_num(grid_data["v"], nan=0.0)
    ax.streamplot(
        grid_data["x"], grid_data["y"], u_plot, v_plot,
        color="white", linewidth=0.8, density=1.5
    )

    if active_shape == "circle":
        patch = plt.Circle((3.0, 2.0), 0.5, color="#1e293b", zorder=10)
    elif active_shape == "rectangle":
        patch = plt.Rectangle((2.0, 1.5), 2.0, 1.0, color="#1e293b", zorder=10)
    ax.add_patch(patch)

    ax.set_title("2D Steady Navier-Stokes Fluid Flow Around Obstacle (PINN)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    shape = "circle"
    trained_model = load_trained_model(shape)
    flow_grid = predict_flow_grid(trained_model, shape)
    plot_local_preview(flow_grid)