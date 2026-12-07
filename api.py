import os
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from visualisation import load_trained_model, predict_flow_grid, get_flow_json

app = FastAPI(
    title="2D PINN Navier-Stokes CFD API",
    description="Real-time inference API serving 2D Steady Navier-Stokes Fluid Flow Around Obstacle (PINN)",
    version="1.0.0",
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
SHAPES = ["circle", "rectangle"]
MODELS = {}
for shape_name in SHAPES:
    try:
        MODELS[shape_name] = load_trained_model(shape_name)
    except FileNotFoundError as exc:
        print(f"Warning: {exc}")

@app.get("/")
def frontend():
    #Serves the interactive web UI if modelWeb.html exists, otherwise returns API status.
    if os.path.exists("modelWeb.html"):
        return FileResponse("modelWeb.html")
    return {"status": "online", "message": "PINN CFD API is running."}

@app.get("/styles.css")
def styles():
    return FileResponse("styles.css", media_type="text/css")

@app.get("/api/flow")
def get_fluid_flow(
    shape: str = Query("circle", description="Obstacle shape: 'circle' or 'rectangle'"),
    nx: int = Query(160, ge=40, le=320, description="Horizontal grid resolution"),
    ny: int = Query(80, ge=20, le=160, description="Vertical grid resolution")):
    #Evaluates the PINN across an (nx,ny) spatial grid and returns u, v, p, speed, and obstacle JSON.
    if shape not in MODELS:
        raise HTTPException(status_code=404, detail=f"Shape '{shape}' not loaded.")
    grid_data = predict_flow_grid(MODELS[shape], shape=shape, nx=nx, ny=ny)
    return get_flow_json(grid_data, shape=shape)