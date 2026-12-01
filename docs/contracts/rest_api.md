# Contract: REST / WebSocket API (backend ↔ web frontend)

Backend: FastAPI at `http://localhost:8000`, all routes under `/api`. JSON bodies, snake_case.
Frontend dev server (Vite, port 5173) proxies `/api` (including WebSocket) to the backend.
Errors: HTTP status + `{"detail": "..."}`.

## System
- `GET /api/health` → `{"status":"ok","version":"0.1.0","solver":"real"|"mock"}`
- `GET /api/system` → `{"cpu_count":4,"memory_total_bytes":..,"memory_available_bytes":..}`

## Geometries
Geometry object:
```json
{"id":"g_ab12","name":"sphere r=1m","source":"generated"|"uploaded","created_at":"ISO8601",
 "n_vertices":1234,"n_triangles":2464,"n_edges":3696,"closed":true,
 "bbox_min":[-1,-1,-1],"bbox_max":[1,1,1],"max_edge_m":0.1,"mean_edge_m":0.08,
 "params":{...}}
```
- `GET /api/geometries` → `[Geometry]`
- `POST /api/geometries/upload` (multipart: `file`, optional `scale`, `name`) → `Geometry`
  Accepts .msh / .stl / .obj surface meshes and .step / .stp CAD surfaces or solids. For STEP, supply a positive `edge_length_m` form field. File units are converted to meters automatically (scale = 1). Jobs use the generated triangle mesh.
- `POST /api/geometries/generate`
  ```json
  {"shape":"sphere|plate|cube|cylinder|ogive|double_ogive|almond|cone_sphere",
   "params":{"radius":1.0},           // shape-specific, meters, see GET /api/geometries/shapes
   "mesh":{"edge_length_m":0.1} | {"frequency_hz":3e8,"elements_per_wavelength":10},
   "name":"optional"}
  ```
  → `Geometry`
- `GET /api/geometries/shapes` → `[{"shape":"sphere","label":"Küre","params":[{"name":"radius","label":"Yarıçap","unit":"m","default":1.0,"min":0}]}...]`
- `GET /api/geometries/{id}` → `Geometry`
- `GET /api/geometries/{id}/mesh` → `{"vertices":[x0,y0,z0,x1,...],"triangles":[i0,j0,k0,...]}`
  (flat arrays; float32-precision is fine). For large meshes the backend may also serve
  `GET /api/geometries/{id}/mesh.bin` (little-endian: u32 Nv, u32 Nt, f32[3Nv], u32[3Nt]).
- `GET /api/geometries/{id}/estimate?frequency_hz=3e8` →
  `{"wavelength_m":1.0,"max_edge_wavelengths":0.1,"n_unknowns":3696,"recommended_method":"mom",
    "estimated_memory_bytes":..,"mesh_ok":true,"warnings":["..."]}`
- `DELETE /api/geometries/{id}`

## Jobs
Job object:
```json
{"id":"j_cd34","geometry_id":"g_ab12","name":"...","status":"queued|running|completed|failed|cancelled",
 "created_at":"..","started_at":"..","finished_at":"..","config":{...job.json without mesh...},
 "progress":{"stage":"solve","fraction":0.3,"stage_fraction":0.25,"excitation":3,"n_excitations":362,
             "iteration":17,"residual":2e-3},
 "mesh_info":{...last "mesh" event...},"setup_info":{...last "setup" event...},
 "error":null,"summary":{"seconds":12.3,"peak_memory_bytes":..}}
```
- `progress.fraction` is the **overall** job progress in [0,1] (monotone non-decreasing:
  fill 0–0.10, precondition –0.15, solve –0.95 by completed excitations, farfield –0.98, write –1.0);
  `progress.stage_fraction` is progress within the current stage. `progress.stage` is a solver stage
  or `"queued"` / `"done"`.
- `POST /api/jobs` body `{"geometry_id":"g_ab12","name":"opt","config":{...}}` → `Job`
  (`config` = job.json from docs/contracts/solver_cli.md minus `mesh`; missing fields get defaults)
- `GET /api/jobs` → `[Job]` (newest first)
- `GET /api/jobs/{id}` → `Job`
- `DELETE /api/jobs/{id}` → cancels if running, deletes otherwise
- `WS /api/jobs/{id}/events` → server pushes every solver event (solver_cli.md format) plus
  `{"event":"status","status":"running"}` changes. On connect, the backend first replays the
  events so far, then streams live ones.

## Results (job must be completed)
- `GET /api/jobs/{id}/results/rcs?tx=theta&rx=theta&excitation_phi_deg=0` →
  monostatic:
  ```json
  {"mode":"monostatic","frequency_hz":3e8,"tx":"theta","rx":"theta",
   "theta_deg":[...],"phi_deg":[...],"sigma_m2":[...],"sigma_dbsm":[...]}
  ```
  bistatic (adds `incidence_index` query param, default 0):
  ```json
  {"mode":"bistatic","incidence":{"theta_deg":0,"phi_deg":0},"tx":"theta","rx":"theta",
   "theta_deg":[...obs...],"phi_deg":[...obs...],"sigma_m2":[...],"sigma_dbsm":[...]}
  ```
- `GET /api/jobs/{id}/results/rcs/all` → all polarization combinations in one response:
  `{"mode":..,"theta_deg":[..],"phi_deg":[..],"series":{"theta_theta":{"sigma_dbsm":[..]},...}}`
  Series keys are `<rx>_<tx>` (σ_pq, p = receive, q = transmit), e.g. `phi_theta` = θ-transmit, φ-receive.
- `GET /api/jobs/{id}/results/currents?excitation=0` →
  `{"excitation":0,"available":[0],"magnitude":[|J| per triangle],"min":..,"max":..,
    "real":[3*Nt] (optional, only if ?vectors=true),"imag":[3*Nt]}`
- `GET /api/jobs/{id}/results/convergence` →
  `{"excitations":[{"index":0,"theta_deg":..,"phi_deg":..,"polarization":"theta",
     "iterations":24,"residuals":[...]}]}`
- `GET /api/jobs/{id}/results/download` → the HDF5 file

## Analytic reference
- `GET /api/reference/mie?radius_m=1&frequency_hz=3e8&mode=monostatic` →
  `{"sigma_m2":..,"sigma_dbsm":..}`
- `GET /api/reference/mie?radius_m=1&frequency_hz=3e8&mode=bistatic&phi_deg=0&theta_start=0&theta_stop=180&theta_step=1`
  → `{"theta_deg":[..],"sigma_theta_theta_dbsm":[..],"sigma_phi_phi_dbsm":[..]}`
  (incidence from θi = 0 per CONVENTIONS.md; bistatic angle measured as observation θ)
- `GET /api/reference/mie/sweep?radius_m=1&f_start=1e7&f_stop=1e9&n=400` →
  `{"frequency_hz":[..],"ka":[..],"sigma_dbsm":[..]}` (monostatic vs frequency)
