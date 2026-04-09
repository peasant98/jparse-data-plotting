# jparse-data-plotting

Standalone plotting scripts for J-PARSE experiment data. No ROS installation
required — `data_plotter_standalone.py` reads ROS1 `.bag` files via `rosbags`,
and `hdf5_plotter.py` reads `.hdf5` experiment files via `h5py`.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick start — bag plotter

A small set of xArm sim bags is included under `samples/xarm_sim_v2/`
(JParse, DLS λ=0.06, and Pseudo-Inverse, for two trajectories).

```bash
python3 data_plotter_standalone.py \
    --robot_type xarm_sim_v2 \
    --bag_directory ./samples/xarm_sim_v2 \
    --methods JParse JacobianDampedLeastSquares_0_06 JacobianPseudoInverse \
    --trajectories ellipse_keypoints \
    --save_figures
```

Swap `ellipse_keypoints` for `line_extended_keypoints` to see the other
trajectory. Drop `--save_figures` to just view the plots.

### Useful flags

| Flag | Meaning |
|---|---|
| `--methods M1 M2 ...` | Override which methods to plot |
| `--trajectories T1 T2 ...` | Override which trajectories to plot |
| `--xstart`, `--xlim` | Crop the time axis |
| `--max_pos_error`, `--max_orient_error` | Cap the error y-axes |
| `--singularity_threshold 0.005` | Shade near-singular regions |
| `--use_inverse_cond` | Use inverse condition number instead of manipulability |
| `--joints 2 6` | Plot only specific joints (1-indexed) |
| `--yellow_region 19 39 59 79` | Yellow shading over given (start, end) intervals |

Run `python3 data_plotter_standalone.py --help` for the full list.

## HDF5 plotter

`hdf5_plotter.py` plots EE pose, manipulability, and inverse condition number
from arm_learning HDF5 files. **No sample HDF5 is included** (the smallest
files are >200 MB, over GitHub's per-file limit) — point it at your own:

```bash
python3 hdf5_plotter.py path/to/experiment.hdf5
python3 hdf5_plotter.py file1.hdf5 file2.hdf5            # compare methods
python3 hdf5_plotter.py file.hdf5 --gen3                 # Kinova Gen3 schema
python3 hdf5_plotter.py file.hdf5 --xlim 60 --save out   # crop and save
```

Expected HDF5 schema (xarm-style):

- Datasets: `pose` (N×7 xyz+quat), `manipulability`, `inverse_condition_number`,
  `joint_angles`, `joint_velocities`
- Attributes: `fps`, `num_frames`, `control_method`

## Repo layout

```
.
├── data_plotter_standalone.py   # bag plotter (rosbags-based, no ROS needed)
├── hdf5_plotter.py              # HDF5 experiment plotter
├── requirements.txt
└── samples/
    └── xarm_sim_v2/             # 6 sample bags (~70 MB total)
```
