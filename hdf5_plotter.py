#!/usr/bin/env python3
"""
Standalone HDF5 plotter for arm_learning experiment files.
Plots end-effector pose (x/y/z) and manipulability over time.

Usage:
    python3 hdf5_plotter.py <file.hdf5>
    python3 hdf5_plotter.py <file.hdf5> --use_inverse_cond
    python3 hdf5_plotter.py <file1.hdf5> <file2.hdf5>  (compare multiple)
"""

import argparse
import os
import sys

import h5py
import numpy as np
import matplotlib.pyplot as plt

# ── Style (matches data_plotter_standalone.py) ───────────────────────────────
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Roboto', 'Roboto Condensed', 'DejaVu Sans', 'sans-serif'],
    'font.size': 18,
    'font.weight': 'light',
    'mathtext.fontset': 'dejavusans',
    'axes.labelsize': 22,
    'axes.titlesize': 22,
    'axes.linewidth': 1.2,
    'xtick.labelsize': 22,
    'ytick.labelsize': 18,
    'xtick.major.width': 1.0,
    'ytick.major.width': 1.0,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'lines.linewidth': 4.0,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'grid.alpha': 0.35,
    'grid.linewidth': 0.5,
    'grid.linestyle': '--',
})

# Color palette (matches main plotter)
_COLORS = {
    'jparse':       '#6A1B9A',
    'pinv':         '#E57373',
    'dls':          '#E69F00',
    'adls':         '#AD1457',
    'safety':       '#00838F',
    'proj':         '#FF9800',
    'target_x':     '#D32F2F',
    'target_y':     '#1565C0',
    'target_z':     '#2E7D32',
}

CONTROL_METHOD_STYLE = {
    'jparse':         (_COLORS['jparse'],  '-',  'J-PARSE'),
    'cartesian':      ('#C2185B',          '--', 'Default Controller (failed)'),
    'pinv':           (_COLORS['pinv'],    '--', 'Pseudo-Inverse'),
    'pseudoinverse':  (_COLORS['pinv'],    '--', 'Pseudo-Inverse'),
    'dls':            (_COLORS['dls'],     '--', 'DLS'),
    'adls':           (_COLORS['adls'],    '-',  'ADLS'),
    'safety':         (_COLORS['safety'],  '--', 'Jacobian Safety'),
    'projection':     (_COLORS['proj'],    '--', 'Jacobian Projection'),
}


def _format_ax(ax):
    ax.grid(True, linestyle='--', alpha=0.4, linewidth=0.6)
    ax.tick_params(axis='x', which='major', labelsize=22, width=1.0)
    ax.tick_params(axis='y', which='major', labelsize=18, width=1.0)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight('bold')
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)


def load_hdf5(path):
    """Load relevant fields from an HDF5 experiment file."""
    with h5py.File(path, 'r') as f:
        attrs = dict(f.attrs)
        fps = float(attrs.get('fps', 30))
        n = int(attrs.get('num_frames', f['pose'].shape[0]))
        method = str(attrs.get('control_method', 'unknown'))

        data = {
            'pose': f['pose'][:],                          # (N, 7) xyz + quat
            'manipulability': f['manipulability'][:],
            'inverse_condition_number': f['inverse_condition_number'][:],
            'joint_angles': f['joint_angles'][:],
            'joint_velocities': f['joint_velocities'][:],
            'time': np.arange(n) / fps,
            'method': method,
            'attrs': attrs,
        }
    return data


def render_robot_at_joints(urdf_path, joint_angles, resolution=(400, 400)):
    """Render the robot at a joint configuration and return an RGB array.
    Uses a FIXED camera pose (isometric workspace view) so all frames look alike.
    Returns None on failure."""
    try:
        import yourdfpy
        import trimesh
        from PIL import Image
        import io
    except ImportError:
        return None

    # Cache loaded URDF for speed
    if not hasattr(render_robot_at_joints, '_cache'):
        render_robot_at_joints._cache = {}
    if urdf_path not in render_robot_at_joints._cache:
        try:
            robot = yourdfpy.URDF.load(urdf_path)
        except Exception as e:
            print(f"[WARN] Failed to load URDF {urdf_path}: {e}")
            return None
        render_robot_at_joints._cache[urdf_path] = robot
    robot = render_robot_at_joints._cache[urdf_path]

    # Build joint config dict
    actuated = robot.actuated_joint_names
    cfg = {name: 0.0 for name in actuated}
    for i, name in enumerate(actuated):
        if i < len(joint_angles):
            cfg[name] = float(joint_angles[i])
    try:
        robot.update_cfg(cfg)
        scene = robot.scene

        # Fixed camera: isometric view of the full workspace
        # Center on the mid-workspace of a 7DOF arm (~0.4m up, 0.3m forward)
        center = np.array([0.3, 0.0, 0.4])
        # Angles: yaw 45°, pitch -25°, roll 0 (elevated corner view)
        scene.set_camera(
            angles=(np.deg2rad(70), 0, np.deg2rad(45)),
            distance=2.2,
            center=center,
        )
        png_bytes = scene.save_image(resolution=resolution)
        img = Image.open(io.BytesIO(png_bytes))
        return np.array(img)
    except Exception as e:
        print(f"[WARN] Robot render failed: {e}")
        return None


def load_gen3_hdf5(path):
    """Load a Kinova Gen3 apriltag-tracking HDF5 (different schema from xarm)."""
    with h5py.File(path, 'r') as f:
        attrs = dict(f.attrs)
        timestamps = f['timestamps'][:]
        t = timestamps - timestamps[0]
        n = len(t)
        data = {
            'time': t,
            'ee_pose': f['ee_pose'][:],
            'ee_orientation': f['ee_orientation'][:],
            'tag_pose': f['tag_pose'][:] if 'tag_pose' in f else np.zeros((n, 3)),
            'tag_orientation': f['tag_orientation'][:] if 'tag_orientation' in f else np.zeros((n, 9)),
            'tag_detected': f['tag_detected'][:] if 'tag_detected' in f else np.zeros(n, dtype=bool),
            'manipulability': f['manipulability'][:],
            'inverse_condition_number': f['inverse_condition_number'][:],
            'joint_angles': f['joint_angles'][:],
            'joint_velocities': f['joint_velocities'][:],
            'wrist_rgb': f['wrist_rgb'][:] if 'wrist_rgb' in f else None,
            'method': 'jparse',
            'attrs': attrs,
        }
    return data


def extract_video_frame(video_path, t_sec):
    """Return RGB frame at t_sec from a video file using ffmpeg."""
    import subprocess
    import io
    from PIL import Image
    cmd = [
        "ffmpeg", "-y", "-ss", f"{t_sec:.3f}", "-i", video_path,
        "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        return None
    try:
        img = Image.open(io.BytesIO(proc.stdout))
        return np.array(img)
    except Exception:
        return None


def plot_gen3_with_video(d, video_path, time_offset=0.0, xlim=None,
                        save_path=None, yellow_regions=None, n_thumbnails=8):
    """Plot gen3 visual servoing data with RGB frames from the video flanking the plots.

    Layout: [ left thumbnails | plots in the middle | right thumbnails ]
      Left column: first half of video thumbnails (early time)
      Middle: 3 stacked plots (pose+rpy, inv cond, joint velocities)
      Right column: second half of video thumbnails (late time)

    time_offset is added to HDF5 time to get video time:
      video_time = hdf5_time + time_offset
    """
    from matplotlib.gridspec import GridSpec

    t = d['time']
    ee_pose = d['ee_pose']
    ee_orientation = d['ee_orientation']
    inv_cond = d['inverse_condition_number']
    jv = d['joint_velocities']

    if xlim is not None:
        mask = t <= xlim
        t = t[mask]
        ee_pose = ee_pose[mask]
        ee_orientation = ee_orientation[mask]
        inv_cond = inv_cond[mask]
        jv = jv[mask]

    # Split thumbnails into two equal halves
    n_left = n_thumbnails // 2
    n_right = n_thumbnails - n_left
    n_thumbs_per_side = max(n_left, n_right)

    # GridSpec: rows = # of thumbnails on each side, cols = left + middle + right
    total_rows = n_thumbs_per_side
    left_cols = 2
    right_cols = 2
    plot_cols = 6
    total_cols = left_cols + plot_cols + right_cols

    fig = plt.figure(figsize=(22, 3 * n_thumbs_per_side + 2))
    gs = GridSpec(total_rows, total_cols, figure=fig,
                  height_ratios=[1] * total_rows,
                  hspace=0.35, wspace=1.2)

    # ── Plots in the middle ─────────────────────────────────────────
    # Split the 3 plots evenly across total_rows rows
    n_plot_rows = 3
    rows_per_plot = total_rows // n_plot_rows
    extra = total_rows - rows_per_plot * n_plot_rows
    plot_row_starts = [0]
    for i in range(n_plot_rows):
        plot_row_starts.append(plot_row_starts[-1] + rows_per_plot + (1 if i < extra else 0))

    axs = []
    for i in range(n_plot_rows):
        ax = fig.add_subplot(gs[plot_row_starts[i]:plot_row_starts[i+1],
                                left_cols:left_cols + plot_cols])
        axs.append(ax)
    # Share x
    axs[0].sharex(axs[2])
    axs[1].sharex(axs[2])
    axs[0].tick_params(labelbottom=False)
    axs[1].tick_params(labelbottom=False)

    rpy = rot_matrix_to_rpy(ee_orientation)

    pos_colors = {'x': _COLORS['target_x'], 'y': _COLORS['target_z'], 'z': _COLORS['target_y']}
    rpy_colors = {'roll': '#8E24AA', 'pitch': '#F57C00', 'yaw': '#00838F'}

    # Plot 1: Pose (left: xyz, right: rpy)
    axs[0].plot(t, ee_pose[:, 0], color=pos_colors['x'], linewidth=4.0, label=r"$x$")
    axs[0].plot(t, ee_pose[:, 1], color=pos_colors['y'], linewidth=4.0, label=r"$y$")
    axs[0].plot(t, ee_pose[:, 2], color=pos_colors['z'], linewidth=4.0, label=r"$z$")
    axs[0].set_ylabel('Position (m)', fontsize=18, fontweight='bold')
    ax_r = axs[0].twinx()
    ax_r.plot(t, rpy[:, 0], color=rpy_colors['roll'], linewidth=3.0, linestyle='--', label=r"$\phi$")
    ax_r.plot(t, rpy[:, 1], color=rpy_colors['pitch'], linewidth=3.0, linestyle='--', label=r"$\theta$")
    ax_r.plot(t, rpy[:, 2], color=rpy_colors['yaw'], linewidth=3.0, linestyle='--', label=r"$\psi$")
    ax_r.set_ylabel('RPY (rad)', fontsize=18, fontweight='bold')
    ax_r.tick_params(axis='y', labelsize=18, width=1.0)
    for lab in ax_r.get_yticklabels():
        lab.set_fontweight('bold')

    # Plot 2: inv cond
    axs[1].plot(t, inv_cond, color=_COLORS['jparse'], linewidth=4.0)
    axs[1].set_ylabel('Inverse Cond. Number', fontsize=18, fontweight='bold')
    axs[1].axhline(y=0, color='black', linewidth=1.0, alpha=0.4, zorder=5)

    # Plot 3: joint velocities
    n_joints = jv.shape[1]
    joint_palette = plt.cm.tab10.colors
    for j in range(n_joints):
        axs[2].plot(t, jv[:, j], color=joint_palette[j % 10],
                    linewidth=2.8, alpha=0.95, label=rf"$\dot{{q}}_{{{j+1}}}$")
    axs[2].set_ylabel('Joint Velocities (rad/s)', fontsize=18, fontweight='bold')
    axs[2].axhline(y=0, color='black', linewidth=1.0, alpha=0.4, zorder=5)

    max_t = t[-1] if len(t) else 0
    if xlim is not None:
        max_t = min(max_t, xlim)
    for i, ax in enumerate(axs):
        ax.set_xlim(0, max_t)
        _format_ax(ax)
        ax.axvspan(0, max_t, color='#E8E8E8', alpha=0.7, zorder=0)
        if yellow_regions:
            for y0, y1 in yellow_regions:
                ax.axvspan(y0, min(y1, max_t), color='#FFFFCC', alpha=0.85, zorder=0)
    axs[-1].set_xlabel('Time (s)', fontsize=22, fontweight='bold', loc='left')

    # Combined legend on pose plot
    h1, l1 = axs[0].get_legend_handles_labels()
    h1r, l1r = ax_r.get_legend_handles_labels()
    axs[0].legend(h1 + h1r, l1 + l1r, loc='center right', ncol=2,
                  fontsize=16, framealpha=0.9, prop={'weight': 'bold'})
    axs[2].legend(loc='center left', ncol=2, fontsize=13,
                  framealpha=0.9, prop={'weight': 'bold'})

    # ── Video thumbnails flanking the plots ───────────────────────────
    # Sample n_thumbnails uniformly in HDF5 time, then convert to video time
    sample_t_hdf5 = np.linspace(0, max_t, n_thumbnails)
    sample_t_video = sample_t_hdf5 + time_offset

    # Unique color per thumbnail — matches the vertical line on plots + thumbnail border
    thumb_colors = plt.cm.turbo(np.linspace(0.05, 0.95, n_thumbnails))

    def _render_thumb(row_slice, col_slice, idx):
        hdf5_t = sample_t_hdf5[idx]
        vid_t = sample_t_video[idx]
        ax_t = fig.add_subplot(gs[row_slice, col_slice])
        img = extract_video_frame(video_path, vid_t)
        if img is not None:
            ax_t.imshow(img)
        else:
            ax_t.text(0.5, 0.5, f"no frame\nt={vid_t:.1f}s",
                      ha='center', va='center', transform=ax_t.transAxes,
                      fontsize=12)
        ax_t.set_xticks([])
        ax_t.set_yticks([])
        ax_t.set_title(f"[{idx+1}]  t = {hdf5_t:.1f}s",
                       fontsize=16, fontweight='bold', pad=4,
                       color=thumb_colors[idx])
        # Colored border matching the vertical marker on the plots
        for spine in ax_t.spines.values():
            spine.set_linewidth(3.5)
            spine.set_edgecolor(thumb_colors[idx])

    # Left side: first n_left thumbnails, stacked top to bottom
    for i in range(n_left):
        row = i if n_left == total_rows else int(i * total_rows / n_left)
        row_end = row + 1 if n_left == total_rows else int((i + 1) * total_rows / n_left)
        _render_thumb(slice(row, row_end), slice(0, left_cols), i)

    # Right side: remaining thumbnails, stacked top to bottom
    for i in range(n_right):
        global_idx = n_left + i
        row = i if n_right == total_rows else int(i * total_rows / n_right)
        row_end = row + 1 if n_right == total_rows else int((i + 1) * total_rows / n_right)
        _render_thumb(slice(row, row_end),
                      slice(left_cols + plot_cols, total_cols), global_idx)

    # Draw color-coded vertical markers on each plot — each thumbnail gets its own hue
    for ax in axs:
        for i, t_s in enumerate(sample_t_hdf5):
            ax.axvline(t_s, color=thumb_colors[i], linestyle='-',
                       linewidth=3.5, alpha=0.95, zorder=6)
            # subtle shaded band for extra visibility
            band = 0.25
            ax.axvspan(t_s - band, t_s + band,
                       color=thumb_colors[i], alpha=0.15, zorder=5)

    # Numbered labels above the top subplot to pair with thumbnail titles
    top_ax = axs[0]
    y_top = top_ax.get_ylim()[1]
    for i, t_s in enumerate(sample_t_hdf5):
        top_ax.annotate(
            f"[{i+1}]",
            xy=(t_s, y_top),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center", va="bottom",
            fontsize=14, fontweight="bold",
            color=thumb_colors[i],
            annotation_clip=False,
        )

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path + '.png', dpi=200, bbox_inches='tight')
        fig.savefig(save_path + '.pdf', format='pdf', bbox_inches='tight')
        print(f"  Saved: {save_path}.png")
        print(f"  Saved: {save_path}.pdf")

    plt.show()


def rot_matrix_to_rpy(R_flat):
    """Convert (N, 9) row-major rotation matrices to (N, 3) roll/pitch/yaw."""
    R = R_flat.reshape(-1, 3, 3)
    # Roll (x), Pitch (y), Yaw (z) — ZYX intrinsic
    sy = np.sqrt(R[:, 0, 0] ** 2 + R[:, 1, 0] ** 2)
    singular = sy < 1e-6
    roll = np.where(singular,
                    np.arctan2(-R[:, 1, 2], R[:, 1, 1]),
                    np.arctan2(R[:, 2, 1], R[:, 2, 2]))
    pitch = np.arctan2(-R[:, 2, 0], sy)
    yaw = np.where(singular, 0.0, np.arctan2(R[:, 1, 0], R[:, 0, 0]))
    rpy = np.stack([roll, pitch, yaw], axis=1)
    return _unwrap_rpy(rpy)


def plot_gen3_apriltag(d, xlim=None, save_path=None, yellow_regions=None,
                       n_thumbnails=6, robot_urdf=None):
    """Gen3 AprilTag plot with a row of wrist-cam thumbnails across the top:
       Row 1) n_thumbnails wrist RGB images sampled uniformly in time
       Row 2) EE pose (xyz left axis) + RPY (right axis)
       Row 3) Inverse condition number
       Row 4) Per-joint joint velocities (each joint different color)
    """
    from matplotlib.gridspec import GridSpec

    t = d['time']
    ee_pose = d['ee_pose']
    ee_orientation = d['ee_orientation']
    inv_cond = d['inverse_condition_number']
    jv = d['joint_velocities']
    ja = d.get('joint_angles', None)
    wrist_rgb = d.get('wrist_rgb', None)

    if xlim is not None:
        mask = t <= xlim
        t = t[mask]
        ee_pose = ee_pose[mask]
        ee_orientation = ee_orientation[mask]
        inv_cond = inv_cond[mask]
        jv = jv[mask]
        if ja is not None:
            ja = ja[mask]
        if wrist_rgb is not None:
            wrist_rgb = wrist_rgb[mask]

    has_images = wrist_rgb is not None and len(wrist_rgb) > 0
    has_robot = robot_urdf is not None and d['joint_angles'] is not None

    # Layout: thumbnail row(s) + 3 data rows
    n_thumb_rows = int(has_images) + int(has_robot)
    if n_thumb_rows > 0:
        total_rows = n_thumb_rows + 3
        height_ratios = ([1.0] * n_thumb_rows) + [1.6, 1.1, 1.3]
        fig_h = 12 + 2.5 * n_thumb_rows
        fig = plt.figure(figsize=(13, fig_h))
        gs = GridSpec(total_rows, n_thumbnails, figure=fig,
                      height_ratios=height_ratios,
                      hspace=0.35, wspace=0.06)
        row_idx = 0
        wrist_axes = []
        robot_axes = []
        if has_images:
            wrist_axes = [fig.add_subplot(gs[row_idx, i]) for i in range(n_thumbnails)]
            row_idx += 1
        if has_robot:
            robot_axes = [fig.add_subplot(gs[row_idx, i]) for i in range(n_thumbnails)]
            row_idx += 1
        axs = [
            fig.add_subplot(gs[row_idx, :]),
            fig.add_subplot(gs[row_idx + 1, :]),
            fig.add_subplot(gs[row_idx + 2, :]),
        ]
        axs[0].sharex(axs[2])
        axs[1].sharex(axs[2])
        axs[0].tick_params(labelbottom=False)
        axs[1].tick_params(labelbottom=False)
        thumb_axes = wrist_axes  # kept for backward compat usage below
    else:
        fig, raw = plt.subplots(3, 1, figsize=(11, 12), sharex=True,
                                gridspec_kw={'height_ratios': [1.4, 1, 1.2]})
        thumb_axes = []
        wrist_axes = []
        robot_axes = []
        axs = list(raw)

    rpy = rot_matrix_to_rpy(ee_orientation)

    pos_colors = {'x': _COLORS['target_x'],
                  'y': _COLORS['target_z'],   # green
                  'z': _COLORS['target_y']}   # blue
    rpy_colors = {'roll': '#8E24AA', 'pitch': '#F57C00', 'yaw': '#00838F'}

    # Plot 1: EE position (left axis) + RPY (right axis)
    axs[0].plot(t, ee_pose[:, 0], color=pos_colors['x'], linewidth=4.0, label=r"$x$")
    axs[0].plot(t, ee_pose[:, 1], color=pos_colors['y'], linewidth=4.0, label=r"$y$")
    axs[0].plot(t, ee_pose[:, 2], color=pos_colors['z'], linewidth=4.0, label=r"$z$")
    axs[0].set_ylabel('Position (m)', fontsize=18, fontweight='bold')

    ax_r = axs[0].twinx()
    ax_r.plot(t, rpy[:, 0], color=rpy_colors['roll'], linewidth=3.0,
              linestyle='--', label=r"$\phi$")
    ax_r.plot(t, rpy[:, 1], color=rpy_colors['pitch'], linewidth=3.0,
              linestyle='--', label=r"$\theta$")
    ax_r.plot(t, rpy[:, 2], color=rpy_colors['yaw'], linewidth=3.0,
              linestyle='--', label=r"$\psi$")
    ax_r.set_ylabel('RPY (rad)', fontsize=18, fontweight='bold')
    ax_r.tick_params(axis='y', labelsize=18, width=1.0)
    for label in ax_r.get_yticklabels():
        label.set_fontweight('bold')

    # Plot 2: Inverse condition number
    axs[1].plot(t, inv_cond, color=_COLORS['jparse'], linewidth=4.0, label='J-PARSE')
    axs[1].set_ylabel(r'Inverse Cond. Number', fontsize=18, fontweight='bold')
    axs[1].axhline(y=0, color='black', linewidth=1.0, alpha=0.4, zorder=5)

    # Plot 3: Per-joint velocities — distinct color per joint
    n_joints = jv.shape[1]
    joint_palette = plt.cm.tab10.colors
    for j in range(n_joints):
        axs[2].plot(t, jv[:, j], color=joint_palette[j % 10], linewidth=2.8,
                    alpha=0.95, label=rf"$\dot{{q}}_{{{j+1}}}$")
    axs[2].set_ylabel(r'Joint Velocities (rad/s)', fontsize=18, fontweight='bold')
    axs[2].axhline(y=0, color='black', linewidth=1.0, alpha=0.4, zorder=5)

    # Determine x-extent for shading
    max_t = t[-1] if len(t) else 0
    if xlim is not None:
        max_t = min(max_t, xlim)

    for i, ax in enumerate(axs):
        ax.set_xlim(0, max_t)
        _format_ax(ax)
        ax.axvspan(0, max_t, color='#E8E8E8', alpha=0.7, zorder=0)
        if yellow_regions:
            for y0, y1 in yellow_regions:
                ax.axvspan(y0, min(y1, max_t), color='#FFFFCC', alpha=0.85, zorder=0)

    axs[-1].set_xlabel('Time (s)', fontsize=22, fontweight='bold', loc='left')

    # Combined legend on plot 1 (xyz + rpy)
    h1, l1 = axs[0].get_legend_handles_labels()
    h1r, l1r = ax_r.get_legend_handles_labels()
    axs[0].legend(h1 + h1r, l1 + l1r, loc='center right', ncol=2,
                  fontsize=18, framealpha=0.9, prop={'weight': 'bold'})

    # Joint legend on plot 3
    axs[2].legend(loc='center right', ncol=2, fontsize=14,
                  framealpha=0.9, prop={'weight': 'bold'})

    # ── Thumbnail rows (if available) ─────────────────────────────────────
    if has_images or has_robot:
        # Use whichever data determines the sample count
        n = len(t)
        sample_idxs = np.linspace(0, n - 1, n_thumbnails).astype(int)

        # Wrist RGB row
        if has_images and wrist_axes:
            for idx, ax_t in zip(sample_idxs, wrist_axes):
                img = wrist_rgb[idx]
                if img.ndim == 3 and img.shape[0] == 3 and img.shape[-1] != 3:
                    img = np.transpose(img, (1, 2, 0))
                ax_t.imshow(img)
                ax_t.set_xticks([])
                ax_t.set_yticks([])
                ax_t.set_title(f't = {t[idx]:.1f}s', fontsize=14,
                               fontweight='bold', pad=4)
                for spine in ax_t.spines.values():
                    spine.set_linewidth(1.5)
                    spine.set_edgecolor('#333333')
            # Label the row on the leftmost axes
            wrist_axes[0].set_ylabel('Wrist Cam', fontsize=14,
                                     fontweight='bold', rotation=90, labelpad=8)

        # Robot render row
        if has_robot and robot_axes and ja is not None:
            print("  Rendering robot thumbnails...")
            for idx, ax_t in zip(sample_idxs, robot_axes):
                img = render_robot_at_joints(robot_urdf, ja[idx])
                if img is not None:
                    ax_t.imshow(img)
                else:
                    ax_t.text(0.5, 0.5, 'render\nfailed',
                              ha='center', va='center',
                              transform=ax_t.transAxes, fontsize=10)
                ax_t.set_xticks([])
                ax_t.set_yticks([])
                if not has_images:
                    ax_t.set_title(f't = {t[idx]:.1f}s', fontsize=14,
                                   fontweight='bold', pad=4)
                for spine in ax_t.spines.values():
                    spine.set_linewidth(1.5)
                    spine.set_edgecolor('#333333')
            robot_axes[0].set_ylabel('Robot Pose', fontsize=14,
                                     fontweight='bold', rotation=90, labelpad=8)

        # Draw vertical dashed markers on each data subplot
        for ax in axs:
            for idx in sample_idxs:
                ax.axvline(t[idx], color='#424242', linestyle=':',
                           linewidth=1.5, alpha=0.7, zorder=6)
    else:
        fig.tight_layout()
        fig.subplots_adjust(hspace=0.20)

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path + '.png', dpi=300, bbox_inches='tight')
        fig.savefig(save_path + '.pdf', format='pdf', bbox_inches='tight')
        print(f"  Saved: {save_path}.png")
        print(f"  Saved: {save_path}.pdf")

    plt.show()


def get_style(method):
    key = method.lower()
    if key in CONTROL_METHOD_STYLE:
        return CONTROL_METHOD_STYLE[key]
    # fuzzy fallback
    for k, v in CONTROL_METHOD_STYLE.items():
        if k in key:
            return v
    return (_COLORS['jparse'], '-', method)


def _make_quats_continuous(quats):
    """Ensure quaternion continuity by flipping sign when dot product with
    previous is negative (q and -q are the same rotation)."""
    q = quats.copy()
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    return q


def _unwrap_rpy(rpy):
    """Unwrap each RPY channel to remove 2π jumps."""
    return np.stack([np.unwrap(rpy[:, i]) for i in range(3)], axis=1)


def quat_to_rpy(quats):
    """Convert (N, 4) quaternions (xyzw) to (N, 3) roll/pitch/yaw in radians.
    Handles quaternion sign flips and angle wrapping for smooth output."""
    quats = _make_quats_continuous(quats)
    qx, qy, qz, qw = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
    # Roll (X-axis rotation)
    sinr_cosp = 2 * (qw * qx + qy * qz)
    cosr_cosp = 1 - 2 * (qx * qx + qy * qy)
    roll = np.arctan2(sinr_cosp, cosr_cosp)
    # Pitch (Y-axis rotation)
    sinp = 2 * (qw * qy - qz * qx)
    pitch = np.where(np.abs(sinp) >= 1, np.sign(sinp) * np.pi / 2, np.arcsin(sinp))
    # Yaw (Z-axis rotation)
    siny_cosp = 2 * (qw * qz + qx * qy)
    cosy_cosp = 1 - 2 * (qy * qy + qz * qz)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    rpy = np.stack([roll, pitch, yaw], axis=1)
    return _unwrap_rpy(rpy)


def plot_pose_comparison(datasets, xlim=None, save_path=None, yellow_regions=None):
    """4-subplot comparison:
       1) JParse pose (xyz left, rpy right)
       2) Other method pose (xyz left, rpy right)
       3) Inverse condition number for both methods
       4) Joint speeds (norm of joint_velocities) for both methods
    """
    if len(datasets) < 2:
        print("Need at least 2 datasets for pose comparison")
        return

    # Identify JParse vs other
    jparse_d = next((d for d in datasets if 'jparse' in d['method'].lower()), datasets[0])
    other_d = next((d for d in datasets if d is not jparse_d), datasets[1])

    fig, axs = plt.subplots(4, 1, figsize=(11, 15), sharex=True,
                            gridspec_kw={'height_ratios': [1.2, 1.2, 1, 1]})

    # Position colors (RGB)
    pos_colors = {'x': _COLORS['target_x'], 'y': _COLORS['target_z'], 'z': _COLORS['target_y']}
    rpy_colors = {'roll': '#8E24AA', 'pitch': '#F57C00', 'yaw': '#00838F'}

    def plot_pose_axis(ax, d, title):
        t = d['time']
        pose = d['pose']
        if xlim is not None:
            mask = t <= xlim
            t, pose = t[mask], pose[mask]
        rpy = quat_to_rpy(pose[:, 3:7])

        # Position on left axis (convert mm → m)
        pos_m = pose[:, :3] / 1000.0
        ax.plot(t, pos_m[:, 0], color=pos_colors['x'], linewidth=4.0, label=r"$x$")
        ax.plot(t, pos_m[:, 1], color=pos_colors['y'], linewidth=4.0, label=r"$y$")
        ax.plot(t, pos_m[:, 2], color=pos_colors['z'], linewidth=4.0, label=r"$z$")
        ax.set_ylabel('Position (m)', fontsize=18, fontweight='bold')

        # RPY on right axis
        ax_r = ax.twinx()
        ax_r.plot(t, rpy[:, 0], color=rpy_colors['roll'], linewidth=3.0,
                  linestyle='--', label=r"$\phi$")
        ax_r.plot(t, rpy[:, 1], color=rpy_colors['pitch'], linewidth=3.0,
                  linestyle='--', label=r"$\theta$")
        ax_r.plot(t, rpy[:, 2], color=rpy_colors['yaw'], linewidth=3.0,
                  linestyle='--', label=r"$\psi$")
        ax_r.set_ylabel('RPY (rad)', fontsize=18, fontweight='bold')
        ax_r.tick_params(axis='y', labelsize=18, width=1.0)
        for label in ax_r.get_yticklabels():
            label.set_fontweight('bold')

        ax.set_title(title, fontsize=20, fontweight='bold', pad=8)
        return ax_r

    # Plot 1: JParse pose
    _, _, jparse_label = get_style(jparse_d['method'])
    ax_r1 = plot_pose_axis(axs[0], jparse_d, jparse_label)

    # Plot 2: Other method pose
    _, _, other_label = get_style(other_d['method'])
    ax_r2 = plot_pose_axis(axs[1], other_d, other_label)

    # Plot 3: Inverse condition number for both
    for d in [jparse_d, other_d]:
        method_color, ls, label = get_style(d['method'])
        t = d['time']
        inv_cond = d['inverse_condition_number']
        if xlim is not None:
            mask = t <= xlim
            t, inv_cond = t[mask], inv_cond[mask]
        axs[2].plot(t, inv_cond, color=method_color, linestyle=ls,
                    linewidth=4.0, label=label)
    axs[2].set_ylabel(r'Inverse Cond. Number', fontsize=18, fontweight='bold')
    axs[2].axhline(y=0, color='black', linewidth=1.0, alpha=0.4, zorder=5)

    # Plot 4: Joint speeds — each of 7 joints individually
    # Fall back to differentiating joint_angles if joint_velocities is all zero
    n_joints = jparse_d['joint_velocities'].shape[1]
    # Shades of purple for jparse (matches J-PARSE color), shades of red for fail
    purple_shades = plt.cm.Purples(np.linspace(0.4, 0.95, n_joints))
    red_shades = plt.cm.Reds(np.linspace(0.4, 0.95, n_joints))

    def get_joint_vel(d):
        jv = d['joint_velocities']
        if np.all(jv == 0):
            ja = d['joint_angles']
            if np.max(np.abs(ja)) > 2 * np.pi:
                ja = np.deg2rad(ja)
            dt = 1.0 / float(d['attrs'].get('fps', 30))
            jv = np.gradient(ja, dt, axis=0)
        return jv

    for d, palette, ls in [(jparse_d, purple_shades, '-'),
                           (other_d, red_shades, '--')]:
        t = d['time']
        jv = get_joint_vel(d)
        if xlim is not None:
            mask = t <= xlim
            t, jv = t[mask], jv[mask]
        for j in range(n_joints):
            axs[3].plot(t, jv[:, j], color=palette[j],
                        linestyle=ls, linewidth=2.5, alpha=0.9)

    axs[3].set_ylabel(r'Joint Velocities (rad/s)', fontsize=18, fontweight='bold')
    axs[3].axhline(y=0, color='black', linewidth=1.0, alpha=0.4, zorder=5)
    # Joint legend: 2 entries showing green/red gradient meaning
    legend_handles = [
        plt.Line2D([0], [0], color=purple_shades[-1], linewidth=3.0,
                   label='J-PARSE joints'),
        plt.Line2D([0], [0], color=red_shades[-1], linewidth=3.0, linestyle='--',
                   label='Default (failed) joints'),
    ]
    axs[3].legend(handles=legend_handles, loc='center right',
                  fontsize=16, framealpha=0.9, prop={'weight': 'bold'})

    # Determine x-extent for shading and limits
    max_t = max((d['time'][-1] for d in datasets), default=0.0)
    if xlim is not None:
        max_t = min(max_t, xlim)

    for i, ax in enumerate(axs):
        ax.set_xlim(0, max_t)
        _format_ax(ax)
        ax.axvspan(0, max_t, color='#E8E8E8', alpha=0.7, zorder=0)
        # Light red shading only on the last 3 subplots (skip JParse pose at top)
        if yellow_regions and i >= 1:
            for y0, y1 in yellow_regions:
                ax.axvspan(y0, min(y1, max_t), color='#FFCDD2', alpha=0.7, zorder=0)

    axs[-1].set_xlabel('Time (s)', fontsize=22, fontweight='bold', loc='left')

    # Local legends inside subplots
    # Pose subplot 1: combined legend for xyz + rpy
    h1, l1 = axs[0].get_legend_handles_labels()
    h1r, l1r = ax_r1.get_legend_handles_labels()
    axs[0].legend(h1 + h1r, l1 + l1r, loc='center right', ncol=2,
                  fontsize=18, framealpha=0.9, prop={'weight': 'bold'})
    # Pose subplot 2: combined legend for xyz + rpy
    h2, l2 = axs[1].get_legend_handles_labels()
    h2r, l2r = ax_r2.get_legend_handles_labels()
    axs[1].legend(h2 + h2r, l2 + l2r, loc='center right', ncol=2,
                  fontsize=18, framealpha=0.9, prop={'weight': 'bold'})

    # Bottom shared legend for the two methods (subplot 3 and 4)
    method_handles = []
    method_labels = []
    for d in [jparse_d, other_d]:
        mc, ls_, lbl = get_style(d['method'])
        line, = axs[2].plot([], [], color=mc, linestyle=ls_, linewidth=4.0, label=lbl)
        method_handles.append(line)
        method_labels.append(lbl)

    # Explicit margins so the method legend sits BELOW the xlabels area
    fig.subplots_adjust(left=0.12, right=0.96, top=0.96,
                        bottom=0.14, hspace=0.32)
    fig.legend(method_handles, method_labels,
               loc='lower center', bbox_to_anchor=(0.5, 0.005),
               ncol=2, fontsize=28, framealpha=0.92, edgecolor='0.7',
               handlelength=2.5, borderpad=0.8,
               prop={'weight': 'bold', 'size': 28})

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path + '.png', dpi=300, bbox_inches='tight')
        fig.savefig(save_path + '.pdf', format='pdf', bbox_inches='tight')
        print(f"  Saved: {save_path}.png")
        print(f"  Saved: {save_path}.pdf")

    plt.show()


def plot_experiment(datasets, xlim=None, save_path=None, yellow_regions=None):
    """Plot pose (x/y/z RGB), manipulability, and inverse condition number."""
    fig, axs = plt.subplots(3, 1, figsize=(10, 11), sharex=True,
                            gridspec_kw={'height_ratios': [1.2, 1, 1]})

    for d in datasets:
        method_color, ls, label = get_style(d['method'])
        t = d['time']
        pose = d['pose']
        manip = d['manipulability']
        inv_cond = d['inverse_condition_number']

        if xlim is not None:
            mask = t <= xlim
            t, pose, manip, inv_cond = t[mask], pose[mask], manip[mask], inv_cond[mask]

        # Pose subplot: x (red), y (green), z (blue) — RGB convention
        axs[0].plot(t, pose[:, 0], label=r"$x$",
                    color=_COLORS['target_x'], linestyle=ls, linewidth=4.0)
        axs[0].plot(t, pose[:, 1], label=r"$y$",
                    color=_COLORS['target_z'], linestyle=ls, linewidth=4.0)  # green for y
        axs[0].plot(t, pose[:, 2], label=r"$z$",
                    color=_COLORS['target_y'], linestyle=ls, linewidth=4.0)  # blue for z

        # Manipulability and inverse condition number — use method color
        axs[1].plot(t, manip, label=label,
                    color=method_color, linestyle=ls, linewidth=4.0)
        axs[2].plot(t, inv_cond, label=label,
                    color=method_color, linestyle=ls, linewidth=4.0)

    # Zero lines
    axs[1].axhline(y=0, color='black', linewidth=1.0, linestyle='-', alpha=0.4, zorder=5)
    axs[2].axhline(y=0, color='black', linewidth=1.0, linestyle='-', alpha=0.4, zorder=5)

    ylabels = [
        r'EE Position (m)',
        r'Manipulability $w$',
        r'Inverse Cond. Number',
    ]
    # Determine x-extent for shading
    max_t = max((d['time'][-1] for d in datasets), default=0.0)
    if xlim is not None:
        max_t = min(max_t, xlim)

    for i, ax in enumerate(axs):
        ax.set_ylabel(ylabels[i], fontsize=18, fontweight='bold')
        ax.set_xlim(0, max_t)
        _format_ax(ax)
        # Light gray background everywhere, then yellow on top for singular regions
        ax.axvspan(0, max_t, color='#E8E8E8', alpha=0.7, zorder=0)
        if yellow_regions:
            for y0, y1 in yellow_regions:
                ax.axvspan(y0, min(y1, max_t), color='#FFFFCC', alpha=0.85, zorder=0)

    axs[-1].set_xlabel('Time (s)', fontsize=22, fontweight='bold', loc='left')

    # Local legend on top subplot for x/y/z
    axs[0].legend(loc='center right', fontsize=22, framealpha=0.9,
                  handlelength=2.0, prop={'weight': 'bold'})

    # Bottom shared legend if multiple datasets (methods)
    if len(datasets) > 1:
        method_handles = []
        method_labels = []
        for d in datasets:
            mc, ls, lbl = get_style(d['method'])
            line, = axs[1].plot([], [], color=mc, linestyle=ls, linewidth=4.0, label=lbl)
            method_handles.append(line)
            method_labels.append(lbl)
        n = len(datasets)
        fs = 34 if n <= 2 else (22 if n == 3 else 18)
        # Big explicit bottom margin so subplots end at 0.22.
        # Below that: xlabel area (0.12-0.22), then legend pinned to bottom (0.0-0.10).
        fig.subplots_adjust(left=0.12, right=0.96, top=0.96,
                            bottom=0.22, hspace=0.32)
        fig.legend(method_handles, method_labels,
                   loc='lower center', bbox_to_anchor=(0.5, 0.005),
                   ncol=n, fontsize=fs, framealpha=0.92, edgecolor='0.7',
                   handlelength=2.5, borderpad=0.8,
                   prop={'weight': 'bold', 'size': fs})
    else:
        fig.tight_layout()
        fig.subplots_adjust(hspace=0.15)

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        fig.savefig(save_path + '.png', dpi=300, bbox_inches='tight')
        fig.savefig(save_path + '.pdf', format='pdf', bbox_inches='tight')
        print(f"  Saved: {save_path}.png")
        print(f"  Saved: {save_path}.pdf")

    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Plot HDF5 arm_learning experiment files.")
    parser.add_argument('files', nargs='+', help='HDF5 file path(s)')
    parser.add_argument('--xlim', type=float, default=None, help='Max x-axis time (s)')
    parser.add_argument('--yellow_region', nargs='+', type=float, default=None,
                        help='Yellow shading region(s) as pairs of START END (e.g. --yellow_region 10 23)')
    parser.add_argument('--save', type=str, default=None,
                        help='Save figure to this path (no extension)')
    parser.add_argument('--compare', action='store_true',
                        help='Show 4-subplot comparison: pose+rpy for each method, inv cond, joint speeds')
    parser.add_argument('--gen3', action='store_true',
                        help='Plot Kinova Gen3 AprilTag tracking experiment')
    parser.add_argument('--robot_urdf', type=str, default=None,
                        help='Path to URDF for robot pose rendering (e.g. assets/gen3/gen3_7dof_vision.urdf)')
    parser.add_argument('--n_thumbnails', type=int, default=6,
                        help='Number of thumbnails to show above the gen3 plot (default 6)')
    parser.add_argument('--video', type=str, default=None,
                        help='Path to video file; when set, replaces wrist_rgb and lays out plots with video frames on the side')
    parser.add_argument('--time_offset', type=float, default=0.0,
                        help='Seconds to add to HDF5 time to get video time (default 0)')
    args = parser.parse_args()

    if args.gen3:
        if len(args.files) != 1:
            print("--gen3 expects a single file")
            sys.exit(1)
        path = args.files[0]
        if not os.path.exists(path):
            print(f"[ERROR] {path} not found")
            sys.exit(1)
        print(f"Loading (gen3): {path}")
        d = load_gen3_hdf5(path)
        print(f"  duration: {d['time'][-1]:.1f}s, frames: {len(d['time'])}")
        print(f"  tag detected in {int(d['tag_detected'].sum())}/{len(d['tag_detected'])} frames")
        yellow = None
        if args.yellow_region:
            yellow = [tuple(args.yellow_region[i:i+2]) for i in range(0, len(args.yellow_region), 2)]
        if args.video:
            plot_gen3_with_video(d, video_path=args.video,
                                 time_offset=args.time_offset,
                                 xlim=args.xlim, save_path=args.save,
                                 yellow_regions=yellow,
                                 n_thumbnails=args.n_thumbnails)
        else:
            plot_gen3_apriltag(d, xlim=args.xlim, save_path=args.save,
                               yellow_regions=yellow, robot_urdf=args.robot_urdf,
                               n_thumbnails=args.n_thumbnails)
        return

    datasets = []
    for path in args.files:
        if not os.path.exists(path):
            print(f"[SKIP] {path} not found")
            continue
        print(f"Loading: {path}")
        d = load_hdf5(path)
        print(f"  control_method: {d['method']}")
        print(f"  num_frames: {len(d['time'])}, duration: {d['time'][-1]:.1f}s")
        datasets.append(d)

    if not datasets:
        print("No valid files loaded")
        sys.exit(1)

    yellow = None
    if args.yellow_region:
        yellow = [tuple(args.yellow_region[i:i+2]) for i in range(0, len(args.yellow_region), 2)]

    if args.compare:
        plot_pose_comparison(datasets, xlim=args.xlim, save_path=args.save, yellow_regions=yellow)
    else:
        plot_experiment(datasets, xlim=args.xlim, save_path=args.save, yellow_regions=yellow)


if __name__ == "__main__":
    main()
