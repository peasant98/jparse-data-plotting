#!/usr/bin/env python3
"""
Standalone data plotter for JParse bag files.
No ROS installation required — uses rosbags for reading ROS1 .bag files.

Usage:
    python3 data_plotter_standalone.py --robot_type kinova
    python3 data_plotter_standalone.py --robot_type xarm_sim --save_figures
    python3 data_plotter_standalone.py --robot_type puma --save_figures
    python3 data_plotter_standalone.py --robot_type xarm --modified_bag

Requires: pip install rosbags matplotlib numpy
"""

import argparse
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores, get_typestore

_typestore = get_typestore(Stores.ROS2_HUMBLE)

# ── Matplotlib defaults — Roboto Light, large readable legends ─────────────────
plt.rcParams.update({
    # Font — clean sans-serif (Roboto Light)
    'font.family': 'sans-serif',
    'font.sans-serif': ['Roboto', 'Roboto Condensed', 'DejaVu Sans', 'sans-serif'],
    'font.size': 18,
    'font.weight': 'light',
    # Math text
    'mathtext.fontset': 'dejavusans',
    # Axes
    'axes.labelsize': 22,
    'axes.titlesize': 22,
    'axes.labelweight': 'normal',
    'axes.linewidth': 1.2,
    # Ticks
    'xtick.labelsize': 18,
    'ytick.labelsize': 18,
    'xtick.major.width': 1.0,
    'ytick.major.width': 1.0,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    # Legend — large and readable
    'legend.fontsize': 20,
    'legend.framealpha': 0.92,
    'legend.edgecolor': '0.7',
    'legend.handlelength': 2.5,
    'legend.handletextpad': 0.6,
    # Lines
    'lines.linewidth': 4.0,
    # Figure
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    # Grid
    'grid.alpha': 0.35,
    'grid.linewidth': 0.5,
    'grid.linestyle': '--',
})

# ── Consistent color + linestyle per method category ───────────────────────────
# Every method maps to exactly ONE (color, linestyle, display-name) triple.
# This guarantees the AE/R2 requirement: same color across all figures.

# Base palette — colorblind-friendly, high-contrast
_COLORS = {
    'jparse':       '#6A1B9A',   # deep purple (distinct from RGB)
    'jparse_alt':   '#9C27B0',   # medium purple
    'dls':          '#E65100',   # deep orange
    'dls_alt':      '#FF9800',   # medium orange
    'adls':         '#AD1457',   # dark magenta
    'adls_alt':     '#D81B60',   # magenta
    'edls':         '#4E342E',   # brown
    'pinv':         '#F57C00',   # amber/orange (distinct from red ref)
    'proj':         '#FF9800',   # light orange
    'safety':       '#00838F',   # dark cyan/teal
    'safety_proj':  '#4FC3F7',   # light blue/aqua
    'target_x':     '#D32F2F',   # red for X ref
    'target_y':     '#1565C0',   # blue for Y ref
    'target_z':     '#2E7D32',   # green for Z ref
}

# Map every known method key → (color, linestyle)
# Methods in the same family share a color but vary by linestyle.
METHOD_STYLE = {
    # ── JParse family ──
    'JParse':                                     (_COLORS['jparse'],     '-'),
    'JParse_xarm_real_gamma_0_07_freq_0_05':      (_COLORS['jparse'],     '-'),
    'JParse_xarm_real_gamma_0_07_freq_0_06':      (_COLORS['jparse'],     '-'),
    'JParse_gimbalcont_gamma_0_1':                (_COLORS['jparse'],     '-'),
    'jparse_gamma_0_1':                           (_COLORS['jparse'],     '-'),
    'JParseKp1':                                  (_COLORS['jparse_alt'], '--'),
    'JParseKp2':                                  (_COLORS['jparse'],     '-'),
    'JParse_Kp1_gamma_01':                        (_COLORS['jparse_alt'], ':'),
    'JParse_Kp2_gamma_01':                        (_COLORS['jparse_alt'], '--'),
    'JParse_Kp3_gamma_01':                        (_COLORS['jparse_alt'], '-.'),
    'JParse_Kp4_gamma_01':                        (_COLORS['jparse'],     '--'),
    'JParse_Kp5_gamma_01':                        (_COLORS['jparse'],     ':'),
    'JParse_Kp10_gamma_01':                       (_COLORS['jparse'],     '--'),
    'JParse_Kp10_gamma_02':                       (_COLORS['jparse_alt'], '--'),
    'JParse_Kp15_gamma_01':                       (_COLORS['jparse'],     '-'),
    'JParse_Kp15_gamma_02':                       (_COLORS['jparse_alt'], '--'),
    'JParse_Kp20_gamma_01':                       (_COLORS['jparse'],     '-.'),
    'JParse_Kp20_gamma_02':                       (_COLORS['jparse_alt'], '-.'),
    'JParse_Kp30_gamma_01':                       (_COLORS['jparse'],     ':'),
    'JParse_Kp30_gamma_02':                       (_COLORS['jparse_alt'], ':'),
    'JParse_Kp40_gamma_01':                       (_COLORS['jparse'],     (0, (3, 1, 1, 1))),
    'JParse_Kp40_gamma_02':                       (_COLORS['jparse_alt'], (0, (3, 1, 1, 1))),
    'JParse_Kp50_gamma_01':                       (_COLORS['jparse'],     (0, (5, 2, 1, 2))),
    'JParse_Kp50_gamma_02':                       (_COLORS['jparse_alt'], (0, (5, 2, 1, 2))),
    # ── JParse ks sweep ──
    'vary_ks_JParse_ks1_gamma_0_1':               (_COLORS['jparse'],     '-'),
    'vary_ks_JParse_ks2_gamma_0_1':               (_COLORS['jparse_alt'], '--'),
    'vary_ks_JParse_ks3_gamma_0_1':               ('#67A9CF',             '-.'),
    'vary_ks_JParse_ks4_gamma_0_1':               ('#3690C0',             ':'),
    'vary_ks_JParse_ks5_gamma_0_1':               ('#02818A',             '-'),
    'vary_ks_JParse_ks1_gamma_0_07':              (_COLORS['jparse'],     '-'),
    'vary_ks_JParse_ks2_gamma_0_07':              (_COLORS['jparse_alt'], '--'),
    'vary_ks_JParse_ks3_gamma_0_07':              ('#67A9CF',             '-.'),
    'vary_ks_JParse_ks4_gamma_0_07':              ('#3690C0',             ':'),
    'vary_ks_JParse_ks5_gamma_0_07':              ('#02818A',             '-'),
    # ── DLS family ──
    'JacobianDampedLeastSquares':                 (_COLORS['dls'],        '-'),
    'JacobianDampedLeastSquares_0_03':            (_COLORS['dls'],        ':'),
    'JacobianDampedLeastSquares_0_05':            (_COLORS['dls'],        '--'),
    'JacobianDampedLeastSquares_0_055':           (_COLORS['dls'],        '-.'),
    'JacobianDampedLeastSquares_0_06':            ('#E69F00',             '--'),  # Okabe-Ito orange
    'JacobianDampedLeastSquares_0_08':            ('#0072B2',             '-.'),  # Okabe-Ito blue
    'JacobianDampedLeastSquares_0_1':             ('#009E73',             ':'),   # Okabe-Ito bluish green
    'JacobianDampedLeastSquares_03_kp':           (_COLORS['dls'],        ':'),
    'JacobianDampedLeastSquares_05_kp':           (_COLORS['dls'],        '--'),
    'JacobianDampedLeastSquaresPoint03':          (_COLORS['dls'],        ':'),
    'JacobianDampedLeastSquaresPoint05':          (_COLORS['dls'],        '--'),
    'JacobianDampedLeastSquaresPoint1':           (_COLORS['dls_alt'],    '-.'),
    'JacobianDampedLeastSquares_Point03':         (_COLORS['dls'],        ':'),
    'JacobianDampedLeastSquares_Point05':         (_COLORS['dls'],        '--'),
    'DampedLeastSquares_Point03':                 (_COLORS['dls'],        ':'),
    'DampedLeastSquares_Point05':                 (_COLORS['dls'],        '--'),
    'DLS_gimbalcont_lambda_0_1':                  (_COLORS['dls'],        '-'),
    'DLS_gimbalcont_0_03':                        (_COLORS['dls'],        ':'),
    'DLS_gimbalcont_0_1':                         (_COLORS['dls'],        '-'),
    'dls_lambda_0_01':                            (_COLORS['dls'],        '-'),
    'dls_0_03':                                   ('#E69F00',             '--'),
    'dls_0_05':                                   ('#D55E00',             '-.'),
    'dls_0_1':                                    ('#0072B2',             ':'),
    'gamma_0_05':                                 ('#9C27B0',             '-'),
    'gamma_0_1':                                  (_COLORS['jparse'],     '-'),
    # ── ADLS family ──
    'adls_gimbalcont_lambda_0_1_w_0_02':          (_COLORS['adls'],       '-'),
    'adls_lambda_0_1_w0_0_02':                    (_COLORS['adls'],       '-'),
    # ── EDLS ──
    'edls':                                       (_COLORS['edls'],       '-'),
    # ── Pseudoinverse ──
    'JacobianPseudoInverse':                      (_COLORS['pinv'],       '--'),
    # ── Projection variants ──
    'JacobianProjection':                         (_COLORS['proj'],       '--'),
    'JacobianSafetyProjection':                   (_COLORS['safety_proj'], '--'),
    'JacobianSafety':                             (_COLORS['safety'],     '--'),
    # ── Spacemouse ──
    'default':                                    (_COLORS['dls'],        '-'),
    'jparse':                                     (_COLORS['jparse'],     '-'),
}

# Display names (unchanged from before, just canonical)
METHOD_TO_PLT_NAME = {
    'JacobianDampedLeastSquares_03_kp':           r"DLS $\lambda$=0.03",
    'JacobianDampedLeastSquares_05_kp':           r"DLS $\lambda$=0.05",
    'JacobianDampedLeastSquares':                 "DLS",
    'JacobianDampedLeastSquares_0_1':             r"DLS $\lambda$=0.1",
    'JacobianDampedLeastSquares_0_08':            r"DLS $\lambda$=0.08",
    'JacobianDampedLeastSquares_0_06':            r"DLS $\lambda$=0.06",
    'JacobianDampedLeastSquares_0_05':            r"DLS $\lambda$=0.05",
    'JacobianDampedLeastSquares_0_055':           r"DLS $\lambda$=0.055",
    'JacobianDampedLeastSquares_0_03':            r"DLS $\lambda$=0.03",
    'JParse':                                     "J-PARSE",
    'JParse_xarm_real_gamma_0_07_freq_0_05':      r"J-PARSE ($\gamma$=0.07)",
    'JParse_xarm_real_gamma_0_07_freq_0_06':      r"J-PARSE ($\gamma$=0.07)",
    'JParse_Kp10_gamma_01':                       r"J-PARSE $k_p$=10, $\gamma$=0.1",
    'JParse_Kp15_gamma_01':                       r"J-PARSE $k_p$=15, $\gamma$=0.1",
    'JParse_Kp15_gamma_02':                       r"J-PARSE $k_p$=15, $\gamma$=0.2",
    'JParse_Kp20_gamma_01':                       r"J-PARSE $k_p$=20, $\gamma$=0.1",
    'JParse_Kp20_gamma_02':                       r"J-PARSE $k_p$=20, $\gamma$=0.2",
    'JParse_Kp30_gamma_01':                       r"J-PARSE $k_p$=30, $\gamma$=0.1",
    'JParse_Kp30_gamma_02':                       r"J-PARSE $k_p$=30, $\gamma$=0.2",
    'JParse_Kp40_gamma_01':                       r"J-PARSE $k_p$=40, $\gamma$=0.1",
    'JParse_Kp40_gamma_02':                       r"J-PARSE $k_p$=40, $\gamma$=0.2",
    'JParse_Kp50_gamma_01':                       r"J-PARSE $k_p$=50, $\gamma$=0.1",
    'JParse_Kp50_gamma_02':                       r"J-PARSE $k_p$=50, $\gamma$=0.2",
    'JParse_Kp1_gamma_01':                        r"J-PARSE $k_p$=1",
    'JParse_Kp2_gamma_01':                        r"J-PARSE $k_p$=2",
    'JParse_Kp3_gamma_01':                        r"J-PARSE $k_p$=3",
    'JParse_Kp4_gamma_01':                        r"J-PARSE $k_p$=4",
    'JParse_Kp5_gamma_01':                        r"J-PARSE $k_p$=5",
    'vary_ks_JParse_ks1_gamma_0_1':               r"J-PARSE $k_s$=1",
    'vary_ks_JParse_ks2_gamma_0_1':               r"J-PARSE $k_s$=2",
    'vary_ks_JParse_ks3_gamma_0_1':               r"J-PARSE $k_s$=3",
    'vary_ks_JParse_ks4_gamma_0_1':               r"J-PARSE $k_s$=4",
    'vary_ks_JParse_ks5_gamma_0_1':               r"J-PARSE $k_s$=5",
    'vary_ks_JParse_ks1_gamma_0_07':              r"J-PARSE $k_s$=1",
    'vary_ks_JParse_ks2_gamma_0_07':              r"J-PARSE $k_s$=2",
    'vary_ks_JParse_ks3_gamma_0_07':              r"J-PARSE $k_s$=3",
    'vary_ks_JParse_ks4_gamma_0_07':              r"J-PARSE $k_s$=4",
    'vary_ks_JParse_ks5_gamma_0_07':              r"J-PARSE $k_s$=5",
    'adls_gimbalcont_lambda_0_1_w_0_02':          r"ADLS $\lambda$=0.1, $w_0$=0.02",
    'DLS_gimbalcont_lambda_0_1':                  r"DLS $\lambda$=0.1",
    'DLS_gimbalcont_0_03':                        r"DLS $\lambda$=0.03",
    'DLS_gimbalcont_0_1':                         r"DLS $\lambda$=0.1",
    'JParse_gimbalcont_gamma_0_1':                r"J-PARSE $\gamma$=0.1",
    'JacobianPseudoInverse':                      "Pseudo-Inverse",
    'JacobianProjection':                         "Jacobian Projection",
    'JacobianSafetyProjection':                   "Safety Projection",
    'JacobianSafety':                             "Jacobian Safety",
    'JParseKp2':                                  "J-PARSE",
    'JParseKp1':                                  r"J-PARSE $k_p$=1",
    'JacobianDampedLeastSquaresPoint1':           r"DLS $\lambda$=0.1",
    'JacobianDampedLeastSquaresPoint05':          r"DLS $\lambda$=0.05",
    'DampedLeastSquares_Point03':                 r"DLS $\lambda$=0.03",
    'DampedLeastSquares_Point05':                 r"DLS $\lambda$=0.05",
    'JacobianDampedLeastSquares_Point03':         r"DLS $\lambda$=0.03",
    'JacobianDampedLeastSquares_Point05':         r"DLS $\lambda$=0.05",
    'JacobianDampedLeastSquaresPoint03':          r"DLS $\lambda$=0.03",
    'JacobianDampedLeastSquaresPoint05':          r"DLS $\lambda$=0.05",
    'JacobianDampedLeastSquaresPoint1':           r"DLS $\lambda$=0.1",
    'dls_lambda_0_01':                            r"DLS $\lambda$=0.01",
    'dls_0_03':                                   r"DLS $\lambda$=0.03",
    'dls_0_05':                                   r"DLS $\lambda$=0.05",
    'dls_0_1':                                    r"DLS $\lambda$=0.1",
    'gamma_0_05':                                 r"J-PARSE $\gamma$=0.05",
    'gamma_0_1':                                  r"J-PARSE $\gamma$=0.1",
    'adls_lambda_0_1_w0_0_02':                    r"ADLS $\lambda$=0.1, $w_0$=0.02",
    'jparse_gamma_0_1':                           r"J-PARSE $\gamma$=0.1",
    'default':                                    "Default",
    'jparse':                                     "J-PARSE",
}

# Legend ordering priority: J-PARSE first, then DLS, ADLS, others
_LEGEND_ORDER_PREFIX = ['J-PARSE', 'DLS', 'ADLS', 'EDLS', 'Pseudo', 'Jacobian', 'Safety']


def _method_color(method):
    """Return (color, linestyle) for a method, with sensible fallback."""
    if method in METHOD_STYLE:
        return METHOD_STYLE[method]
    # Fallback heuristic
    ml = method.lower()
    if 'jparse' in ml or 'parse' in ml:
        return _COLORS['jparse'], '-'
    elif 'adls' in ml:
        return _COLORS['adls'], '-'
    elif 'dls' in ml or 'damped' in ml:
        return _COLORS['dls'], '-'
    elif 'pinv' in ml or 'pseudo' in ml:
        return _COLORS['pinv'], '-'
    return '#333333', '-'


def _sort_key(label):
    # Ref labels ($x_{ref}$ etc.) come first (group 0), then methods
    if 'ref' in label:
        # Order: x, y, z
        if 'x' in label:
            return (0, 0, label)
        elif 'y' in label:
            return (0, 1, label)
        elif 'z' in label:
            return (0, 2, label)
        return (0, 3, label)
    for i, prefix in enumerate(_LEGEND_ORDER_PREFIX):
        if label.startswith(prefix):
            return (1, i, label)
    return (1, len(_LEGEND_ORDER_PREFIX), label)


def _sorted_legend(ax):
    """Re-order legend handles on a single axes. Used for standalone plots."""
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return

    paired = sorted(zip(labels, handles), key=lambda x: _sort_key(x[0]))
    sorted_labels, sorted_handles = zip(*paired) if paired else ([], [])
    ax.legend(sorted_handles, sorted_labels,
              loc='best', fontsize=24, framealpha=0.92, edgecolor='0.7',
              handlelength=2.5,
              prop={'weight': 'bold'})


def _shared_legend(fig, axs):
    """Collect unique legend entries from all axes, deduplicate, sort, and place
    a single horizontal legend across the top of the figure."""
    seen = {}
    for ax in axs:
        if ax is None:
            continue
        handles, labels = ax.get_legend_handles_labels()
        for h, l in zip(handles, labels):
            if l not in seen:
                seen[l] = h
        # Remove per-axes legend if any
        leg = ax.get_legend()
        if leg is not None:
            leg.remove()

    if not seen:
        return

    paired = sorted(seen.items(), key=lambda x: _sort_key(x[0]))
    sorted_labels, sorted_handles = zip(*paired)

    fig.legend(sorted_handles, sorted_labels,
               loc='lower center',
               bbox_to_anchor=(0.5, 0.0),
               ncol=len(sorted_labels),
               fontsize=30,
               framealpha=0.92,
               edgecolor='0.7',
               handlelength=2.5,
               handletextpad=0.6,
               columnspacing=2.0,
               borderpad=1.0,
               prop={'weight': 'bold', 'size': 30})


def _shared_legend_right(fig, axs):
    """Place a method-only legend at bottom-right of figure."""
    seen = {}
    for ax in axs:
        if ax is None:
            continue
        handles, labels = ax.get_legend_handles_labels()
        for h, l in zip(handles, labels):
            if l not in seen:
                seen[l] = h
        leg = ax.get_legend()
        if leg is not None:
            leg.remove()

    if not seen:
        return

    # Filter out ref labels (those go in the left legend)
    method_items = [(l, h) for l, h in seen.items() if 'ref' not in l]
    if not method_items:
        return

    method_items.sort(key=lambda x: _sort_key(x[0]))
    sorted_labels, sorted_handles = zip(*method_items)

    # Scale font size + column count; wrap into 2 rows when 3+ methods
    n = len(sorted_labels)
    if n <= 2:
        fs, ncol = 34, n
    elif n == 3:
        fs, ncol = 28, 2  # 2 cols × 2 rows (last row has 1)
    elif n == 4:
        fs, ncol = 26, 2  # 2 cols × 2 rows
    elif n <= 6:
        fs, ncol = 22, 3  # 3 cols × 2 rows
    else:
        fs, ncol = 18, 4

    # Vertical offset to align center with the larger ref legend
    if n <= 2:
        y_offset = 0.0
    elif n <= 4:
        y_offset = 0.005
    else:
        y_offset = 0.01

    fig.legend(sorted_handles, sorted_labels,
               loc='lower center',
               bbox_to_anchor=(0.72, y_offset),
               ncol=ncol,
               fontsize=fs,
               framealpha=0.92,
               edgecolor='0.7',
               handlelength=2.5,
               handletextpad=0.6,
               columnspacing=1.5,
               borderpad=1.0,
               prop={'weight': 'bold', 'size': fs})


# ── Shading colors (unchanged) ────────────────────────────────────────────────
shading_colors = {
    'light_blue':   '#CCE5FF',
    'light_yellow': '#FFFFCC',
    'light_gray':   '#F0F0F0',
}


# ── Bag reading helpers ────────────────────────────────────────────────────────

def _read_topic(reader, topic, msgtype_filter=None):
    """Read all messages from a topic. Returns (timestamps_sec, messages)."""
    conns = [c for c in reader.connections if c.topic == topic]
    if msgtype_filter:
        conns = [c for c in conns if c.msgtype == msgtype_filter]
    if not conns:
        return np.array([]), []

    timestamps = []
    msgs = []
    for conn, timestamp, rawdata in reader.messages(connections=conns):
        ts_sec = timestamp * 1e-9
        msg = _typestore.deserialize_cdr(
            _typestore.ros1_to_cdr(rawdata, conn.msgtype), conn.msgtype
        )
        timestamps.append(ts_sec)
        msgs.append(msg)
    return np.array(timestamps), msgs


def extract_pose_stamped_positions(reader, topic):
    ts, msgs = _read_topic(reader, topic, 'geometry_msgs/msg/PoseStamped')
    if len(ts) == 0:
        return np.array([]), np.array([])
    data = np.array([[m.pose.position.x, m.pose.position.y, m.pose.position.z] for m in msgs])
    return ts, data


def extract_vector3(reader, topic):
    ts, msgs = _read_topic(reader, topic, 'geometry_msgs/msg/Vector3')
    if len(ts) == 0:
        return np.array([]), np.array([])
    data = np.array([[m.x, m.y, m.z] for m in msgs])
    return ts, data


def extract_float64(reader, topic):
    ts, msgs = _read_topic(reader, topic, 'std_msgs/msg/Float64')
    if len(ts) == 0:
        return np.array([]), np.array([])
    data = np.array([m.data for m in msgs])
    return ts, data


def extract_start_time(reader, index=0):
    ts, msgs = _read_topic(reader, '/start_here', 'std_msgs/msg/Header')
    if len(ts) == 0:
        return 0.0
    if index >= len(ts):
        index = len(ts) - 1
    return ts[index]


def extract_joint_states(reader, topic='/xarm/joint_states'):
    """Extract joint positions over time. Returns (timestamps, positions_array)."""
    # Try common joint state topic names
    for t in [topic, '/my_gen3/joint_states', '/puma560_description/joint_states', '/joint_states']:
        ts, msgs = _read_topic(reader, t, 'sensor_msgs/msg/JointState')
        if len(ts) > 0:
            positions = np.array([list(m.position) for m in msgs])
            return ts, positions
    return np.array([]), np.array([])


# ── Main processor ─────────────────────────────────────────────────────────────

class BagFileProcessor:
    def __init__(self, robot_type, save_figures=False, modified_bag=False,
                 bag_directory=None, methods_override=None, trajectories_override=None,
                 max_orient_error_y=None, max_position_error_y=None,
                 xstart=None, xlim=None, tshift=None, singularity_threshold=None,
                 use_inverse_cond=False, yellow_region=None, blue_region=None,
                 joints=None, start_here_index=0):
        self.robot_type = robot_type
        self.save_figures_bool = save_figures
        self.modified_bag_bool = modified_bag
        self.plot_all_methods = False

        self.highlight_regions = True
        self.xlim = 95
        self.many_methods = False
        self.interval = 20

        self.plot_start_time = xstart if xstart is not None else 0
        self.plot_end_time = xlim if xlim is not None else 1000
        self._xstart_explicit = xstart
        self._xlim_explicit = xlim
        self._tshift = tshift if tshift is not None else 0.0
        self._use_inverse_cond = use_inverse_cond
        self._yellow_region = yellow_region  # list of (start, end) tuples or None
        self._blue_region = blue_region      # list of (start, end) tuples or None
        self._joints_filter = joints  # 1-indexed list of joints to plot, or None for all
        self._start_here_index = start_here_index

        self.max_position_error_y = max_position_error_y
        self.max_orient_error_y = max_orient_error_y

        # Manipulability threshold for marking near-singular regions
        self.singularity_manip_threshold = singularity_threshold

        # Resolve package path
        package_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), os.pardir)
        )

        # ── Per-robot configuration ────────────────────────────────────────
        if robot_type == "xarm":
            self.data_figure_folder = package_path + "/data_figures/xarm_figures"
            local_directory = "/xarm/"
            self.methods = ["JParse_xarm_real_gamma_0_07_freq_0_06"]
            self.trajectories = ["line_extended"]
            self.traj_name_plot = {"line_extended": "Line Extended Keypoint"}

        elif robot_type == "xarm_sim":
            self.data_figure_folder = package_path + "/data_figures/xarm_sim_figures"
            local_directory = "/xarm_sim/"
            self.methods = [
                "JacobianDampedLeastSquares_0_06",
                "JacobianDampedLeastSquares_0_08",
                "JacobianDampedLeastSquares_0_1",
                "JParse",
            ]
            self.trajectories = ["line_extended_keypoints"]
            self.traj_name_plot = {"line_extended_keypoints": "Line Extended Keypoints"}

        elif robot_type == "xarm_sim_v2":
            self.data_figure_folder = package_path + "/data_figures/xarm_sim_v2_figures"
            local_directory = "/../../../"  # bags are in jparse_ws/src/ directly
            self.methods = [
                "JParse",
                "JacobianPseudoInverse",
                "JacobianDampedLeastSquares_0_06",
                "JacobianDampedLeastSquares_0_08",
                "JacobianDampedLeastSquares_0_1",
                "JacobianProjection",
                "JacobianSafety",
                "JacobianSafetyProjection",
            ]
            self.trajectories = ["line_extended_keypoints", "ellipse_keypoints"]
            self.traj_name_plot = {
                "line_extended_keypoints": "Line Extended Keypoints",
                "ellipse_keypoints": "Ellipse Keypoints",
            }

        elif robot_type == "panda":
            self.data_figure_folder = package_path + "/data_figures/panda_figures"
            local_directory = "/kpx_15_kpth_15_variable_retraction_gain/kpx_15_kpth_15_variable_retraction_gain"
            self.methods = ["JParse_Kp15_gamma_01", "JParse_Kp15_gamma_02", "JacobianDampedLeastSquares"]
            self.trajectories = ["line_extended_keypoints"]
            self.traj_name_plot = {"line_extended_keypoints": "Line Extended Keypoints"}

        elif robot_type == "kinova":
            self.data_figure_folder = package_path + "/data_figures/kinova_figures"
            local_directory = "/kinova/"
            self.methods = ["dls_lambda_0_01", "adls_lambda_0_1_w0_0_02", "jparse_gamma_0_1"]
            self.trajectories = ["goal_reaching"]
            self.traj_name_plot = {"goal_reaching": "Goal Reaching"}
            self.time_adjustments = {}

        elif robot_type == "kinova_v2":
            # New gen3 bags from Downloads/gen3_best/ — pattern: kinova_{method}_adjusted.bag
            # Lives in jparse_ws/src/ directly
            self.data_figure_folder = package_path + "/data_figures/kinova_v2_figures"
            local_directory = "/../../../"
            self.methods = ["dls_0_03", "dls_0_1", "gamma_0_1"]
            self.trajectories = ["adjusted"]
            self.traj_name_plot = {"adjusted": "Reaching Task"}
            self.time_adjustments = {}

        elif robot_type == "kinova_fc":
            # Feedforward-cartesian style bags with kp=1, lead=0.01
            # Pattern: kinova_{method}_adjusted_kp_1_lead_0_01.bag
            self.data_figure_folder = package_path + "/data_figures/kinova_fc_figures"
            local_directory = "/../../../"
            self.methods = ["dls_0_03", "dls_0_05", "dls_0_1", "gamma_0_1"]
            self.trajectories = ["adjusted_kp_1_lead_0_01"]
            self.traj_name_plot = {"adjusted_kp_1_lead_0_01": "Reaching (kp=1, lead=0.01)"}
            self.time_adjustments = {}

        elif robot_type == "puma":
            self.data_figure_folder = package_path + "/data_figures/puma_figures"
            local_directory = "/puma/"
            self.highlight_regions = False
            self.methods = [
                "adls_gimbalcont_lambda_0_1_w_0_02",
                "DLS_gimbalcont_lambda_0_1",
                "JParse_gimbalcont_gamma_0_1",
            ]
            self.trajectories = ["cont"]
            self.traj_name_plot = {"cont": "Continuous"}

        elif robot_type == "xarm_real":
            self.data_figure_folder = package_path + "/data_figures/xarm_real_figures"
            local_directory = "/xarm_real/"
            self.methods = ["JParse"]
            self.trajectories = ["cartesian"]
            self.traj_name_plot = {"cartesian": "Teleoperation"}

        elif robot_type == "xarm_real_spacemouse":
            self.data_figure_folder = package_path + "/data_figures/xarm_real_figures"
            local_directory = "/xarm_real_bags/demonstration"
            self.methods = ["default", "jparse"]
            self.trajectories = ["cartesian"]
            self.traj_name_plot = {"cartesian": "Cartesian"}
            self.time_adjustments = {
                "xarm_spacemouse_default_cartesian": {"start_time": 0.0, "end_time": 200.0},
                "xarm_spacemouse_jparse_cartesian": {"start_time": 0.0, "end_time": 200.0},
            }

        else:
            print(f"ERROR: Invalid robot type '{robot_type}'.")
            print(f"Valid types: xarm, xarm_sim, xarm_sim_v2, panda, kinova, puma, xarm_real, xarm_real_spacemouse")
            sys.exit(1)

        if bag_directory:
            self.bag_dir = bag_directory
        else:
            self.bag_dir = os.path.join(package_path, "bag" + local_directory)

        # CLI overrides (applied after per-robot defaults)
        if methods_override:
            self.methods = methods_override
        if trajectories_override:
            self.trajectories = trajectories_override
            # Auto-populate traj_name_plot for any new trajectories
            for t in trajectories_override:
                if t not in self.traj_name_plot:
                    self.traj_name_plot[t] = t.replace('_', ' ').title()

        self.process_bag_files()

    # ── Helpers ────────────────────────────────────────────────────────────
    def format_method_name(self, method):
        return METHOD_TO_PLT_NAME.get(method, method)

    def align_time(self, times):
        if times.size == 0:
            return times, 0
        aligned = times - times[0]
        return aligned, aligned[-1]

    def _bag_path_for(self, method, traj):
        rt = self.robot_type
        d = self.bag_dir
        if rt == "xarm":
            suffix = "_modified" if self.modified_bag_bool else ""
            return os.path.join(d, f"{method}_{traj}{suffix}.bag")
        elif rt == "xarm_sim":
            return os.path.join(d, f"xarm_sim_{method}_{traj}.bag")
        elif rt == "xarm_sim_v2":
            return os.path.join(d, f"xarm_sim_gamma_0_1_{method}_{traj}.bag")
        elif rt == "panda":
            suffix = "_modified" if self.modified_bag_bool else ""
            return os.path.join(d, f"panda_sim_{method}_{traj}{suffix}.bag")
        elif rt == "kinova":
            return os.path.join(d, f"gen3_sim_{method}_{traj}.bag")
        elif rt == "kinova_v2":
            # adjusted bags use a slightly different stem
            return os.path.join(d, f"kinova_{method}_{traj}.bag")
        elif rt == "kinova_fc":
            return os.path.join(d, f"kinova_{method}_{traj}.bag")
        elif rt == "puma":
            return os.path.join(d, f"puma_sim_{method}_{traj}.bag")
        elif rt == "xarm_real":
            return os.path.join(d, f"xarm_real_{method}_{traj}.bag")
        elif rt == "xarm_real_spacemouse":
            return os.path.join(d, f"xarm_spacemouse_{method}_{traj}.bag")
        return None

    def _bag_key_for(self, method, traj):
        rt = self.robot_type
        if rt in ("xarm_sim", "xarm_sim_v2"):
            return f"xarm_sim_{method}_{traj}"
        elif rt == "panda":
            return f"panda_sim_{method}_{traj}"
        elif rt == "xarm_real_spacemouse":
            return f"xarm_spacemouse_{method}_{traj}"
        elif rt == "puma":
            return f"puma_sim_{method}_{traj}"
        return None

    def _get_time_window(self, method, traj):
        """Get (start, end) time for a method+traj, checking time_adjustments."""
        bag_key = self._bag_key_for(method, traj)
        if bag_key and hasattr(self, 'time_adjustments') and bag_key in self.time_adjustments:
            return (self.time_adjustments[bag_key]["start_time"],
                    self.time_adjustments[bag_key]["end_time"])
        return self.plot_start_time, self.plot_end_time

    def _filter_time(self, ts, data, t_start, t_end):
        """Filter to [t_start, t_end). Keep absolute times if xstart is set."""
        mask = (ts >= t_start) & (ts < t_end)
        if self._xstart_explicit is not None:
            return ts[mask], data[mask]
        return ts[mask] - t_start, data[mask]

    def _apply_shading(self, ax, max_duration):
        """Add alternating background shading to mark trajectory segments."""
        if not self.highlight_regions:
            return

        def _normalize(regions):
            if regions is None:
                return []
            if len(regions) == 2 and not isinstance(regions[0], (tuple, list)):
                regions = [tuple(regions)]
            return sorted([tuple(r) for r in regions], key=lambda r: r[0])

        yellow_regions = _normalize(self._yellow_region)
        blue_regions = _normalize(self._blue_region)

        # Custom regions override default pattern
        if yellow_regions or blue_regions:
            # Gray background everywhere first
            ax.axvspan(0, max_duration, color=shading_colors['light_gray'], alpha=0.5, zorder=0)
            # Blue regions
            for y0, y1 in blue_regions:
                ax.axvspan(y0, min(y1, max_duration),
                           color=shading_colors['light_blue'], alpha=0.7, zorder=0)
            # Yellow regions on top
            for y0, y1 in yellow_regions:
                ax.axvspan(y0, min(y1, max_duration),
                           color=shading_colors['light_yellow'], alpha=0.7, zorder=0)
            return
        iv = self.interval
        shade_seq = ['light_gray', 'light_blue', 'light_yellow', 'light_blue', 'light_gray']
        for s_idx, color_key in enumerate(shade_seq):
            x0 = s_idx * iv
            x1 = (s_idx + 1) * iv
            if x0 >= max_duration:
                break
            ax.axvspan(x0, min(x1, max_duration),
                       color=shading_colors[color_key], alpha=0.5, zorder=0)

    def _get_singular_intervals(self, extracted_data, traj):
        """Find time intervals where ANY method's manipulability < threshold.
        Returns list of (t_start, t_end) tuples in shifted time coordinates."""
        if self.singularity_manip_threshold is None:
            return []

        thresh = self.singularity_manip_threshold
        intervals = []

        for method, d in extracted_data.items():
            manip_ts_aligned, _ = d['manip_ts']
            manip_data = d['manip_data']
            if manip_ts_aligned.size == 0:
                continue

            t_start, t_end = self._get_time_window(method, traj)
            m_t, m_data = self._filter_time(manip_ts_aligned, manip_data, t_start, t_end)
            if m_t.size == 0:
                continue

            # Find contiguous regions below threshold
            below = m_data < thresh
            in_region = False
            region_start = 0.0
            for i in range(len(below)):
                if below[i] and not in_region:
                    region_start = m_t[i]
                    in_region = True
                elif not below[i] and in_region:
                    intervals.append((region_start, m_t[i]))
                    in_region = False
            if in_region:
                intervals.append((region_start, m_t[-1]))

        # Merge overlapping intervals
        if not intervals:
            return []
        intervals.sort()
        merged = [intervals[0]]
        for start, end in intervals[1:]:
            if start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        return merged

    def _apply_singular_shading(self, ax, singular_intervals):
        """Draw light red vertical bands for near-singular regions."""
        for t0, t1 in singular_intervals:
            ax.axvspan(t0, t1, color='#FFCCCC', alpha=0.6, zorder=0)

    def _format_ax(self, ax):
        """Apply consistent axis formatting."""
        ax.grid(True, linestyle='--', alpha=0.4, linewidth=0.6)
        ax.tick_params(axis='x', which='major', labelsize=22, width=1.0)
        ax.tick_params(axis='y', which='major', labelsize=18, width=1.0)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontweight('bold')
        for spine in ax.spines.values():
            spine.set_linewidth(1.2)

    # ── Main processing loop ───────────────────────────────────────────────
    def process_bag_files(self):
        print(f"\n{'='*60}")
        print(f"  Robot type    : {self.robot_type}")
        print(f"  Bag directory : {self.bag_dir}")
        print(f"  Trajectories  : {self.trajectories}")
        print(f"  Methods       : {self.methods}")
        print(f"  Save figures  : {self.save_figures_bool}")
        print(f"{'='*60}\n")

        for traj in self.trajectories:
            print(f"--- Trajectory: {traj} ---")
            extracted_data = {}

            for method in self.methods:
                bag_path = self._bag_path_for(method, traj)
                if not bag_path or not os.path.exists(bag_path):
                    print(f"  [SKIP] {bag_path} not found")
                    continue

                print(f"  Reading: {os.path.basename(bag_path)}")
                with Reader(bag_path) as reader:
                    take = extract_start_time(reader, index=self._start_here_index)

                    target_ts, target_data = extract_pose_stamped_positions(reader, '/current_target_pose')
                    if target_ts.size == 0:
                        # Fallback for bags that use /target_pose
                        target_ts, target_data = extract_pose_stamped_positions(reader, '/target_pose')
                    if target_ts.size > 0 and take > 0:
                        mask = target_ts >= take
                        target_ts, target_data = target_ts[mask], target_data[mask]

                    pose_ts, pose_error = extract_pose_stamped_positions(reader, '/pose_error')
                    if pose_ts.size > 0 and take > 0:
                        mask = pose_ts >= take
                        pose_ts, pose_error = pose_ts[mask], pose_error[mask]

                    orient_ts, orient_error = extract_vector3(reader, '/orientation_error')
                    if orient_ts.size > 0 and take > 0:
                        mask = orient_ts >= take
                        orient_ts, orient_error = orient_ts[mask], orient_error[mask]

                    ee_ts, ee_data = extract_pose_stamped_positions(reader, '/current_end_effector_pose')
                    if ee_ts.size > 0 and take > 0:
                        mask = ee_ts >= take
                        ee_ts, ee_data = ee_ts[mask], ee_data[mask]

                    # Use inverse condition number if requested, else manipulability
                    metric_topic = '/inverse_cond_number' if self._use_inverse_cond else '/manip_measure'
                    manip_ts, manip_data = extract_float64(reader, metric_topic)
                    if manip_ts.size > 0 and take > 0:
                        mask = manip_ts >= take
                        manip_ts, manip_data = manip_ts[mask], manip_data[mask]

                    joint_ts, joint_data = extract_joint_states(reader)
                    if joint_ts.size > 0 and take > 0:
                        mask = joint_ts >= take
                        joint_ts, joint_data = joint_ts[mask], joint_data[mask]

                # Detect crashed methods (joint_states only, no pose data)
                crashed = False
                if self.robot_type == "kinova":
                    if pose_ts.size == 0:
                        if joint_ts.size > 0:
                            crashed = True
                            print(f"    [CRASHED] Only joint_states present — marking as crashed")
                        else:
                            print(f"    [SKIP] No data at all")
                            continue
                else:
                    if target_ts.size == 0 or ee_ts.size == 0:
                        if joint_ts.size > 0:
                            crashed = True
                            print(f"    [CRASHED] Only joint_states present — marking as crashed")
                        else:
                            print(f"    [SKIP] No data at all")
                            continue

                # Align all topics across methods.
                # Prefer /start_here timestamp if available (explicit alignment marker).
                # Otherwise fall back to first waypoint change in x.
                if take > 0:
                    t0 = take
                elif target_ts.size > 0 and target_data.size > 0:
                    x_target = target_data[:, 0]
                    changes = np.where(np.abs(np.diff(x_target)) > 0.01)[0]
                    if len(changes) > 0:
                        t0 = target_ts[changes[0]]
                    else:
                        t0 = target_ts[0]
                else:
                    t0 = 0.0

                # Apply additional time shift if requested
                t0 += self._tshift

                def _align_to(ts):
                    if ts.size == 0:
                        return ts, 0
                    aligned = ts - t0
                    return aligned, aligned[-1]

                pose_error_norm = np.linalg.norm(pose_error, axis=1) if pose_error.size else np.array([])
                orient_error_norm = np.linalg.norm(orient_error, axis=1) if orient_error.size else np.array([])

                extracted_data[method] = {
                    'target_ts': _align_to(target_ts),
                    'target_data': target_data,
                    'pose_ts': _align_to(pose_ts),
                    'pose_error': pose_error,
                    'pose_error_norm': pose_error_norm,
                    'orient_ts': _align_to(orient_ts),
                    'orient_error': orient_error,
                    'orient_error_norm': orient_error_norm,
                    'ee_ts': _align_to(ee_ts),
                    'ee_data': ee_data,
                    'manip_ts': _align_to(manip_ts),
                    'manip_data': manip_data,
                    'joint_ts': _align_to(joint_ts),
                    'joint_data': joint_data,
                    'crashed': crashed,
                }
                print(f"    OK ({pose_ts.size} pose, {manip_ts.size} manip, {joint_ts.size} joint msgs)")

            if not extracted_data:
                print(f"  No valid data for trajectory '{traj}', skipping.\n")
                continue

            if self.robot_type != "kinova":
                self._plot_target_positions(traj, extracted_data)
            self._plot_errors_and_manip(traj, extracted_data)
            self._plot_joint_trajectories(traj, extracted_data)

        print("\nAll done.")

    # ── Plot 1: Per-method reference + EE tracking per axis ────────────────
    def _plot_target_positions(self, traj, extracted_data):
        fig, axs = plt.subplots(3, 1, figsize=(10, 11), sharex=True)

        # Each method has its own reference (e.g. 1mm ahead of its own EE)
        for method, d in extracted_data.items():
            if d.get('crashed'):
                continue

            t_start, t_end = self._get_time_window(method, traj)
            color, ls = _method_color(method)
            label = self.format_method_name(method)

            # Per-method reference (dashed, thinner)
            tgt_ts_aligned, _ = d['target_ts']
            if tgt_ts_aligned.size > 0 and d['target_data'].size > 0:
                tgt_t, tgt_xyz = self._filter_time(tgt_ts_aligned, d['target_data'], t_start, t_end)
                if tgt_t.size > 0:
                    for i in range(3):
                        axs[i].plot(tgt_t, tgt_xyz[:, i],
                                    color=color, linestyle='--',
                                    linewidth=2.5, alpha=0.6)

            # Per-method actual EE position (solid)
            ee_ts_aligned, _ = d['ee_ts']
            if ee_ts_aligned.size > 0 and d['ee_data'].size > 0:
                ee_t, ee_xyz = self._filter_time(ee_ts_aligned, d['ee_data'], t_start, t_end)
                if ee_t.size > 0:
                    for i in range(3):
                        axs[i].plot(ee_t, ee_xyz[:, i], label=label if i == 0 else None,
                                    color=color, linestyle=ls, linewidth=3.5)

        # Determine x-limit from actual data
        data_tmax = max(
            (d['target_ts'][1] for d in extracted_data.values() if d['target_ts'][0].size > 0),
            default=1.0
        )

        ylabels = [r'$x$ (m)', r'$y$ (m)', r'$z$ (m)']
        for i, ax in enumerate(axs):
            ax.set_ylabel(ylabels[i], fontsize=18, fontweight='bold')
            x_end = self._xlim_explicit if self._xlim_explicit else data_tmax * 1.02
            ax.set_xlim(self.plot_start_time, x_end)
            self._format_ax(ax)
        axs[-1].set_xlabel('Time (s)', fontsize=22, fontweight='bold', loc='left')

        traj_label = self.traj_name_plot.get(traj, traj)
        fig.tight_layout()
        _shared_legend(fig, list(axs))
        fig.subplots_adjust(bottom=0.20)

        if self.save_figures_bool:
            self._save_fig(fig, f"{self.robot_type}_target_poses_{traj}")
        plt.show()

    # ── Plot 2: Errors + Manipulability (main comparison figure) ───────────
    def _plot_errors_and_manip(self, traj, extracted_data):
        is_kinova = self.robot_type == "kinova"

        if is_kinova:
            fig, raw_axs = plt.subplots(3, 1, figsize=(10, 9), sharex=True,
                                        gridspec_kw={'height_ratios': [1.2, 1, 1]})
            axs = [None] + list(raw_axs)
        else:
            fig, raw_axs = plt.subplots(4, 1, figsize=(10, 12), sharex=True,
                                        gridspec_kw={'height_ratios': [1, 1.2, 1, 1]})
            axs = list(raw_axs)

        plotted_pos = False
        max_duration = 0
        crashed_methods = []

        for method, d in extracted_data.items():
            t_start, t_end = self._get_time_window(method, traj)

            label = self.format_method_name(method)
            color, ls = _method_color(method)

            # Handle crashed methods: add to legend as ghost line, no data
            if d.get('crashed'):
                crashed_methods.append(label)
                # Ghost line so it appears in the legend
                for ax_idx in [1, 2, 3]:
                    if axs[ax_idx] is not None:
                        axs[ax_idx].plot([], [], label=f"{label} (crashed)",
                                         linewidth=4.0, linestyle=ls, color=color)
                continue

            pose_ts_aligned, _ = d['pose_ts']
            orient_ts_aligned, _ = d['orient_ts']
            manip_ts_aligned, _ = d['manip_ts']
            target_ts_aligned, _ = d['target_ts']

            p_t, p_err_norm = self._filter_time(pose_ts_aligned, d['pose_error_norm'], t_start, t_end)
            o_t, o_err_norm = self._filter_time(orient_ts_aligned, d['orient_error_norm'], t_start, t_end)
            m_t, m_data = self._filter_time(manip_ts_aligned, d['manip_data'], t_start, t_end)

            # Track max duration from actual data, not config
            for ts in (p_t, o_t, m_t):
                if ts.size > 0 and ts[-1] > max_duration:
                    max_duration = ts[-1]

            # Plot target position (once, using the method with the longest data)
            if not is_kinova and not plotted_pos and target_ts_aligned.size > 0:
                # Find the method with the most target data points
                best_method = max(extracted_data.keys(),
                                  key=lambda m: extracted_data[m]['target_ts'][0].size)
                best_d = extracted_data[best_method]
                best_ts, _ = best_d['target_ts']
                best_t_start, best_t_end = self._get_time_window(best_method, traj)
                tt, td = self._filter_time(best_ts, best_d['target_data'], best_t_start, best_t_end)
                mask2 = tt > 0
                if mask2.any():
                    axs[0].plot(tt[mask2], td[mask2, 0], label=r"$x_{ref}$",
                                linewidth=4.0, color=_COLORS['target_x'])
                    axs[0].plot(tt[mask2], td[mask2, 1], label=r"$y_{ref}$",
                                linewidth=4.0, color=_COLORS['target_y'])
                    axs[0].plot(tt[mask2], td[mask2, 2], label=r"$z_{ref}$",
                                linewidth=4.0, color=_COLORS['target_z'])
                    plotted_pos = True

            axs[1].plot(p_t, p_err_norm, label=label, linewidth=4.0,
                        linestyle=ls, color=color)
            axs[2].plot(o_t, o_err_norm, label=label, linewidth=4.0,
                        linestyle=ls, color=color)
            axs[3].plot(m_t, m_data, label=label, linewidth=4.0,
                        linestyle=ls, color=color)

        # Zero-lines on error plots and manipulability
        for idx in [1, 2, 3]:
            if axs[idx] is not None:
                axs[idx].axhline(y=0, color='black', linewidth=1.0, linestyle='-', alpha=0.4, zorder=5)

        # ── Axis formatting ────────────────────────────────────────────────
        # Y-labels
        ylabel_map = {
            0: r'Reference Position (m)',
            1: r'Position Error (m)',
            2: r'Orientation Error (rad)',
            3: r'Inverse Cond. Number' if self._use_inverse_cond else r'Manipulability $w$',
        }
        x_end = self._xlim_explicit if self._xlim_explicit else max_duration * 1.02
        singular_intervals = self._get_singular_intervals(extracted_data, traj)
        for i, ax in enumerate(axs):
            if ax is None:
                continue
            ax.set_xlim(self.plot_start_time, x_end)
            ax.set_ylabel(ylabel_map[i], fontsize=18, fontweight='bold')
            self._format_ax(ax)
            self._apply_shading(ax, x_end)
            self._apply_singular_shading(ax, singular_intervals)

        axs[3].set_xlabel('Time (s)', fontsize=22, fontweight='bold', loc='left')

        # Mark threshold line on manipulability plot
        if self.singularity_manip_threshold is not None:
            axs[3].axhline(y=self.singularity_manip_threshold, color='red',
                           linewidth=1.0, linestyle=':', alpha=0.7, label=r'$w$ threshold')

        # Y-limit adjustments for error plots
        for i, ax in enumerate(axs):
            if ax is None or i == 3 or i == 0:
                continue
            if self.plot_all_methods:
                continue
            y_min, y_max = ax.get_ylim()
            # Clamp error plots to y_min = 0 (errors are non-negative)
            y_min = 0
            # max_*_error is an OVERRIDE — forces the y-axis max when set
            if i == 1 and self.max_position_error_y is not None:
                y_max = self.max_position_error_y
            elif i == 2 and self.max_orient_error_y is not None:
                y_max = self.max_orient_error_y
            # Ensure a minimum visible range so flat/near-zero data still shows
            if y_max <= 1e-9:
                y_max = 0.01
            ax.set_ylim(y_min, y_max)

        fig.tight_layout()

        # Two bottom legends centered: refs on center-left, methods on center-right
        # 1) Ref legend
        if not is_kinova and axs[0] is not None:
            ref_handles, ref_labels = axs[0].get_legend_handles_labels()
            if ref_handles:
                fig.legend(ref_handles, ref_labels,
                           loc='lower center',
                           bbox_to_anchor=(0.28, 0.0),
                           ncol=len(ref_labels),
                           fontsize=34, framealpha=0.92, edgecolor='0.7',
                           handlelength=2.5, borderpad=1.0,
                           prop={'weight': 'bold', 'size': 34})

        # 2) Method legend
        method_axs = [ax for ax in axs[1:] if ax is not None]
        _shared_legend_right(fig, method_axs)

        # Annotate crashed methods on the position error subplot
        if crashed_methods and axs[1] is not None:
            crash_text = " · ".join([f"{m}: simulator crashed" for m in crashed_methods])
            axs[1].text(0.5, 0.95, crash_text,
                        transform=axs[1].transAxes,
                        ha='center', va='top',
                        fontsize=18, fontweight='bold',
                        color='#B71C1C',
                        bbox=dict(boxstyle='round,pad=0.4',
                                  facecolor='#FFEBEE',
                                  edgecolor='#B71C1C',
                                  linewidth=1.5))

        fig.subplots_adjust(bottom=0.20, hspace=0.15)

        if self.save_figures_bool:
            self._save_fig(fig, f"{self.robot_type}_errors_manip_{traj}")
        plt.show()

    # ── Plot 3: Joint-space trajectories (new — requested by R2) ───────────
    def _plot_joint_trajectories(self, traj, extracted_data):
        """Plot joint positions over time for each method (if joint data exists)."""
        has_joints = any(d['joint_data'].size > 0
                         for d in extracted_data.values()
                         if isinstance(d['joint_data'], np.ndarray))
        if not has_joints:
            return

        # Determine number of joints from first available
        n_joints = 0
        for d in extracted_data.values():
            if isinstance(d['joint_data'], np.ndarray) and d['joint_data'].size > 0:
                n_joints = d['joint_data'].shape[1]
                break
        if n_joints == 0:
            return

        # Filter to selected joints if requested (1-indexed input → 0-indexed)
        if self._joints_filter:
            joint_indices = [j - 1 for j in self._joints_filter if 1 <= j <= n_joints]
        else:
            joint_indices = list(range(n_joints))
        n_plots = len(joint_indices)
        if n_plots == 0:
            return

        fig, axs = plt.subplots(n_plots, 1, figsize=(10, 2.5 * n_plots), sharex=True)
        if n_plots == 1:
            axs = [axs]

        max_duration = 0
        for method, d in extracted_data.items():
            jt_aligned, _ = d['joint_ts']
            jd = d['joint_data']
            if not isinstance(jd, np.ndarray) or jd.size == 0:
                continue

            t_start, t_end = self._get_time_window(method, traj)

            mask = (jt_aligned >= t_start) & (jt_aligned < t_end)
            t_shifted = jt_aligned[mask] - t_start

            if t_shifted.size > 0 and t_shifted[-1] > max_duration:
                max_duration = t_shifted[-1]
            jd_filtered = jd[mask]

            label = self.format_method_name(method)
            color, ls = _method_color(method)

            for plot_idx, j in enumerate(joint_indices):
                if j < jd_filtered.shape[1]:
                    axs[plot_idx].plot(t_shifted, jd_filtered[:, j], label=label,
                                       linewidth=4.0, color=color, linestyle=ls)

        x_end = self._xlim_explicit if self._xlim_explicit else max_duration * 1.02
        singular_intervals = self._get_singular_intervals(extracted_data, traj)
        for plot_idx, j in enumerate(joint_indices):
            ax = axs[plot_idx]
            ax.set_ylabel(rf'$q_{{{j+1}}}$ (rad)', fontsize=18, fontweight='bold')
            ax.set_xlim(self.plot_start_time, x_end)
            self._format_ax(ax)
            self._apply_shading(ax, x_end)
            self._apply_singular_shading(ax, singular_intervals)

        axs[-1].set_xlabel('Time (s)', fontsize=22, fontweight='bold', loc='left')

        traj_label = self.traj_name_plot.get(traj, traj)
        fig.tight_layout()
        _shared_legend(fig, list(axs))
        fig.subplots_adjust(bottom=0.14, hspace=0.12)

        if self.save_figures_bool:
            self._save_fig(fig, f"{self.robot_type}_joint_trajectories_{traj}")
        plt.show()

    # ── Save helper ────────────────────────────────────────────────────────
    def _save_fig(self, fig, name):
        os.makedirs(self.data_figure_folder, exist_ok=True)
        png_path = os.path.join(self.data_figure_folder, name + ".png")
        pdf_path = os.path.join(self.data_figure_folder, name + ".pdf")
        fig.savefig(png_path, dpi=300, bbox_inches='tight')
        fig.savefig(pdf_path, format="pdf", bbox_inches='tight')
        print(f"  Saved: {png_path}")
        print(f"  Saved: {pdf_path}")


# ── CLI entry point ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Standalone JParse bag file plotter (no ROS required).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python3 data_plotter_standalone.py --robot_type kinova
  python3 data_plotter_standalone.py --robot_type xarm_sim --save_figures
  python3 data_plotter_standalone.py --robot_type puma
  python3 data_plotter_standalone.py --robot_type xarm --modified_bag
""",
    )
    parser.add_argument('--robot_type', required=True,
                        choices=['xarm', 'xarm_sim', 'xarm_sim_v2', 'panda', 'kinova',
                                 'kinova_v2', 'kinova_fc', 'puma', 'xarm_real',
                                 'xarm_real_spacemouse'],
                        help='Robot type to process')
    parser.add_argument('--save_figures', action='store_true',
                        help='Save figures as PNG and PDF')
    parser.add_argument('--modified_bag', action='store_true',
                        help='Use modified bag files')
    parser.add_argument('--bag_directory', type=str, default=None,
                        help='Override bag file directory')
    parser.add_argument('--methods', nargs='+', default=None,
                        help='Override methods list (e.g. --methods JacobianPseudoInverse JParse)')
    parser.add_argument('--trajectories', nargs='+', default=None,
                        help='Override trajectories list (e.g. --trajectories line_extended_keypoints)')
    parser.add_argument('--max_orient_error', type=float, default=None,
                        help='Max y-axis for orientation error plot (e.g. --max_orient_error 1.5)')
    parser.add_argument('--max_pos_error', type=float, default=None,
                        help='Max y-axis for position error plot')
    parser.add_argument('--xstart', type=float, default=None,
                        help='Start x-axis time in seconds (e.g. --xstart 100)')
    parser.add_argument('--xlim', type=float, default=None,
                        help='End x-axis time in seconds (e.g. --xlim 200)')
    parser.add_argument('--tshift', type=float, default=None,
                        help='Shift aligned data by N seconds (e.g. --tshift 20 to skip first 20s)')
    parser.add_argument('--singularity_threshold', type=float, default=None,
                        help='Manipulability threshold for marking singular regions (e.g. --singularity_threshold 0.005)')
    parser.add_argument('--use_inverse_cond', action='store_true',
                        help='Use inverse condition number instead of manipulability measure')
    parser.add_argument('--joints', nargs='+', type=int, default=None,
                        help='1-indexed joint numbers to plot (e.g. --joints 2 6)')
    parser.add_argument('--start_here_index', type=int, default=0,
                        help='Which /start_here marker to use as t0 (0-indexed, default 0)')
    parser.add_argument('--yellow_region', nargs='+', type=float, default=None,
                        help='Yellow shading region(s) as pairs of START END (e.g. --yellow_region 19 39 59 79)')
    parser.add_argument('--blue_region', nargs='+', type=float, default=None,
                        help='Blue shading region(s) as pairs of START END (e.g. --blue_region 40 60)')
    args = parser.parse_args()

    BagFileProcessor(
        robot_type=args.robot_type,
        save_figures=args.save_figures,
        modified_bag=args.modified_bag,
        bag_directory=args.bag_directory,
        methods_override=args.methods,
        trajectories_override=args.trajectories,
        max_orient_error_y=args.max_orient_error,
        max_position_error_y=args.max_pos_error,
        xstart=args.xstart,
        xlim=args.xlim,
        tshift=args.tshift,
        singularity_threshold=args.singularity_threshold,
        use_inverse_cond=args.use_inverse_cond,
        joints=args.joints,
        start_here_index=args.start_here_index,
        yellow_region=(
            [tuple(args.yellow_region[i:i+2]) for i in range(0, len(args.yellow_region), 2)]
            if args.yellow_region else None
        ),
        blue_region=(
            [tuple(args.blue_region[i:i+2]) for i in range(0, len(args.blue_region), 2)]
            if args.blue_region else None
        ),
    )


if __name__ == "__main__":
    main()
