"""
Shared utilities to analyze CAT experiments.

Key features
- Discovers per-run folders under experiments/<EXPERIMENT_NAME>
- Loads val_acc.npy / val_loss.npy and cost logs (cat_log.csv OR log.csv)
- Computes cumulative calculations using your logic:
    * prefer cat_log.csv['flops_cost']
    * else use log.csv['D'] * multiplier
        - Adam: *15
        - SGD: *3
        - CoordinateDescentSGD: *3 * cd_block_frac
        - fallback: ones
- Parses parameters from folder names: key=value__... (keeps types)
- Builds per-run DataFrame with arrays for val_acc, val_loss, cum_calcs
- Provides plotting helpers that SAVE figures to .../analysis/
"""

from __future__ import annotations
import os, re, json
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

# -------------------------
# Parsing & loading helpers
# -------------------------

COMMON_KEYS = {'T0_input', 'a_t_pct', 'debug', 'estimator_type', 'gamma', 'lr', 'run'}

def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)

def parse_keyvals_from_name(exp_str: str) -> Dict[str, object]:
    """
    turn 'k=v__k2=v2__...' into dict with typed values.
    retains ALL keys (common and non-common); you can drop later.
    """
    out = {}
    for seg in exp_str.split('__'):
        if '=' not in seg: 
            continue
        k, v = seg.split('=', 1)
        low = v.lower()
        # booleans
        if low == 'true' or low == 'false':
            out[k] = (low == 'true')
            continue
        # ints / floats
        try:
            out[k] = int(v)
            continue
        except ValueError:
            pass
        try:
            out[k] = float(v)
            continue
        except ValueError:
            pass
        out[k] = v
    return out

def _read_np(path: str) -> Optional[np.ndarray]:
    try:
        return np.load(path)
    except Exception:
        return None

def _read_log_steps(run_dir: str, exp_name: str, params: Dict[str, object]) -> Optional[np.ndarray]:
    """
    Return PER-EPOCH step costs (not cumulative) to match your aggregator.
    Priority: 
    1. Unified log.csv['flops_total'] (new format)
    2. cat_log.csv['flops_cost'] (legacy CAT)
    3. log.csv with heuristics (legacy generic)
    """
    unified_log = os.path.join(run_dir, 'log.csv')
    catlog = os.path.join(run_dir, 'cat_log.csv')
    
    # 1) Try new unified log format first
    if os.path.exists(unified_log):
        try:
            df = pd.read_csv(unified_log)
            # Check if this is the new unified format (has step-level data)
            if 'flops_total' in df.columns and 'step' in df.columns:
                # Group by epoch and sum flops_total per epoch
                if 'epoch' in df.columns:
                    epoch_groups = df.groupby('epoch')['flops_total'].sum()
                    return epoch_groups.values
                else:
                    # If no epoch column, return per-step costs
                    return df['flops_total'].values
            # Check for legacy cat format in unified log
            elif 'flops_cost' in df.columns:
                return df['flops_cost'].values
        except Exception as e:
            print(f"Warning: Could not read unified log.csv for {run_dir}: {e}")
            pass

    # 2) Fallback to CAT-specific log (legacy)
    if os.path.exists(catlog):
        try:
            df = pd.read_csv(catlog)
            if 'flops_cost' in df.columns:
                steps = df['flops_cost'].values
                return steps
        except Exception:
            pass

    # 3) Final fallback to generic log with heuristics (legacy)
    if os.path.exists(unified_log):
        try:
            df = pd.read_csv(unified_log)
            if 'D' in df.columns:
                base = df['D'].values.astype(float)
                # heuristic multipliers per your snippet
                exp_lower = exp_name.lower()
                est = str(params.get('estimator_type', '')).lower()
                cd_frac = params.get('cd_block_frac', None)
                # normalize class names if they appear as objects
                def tag_contains(s, needle):
                    return needle in s

                if tag_contains(exp_lower, 'adam') or tag_contains(est, 'adam'):
                    return base * 15.0
                if tag_contains(exp_lower, 'sgd') or tag_contains(est, 'sgd'):
                    return base * 3.0
                if tag_contains(exp_lower, 'coordinatedescentsgd') or tag_contains(est, 'coordinatedescentsgd'):
                    try:
                        frac = float(cd_frac) if cd_frac is not None else 1.0
                    except Exception:
                        frac = 1.0
                    return base * 3.0 * frac
                # unknown baseline: return as-is
                return base
        except Exception:
            pass

    # 3) Could not read steps
    return None

def discover_runs(base_dir: str) -> List[str]:
    if not os.path.isdir(base_dir):
        return []
    subdirs = []
    for d in os.listdir(base_dir):
        full = os.path.join(base_dir, d)
        if os.path.isdir(full) and d not in {'aggregate', 'analysis'}:
            subdirs.append(full)
    return sorted(subdirs)

def load_runs_df(base_dir: str) -> pd.DataFrame:
    """
    Build a tidy per-run dataframe.
    Columns:
      exp_name, run_path, params(json), estimator_type(str),
      val_acc(ndarray), val_loss(ndarray), steps(ndarray), cum_calcs(ndarray),
      best_val_acc(float), accumulated_calculations(int), acc_per_calc(float),
      lr(str), a_t(str), T0_input(str), run(str), plus expanded parameter columns.
    """
    rows = []
    runs = discover_runs(base_dir)
    if not runs:
        return pd.DataFrame()

    for run_dir in runs:
        exp_name = os.path.basename(run_dir)
        params = parse_keyvals_from_name(exp_name)

        acc = _read_np(os.path.join(run_dir, 'val_acc.npy'))
        loss = _read_np(os.path.join(run_dir, 'val_loss.npy'))
        if acc is None or loss is None:
            # skip incomplete run
            continue

        steps = _read_log_steps(run_dir, exp_name, params)
        if steps is None or len(steps) != len(acc):
            # fallback: ones
            steps = np.ones_like(acc, dtype=float)
        cum = np.cumsum(steps)
        best_acc = float(np.nanmax(acc))
        total_calc = int(np.nansum(steps))
        acc_per_calc = (best_acc / total_calc) if total_calc > 0 else np.nan

        # string for estimator type (massage common cases)
        est = str(params.get('estimator_type', ''))
        # If it's a class repr, try to keep only final token
        if '.' in est and "<" not in est and ">" not in est:
            est = est.split('.')[-1]
        # Clean common torch class repr cases
        est = est.replace("<class '", '').replace("'>", '')

        row = {
            'exp_name': exp_name,
            'run_path': run_dir,
            'params_raw': params,
            'estimator_type': est,
            'val_acc': acc,
            'val_loss': loss,
            'steps': steps,
            'cum_calcs': cum,
            'best_val_acc': best_acc,
            'accumulated_calculations': total_calc,
            'acc_per_calc': acc_per_calc,
            # convenient selects
            'lr': str(params.get('lr', '')),
            'a_t': str(params.get('a_t_pct', '')),
            'T0_input': str(params.get('T0_input', '')),
            'run': str(params.get('run', '')),
        }
        # expand param dict into columns (non-destructive)
        for k, v in params.items():
            safe = k
            if safe in row:
                safe = f'param__{k}'
            row[safe] = v
        rows.append(row)

    df = pd.DataFrame(rows)
    return df.sort_values('exp_name').reset_index(drop=True)


def load_unified_metrics_df(base_dir: str, run_name: str = None) -> pd.DataFrame:
    """
    Load unified metrics from log.csv files.
    
    Args:
        base_dir: Base directory containing experiments
        run_name: Optional specific run name. If provided, loads only that run.
                 If None, loads all runs. Use "." to load from base_dir directly.
    
    Returns:
        DataFrame with step-level metrics including CAT-specific data.
    """
    if run_name == ".":
        # Load directly from base_dir
        unified_log = os.path.join(base_dir, 'log.csv')
        if os.path.exists(unified_log):
            try:
                df = pd.read_csv(unified_log)
                df['exp_name'] = os.path.basename(base_dir)
                return df
            except Exception as e:
                print(f"Error loading {unified_log}: {e}")
                return pd.DataFrame()
        else:
            return pd.DataFrame()
    
    if run_name is not None:
        # Load specific run
        run_dir = os.path.join(base_dir, run_name)
        unified_log = os.path.join(run_dir, 'log.csv')
        if os.path.exists(unified_log):
            try:
                df = pd.read_csv(unified_log)
                df['exp_name'] = run_name
                return df
            except Exception as e:
                print(f"Error loading {unified_log}: {e}")
                return pd.DataFrame()
        else:
            return pd.DataFrame()
    
    # Load all runs
    rows = []
    runs = discover_runs(base_dir)
    if not runs:
        return pd.DataFrame()

    for run_dir in runs:
        exp_name = os.path.basename(run_dir)
        params = parse_keyvals_from_name(exp_name)
        
        # Try to load unified log.csv
        unified_log = os.path.join(run_dir, 'log.csv')
        if not os.path.exists(unified_log):
            continue
            
        try:
            df = pd.read_csv(unified_log)
            # Add experiment metadata to each row
            df['exp_name'] = exp_name
            df['run_path'] = run_dir
            
            # Add parsed parameters as columns
            for k, v in params.items():
                df[f'param_{k}'] = v
                
            # Convert estimator_type to string for consistency
            est = str(params.get('estimator_type', ''))
            if '.' in est and "<" not in est and ">" not in est:
                est = est.split('.')[-1]
            est = est.replace("<class '", '').replace("'>", '')
            df['estimator_type'] = est
            
            rows.append(df)
        except Exception as e:
            print(f"Warning: Could not load unified metrics for {run_dir}: {e}")
            continue
    
    if not rows:
        return pd.DataFrame()
        
    # Combine all experiments
    combined_df = pd.concat(rows, ignore_index=True)
    return combined_df.sort_values(['exp_name', 'step']).reset_index(drop=True)


# -------------------------
# Plotting utilities
# -------------------------

def _savefig(path: str) -> None:
    ensure_dir(os.path.dirname(path))
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()

def shaded_epoch_plot(
    df: pd.DataFrame,
    group_cols: List[str],
    title: str,
    out_path: str,
    # --- style controls (match shaded_acc_vs_calc) ---
    color_by: Optional[str] = None,              # e.g. 'a_t' for gradient
    cmap: str = "viridis",
    color_range: Optional[Tuple[float, float]] = None,  # (vmin, vmax) to keep scales consistent across plots
    show_colorbar: bool = True,                  # only when color_by is numeric
    linestyle_by: Optional[str] = None,          # e.g. 'r_max'
    linestyle_map: Optional[Dict[Any, str]] = None,      # e.g. {2:'-', 8:'--'}
    linestyle_cycle: Tuple[str, ...] = ("-", "--", "-.", ":"),  # fallback cycle
    # --- legacy arg kept for compatibility ---
    color_col: Optional[str] = None,             # DEPRECATED: use color_by instead
    with_legend: bool = True,
    number_cols: int = 2,
) -> None:
    """
    Mean ± std over epochs for groups; expects df rows each with 'val_acc' 1D array.
    Styling matches shaded_acc_vs_calc:
      - numeric color_by -> gradient + colorbar
      - categorical color_by -> evenly spaced colours
      - linestyle_by -> explicit map or automatic cycle
    """
    # Back-compat shim
    if color_by is None and color_col is not None:
        color_by = color_col

    plt.figure(figsize=(9, 6))
    if not group_cols:
        group_cols = ['estimator_type']

    # ----- prepare colour mapping -----
    use_color = color_by is not None and color_by in df.columns
    is_numeric_color = False
    color_map = None
    color_norm = None
    cat_color_lookup: Dict[str, Any] = {}

    if use_color:
        color_map = get_cmap(cmap)
        numeric_series = pd.to_numeric(df[color_by], errors="coerce")
        is_numeric_color = numeric_series.notna().any()
        if is_numeric_color:
            vmin, vmax = (numeric_series.min(), numeric_series.max())
            if color_range is not None:
                vmin, vmax = color_range
            if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
                vmin, vmax = 0.0, 1.0
            color_norm = Normalize(vmin=float(vmin), vmax=float(vmax))
        else:
            cats = df[color_by].astype(str).unique().tolist()
            cats.sort()
            n = max(1, len(cats))
            positions = np.linspace(0.0, 1.0, n)
            cat_color_lookup = {c: color_map(p) for c, p in zip(cats, positions)}

    # ----- prepare linestyle mapping -----
    use_style = linestyle_by is not None and linestyle_by in df.columns
    style_lookup: Dict[Any, str] = {}
    if use_style:
        if linestyle_map is not None:
            style_lookup = dict(linestyle_map)
        else:
            uniq = df[linestyle_by].dropna().unique().tolist()
            try:
                uniq = sorted(uniq, key=lambda x: float(x))
            except Exception:
                uniq = sorted(map(str, uniq))
            if len(uniq) == 0:
                uniq = [None]
            cycle = list(linestyle_cycle)
            i = 0
            for u in uniq:
                style_lookup[u] = cycle[i % len(cycle)]
                i += 1

    # ----- group and plot -----
    G = df.groupby(group_cols)
    for label, grp in G:
        arrs = [np.asarray(v) for v in grp['val_acc'].tolist() if v is not None]
        if not arrs:
            continue
        M = np.nanmean(np.stack(arrs, axis=0), axis=0)
        S = np.nanstd (np.stack(arrs, axis=0), axis=0)
        x = np.arange(1, len(M) + 1)

        # pretty label
        if isinstance(label, tuple):
            label_str = " | ".join([f"{c}={v}" for c, v in zip(group_cols, label)])
        else:
            label_str = str(label)

        # resolve colour
        plot_kwargs: Dict[str, Any] = {}
        if use_color:
            if is_numeric_color:
                gval = pd.to_numeric(grp[color_by], errors="coerce").dropna()
                val  = float(gval.iloc[0]) if len(gval) else np.nan
                col  = color_map(color_norm(val)) if np.isfinite(val) else None
            else:
                sval = str(grp[color_by].iloc[0]) if len(grp) else ""
                col  = cat_color_lookup.get(sval)
            if col is not None:
                plot_kwargs["color"] = col

        # resolve linestyle
        if use_style:
            sval = grp[linestyle_by].iloc[0] if len(grp) else None
            try:
                sval_num = float(sval)
            except Exception:
                sval_num = None
            if sval in style_lookup:
                plot_kwargs["linestyle"] = style_lookup[sval]
            elif sval_num is not None and sval_num in style_lookup:
                plot_kwargs["linestyle"] = style_lookup[sval_num]
            else:
                plot_kwargs["linestyle"] = linestyle_cycle[0]

        # draw
        plt.plot(x, M, label=label_str, **plot_kwargs)
        fill_color = plot_kwargs.get("color", None)
        plt.fill_between(x, M - S, M + S, alpha=0.20, color=fill_color)

    plt.xlabel('Epoch')
    plt.ylabel('Validation Accuracy')
    plt.title(title)
    plt.grid(True, alpha=0.3)

    # numeric colourbar if requested
    if use_color and is_numeric_color and show_colorbar:
        fig, ax = plt.gcf(), plt.gca()
        sm = plt.cm.ScalarMappable(cmap=color_map, norm=color_norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, pad=0.01)
        cbar.set_label(color_by)

    if with_legend:
        plt.legend(fontsize='small', ncol=number_cols, loc='best')

    _savefig(out_path)


from typing import List, Optional, Dict, Any, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.cm import get_cmap
from matplotlib.colors import Normalize

def shaded_acc_vs_calc(
    df: pd.DataFrame,
    group_cols: List[str],
    title: str,
    out_path: str,
    logx: bool = True,
    *,
    color_by: Optional[str] = None,             # e.g. 'a_t'
    cmap: str = "viridis",
    color_range: Optional[Tuple[float, float]] = None,  # (vmin, vmax) to keep scales consistent across plots
    show_colorbar: bool = True,                 # only used when color_by is numeric
    linestyle_by: Optional[str] = None,         # e.g. 'r_max'
    linestyle_map: Optional[Dict[Any, str]] = None,     # e.g. {2:'-', 8:'--'}
    linestyle_cycle: Tuple[str, ...] = ("-", "--", "-.", ":"),  # fallback cycle
    number_cols: int = 2,
) -> None:
    """
    Plot mean accuracy vs mean cumulative calculations with shaded std.
    Extra features:
      - colour curves by a column (numeric -> gradient with colorbar; categorical -> evenly spaced colours)
      - set linestyles by another column (explicit map or automatic cycle)
    """
    plt.figure(figsize=(9, 6))

    # -------- prepare color mapping (if requested) --------
    use_color = color_by is not None and color_by in df.columns
    is_numeric_color = False
    color_norm = None
    color_map = None
    cat_color_lookup: Dict[str, Any] = {}

    if use_color:
        # try to treat as numeric
        numeric_series = pd.to_numeric(df[color_by], errors="coerce")
        is_numeric_color = numeric_series.notna().any()
        color_map = get_cmap(cmap)
        if is_numeric_color:
            vmin, vmax = (numeric_series.min(), numeric_series.max())
            if color_range is not None:
                vmin, vmax = color_range
            # guard degenerate range
            if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
                vmin, vmax = 0.0, 1.0
            color_norm = Normalize(vmin=float(vmin), vmax=float(vmax))
        else:
            # categorical: make a stable lookup table across however many categories exist
            cats = df[color_by].astype(str).unique().tolist()
            cats.sort()
            n = max(1, len(cats))
            positions = np.linspace(0.0, 1.0, n)
            cat_color_lookup = {c: color_map(p) for c, p in zip(cats, positions)}

    # -------- prepare linestyle mapping (if requested) --------
    use_style = linestyle_by is not None and linestyle_by in df.columns
    style_lookup: Dict[Any, str] = {}

    if use_style:
        if linestyle_map is not None:
            style_lookup = dict(linestyle_map)  # user-provided mapping wins
        else:
            # auto-assign a cycle across unique values
            uniq = df[linestyle_by].dropna().unique().tolist()
            try:
                # try numeric sort if possible
                uniq = sorted(uniq, key=lambda x: float(x))
            except Exception:
                uniq = sorted(map(str, uniq))
            if len(uniq) == 0:
                uniq = [None]
            cycle = list(linestyle_cycle)
            # special-case common pattern for ranks 2 and 8
            if set(uniq) >= {2, 8} or set(map(int, [u for u in uniq if isinstance(u, (int, float))])) >= {2, 8}:
                style_lookup[2] = "-"
                style_lookup[8] = "--"
            # fill remaining with cycle
            i = 0
            for u in uniq:
                if u in style_lookup:
                    continue
                style_lookup[u] = cycle[i % len(cycle)]
                i += 1

    # -------- group and plot --------
    if not group_cols:
        group_cols = ["estimator_type"]
    G = df.groupby(group_cols)

    for label, grp in G:
        # aggregate arrays
        accs  = [np.asarray(v) for v in grp["val_acc"].tolist()   if v is not None]
        calcs = [np.asarray(v) for v in grp["cum_calcs"].tolist() if v is not None]
        if not accs or not calcs:
            continue
        A = np.stack(accs, axis=0)
        C = np.stack(calcs, axis=0)
        Mx = np.nanmean(C, axis=0)
        My = np.nanmean(A, axis=0)
        Sy = np.nanstd (A, axis=0)

        # pretty label
        if isinstance(label, tuple):
            label_str = " | ".join([f"{c}={v}" for c, v in zip(group_cols, label)])
            # also recover a dict for styling fields (robust even if color_by/linestyle_by not in group_cols)
            group_vals = {c: v for c, v in zip(group_cols, label)}
        else:
            label_str = str(label)
            group_vals = {group_cols[0]: label}

        # resolve colour
        plot_kwargs = {}
        if use_color:
            if is_numeric_color:
                # prefer the group's (numeric) value — take the first valid value
                gval = pd.to_numeric(grp[color_by], errors="coerce").dropna()
                val  = float(gval.iloc[0]) if len(gval) else np.nan
                col  = color_map(color_norm(val)) if np.isfinite(val) else None
            else:
                # categorical: use string key
                sval = str(grp[color_by].iloc[0]) if len(grp) else ""
                col  = cat_color_lookup.get(sval)
            if col is not None:
                plot_kwargs["color"] = col

        # resolve linestyle
        if use_style:
            sval = grp[linestyle_by].iloc[0] if len(grp) else None
            # normalize numerical strings to numeric keys if present in lookup
            try:
                sval_numeric = float(sval)
            except Exception:
                sval_numeric = None
            if sval in style_lookup:
                plot_kwargs["linestyle"] = style_lookup[sval]
            elif sval_numeric is not None and sval_numeric in style_lookup:
                plot_kwargs["linestyle"] = style_lookup[sval_numeric]
            else:
                # fallback to first cycle style
                plot_kwargs["linestyle"] = linestyle_cycle[0]

        # draw
        plt.plot(Mx, My, label=label_str, **plot_kwargs)
        # shade with same colour if available
        fill_color = plot_kwargs.get("color", None)
        plt.fill_between(Mx, My - Sy, My + Sy, alpha=0.20, color=fill_color)

    # axes, scales, legends
    plt.xlabel("Cumulative Calculations")
    plt.ylabel("Validation Accuracy")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    if logx:
        plt.xscale("log")

    # add colorbar for numeric color_by
    if use_color and is_numeric_color and show_colorbar:
        fig, ax = plt.gcf(), plt.gca()
        sm = plt.cm.ScalarMappable(cmap=color_map, norm=color_norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, pad=0.01)
        cbar.set_label(color_by)

    plt.legend(fontsize="small", ncol=number_cols, loc='best')
    _savefig(out_path)


from typing import List, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.cm import get_cmap

def box_by(
    df: pd.DataFrame,
    by: str,                      # primary x-axis grouping (e.g., 'a_t')
    value: str,                   # column to boxplot (e.g., 'acc_per_calc')
    title: str,
    out_path: str,
    *,
    by2: Optional[str] = None,    # OPTIONAL secondary grouping (e.g., 'r_max')
    order: Optional[List] = None, # explicit order for 'by'
    order2: Optional[List] = None,# explicit order for 'by2'
    palette: str = "tab10",
    showfliers: bool = False,
    box_width: float = 0.7,
    # NEW: labels & layout
    x_major_label: Optional[str] = None,  # label under the major tick row (defaults to `by`)
    x_minor_label: Optional[str] = None,  # label under the minor tick row (defaults to `by2` if given)
    major_tick_pad: int = 22,             # pad (points) between major tick labels and minor tick labels
    minor_tick_pad: int = 4,              # pad (points) between minor tick labels and their axis
    bottom_margin: float = 0.25,          # extra bottom space when using by2 (0..1 figure fraction)
    minor_rotation: int = 45,             # rotation for minor labels
) -> None:
    """
    If `by2` is given, draws grouped (side-by-side) boxplots with a two-level X axis:
     - major ticks: levels of `by` centered over each group
     - minor ticks: levels of `by2` under each box
    Adds labeled rows for the major and minor x-axes.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    # Establish levels & orders
    prim_levels = (list(order) if order is not None
                   else df[by].dropna().unique().tolist())
    sec_levels = []
    if by2 is not None:
        sec_levels = (list(order2) if order2 is not None
                      else df[by2].dropna().unique().tolist())

    # If no secondary grouping, keep original behavior and add a single x label
    if not by2:
        df.boxplot(column=value, by=by, rot=45, showfliers=showfliers, ax=ax)
        ax.set_title(title); ax.set_ylabel(value); ax.grid(True, axis='y', alpha=0.2)
        plt.suptitle('')
        ax.set_xlabel(x_major_label if x_major_label is not None else by)
        _savefig(out_path)
        return

    # Grouped boxplots (two-level x-axis)
    cmap = get_cmap(palette)
    nP, nS = len(prim_levels), len(sec_levels)
    if nP == 0 or nS == 0:
        ax.text(0.5, 0.5, "No data for requested grouping", ha='center', va='center')
        ax.axis('off'); _savefig(out_path); return

    sec_colors = {lvl: cmap(i / max(1, nS - 1)) for i, lvl in enumerate(sec_levels)}

    # spacing: each primary group uses (nS + 1) “slots” to make a small gap between groups
    def group_base(i): return i * (nS + 1)

    all_positions = []
    legends = []

    for j, sec in enumerate(sec_levels):
        data_j, pos_j = [], []
        for i, prim in enumerate(prim_levels):
            vals = df[(df[by] == prim) & (df[by2] == sec)][value].dropna().values
            if len(vals) == 0:
                continue
            data_j.append(vals)
            pos_j.append(group_base(i) + j)
        if not data_j:
            continue

        bp = ax.boxplot(
            data_j, positions=pos_j, widths=box_width,
            patch_artist=True, showfliers=showfliers
        )
        color = sec_colors.get(sec, 'gray')
        for patch in bp['boxes']:
            patch.set_facecolor(color); patch.set_edgecolor('black'); patch.set_alpha(0.85)
        for k in ('whiskers','caps','medians'):
            for line in bp[k]:
                line.set_color('black')

        all_positions.extend(pos_j)
        legends.append((sec, color))

    # Major ticks (primary): centered over each group
    centers = [group_base(i) + (nS - 1) / 2 for i in range(nP)]
    ax.set_xticks(centers)
    ax.set_xticklabels([str(p) for p in prim_levels])
    ax.tick_params(axis='x', which='major', pad=major_tick_pad)

    # Minor ticks (secondary): each box labeled by its `by2`
    minor_positions, minor_labels = [], []
    for i in range(nP):
        for sec in sec_levels:
            pos = group_base(i) + sec_levels.index(sec)
            if pos in all_positions:
                minor_positions.append(pos)
                minor_labels.append(str(sec))
    ax.set_xticks(minor_positions, minor=True)
    ax.set_xticklabels(minor_labels, minor=True, rotation=minor_rotation, ha='right')
    ax.tick_params(axis='x', which='minor', pad=minor_tick_pad)

    # Legend for `by2`
    if legends:
        handles = [plt.Line2D([0],[0], color=c, lw=6) for _, c in legends]
        labels  = [str(s) for s, _ in legends]
        ax.legend(handles, labels, title=by2, ncol=min(4, len(labels)),
                  frameon=False, loc='upper left')

    # Titles, grids
    ax.set_title(title); plt.suptitle('')
    ax.set_ylabel(value); ax.grid(True, axis='y', alpha=0.2)
    ax.margins(x=0.02)

    # --- NEW: label rows for the multi-axis x-axis ---
    # Add extra bottom margin so labels don’t get clipped
    fig.subplots_adjust(bottom=bottom_margin)

    # Major row label (defaults to the primary column name)
    major_lbl = x_major_label if x_major_label is not None else by
    # Minor row label (defaults to the secondary column name)
    minor_lbl = x_minor_label if x_minor_label is not None else by2

    # Place text using axes coordinates (x in [0,1], y below axis)
    # Tune y offsets if you change tick pads substantially
    ax.text(0.5, -0.12, major_lbl, transform=ax.transAxes,
            ha='center', va='top', fontsize=plt.rcParams['axes.labelsize'], fontweight='bold')
    ax.text(0.5, -0.02,  minor_lbl, transform=ax.transAxes,
            ha='center', va='top', fontsize=plt.rcParams['axes.labelsize'])

    _savefig(out_path)


def heatmap(df_pivot: pd.DataFrame, title: str, out_path: str, annot: bool=True) -> None:
    plt.figure(figsize=(6,4.5))
    # simple matshow to avoid seaborn dependency
    data = df_pivot.values.astype(float)
    plt.imshow(data, aspect='auto')
    plt.colorbar(label=df_pivot.columns.name or '')
    plt.xticks(range(df_pivot.shape[1]), df_pivot.columns, rotation=45, ha='right')
    plt.yticks(range(df_pivot.shape[0]), df_pivot.index)
    plt.title(title)
    for i in range(df_pivot.shape[0]):
        for j in range(df_pivot.shape[1]):
            if annot:
                text = f"{data[i,j]:.4f}"
                plt.text(j, i, text, ha='center', va='center', fontsize=8, color='white' if data[i,j] < np.nanmean(data) else 'black')
    _savefig(out_path)

def save_table(df: pd.DataFrame, out_csv: str) -> None:
    ensure_dir(os.path.dirname(out_csv))
    df.to_csv(out_csv, index=False)

def topk_by_group(df: pd.DataFrame, group_cols: List[str], sort_cols: List[Tuple[str, bool]], k: int=3) -> pd.DataFrame:
    """
    sort_cols: list of (col, descending?) tuples
    """
    def _sortkey(sub):
        for col, desc in sort_cols:
            sub = sub.sort_values(col, ascending=not desc, kind='mergesort')
        return sub.head(k)
    return df.groupby(group_cols, as_index=False, group_keys=False).apply(_sortkey)

# Convenience: filter by estimator / params safely
def where(df: pd.DataFrame, **pred) -> pd.DataFrame:
    out = df.copy()
    for k, v in pred.items():
        out = out[out[k].astype(str) == str(v)]
    return out

def analysis_prelude(base_dir: str) -> Tuple[pd.DataFrame, str]:
    df = load_runs_df(base_dir)
    analysis_dir = os.path.join(base_dir, 'analysis')
    ensure_dir(analysis_dir)
    # quick drop of empty
    if df.empty:
        print(f"[analysis_utilities] No runs found under: {base_dir}")
    return df, analysis_dir


# NEW: Enhanced analysis functions leveraging unified metrics

def load_gradient_analysis(base_dir: str, run_name: str) -> pd.DataFrame:
    """Load detailed gradient metrics for a specific run."""
    try:
        df = load_unified_metrics_df(base_dir, run_name)
        gradient_cols = [col for col in df.columns if 'gradient' in col.lower()]
        if gradient_cols:
            return df[['step', 'epoch'] + gradient_cols].copy()
        else:
            print(f"No gradient metrics found for run: {run_name}")
            return pd.DataFrame()
    except Exception as e:
        print(f"Error loading gradient analysis for {run_name}: {e}")
        return pd.DataFrame()


def load_computational_analysis(base_dir: str, run_name: str) -> pd.DataFrame:
    """Load computational metrics (FLOPs, memory) for a specific run."""
    try:
        df = load_unified_metrics_df(base_dir, run_name)
        comp_cols = ['flops_step', 'flops_total', 'memory_used_mb', 'memory_peak_mb', 'time_step_s']
        available_cols = [col for col in comp_cols if col in df.columns]
        if available_cols:
            return df[['step', 'epoch'] + available_cols].copy()
        else:
            print(f"No computational metrics found for run: {run_name}")
            return pd.DataFrame()
    except Exception as e:
        print(f"Error loading computational analysis for {run_name}: {e}")
        return pd.DataFrame()


def compare_optimizer_efficiency(base_dir: str, estimator_pairs: list = None) -> pd.DataFrame:
    """Compare computational efficiency between different optimizers."""
    df = load_runs_df(base_dir)
    if df.empty:
        return pd.DataFrame()
    
    # If no specific pairs provided, compare all available estimators
    if estimator_pairs is None:
        estimators = df['estimator'].unique()
        estimator_pairs = [(est, 'SGD') for est in estimators if est != 'SGD']
        if 'SGD' not in estimators:
            estimator_pairs = [(estimators[0], estimators[1]) if len(estimators) > 1 else []]
    
    efficiency_data = []
    
    for est1, est2 in estimator_pairs:
        runs1 = df[df['estimator'] == est1]
        runs2 = df[df['estimator'] == est2]
        
        for _, run1 in runs1.iterrows():
            for _, run2 in runs2.iterrows():
                # Load computational metrics
                comp1 = load_computational_analysis(base_dir, run1['run_name'])
                comp2 = load_computational_analysis(base_dir, run2['run_name'])
                
                if not comp1.empty and not comp2.empty and 'flops_total' in comp1.columns and 'flops_total' in comp2.columns:
                    # Compare final performance vs computational cost
                    final_flops1 = comp1['flops_total'].iloc[-1] if not comp1.empty else 0
                    final_flops2 = comp2['flops_total'].iloc[-1] if not comp2.empty else 0
                    
                    efficiency_data.append({
                        'estimator_1': est1,
                        'estimator_2': est2,
                        'run_1': run1['run_name'],
                        'run_2': run2['run_name'],
                        'final_loss_1': run1.get('final_loss', np.nan),
                        'final_loss_2': run2.get('final_loss', np.nan),
                        'flops_1': final_flops1,
                        'flops_2': final_flops2,
                        'flops_ratio': final_flops1 / final_flops2 if final_flops2 > 0 else np.nan,
                        'loss_improvement': run2.get('final_loss', np.nan) - run1.get('final_loss', np.nan)
                    })
    
    return pd.DataFrame(efficiency_data)


def analyze_cat_warmup_transition(base_dir: str, cat_run_name: str) -> dict:
    """Analyze the transition from warmup to CAT phase."""
    try:
        df = load_unified_metrics_df(base_dir, cat_run_name)
        if df.empty or 'warmup_steps' not in df.columns:
            return {'error': 'No CAT-specific metrics found'}
        
        # Find transition point
        warmup_end = df['warmup_steps'].iloc[-1] if 'warmup_steps' in df.columns else 0
        
        # Analyze metrics around transition
        window = 5  # steps around transition
        transition_idx = df[df['step'] == warmup_end].index
        if len(transition_idx) == 0:
            return {'error': 'Warmup transition point not found'}
        
        idx = transition_idx[0]
        start_idx = max(0, idx - window)
        end_idx = min(len(df), idx + window + 1)
        
        transition_data = df.iloc[start_idx:end_idx].copy()
        
        analysis = {
            'warmup_end_step': warmup_end,
            'transition_window': transition_data[['step', 'loss', 'gradient_norm']].to_dict('records'),
            'pre_transition_loss': transition_data[transition_data['step'] <= warmup_end]['loss'].mean(),
            'post_transition_loss': transition_data[transition_data['step'] > warmup_end]['loss'].mean(),
        }
        
        # Add gradient correlation analysis if available
        if 'gradient_correlation' in df.columns:
            analysis['avg_gradient_correlation'] = df[df['step'] > warmup_end]['gradient_correlation'].mean()
        
        return analysis
    
    except Exception as e:
        return {'error': f'Analysis failed: {str(e)}'}


def plot_training_dynamics(base_dir: str, run_name: str, out_path: str = None):
    """Plot comprehensive training dynamics including loss, gradients, and computational metrics."""
    try:
        df = load_unified_metrics_df(base_dir, run_name)
        if df.empty:
            print(f"No unified metrics found for run: {run_name}")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'Training Dynamics: {run_name}', fontsize=16)
        
        # Plot 1: Loss over time
        axes[0, 0].plot(df['step'], df['loss'])
        axes[0, 0].set_xlabel('Step')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training Loss')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Gradient norm
        if 'gradient_norm' in df.columns:
            axes[0, 1].plot(df['step'], df['gradient_norm'])
            axes[0, 1].set_xlabel('Step')
            axes[0, 1].set_ylabel('Gradient Norm')
            axes[0, 1].set_title('Gradient Magnitude')
            axes[0, 1].grid(True, alpha=0.3)
        else:
            axes[0, 1].text(0.5, 0.5, 'No gradient norm data', ha='center', va='center', transform=axes[0, 1].transAxes)
            axes[0, 1].set_title('Gradient Magnitude (N/A)')
        
        # Plot 3: Computational cost
        if 'flops_total' in df.columns:
            axes[1, 0].plot(df['step'], df['flops_total'] / 1e9)  # Convert to GFLOPs
            axes[1, 0].set_xlabel('Step')
            axes[1, 0].set_ylabel('Total FLOPs (G)')
            axes[1, 0].set_title('Cumulative Computational Cost')
            axes[1, 0].grid(True, alpha=0.3)
        else:
            axes[1, 0].text(0.5, 0.5, 'No FLOP data', ha='center', va='center', transform=axes[1, 0].transAxes)
            axes[1, 0].set_title('Computational Cost (N/A)')
        
        # Plot 4: Memory usage
        if 'memory_used_mb' in df.columns:
            axes[1, 1].plot(df['step'], df['memory_used_mb'])
            if 'memory_peak_mb' in df.columns:
                axes[1, 1].plot(df['step'], df['memory_peak_mb'], '--', alpha=0.7, label='Peak')
                axes[1, 1].legend()
            axes[1, 1].set_xlabel('Step')
            axes[1, 1].set_ylabel('Memory (MB)')
            axes[1, 1].set_title('Memory Usage')
            axes[1, 1].grid(True, alpha=0.3)
        else:
            axes[1, 1].text(0.5, 0.5, 'No memory data', ha='center', va='center', transform=axes[1, 1].transAxes)
            axes[1, 1].set_title('Memory Usage (N/A)')
        
        plt.tight_layout()
        
        if out_path is None:
            out_path = os.path.join(base_dir, 'analysis', f'{run_name}_training_dynamics.png')
        
        _savefig(out_path)
        
    except Exception as e:
        print(f"Error plotting training dynamics for {run_name}: {e}")


def generate_efficiency_report(base_dir: str, out_path: str = None) -> pd.DataFrame:
    """Generate a comprehensive efficiency report comparing all optimizers."""
    df = load_runs_df(base_dir)
    if df.empty:
        return pd.DataFrame()
    
    report_data = []
    
    for _, run in df.iterrows():
        # Load computational metrics
        comp_df = load_computational_analysis(base_dir, run['run_name'])
        
        if not comp_df.empty:
            final_flops = comp_df['flops_total'].iloc[-1] if 'flops_total' in comp_df.columns else 0
            avg_memory = comp_df['memory_used_mb'].mean() if 'memory_used_mb' in comp_df.columns else 0
            total_time = comp_df['time_step_s'].sum() if 'time_step_s' in comp_df.columns else 0
            
            report_data.append({
                'run_name': run['run_name'],
                'estimator': run['estimator'],
                'final_loss': run.get('final_loss', np.nan),
                'total_flops_g': final_flops / 1e9,
                'avg_memory_mb': avg_memory,
                'total_time_s': total_time,
                'flops_per_loss_reduction': final_flops / max(1e-10, 1 - run.get('final_loss', 1)),
                'time_per_loss_reduction': total_time / max(1e-10, 1 - run.get('final_loss', 1))
            })
    
    report_df = pd.DataFrame(report_data)
    
    if out_path is None:
        out_path = os.path.join(base_dir, 'analysis', 'efficiency_report.csv')
    
    if not report_df.empty:
        save_table(report_df, out_path)
        print(f"Efficiency report saved to: {out_path}")
    
    return report_df
