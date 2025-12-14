import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

TITLE = "Gridded Fertilizer N Requirement Explorer for Ethiopia"


# -------------------------
# File discovery utilities
# -------------------------

def _auto_find_csv(base_dir: Path, data_dir: Path, preferred_names=(), must_have_cols=()):
    candidates = []
    for folder in (base_dir, data_dir):
        if folder.exists():
            candidates.extend(list(folder.glob("*.csv")))

    if not candidates:
        raise FileNotFoundError("No CSV files found. Put inputs next to app.py or inside data/ folder.")

    # Prefer exact filename matches
    lower_map = {p.name.lower(): p for p in candidates}
    for nm in preferred_names:
        p = lower_map.get(nm.lower())
        if p is not None:
            if must_have_cols:
                head = pd.read_csv(p, nrows=10)
                if all(c in head.columns for c in must_have_cols):
                    return p
            else:
                return p

    def score(p: Path):
        n = p.name.lower()
        s = 0
        for k in ("annualrainfall", "n_req", "requirement", "rainfall", "chirps", "yield", "crop"):
            if k in n:
                s += 2
        return s

    candidates = sorted(candidates, key=score, reverse=True)

    if must_have_cols:
        for p in candidates:
            try:
                head = pd.read_csv(p, nrows=10)
            except Exception:
                continue
            if all(c in head.columns for c in must_have_cols):
                return p
        # show helpful error with detected columns for the best candidate
        best = candidates[0]
        cols = pd.read_csv(best, nrows=1).columns.tolist()
        raise FileNotFoundError(
            "No CSV matched required columns: " + ", ".join(must_have_cols) +
            f"\nClosest candidate: {best.name}\nColumns: {cols}"
        )

    return candidates[0]


def _parse_range(s):
    """Parse strings like '30 to 40', '50-80', 'less than 600 mm', 'above 801 mm', '1000 - 2500'."""
    if pd.isna(s):
        return (None, None)
    txt = str(s).lower().replace("to", "-").replace("–", "-")
    nums = re.findall(r"\d+", txt)
    if not nums:
        return (None, None)
    if len(nums) == 1:
        v = float(nums[0])
        if "less" in txt or "<" in txt:
            return (None, v)
        if "above" in txt or "greater" in txt or ">" in txt:
            return (v, None)
        return (v, v)
    return (float(nums[0]), float(nums[1]))


def _mid(lo, hi):
    if lo is None and hi is None:
        return None
    if lo is None:
        return float(hi)
    if hi is None:
        return float(lo)
    return 0.5 * (float(lo) + float(hi))


# -------------------------
# Load & standardize inputs
# -------------------------

@st.cache_data
def load_inputs():
    base_dir = Path(__file__).parent
    data_dir = base_dir / "data"
    data_dir.mkdir(exist_ok=True)

    req_path = _auto_find_csv(
        base_dir, data_dir,
        preferred_names=("AnnualRainfall_N_req.csv",),
        must_have_cols=("Amount (mm)", "Nitrogen (kg/ha)", "Yield (kg/ha)")
    )
    # grid file schema can vary (y or y.1, lon/lat or x/y). Only require rainfall + at least one crop column.
    grid_path = _auto_find_csv(
        base_dir, data_dir,
        preferred_names=("rainfall_with_chirps_mean_1990_2020_&_crop_yield.csv",),
        must_have_cols=("mean_rain_mm",)
    )

    req = pd.read_csv(req_path)
    grid = pd.read_csv(grid_path)

    # --- Clean req ---
    req.columns = [c.strip() for c in req.columns]
    # crop column might be missing or oddly named
    if "Crop" not in req.columns:
        for c in req.columns:
            if c.lower().startswith("crop"):
                req = req.rename(columns={c: "Crop"})
                break
    if "Crop" not in req.columns:
        raise ValueError("AnnualRainfall_N_req.csv must have a 'Crop' column (e.g., Wheat & barley / maize / sorghum).")

    if "Rainfall season" not in req.columns:
        # allow missing rainfall season
        req["Rainfall season"] = ""

    req["Rainfall season"] = req["Rainfall season"].astype(str).str.strip().replace({"Moderae": "Moderate", "moderae": "Moderate"})
    req["Crop"] = req["Crop"].astype(str).str.strip()

    req[["R_min", "R_max"]] = req["Amount (mm)"].apply(lambda s: pd.Series(_parse_range(s)))
    req[["N_min", "N_max"]] = req["Nitrogen (kg/ha)"].apply(lambda s: pd.Series(_parse_range(s)))
    req[["Y_min", "Y_max"]] = req["Yield (kg/ha)"].apply(lambda s: pd.Series(_parse_range(s)))
    req["N_mid"] = req.apply(lambda r: _mid(r["N_min"], r["N_max"]), axis=1)
    req["Y_mid"] = req.apply(lambda r: _mid(r["Y_min"], r["Y_max"]), axis=1)

    # --- Standardize grid ---
    grid.columns = [c.strip() for c in grid.columns]

    # lon/lat
    lon_col = None
    lat_col = None
    for c in ("lon", "longitude", "x"):
        if c in grid.columns:
            lon_col = c
            break
    for c in ("lat", "latitude", "y.1", "y"):
        if c in grid.columns:
            lat_col = c
            break
    if lon_col is None or lat_col is None:
        raise ValueError(f"Grid CSV must contain coordinate columns. Found columns: {grid.columns.tolist()}")

    grid["lon"] = pd.to_numeric(grid[lon_col], errors="coerce")
    grid["lat"] = pd.to_numeric(grid[lat_col], errors="coerce")

    # rainfall
    if "mean_rain_mm" not in grid.columns:
        # attempt other names
        alt = next((c for c in grid.columns if "rain" in c.lower() and "mm" in c.lower()), None)
        if alt is None:
            raise ValueError("Grid CSV must have a rainfall column like 'mean_rain_mm'.")
        grid["mean_rain_mm"] = pd.to_numeric(grid[alt], errors="coerce")
    else:
        grid["mean_rain_mm"] = pd.to_numeric(grid["mean_rain_mm"], errors="coerce")

    # crop yields (allow missing some; keep those present)
    crop_cols = {}
    for name, code in (("Wheat", "whea_a"), ("Barley", "barl_a"), ("Maize", "maiz_a"), ("Sorghum", "sorg_a")):
        if code in grid.columns:
            crop_cols[name] = code

    if not crop_cols:
        raise ValueError("Grid CSV must include at least one crop yield column among: whea_a, barl_a, maiz_a, sorg_a.")

    for code in crop_cols.values():
        grid[code] = pd.to_numeric(grid[code], errors="coerce").fillna(0.0)

    # admins optional
    for c in ("name_adm1", "admin1"):
        if c in grid.columns:
            grid["admin1"] = grid[c].astype(str)
            break
    if "admin1" not in grid.columns:
        grid["admin1"] = ""

    for c in ("name_adm2", "admin2"):
        if c in grid.columns:
            grid["admin2"] = grid[c].astype(str)
            break
    if "admin2" not in grid.columns:
        grid["admin2"] = ""

    if "cell5m" not in grid.columns:
        grid["cell5m"] = ""

    return req, grid, crop_cols, req_path.name, grid_path.name


def match_req_row(req: pd.DataFrame, crop: str, rain_mm: float):
    crop = crop.strip().lower()
    if crop in ("wheat", "barley"):
        group = "wheat & barley"
    elif crop == "maize":
        group = "maize"
    else:
        group = "sorghum"

    sub = req[req["Crop"].str.lower() == group].copy()
    if sub.empty or pd.isna(rain_mm):
        return None

    for _, r in sub.iterrows():
        rmin, rmax = r["R_min"], r["R_max"]
        ok = True
        if rmin is not None and rain_mm < float(rmin):
            ok = False
        if rmax is not None and rain_mm > float(rmax):
            ok = False
        if ok:
            return r

    best = None
    best_diff = None
    for _, r in sub.iterrows():
        mid = _mid(r["R_min"], r["R_max"])
        if mid is None:
            continue
        d = abs(float(rain_mm) - float(mid))
        if best is None or d < best_diff:
            best, best_diff = r, d
    return best


def dry_penalty_fraction(rain_mm: float, low_thr: float, max_pen: float, taper_to: float):
    if rain_mm >= taper_to:
        return 0.0
    if rain_mm <= low_thr:
        return float(max_pen)
    frac = (taper_to - float(rain_mm)) / (taper_to - float(low_thr))
    return float(max_pen) * frac


def n_adjusted(n: float, rain_mm: float, low_thr: float, max_pen: float, taper_to: float):
    pen = dry_penalty_fraction(rain_mm, low_thr, max_pen, taper_to)
    return float(n) * (1.0 - pen), pen


def saturating_yield_curve(n_vals, y0, y_max, n_ref):
    n_ref = max(1.0, float(n_ref))
    y0 = float(y0)
    y_max = float(max(y_max, y0))
    k = -math.log(1 - 0.95) / n_ref
    n_vals = np.asarray(n_vals, dtype=float)
    return y0 + (y_max - y0) * (1.0 - np.exp(-k * n_vals))


def compute_profitability(n_vals, yields, crop_price, n_cost):
    n_vals = np.asarray(n_vals, dtype=float)
    yields = np.asarray(yields, dtype=float)
    return yields * float(crop_price) - n_vals * float(n_cost)


def build_options(req, grid, crop_cols, low_thr, max_pen, taper_to):
    crops = list(crop_cols.keys())
    rows1, rows2 = [], []
    for _, g in grid.iterrows():
        rain = float(g["mean_rain_mm"])
        for crop in crops:
            y = float(g[crop_cols[crop]])
            if y <= 0:
                continue

            r = match_req_row(req, crop, rain)
            if r is None:
                continue

            n_mid = float(r["N_mid"]) if r["N_mid"] is not None else float(_mid(r["N_min"], r["N_max"]) or 0)
            y_mid = float(r["Y_mid"]) if r["Y_mid"] is not None else float(_mid(r["Y_min"], r["Y_max"]) or 0)

            # Option 1: literature potential
            y0_lit = max(0.0, (float(r["Y_min"]) * 0.6) if r["Y_min"] is not None else 0.6 * y_mid)
            y_max_lit = max(y_mid, y0_lit)
            n_adj, pen = n_adjusted(n_mid, rain, low_thr, max_pen, taper_to)

            rows1.append({
                "option": "Option 1 (Good management)",
                "crop": crop,
                "lon": float(g["lon"]), "lat": float(g["lat"]),
                "admin1": g.get("admin1", ""), "admin2": g.get("admin2", ""),
                "cell5m": g.get("cell5m", ""),
                "mean_rain_mm": rain,
                "yield_obs_kg_ha": y,
                "N_rec_mid": n_mid,
                "N_rec_adj": n_adj,
                "penalty_frac": pen,
                "N_min": r["N_min"], "N_max": r["N_max"],
                "Y_pot_min": r["Y_min"], "Y_pot_max": r["Y_max"], "Y_pot_mid": y_mid,
                "y0_kg_ha": y0_lit, "ymax_kg_ha": y_max_lit,
                "rainfall_class": r.get("Rainfall season", ""),
                "rainfall_range": r.get("Amount (mm)", ""),
                "n_range": r.get("Nitrogen (kg/ha)", ""),
                "y_range": r.get("Yield (kg/ha)", ""),
            })

            # Option 2: farmer yield baseline inference
            if 0 < y < 500:
                y0 = y
                fert_flag = "No fertilizer assumed (yield<500)"
            else:
                y0 = 0.6 * y
                fert_flag = "Fertilizer possibly applied (yield>=500)"

            y_pot_min = float(r["Y_min"]) if r["Y_min"] is not None else 0.0
            y_max = min(y_mid, max(y * 1.5, y_pot_min, y0))
            n_adj2, pen2 = n_adjusted(n_mid, rain, low_thr, max_pen, taper_to)

            rows2.append({
                "option": "Option 2 (Farmer yield)",
                "crop": crop,
                "lon": float(g["lon"]), "lat": float(g["lat"]),
                "admin1": g.get("admin1", ""), "admin2": g.get("admin2", ""),
                "cell5m": g.get("cell5m", ""),
                "mean_rain_mm": rain,
                "yield_obs_kg_ha": y,
                "fert_inference": fert_flag,
                "N_rec_mid": n_mid,
                "N_rec_adj": n_adj2,
                "penalty_frac": pen2,
                "N_min": r["N_min"], "N_max": r["N_max"],
                "Y_pot_min": r["Y_min"], "Y_pot_max": r["Y_max"], "Y_pot_mid": y_mid,
                "y0_kg_ha": y0, "ymax_kg_ha": y_max,
                "rainfall_class": r.get("Rainfall season", ""),
                "rainfall_range": r.get("Amount (mm)", ""),
                "n_range": r.get("Nitrogen (kg/ha)", ""),
                "y_range": r.get("Yield (kg/ha)", ""),
            })

    return pd.DataFrame(rows1), pd.DataFrame(rows2)


def make_classes(values, breaks):
    return np.digitize(np.asarray(values, dtype=float), breaks, right=False)


def class_color(idx):
    palette = [
        [33, 102, 172],
        [67, 147, 195],
        [146, 197, 222],
        [253, 219, 199],
        [244, 165, 130],
        [214, 96, 77],
        [178, 24, 43],
    ]
    return palette[min(int(idx), len(palette) - 1)]


def nearest(df, lat, lon, crop):
    sub = df[df["crop"] == crop]
    if sub.empty:
        return None
    d2 = (sub["lat"] - lat) ** 2 + (sub["lon"] - lon) ** 2
    return sub.loc[d2.idxmin()]


def main():
    st.set_page_config(page_title=TITLE, layout="wide")
    st.title(TITLE)
    st.caption("Refined rainfall-based nitrogen recommendation (schema-flexible) with two options and profitability analysis.")

    req, grid, crop_cols, req_name, grid_name = load_inputs()

    with st.sidebar:
        st.header("Mode")
        mode = st.radio("Climate–N recommendation mode", ["Option 1 (Good management)", "Option 2 (Farmer yield)"], index=0)

        st.markdown("---")
        st.caption("Detected input files")
        st.code(f"{req_name}\n{grid_name}")

        st.markdown("---")
        st.header("Dry-season penalty")
        low_thr = st.number_input("Penalty starts below (mm/year)", value=600.0, step=50.0)
        max_pen = st.slider("Max N reduction at very low rainfall", 0.0, 0.6, 0.25, 0.05)
        taper_to = st.number_input("Penalty tapers to 0 by (mm/year)", value=900.0, step=50.0)

        st.markdown("---")
        st.header("Economics")
        crop_price = st.number_input("Crop price (ETB per kg)", value=20.0, step=1.0)
        n_cost = st.number_input("Cost of N (ETB per kg N)", value=60.0, step=1.0)

        st.markdown("---")
        st.header("Map controls")
        show_metric = st.selectbox("Map shows", ["Climate recommended N (adjusted)", "Profit-optimal N", "Observed yield"], index=0)

        breaks = st.multiselect(
            "N class breaks (kg/ha)",
            options=[16, 32, 48, 64, 80, 96, 112, 128, 160, 192, 224],
            default=[32, 64, 96, 128, 160],
        )
        breaks = sorted(set(int(b) for b in breaks)) or [64, 128, 192]

        st.markdown("---")
        st.header("Farmer-style query")
        crop = st.selectbox("Crop", list(crop_cols.keys()), index=0)
        q_lat = st.number_input("Latitude", value=float(grid["lat"].mean()), format="%.5f")
        q_lon = st.number_input("Longitude", value=float(grid["lon"].mean()), format="%.5f")
        run_q = st.button("Get recommendation")

    df1, df2 = build_options(req, grid, crop_cols, float(low_thr), float(max_pen), float(taper_to))
    df = df1 if mode.startswith("Option 1") else df2

    if df.empty:
        st.error("No crop points were found (all yields are 0). Check your grid file.")
        return

    # Profitability per point
    n_max_global = df["N_max"].dropna().max()
    if pd.isna(n_max_global):
        n_max_global = 192
    n_max_global = float(max(192, n_max_global))
    n_grid = np.arange(0, n_max_global + 0.1, 16.0)

    opt_n, opt_profit, opt_yield = [], [], []
    for _, r in df.iterrows():
        y0 = float(r["y0_kg_ha"])
        y_max = float(r["ymax_kg_ha"])
        n_ref = float(max(16.0, r["N_rec_mid"]))
        y_pred = saturating_yield_curve(n_grid, y0, y_max, n_ref)
        profit = compute_profitability(n_grid, y_pred, crop_price, n_cost)

        i = int(np.argmax(profit))
        opt_n.append(float(n_grid[i]))
        opt_profit.append(float(profit[i]))
        opt_yield.append(float(y_pred[i]))

    df["N_opt_kg_ha"] = opt_n
    df["profit_opt_ETB_ha"] = opt_profit
    df["yield_at_opt_kg_ha"] = opt_yield

    # Adjust optimal N by dry penalty
    adj_opt = df.apply(lambda r: n_adjusted(r["N_opt_kg_ha"], r["mean_rain_mm"], float(low_thr), float(max_pen), float(taper_to)), axis=1, result_type="expand")
    df["N_opt_adj_kg_ha"] = adj_opt[0]
    df["penalty_frac_opt"] = adj_opt[1]

    if show_metric.startswith("Climate"):
        value_field = "N_rec_adj"
        unit = "kg/ha"
    elif show_metric.startswith("Profit"):
        value_field = "N_opt_adj_kg_ha"
        unit = "kg/ha"
    else:
        value_field = "yield_obs_kg_ha"
        unit = "kg/ha"

    if "N" in value_field:
        df["class"] = make_classes(df[value_field].astype(float).values, breaks)
    else:
        qs = df[value_field].quantile([0.2, 0.4, 0.6, 0.8]).values.tolist()
        df["class"] = make_classes(df[value_field].astype(float).values, qs)

    df["color"] = df["class"].apply(class_color)

    vmin, vmax = float(df[value_field].min()), float(df[value_field].max())
    if vmax == vmin:
        df["radius"] = 5000
    else:
        df["radius"] = 2500 + (df[value_field] - vmin) / (vmax - vmin) * 7000

    qrow = nearest(df, float(q_lat), float(q_lon), crop) if run_q else None

    col_map, col_panel = st.columns([2.2, 1.0])

    with col_map:
        st.subheader(f"Map – {mode}")
        st.caption(f"Showing: **{show_metric}** ({unit}). Yellow marker = query result.")

        base = df[df["crop"] == crop].copy()
        layers = [
            pdk.Layer(
                "ScatterplotLayer",
                data=base,
                get_position="[lon, lat]",
                get_radius="radius",
                get_fill_color="color",
                get_line_color=[0, 0, 0],
                stroked=True,
                opacity=0.7,
                pickable=True,
            )
        ]
        if qrow is not None:
            qdf = pd.DataFrame([qrow]).copy()
            qdf["radius"] = 15000
            layers.append(
                pdk.Layer(
                    "ScatterplotLayer",
                    data=qdf,
                    get_position="[lon, lat]",
                    get_radius="radius",
                    get_fill_color=[255, 255, 0],
                    get_line_color=[0, 0, 0],
                    stroked=True,
                    opacity=0.95,
                    pickable=False,
                )
            )

        tooltip = {
            "html": "<b>Crop:</b> {crop}<br/>"
                    "<b>Rain (mm):</b> {mean_rain_mm}<br/>"
                    f"<b>{show_metric}:</b> {{{value_field}}}<br/>"
                    "<b>Admin1:</b> {admin1}<br/>"
                    "<b>Admin2:</b> {admin2}",
            "style": {"backgroundColor": "white", "color": "black"},
        }

        deck = pdk.Deck(
            layers=layers,
            initial_view_state=pdk.ViewState(latitude=float(base["lat"].mean()), longitude=float(base["lon"].mean()), zoom=6),
            map_style="light",
            tooltip=tooltip,
        )
        st.pydeck_chart(deck, use_container_width=True)

        st.markdown("**Legend:**")
        if "N" in value_field:
            legend = []
            prev = 0
            for i, b in enumerate(breaks + [999999]):
                lo, hi = prev, b
                label = f"{lo}–{hi}" if hi != 999999 else f"≥{lo}"
                legend.append({"Class": i, "Range (kg/ha)": label, "RGB": str(class_color(i))})
                prev = hi
            st.dataframe(pd.DataFrame(legend), use_container_width=True, hide_index=True)
        else:
            st.caption("Yield classes are quantiles (20%, 40%, 60%, 80%).")

    with col_panel:
        st.subheader("Query result")
        if qrow is None:
            st.info("Enter coordinates and click **Get recommendation**.")
        else:
            st.metric("Mean annual rainfall (mm)", f"{float(qrow['mean_rain_mm']):.0f}")
            st.metric("Observed yield (kg/ha)", f"{float(qrow['yield_obs_kg_ha']):.0f}")
            st.metric("Climate N mid (kg/ha)", f"{float(qrow['N_rec_mid']):.1f}")
            st.metric("Climate N adjusted (kg/ha)", f"{float(qrow['N_rec_adj']):.1f}")
            if float(qrow.get("penalty_frac", 0)) > 0:
                st.caption(f"Dry penalty on climate N: -{float(qrow['penalty_frac'])*100:.0f}%")

            st.markdown("---")
            st.metric("Profit-optimal N adjusted (kg/ha)", f"{float(qrow['N_opt_adj_kg_ha']):.1f}")
            st.metric("Profit at optimum (ETB/ha)", f"{float(qrow['profit_opt_ETB_ha']):.0f}")
            st.metric("Yield at optimum (kg/ha)", f"{float(qrow['yield_at_opt_kg_ha']):.0f}")

    with st.expander("Show full table"):
        st.dataframe(df, use_container_width=True)


if __name__ == "__main__":
    main()
