"""NeuroGraph AI dashboard: walk-forward model comparison with statistical checks.

Run from the project root:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEVELOPER = "Mohammad Hossein"
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from neurograph.config import load_settings
from neurograph.data.loader import SOURCE_REAL, SOURCE_SYNTHETIC, load_market_data
from neurograph.data.real_sample import load_multi_asset_closes  # noqa: E402
from neurograph.monitoring.drift import drift_report  # noqa: E402
from neurograph.monitoring.prediction_log import PredictionLog  # noqa: E402
ROOT = Path(__file__).resolve().parents[1]
from neurograph.data.synthetic import generate_synthetic_universe
from neurograph.experiments.ablation import run_feature_ablation
from neurograph.experiments.runner import ExperimentReport, run_experiment
from neurograph.graph.analysis import summarise_graph
from neurograph.graph.builder import correlation_to_graph, rolling_correlation
from neurograph.graph.features import graph_features
from neurograph.mathlab.linalg import pca, power_iteration
from neurograph.mathlab.optimize import gradient_descent, ridge_gradient

settings = load_settings()

COLORS = {
    "bg": "#070B14", "panel": "#0F1729", "line": "#1E2A44",
    "cyan": "#22D3EE", "violet": "#A78BFA", "amber": "#FBBF24",
    "green": "#34D399", "red": "#F87171", "muted": "#94A3B8", "text": "#E2E8F0",
}
MODEL_COLORS = {
    "zero_return": "#64748B", "historical_mean": "#94A3B8",
    "linear_regression": "#22D3EE", "ridge": "#38BDF8",
    "random_forest": "#A78BFA", "lstm": "#F472B6", "transformer": "#34D399",
    "buy_and_hold": "#FBBF24",
}
MODEL_LABELS = {
    "zero_return": "Zero return (cash)", "historical_mean": "Historical mean",
    "linear_regression": "Linear regression", "ridge": "Ridge",
    "random_forest": "Random forest", "lstm": "LSTM", "transformer": "Transformer",
    "buy_and_hold": "Buy & hold (benchmark)",
}

CSS = """
<style>
.stApp {
  background: radial-gradient(1100px 620px at 12% -12%, #16274A 0%, #070B14 58%) fixed;
}
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.4rem; max-width: 1280px; }
.hero {
  padding: 1.8rem 2rem; border-radius: 18px; margin-bottom: 1.2rem;
  background: linear-gradient(135deg, rgba(34,211,238,.13), rgba(167,139,250,.12) 55%, rgba(251,191,36,.06));
  border: 1px solid rgba(34,211,238,.22);
  box-shadow: 0 0 60px rgba(34,211,238,.08);
}
.kicker { letter-spacing: .32em; font-size: .72rem; color: #22D3EE; text-transform: uppercase; }
.hero h1 { margin: .25rem 0 .35rem 0; font-size: 2.5rem; font-weight: 800;
  background: linear-gradient(90deg, #E2E8F0, #22D3EE 45%, #A78BFA);
  -webkit-background-clip: text; background-clip: text; color: transparent; }
.hero p { color: #94A3B8; margin: 0; max-width: 820px; line-height: 1.6; }
.kpi {
  background: linear-gradient(180deg, #0F1729, #0B1222); border: 1px solid #1E2A44;
  border-radius: 16px; padding: 1rem 1.1rem; height: 100%;
  transition: transform .25s, border-color .25s, box-shadow .25s;
}
.kpi:hover { transform: translateY(-3px); border-color: #22D3EE; box-shadow: 0 10px 30px rgba(34,211,238,.12); }
.kpi .label { color: #94A3B8; font-size: .75rem; letter-spacing: .12em; text-transform: uppercase; }
.kpi .value { font-size: 1.75rem; font-weight: 700; margin: .25rem 0; }
.kpi .value.text { font-size: 1.3rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
[data-testid="stAppDeployButton"], [data-testid="stDeployButton"], .stDeployButton { display: none !important; }
.kpi .sub { color: #64748B; font-size: .8rem; }
.verdict {
  border-radius: 14px; padding: 1rem 1.2rem; margin: .4rem 0 1.2rem 0;
  border: 1px solid; font-size: .95rem; line-height: 1.55;
}
.verdict.neutral { border-color: #FBBF24; background: rgba(251,191,36,.07); color: #FDE68A; }
.verdict.positive { border-color: #34D399; background: rgba(52,211,153,.08); color: #A7F3D0; }
.dev { border: 1px solid rgba(34,211,238,.25); border-radius: 12px; padding: .8rem .9rem; margin-bottom: 1rem;
  background: linear-gradient(135deg, rgba(34,211,238,.08), rgba(167,139,250,.07)); }
.dev-kicker { font-size: .65rem; letter-spacing: .25em; color: #22D3EE; text-transform: uppercase; }
.dev-name { font-size: 1.05rem; font-weight: 700; color: #E2E8F0; margin: .2rem 0; }
.dev-meta { font-size: .72rem; color: #64748B; }
.footer { text-align: center; color: #475569; font-size: .75rem; margin-top: 2rem; padding-bottom: 1rem; }
.note { color: #94A3B8; font-size: .9rem; line-height: 1.65; }
div[data-testid="stTabs"] button[role="tab"] { font-weight: 600; letter-spacing: .03em; }
</style>
"""


def kpi(label: str, value: str, sub: str, color: str) -> str:
    return (f'<div class="kpi"><div class="label">{label}</div>'
            f'<div class="value" style="color:{color}">{value}</div>'
            f'<div class="sub">{sub}</div></div>')


def pct(x: float) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x * 100:+.1f}%"


def num(x: float, digits: int = 2) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x:.{digits}f}"


def plot_layout(height: int = 420) -> dict:
    return dict(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=COLORS["text"], family="Segoe UI, sans-serif"),
        margin=dict(l=10, r=10, t=50, b=70),
        legend=dict(orientation="h", y=-0.16, x=0, bgcolor="rgba(0,0,0,0)"),
        hovermode="x unified",
        xaxis=dict(gridcolor=COLORS["line"], zeroline=False),
        yaxis=dict(gridcolor=COLORS["line"], zeroline=False),
    )


@st.cache_data(show_spinner="Running walk-forward experiment…")
def cached_run(ticker: str, source: str, initial_train: int, test_window: int,
               cost_bps: float, seed: int, include_deep: bool) -> ExperimentReport:
    raw, label = load_market_data(ticker, source, settings.raw_data_dir,
                                  settings.market.interval, seed)
    return run_experiment(
        raw, label=label, seed=seed, initial_train=initial_train, test_window=test_window,
        cost_bps=cost_bps, n_lags=settings.experiment.n_lags,
        sma_windows=settings.features.sma_windows, ema_spans=settings.features.ema_spans,
        volatility_window=settings.features.volatility_window,
        trading_days=settings.features.trading_days_per_year,
        include_deep=include_deep,
    )


@st.cache_data(show_spinner=False)
def cached_universe(tickers: tuple[str, ...], seed: int) -> dict:
    return generate_synthetic_universe(list(tickers), n_days=1500, seed=seed)


@st.cache_data(show_spinner="Running feature ablation (walk-forward, several feature sets)…")
def cached_ablation(tickers: tuple[str, ...], target: str, seed: int, initial_train: int,
                    test_window: int, cost_bps: float, n_lags: int, graph_window: int,
                    graph_threshold: float) -> pd.DataFrame:
    return run_feature_ablation(
        cached_universe(tickers, seed), target, seed=seed, initial_train=initial_train,
        test_window=test_window, cost_bps=cost_bps, n_lags=n_lags, graph_window=graph_window,
        graph_threshold=graph_threshold, trading_days=settings.features.trading_days_per_year,
    )


# ----------------------------------------------------------------- page
st.set_page_config(page_title="NeuroGraph AI", page_icon="◆", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    '<div class="hero"><div class="kicker">Financial AI research platform</div>'
    f'<h1>NeuroGraph AI</h1><div class="kicker" style="margin-top:.4rem">by {DEVELOPER}</div>'
    '<p>Chronological, leakage-free evaluation of forecasting models against naive benchmarks, '
    'with bootstrap confidence intervals. The goal is to report what the data actually supports, '
    'including null results.</p></div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown(f"""<div class="dev"><div class="dev-kicker">Developer</div>
    <div class="dev-name">{DEVELOPER}</div>
    <div class="dev-meta">NeuroGraph AI · v0.4.0 · MIT License</div>
    <div class="dev-meta">© 2026 {DEVELOPER}. All rights reserved under the license.</div></div>""",
                unsafe_allow_html=True)
    st.markdown("### Experiment")
    ticker = st.selectbox("Asset", list(settings.market.default_tickers), index=0)
    source = st.radio("Data source", [SOURCE_SYNTHETIC, SOURCE_REAL], index=0,
                      help="Synthetic is a control series with no predictable mean. "
                           "Real data needs scripts/download_data.py to be run first.")
    initial_train = st.slider("Initial training window (days)", 120, 600,
                              settings.experiment.initial_train_days, 12)
    test_window = st.slider("Test window per fold (days)", 5, 63,
                            settings.experiment.test_window_days, 1)
    cost_bps = st.slider("Transaction cost (bps per trade)", 0.0, 50.0,
                         float(settings.experiment.transaction_cost_bps), 0.5)
    seed = st.number_input("Random seed", 0, 10_000, settings.random_seed, 1)
    include_deep = st.checkbox("Include LSTM and Transformer", value=False,
                               help="Adds deep sequence models. Adds roughly 1.5 minutes on CPU.")
    st.markdown("---")
    st.caption("All models are refit on past data only in every fold. "
               "Metrics are computed on out-of-sample days.")

try:
    report = cached_run(ticker, source, initial_train, test_window, cost_bps, int(seed), include_deep)
except ValueError as exc:
    st.error(str(exc))
    st.stop()
is_real = source == SOURCE_REAL
table = report.table
models_only = [m for m in table.index if m != "buy_and_hold"]
sharpe_best = table.loc[models_only, "sharpe"].idxmax()
any_significant = any(
    np.isfinite(table.loc[m, "sharpe_ci_low"]) and table.loc[m, "sharpe_ci_low"] > 0
    for m in table.index
)

# KPI row
bh = table.loc["buy_and_hold"]
best = table.loc[sharpe_best]
c1, c2, c3, c4 = st.columns(4)
c1.markdown(kpi("Out-of-sample days", f"{report.config['out_of_sample_days']:,}",
                f"{report.config['rows_used']:,} usable rows · {report.label.split(' (')[0]}",
                COLORS["cyan"]), unsafe_allow_html=True)
c2.markdown(kpi("Best model (Sharpe)", MODEL_LABELS[sharpe_best],
                f"Sharpe {num(best['sharpe'])} · return {pct(best['total_return'])}",
                COLORS["violet"]).replace('class="value"', 'class="value text"'),
            unsafe_allow_html=True)
c3.markdown(kpi("Directional accuracy (best)", f"{best['directional_accuracy'] * 100:.1f}%",
                "Coin flip = 50.0%", COLORS["amber"]), unsafe_allow_html=True)
c4.markdown(kpi("Buy & hold return", pct(bh["total_return"]),
                f"Sharpe {num(bh['sharpe'])} · max DD {pct(bh['max_drawdown'])}",
                COLORS["green"] if bh["total_return"] >= 0 else COLORS["red"]),
            unsafe_allow_html=True)

if any_significant:
    st.markdown('<div class="verdict positive"><b>Statistical check:</b> at least one strategy has a '
                '95% Sharpe confidence interval entirely above zero on this sample. '
                'Still verify with other assets and periods before trusting it.</div>',
                unsafe_allow_html=True)
else:
    st.markdown('<div class="verdict neutral"><b>Statistical check:</b> no strategy has a 95% Sharpe '
                'confidence interval above zero on this sample. Any apparent outperformance is '
                'within the range of chance, so it cannot be claimed as a real edge.</div>',
                unsafe_allow_html=True)

tab_market, tab_models, tab_strategy, tab_forecast, tab_graph, tab_math, tab_ablation, tab_monitor, tab_method = st.tabs(
    ["Market", "Model comparison", "Strategy", "Forecasts", "Asset graph",
     "Math lab", "Feature ablation", "Monitoring", "Methodology"])

with tab_market:
    f = report.features
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.6, 0.2, 0.2],
                        vertical_spacing=0.04)
    fig.add_trace(go.Candlestick(x=f.index, open=f["Open"], high=f["High"], low=f["Low"],
                                 close=f["Close"], name="OHLC",
                                 increasing_line_color=COLORS["green"],
                                 decreasing_line_color=COLORS["red"]), row=1, col=1)
    for col, color in [("sma_5", COLORS["cyan"]), ("sma_20", COLORS["violet"])]:
        if col in f:
            fig.add_trace(go.Scatter(x=f.index, y=f[col], name=col.upper().replace("_", " "),
                                     line=dict(color=color, width=1.4)), row=1, col=1)
    fig.add_trace(go.Bar(x=f.index, y=f["Volume"], name="Volume",
                         marker_color="rgba(148,163,184,.45)"), row=2, col=1)
    vol_col = [c for c in f.columns if c.startswith("volatility_")][0]
    fig.add_trace(go.Scatter(x=f.index, y=f[vol_col], name="Annualised volatility",
                             line=dict(color=COLORS["amber"], width=1.6),
                             fill="tozeroy", fillcolor="rgba(251,191,36,.08)"), row=3, col=1)
    layout = plot_layout(640)
    layout["xaxis_rangeslider_visible"] = False
    layout["showlegend"] = True
    fig.update_layout(**layout)
    fig.update_yaxes(gridcolor=COLORS["line"])
    st.plotly_chart(fig, use_container_width=True)

with tab_models:
    labels = [MODEL_LABELS[m] for m in table.index]
    sharpe = table["sharpe"].to_numpy()
    lo = table["sharpe_ci_low"].to_numpy()
    hi = table["sharpe_ci_high"].to_numpy()
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=labels, y=sharpe, marker_color=[MODEL_COLORS[m] for m in table.index],
        error_y=dict(type="data", symmetric=False, array=np.nan_to_num(hi - sharpe),
                     arrayminus=np.nan_to_num(sharpe - lo), color=COLORS["muted"]),
        name="Sharpe (95% bootstrap CI)",
    ))
    fig.update_layout(**plot_layout(380), title="Annualised Sharpe ratio with 95% bootstrap interval")
    fig.add_hline(y=0, line_color=COLORS["muted"], line_dash="dot")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('<p class="note">A missing Sharpe (n/a) means the strategy stayed in cash for the entire '
                'period, so its volatility is zero. Error bars are 95% block-bootstrap intervals; '
                'a bar that crosses zero is not statistically distinguishable from zero.</p>',
                unsafe_allow_html=True)

    show = table.copy()
    show.index = [MODEL_LABELS[m] for m in table.index]
    fmt = pd.DataFrame(index=show.index)
    fmt["MAE"] = show["mae"].map(lambda v: num(v, 4))
    fmt["RMSE"] = show["rmse"].map(lambda v: num(v, 4))
    fmt["R²"] = show["r2"].map(lambda v: num(v, 3))
    fmt["Directional acc."] = show["directional_accuracy"].map(
        lambda v: "n/a" if not np.isfinite(v) else f"{v * 100:.1f}%")
    fmt["Total return"] = show["total_return"].map(pct)
    fmt["Sharpe"] = show["sharpe"].map(lambda v: num(v))
    fmt["Sharpe 95% CI"] = [
        "n/a" if not np.isfinite(a) else f"[{a:.2f}, {b:.2f}]"
        for a, b in zip(show["sharpe_ci_low"], show["sharpe_ci_high"])]
    fmt["Max drawdown"] = show["max_drawdown"].map(pct)
    fmt["Turnover / day"] = show["turnover_per_day"].map(lambda v: f"{v:.2f}")
    st.dataframe(fmt, use_container_width=True)
    st.markdown('<p class="note">Forecast-error metrics are computed on next-day log returns. '
                'Strategy metrics use a long/flat rule after transaction costs of '
                f'{cost_bps:.1f} bps per trade.</p>', unsafe_allow_html=True)

with tab_strategy:
    fig = go.Figure()
    for name, o in report.outcomes.items():
        fig.add_trace(go.Scatter(x=o.strategy_equity.index, y=o.strategy_equity.values,
                                 name=MODEL_LABELS[name],
                                 line=dict(color=MODEL_COLORS[name], width=2)))
    fig.add_trace(go.Scatter(x=report.benchmark_equity.index, y=report.benchmark_equity.values,
                             name=MODEL_LABELS["buy_and_hold"],
                             line=dict(color=MODEL_COLORS["buy_and_hold"], width=2, dash="dot")))
    fig.update_layout(**plot_layout(460), title="Growth of 1 unit, out-of-sample only")
    st.plotly_chart(fig, use_container_width=True)

    dd = {}
    for name, o in report.outcomes.items():
        dd[MODEL_LABELS[name]] = o.strategy_equity / o.strategy_equity.cummax() - 1.0
    dd[MODEL_LABELS["buy_and_hold"]] = report.benchmark_equity / report.benchmark_equity.cummax() - 1.0
    fig_dd = go.Figure()
    for label, series in dd.items():
        key = next(k for k, v in MODEL_LABELS.items() if v == label)
        fig_dd.add_trace(go.Scatter(x=series.index, y=series.values, name=label,
                                    line=dict(color=MODEL_COLORS[key], width=1.4)))
    fig_dd.update_layout(**plot_layout(300), title="Drawdown from peak")
    st.plotly_chart(fig_dd, use_container_width=True)

with tab_forecast:
    chosen = st.selectbox("Model", [m for m in report.outcomes if m not in ("zero_return",)],
                          format_func=lambda m: MODEL_LABELS[m], index=2)
    o = report.outcomes[chosen]
    actual = report.y.loc[o.predictions.index]
    left, right = st.columns([3, 2])
    with left:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=actual.index, y=actual.values, name="Actual next-day log return",
                                 line=dict(color="rgba(148,163,184,.6)", width=1)))
        fig.add_trace(go.Scatter(x=o.predictions.index, y=o.predictions.values, name="Forecast",
                                 line=dict(color=MODEL_COLORS[chosen], width=1.6)))
        fig.update_layout(**plot_layout(380), title="Out-of-sample forecasts vs outcomes")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = go.Figure(go.Scatter(
            x=o.predictions.values, y=actual.values, mode="markers",
            marker=dict(color=MODEL_COLORS[chosen], size=5, opacity=0.55)))
        fig.update_layout(**plot_layout(380), title="Forecast vs actual",
                          xaxis_title="Forecast", yaxis_title="Actual")
        st.plotly_chart(fig, use_container_width=True)
    hit = pd.Series(np.sign(actual.values) == np.sign(o.predictions.values), index=actual.index)
    rolling = hit.rolling(63, min_periods=20).mean()
    fig = go.Figure(go.Scatter(x=rolling.index, y=rolling.values, name="63-day directional accuracy",
                               line=dict(color=COLORS["amber"], width=1.8)))
    fig.add_hline(y=0.5, line_color=COLORS["muted"], line_dash="dot")
    fig.update_layout(**plot_layout(260), title="Rolling directional accuracy (50% = chance)")
    st.plotly_chart(fig, use_container_width=True)

with tab_graph:
    universe_tickers = tuple(settings.market.default_tickers)
    gwin, gthr = 60, 0.3
    if is_real:
        closes = load_multi_asset_closes()
        returns = np.log(closes).diff().dropna()
        st.markdown('<p class="note"><b>Real data.</b> Daily closes for MSFT, IBM, SBUX, AAPL and the S&amp;P 500, '
                    'March 2007 to March 2016, from the sample files in <code>data/sample</code>. '
                    'Each graph uses only the 60 days that end on the displayed date.</p>',
                    unsafe_allow_html=True)
    else:
        universe = cached_universe(universe_tickers, int(seed))
        returns = pd.concat({t: np.log(df["Close"]).diff() for t, df in universe.items()}, axis=1).dropna()
        st.markdown('<p class="note"><b>Synthetic control.</b> Six series that share one market factor. '
                    'Correlations are real by construction; there is no predictable return structure. '
                    'Each graph uses only the 60 days that end on the displayed date.</p>',
                    unsafe_allow_html=True)
    gf = graph_features(returns, window=gwin, threshold=gthr)
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Average pairwise correlation", "Graph density at 0.30"))
    fig.add_trace(go.Scatter(x=gf.index, y=gf["avg_pair_corr"], line=dict(color=COLORS["cyan"])), row=1, col=1)
    fig.add_trace(go.Scatter(x=gf.index, y=gf["graph_density"], line=dict(color=COLORS["violet"])), row=1, col=2)
    fig.update_layout(**plot_layout(320), showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    end_pos = len(returns) - 1
    C = rolling_correlation(returns, end_pos, gwin)
    names = list(returns.columns)
    heat = go.Figure(go.Heatmap(z=C, x=names, y=names, zmin=-1, zmax=1,
                                colorscale=[[0, "#F87171"], [0.5, "#0F1729"], [1, "#22D3EE"]],
                                text=np.round(C, 2), texttemplate="%{text}"))
    heat.update_layout(**plot_layout(380), title=f"Correlation matrix, last {gwin} days")
    left, right = st.columns([3, 2])
    with left:
        st.plotly_chart(heat, use_container_width=True)
    G = correlation_to_graph(C, names, gthr)
    summary = summarise_graph(G)
    with right:
        st.markdown("**Network at the latest date**")
        st.markdown(f"- Edges: **{summary['edges']}** of {len(names) * (len(names) - 1) // 2}")
        st.markdown(f"- Connected components: **{summary['connected_components']}**")
        st.markdown(f"- Communities: **{len(summary['communities'])}**, modularity {summary['modularity']:.2f}")
        st.markdown(f"- Most central asset: **{summary['most_central_asset']}**")
        st.markdown("**Communities**")
        for k, members in enumerate(summary["communities"], 1):
            st.markdown(f"{k}. {', '.join(members)}")

with tab_math:
    st.markdown('<p class="note">Numerical methods implemented from first principles and checked '
                'against NumPy. Each panel is a verifiable computation, not a forecast.</p>',
                unsafe_allow_html=True)
    res = pca(returns.to_numpy())
    fig = go.Figure(go.Bar(x=[f"PC{i + 1}" for i in range(len(res.explained_variance_ratio))],
                           y=res.explained_variance_ratio,
                           marker_color=[COLORS["amber"]] + [COLORS["muted"]] * (len(res.explained_variance_ratio) - 1)))
    fig.update_layout(**plot_layout(300), title="PCA via SVD: share of variance per component")
    st.plotly_chart(fig, use_container_width=True)
    corr_full = np.corrcoef(returns.to_numpy(), rowvar=False)
    lam, vec, iters = power_iteration(corr_full)
    ref = float(np.linalg.eigvalsh(corr_full)[-1])
    c1, c2, c3 = st.columns(3)
    c1.markdown(kpi("Market-mode eigenvalue", f"{lam:.3f}", f"power iteration, {iters} steps",
                    COLORS["amber"]), unsafe_allow_html=True)
    c2.markdown(kpi("NumPy reference", f"{ref:.3f}", f"absolute error {abs(lam - ref):.1e}",
                    COLORS["cyan"]), unsafe_allow_html=True)
    c3.markdown(kpi("Variance explained by PC1", f"{res.explained_variance_ratio[0] * 100:.1f}%",
                    "common factor strength", COLORS["violet"]), unsafe_allow_html=True)

    Xm = report.X.to_numpy()
    Xm = (Xm - Xm.mean(axis=0)) / Xm.std(axis=0)
    ym = report.y.to_numpy()
    alpha = 0.05
    n = len(ym)
    A = Xm.T @ Xm / n + alpha * np.eye(Xm.shape[1])
    w_star = np.linalg.solve(A, Xm.T @ ym / n)
    L = float(np.linalg.eigvalsh(2 * Xm.T @ Xm / n + 2 * alpha * np.eye(Xm.shape[1]))[-1])
    w_gd, hist = gradient_descent(lambda w: ridge_gradient(w, Xm, ym, alpha),
                                  np.zeros(Xm.shape[1]), lr=1.0 / L, n_iter=3000)
    dist = np.linalg.norm(w_gd - w_star)
    fig = go.Figure(go.Scatter(y=hist, line=dict(color=COLORS["red"], width=2)))
    fig.update_layout(**plot_layout(300), title="Gradient descent on ridge regression: gradient norm per step")
    fig.update_yaxes(type="log")
    st.plotly_chart(fig, use_container_width=True)
    st.markdown(f'<p class="note">Step size 1/L with L = {L:.3f} (largest curvature). After {len(hist)} steps '
                f'the distance to the closed-form ridge solution is {dist:.2e}.</p>', unsafe_allow_html=True)

with tab_ablation:
    st.markdown('<p class="note">Does each information source add out-of-sample value? The same folds, '
                'models and costs are used for every feature set. Only the features change.</p>',
                unsafe_allow_html=True)
    if is_real:
        st.warning("Feature ablation needs at least three assets with OHLCV data. The real sample only has "
                   "AAPL with OHLCV, so this test is unavailable in real mode. Download more tickers with "
                   "scripts/download_data.py to enable it.")
    elif st.button("Run feature ablation", type="primary"):
        st.session_state["ablation"] = cached_ablation(
            universe_tickers, ticker, int(seed), initial_train, test_window, cost_bps,
            settings.experiment.n_lags, gwin, gthr)
    if not is_real and "ablation" in st.session_state:
        ab = st.session_state["ablation"].copy()
        show = pd.DataFrame(index=ab.index)
        show["features"] = ab["n_features"]
        show["Directional acc."] = ab["directional_accuracy"].map(lambda v: f"{v * 100:.1f}%")
        show["Total return"] = ab["total_return"].map(pct)
        show["Sharpe"] = ab["sharpe"].map(lambda v: num(v))
        show["Max drawdown"] = ab["max_drawdown"].map(pct)
        st.dataframe(show, use_container_width=True)
        labels = [f"{a} · {MODEL_LABELS.get(b, b)}" for a, b in ab.index]
        fig = go.Figure(go.Bar(x=labels, y=ab["sharpe"].to_numpy(), marker_color=COLORS["cyan"]))
        fig.add_hline(y=0, line_color=COLORS["muted"], line_dash="dot")
        fig.update_layout(**plot_layout(320), title="Sharpe by feature set and model")
        st.plotly_chart(fig, use_container_width=True)
    elif not is_real:
        st.info("Press the button to run the ablation. It takes about half a minute.")

with tab_monitor:
    st.markdown('<p class="note">Feature drift is measured with the Population Stability Index (PSI). '
                'The first 60% of the data is the reference, the last 40% is the current window. '
                'PSI above 0.25 means a major shift.</p>', unsafe_allow_html=True)
    feats = report.features
    cut = int(len(feats) * 0.6)
    cols = [c for c in ["simple_return", "log_return", "volatility_20", "sma_5", "sma_20", "Volume"] if c in feats.columns]
    rep_df = drift_report(feats[cols].iloc[:cut], feats[cols].iloc[cut:])
    show_d = rep_df.copy()
    show_d["psi"] = show_d["psi"].map(lambda v: f"{v:.3f}")
    st.dataframe(show_d, use_container_width=True)
    with PredictionLog(ROOT / "data" / "monitoring" / "predictions.sqlite") as log:
        summary = log.summary(ticker, "ridge")
    if summary.get("reconciled", 0):
        st.markdown(kpi("Reconciled live forecasts (ridge)", str(summary["reconciled"]),
                        f"MAE {num(summary['mae'], 4)} · directional {summary['directional_accuracy'] * 100:.1f}%",
                        COLORS["cyan"]), unsafe_allow_html=True)
    else:
        st.markdown('<p class="note">No reconciled live forecasts yet. The API records a forecast each time it '
                    'runs on current data, and the log is reconciled once the realised return is known.</p>',
                    unsafe_allow_html=True)

with tab_method:
    st.markdown("""
**Question.** Does a forecasting model contain information that is useful after costs,
compared with naive benchmarks?

**Protocol.**
- Each model's features at day *t* use only data up to the close of *t*. The target is the log return
  from *t* to *t+1*. A unit test checks that changing future prices does not change past features.
- Walk-forward evaluation: the model is refit on all earlier data in each fold, then predicts the next
  test window. A one-day gap separates training targets from test features.
- Strategy: fully invested when the forecast is positive, otherwise in cash. Each position change pays
  the configured transaction cost.
- Uncertainty: the Sharpe ratio has a 95% circular block-bootstrap interval (block = 21 days) that keeps
  volatility clustering in the resamples.

**Limitations.**
- A single asset and a single period can produce large, misleading results. Validate across assets and
  regimes before drawing conclusions.
- The synthetic control has no predictable mean, so a valid pipeline should *not* beat the benchmarks on it.
- Costs are a flat assumption. Slippage, borrowing costs and market impact are not modelled.
- Real-mode multi-asset analysis uses close prices only; OHLCV features and the ablation need downloaded data.
- Real market results cover a short sample (AAPL, 2015 to 2017) and do not generalise to other periods.
""")

st.markdown(f'<div class="footer">NeuroGraph AI v0.4.0 · Developed by {DEVELOPER} · MIT License · '
            'Research output only, not investment advice</div>', unsafe_allow_html=True)
