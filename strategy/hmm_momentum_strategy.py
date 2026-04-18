import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from hmmlearn import hmm
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

# ================= CONFIG =================
INITIAL_CAPITAL = 5_000_000
COST_PER_SIDE = 0.00268
REBALANCE_FREQ = 'ME'

TARGET_VOL = 0.25
MIN_EXPOSURE = 0.3
MAX_EXPOSURE = 1.0

N_REGIMES = 5

REGIME_MULT = {0: 1.0, 1: 0.85, 2: 0.65, 3: 0.45, 4: 0.25}
REGIME_MAX_STOCKS = {0: 12, 1: 10, 2: 8, 3: 6, 4: 4}

MIN_DAYS_FOR_HMM = 252


# 1. MARKET BREADTH
def calculate_market_breadth(df):
    df = df.copy()
    df['chg'] = df.groupby('fid')['close'].diff()
    daily = df.groupby('tradedate').agg(
        adv=('chg', lambda x: (x > 0).sum()),
        dec=('chg', lambda x: (x < 0).sum())
    )
    daily['ad'] = (daily['adv'] - daily['dec']).cumsum()
    daily['ad_ma'] = daily['ad'].rolling(20).mean()
    daily['breadth'] = np.where(daily['ad'] < daily['ad_ma'], -1, 1)
    return daily['breadth']


# 2. HMM REGIME
def detect_market_regime_realtime(index_data, current_date):
    hist_data = index_data[index_data.index <= current_date].copy()
    if len(hist_data) < MIN_DAYS_FOR_HMM:
        return 2

    hist_data['ret'] = hist_data['close'].pct_change()
    hist_data['vol'] = hist_data['ret'].rolling(20).std() * np.sqrt(252)
    data = hist_data.dropna()

    if len(data) < MIN_DAYS_FOR_HMM:
        return 2

    try:
        X = StandardScaler().fit_transform(data[['ret', 'vol']])
        model = hmm.GaussianHMM(
            n_components=N_REGIMES,
            covariance_type="full",
            n_iter=1000,
            random_state=42
        )
        model.fit(X)
        states = model.predict(X)

        stats = []
        for s in range(N_REGIMES):
            regime_mask = states == s
            if regime_mask.sum() > 0:
                stats.append({
                    'state': s,
                    'ret': data.loc[regime_mask, 'ret'].mean(),
                    'vol': data.loc[regime_mask, 'vol'].mean()
                })

        if not stats:
            return 2

        stats_df = pd.DataFrame(stats).sort_values(
            ['ret', 'vol'], ascending=[False, True]
        )
        mapping = {int(stats_df.iloc[i]['state']): i for i in range(len(stats_df))}
        return mapping[states[-1]]

    except Exception:
        return 2


# 3. FEATURES (Momentum)
def add_features(df):
    df = df.sort_values(['fid', 'tradedate']).copy()
    df['ret'] = df.groupby('fid')['close'].pct_change()
    df['mom_12m'] = df.groupby('fid')['close'].pct_change(252)
    df['mom_1m'] = df.groupby('fid')['close'].pct_change(21)
    df['mom_12_1'] = df['mom_12m'] - df['mom_1m']
    df['sma_200'] = df.groupby('fid')['close'].transform(
        lambda x: x.rolling(200).mean()
    )
    df['trend'] = (df['close'] > df['sma_200']).astype(int)
    df['exec_price'] = (df['open'] + df['high'] + df['low'] + df['close']) / 4
    return df


# 4. MOMENTUM SELECTION
def select_stocks(df, date, max_stocks):
    hist = df[df['tradedate'] < date]
    latest = hist.groupby('fid').last()
    latest = latest[
        (latest['trend'] == 1) &
        (~latest['mom_12_1'].isna())
    ]
    return list(latest.nlargest(max_stocks, 'mom_12_1').index)


# 5. MACRO RISK ENGINE
def macro_engine(date, regime, breadth, index_vol):
    vol_scalar = index_vol.get(date, 0.15)
    exposure = TARGET_VOL / (vol_scalar + 1e-6)
    exposure *= REGIME_MULT[regime]
    exposure = np.clip(exposure, MIN_EXPOSURE, MAX_EXPOSURE)
    return exposure, REGIME_MAX_STOCKS[regime]


# 6. BACKTEST
def run_strategy(df, index, breadth, index_vol):
    cash = INITIAL_CAPITAL
    holdings = {}
    history = []
    trade_log = []

    dates = sorted(df['tradedate'].unique())
    rebal_dates = pd.date_range(dates[0], dates[-1], freq=REBALANCE_FREQ)

    print("\nRunning backtest...")
    print(f"Total dates to process: {len(dates)}")

    last_pct = 0

    for i in range(len(dates) - 1):
        today, tomorrow = dates[i], dates[i + 1]

        pct = int((i / len(dates)) * 100)
        if pct >= last_pct + 10:
            print(f"Progress: {pct}% complete...")
            last_pct = pct

        prices = df[df['tradedate'] == today].set_index('fid')['close']
        equity = sum(holdings[f] * prices.get(f, 0) for f in holdings)
        nav = cash + equity

        r = detect_market_regime_realtime(index, today)
        exposure, max_stocks = macro_engine(today, r, breadth, index_vol)

        history.append({
            'date': today,
            'nav': nav,
            'exposure': exposure,
            'regime': r,
            'cash': cash,
            'equity': equity,
            'num_holdings': len(holdings),
            'holdings_snapshot': set(holdings.keys())
        })

        if today not in rebal_dates:
            continue

        picks = select_stocks(df, today, max_stocks)

        if not picks:
            if r < 4:
                continue
            else:
                tmr_prices = df[df['tradedate'] == tomorrow].set_index('fid')['exec_price']
                for f in list(holdings):
                    if f in tmr_prices:
                        proceeds = holdings[f] * tmr_prices[f] * (1 - COST_PER_SIDE)
                        trade_log.append({
                            'date': tomorrow, 'fid': f, 'action': 'SELL',
                            'shares': holdings[f], 'price': tmr_prices[f],
                            'value': proceeds, 'reason': 'cash_call'
                        })
                        cash += proceeds
                        del holdings[f]
                continue

        target_val = nav * exposure / len(picks)
        tmr_prices = df[df['tradedate'] == tomorrow].set_index('fid')['exec_price']

        for f in list(holdings):
            if f not in picks and f in tmr_prices:
                proceeds = holdings[f] * tmr_prices[f] * (1 - COST_PER_SIDE)
                trade_log.append({
                    'date': tomorrow, 'fid': f, 'action': 'SELL',
                    'shares': holdings[f], 'price': tmr_prices[f],
                    'value': proceeds, 'reason': 'rebalance_exit'
                })
                cash += proceeds
                del holdings[f]

        for f in picks:
            if f not in tmr_prices:
                continue
            price = tmr_prices[f]
            target_sh = int(target_val / price)
            cur = holdings.get(f, 0)
            delta = target_sh - cur

            if delta > 0:
                cost = delta * price * (1 + COST_PER_SIDE)
                if cash >= cost:
                    cash -= cost
                    holdings[f] = target_sh
                    trade_log.append({
                        'date': tomorrow, 'fid': f, 'action': 'BUY',
                        'shares': delta, 'price': price,
                        'value': cost, 'reason': 'rebalance_entry'
                    })
            elif delta < 0:
                proceeds = (-delta) * price * (1 - COST_PER_SIDE)
                cash += proceeds
                holdings[f] = target_sh
                trade_log.append({
                    'date': tomorrow, 'fid': f, 'action': 'TRIM',
                    'shares': delta, 'price': price,
                    'value': proceeds, 'reason': 'rebalance_size'
                })

    print(" Backtest complete!\n")
    pf = pd.DataFrame(history)
    trades = pd.DataFrame(trade_log)
    return pf, trades


# 7. PORTFOLIO TURNOVER
def calculate_turnover(pf, trades):
    if trades.empty:
        return pd.Series(dtype=float), 0.0

    trades['month'] = pd.to_datetime(trades['date']).dt.to_period('M')
    monthly_buy = trades[trades['action'].isin(['BUY'])].groupby('month')['value'].sum()
    monthly_sell = trades[trades['action'].isin(['SELL', 'TRIM'])].groupby('month')['value'].sum()

    all_months = monthly_buy.index.union(monthly_sell.index)
    monthly_turnover = pd.Series(index=all_months, dtype=float)
    for m in all_months:
        b = monthly_buy.get(m, 0)
        s = monthly_sell.get(m, 0)
        monthly_turnover[m] = min(b, s)

    pf_monthly = pf.set_index(pd.to_datetime(pf['date'])).resample('ME')['nav'].mean()
    pf_monthly.index = pf_monthly.index.to_period('M')

    monthly_tr = monthly_turnover / pf_monthly.reindex(monthly_turnover.index).ffill()
    annual_turnover = monthly_tr.mean() * 12

    return monthly_tr, annual_turnover


# 8. ROLLING OUTPERFORMANCE
def rolling_outperformance(pf, index, windows=[252, 756, 1260]):
    """
    Rolling cumulative return and outperformance table.
    Windows: 252=1Y, 756=3Y, 1260=5Y
    """
    pf_ret = pf.set_index(pd.to_datetime(pf['date']))['nav'].pct_change()
    idx_aligned = index['close'].reindex(pf_ret.index, method='ffill')
    idx_ret = idx_aligned.pct_change()

    results = {}
    for w in windows:
        port_roll = pf_ret.rolling(w).apply(lambda x: (1 + x).prod() - 1)
        bench_roll = idx_ret.rolling(w).apply(lambda x: (1 + x).prod() - 1)
        alpha = port_roll - bench_roll
        results[f'{w}d_port'] = port_roll
        results[f'{w}d_bench'] = bench_roll
        results[f'{w}d_alpha'] = alpha

    df_roll = pd.DataFrame(results)

    print("\n ROLLING OUTPERFORMANCE TABLE")
    print("=" * 85)
    header = f"{'Window':<12} {'Port Avg':>10} {'Bench Avg':>10} {'Alpha Avg':>12} {'Hit Rate':>10} {'Worst':>10}"
    print(header)
    print("-" * 85)

    for w in windows:
        port = df_roll[f'{w}d_port'].dropna()
        bench = df_roll[f'{w}d_bench'].dropna()
        alpha = df_roll[f'{w}d_alpha'].dropna()
        if len(alpha) == 0:
            continue
        hit = (alpha > 0).mean()
        label = f"{w//252}Y"
        print(f"{label:<12} {port.mean():>9.2%} "
              f"{bench.mean():>9.2%} "
              f"{alpha.mean():>11.2%} "
              f"{hit:>9.2%} "
              f"{alpha.min():>9.2%}")

    print("=" * 85)
    return df_roll  # FIX: was missing return statement


# 9. COMPREHENSIVE METRICS
def calculate_metrics(pf):
    # FIX: this function was entirely missing from the previous version
    pf = pf.copy()
    pf['ret'] = pf['nav'].pct_change()

    years = (pf['date'].iloc[-1] - pf['date'].iloc[0]).days / 365.25
    total_return = (pf['nav'].iloc[-1] / pf['nav'].iloc[0]) - 1
    cagr = (pf['nav'].iloc[-1] / pf['nav'].iloc[0]) ** (1 / years) - 1

    daily_vol = pf['ret'].std()
    annual_vol = daily_vol * np.sqrt(252)

    sharpe = (pf['ret'].mean() / daily_vol) * np.sqrt(252) if daily_vol > 0 else 0

    downside_ret = pf['ret'][pf['ret'] < 0]
    sortino = (pf['ret'].mean() / downside_ret.std()) * np.sqrt(252) if len(downside_ret) > 0 else 0

    pf['cummax'] = pf['nav'].cummax()
    pf['dd'] = (pf['nav'] / pf['cummax'] - 1)
    max_dd = pf['dd'].min()
    calmar = cagr / abs(max_dd) if max_dd != 0 else 0

    win_rate = (pf['ret'] > 0).sum() / len(pf['ret'].dropna())
    wins = pf['ret'][pf['ret'] > 0]
    losses = pf['ret'][pf['ret'] < 0]
    avg_win = wins.mean() if len(wins) > 0 else 0
    avg_loss = losses.mean() if len(losses) > 0 else 0
    win_loss_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else 0

    best_day = pf['ret'].max()
    worst_day = pf['ret'].min()

    pf_monthly = pf.set_index('date').resample('ME').last()
    pf_monthly['ret'] = pf_monthly['nav'].pct_change()
    best_month = pf_monthly['ret'].max()
    worst_month = pf_monthly['ret'].min()
    positive_months = (pf_monthly['ret'] > 0).sum() / len(pf_monthly['ret'].dropna())

    var_95 = pf['ret'].quantile(0.05)
    cvar_95 = pf['ret'][pf['ret'] <= var_95].mean()

    dd_duration = 0
    max_dd_duration = 0
    for dd in pf['dd']:
        if dd < 0:
            dd_duration += 1
            max_dd_duration = max(max_dd_duration, dd_duration)
        else:
            dd_duration = 0

    metrics = {
        'Total Return': f"{total_return:.2%}",
        'CAGR': f"{cagr:.2%}",
        'Annual Volatility': f"{annual_vol:.2%}",
        'Sharpe Ratio': f"{sharpe:.2f}",
        'Sortino Ratio': f"{sortino:.2f}",
        'Calmar Ratio': f"{calmar:.2f}",
        'Max Drawdown': f"{max_dd:.2%}",
        'Max DD Duration (days)': f"{max_dd_duration}",
        'Win Rate (daily)': f"{win_rate:.2%}",
        'Avg Win': f"{avg_win:.2%}",
        'Avg Loss': f"{avg_loss:.2%}",
        'Win/Loss Ratio': f"{win_loss_ratio:.2f}",
        'Best Day': f"{best_day:.2%}",
        'Worst Day': f"{worst_day:.2%}",
        'Best Month': f"{best_month:.2%}",
        'Worst Month': f"{worst_month:.2%}",
        'Positive Months %': f"{positive_months:.2%}",
        'VaR (95%)': f"{var_95:.2%}",
        'CVaR (95%)': f"{cvar_95:.2%}",
        'Final NAV': f"₹{pf['nav'].iloc[-1]:,.0f}",
        'Start Date': pf['date'].iloc[0].strftime('%Y-%m-%d'),
        'End Date': pf['date'].iloc[-1].strftime('%Y-%m-%d'),
        'Trading Days': len(pf)
    }
    return metrics, pf


def calculate_metrics_from_nav(nav_series, date_series):
    """
    Compute the same display metrics as calculate_metrics() but from a
    plain NAV series + matching date series (no exposure/holdings columns needed).
    Returns a dict of formatted strings matching the calculate_metrics() output keys.
    """
    ret = nav_series.pct_change()

    years = (date_series.iloc[-1] - date_series.iloc[0]).days / 365.25
    total_return = (nav_series.iloc[-1] / nav_series.iloc[0]) - 1
    cagr = (nav_series.iloc[-1] / nav_series.iloc[0]) ** (1 / years) - 1

    daily_vol = ret.std()
    annual_vol = daily_vol * np.sqrt(252)

    sharpe = (ret.mean() / daily_vol) * np.sqrt(252) if daily_vol > 0 else 0

    downside_ret = ret[ret < 0]
    sortino = (ret.mean() / downside_ret.std()) * np.sqrt(252) if len(downside_ret) > 0 else 0

    cummax = nav_series.cummax()
    dd = nav_series / cummax - 1
    max_dd = dd.min()
    calmar = cagr / abs(max_dd) if max_dd != 0 else 0

    win_rate = (ret > 0).sum() / len(ret.dropna())
    wins = ret[ret > 0]
    losses = ret[ret < 0]
    avg_win = wins.mean() if len(wins) > 0 else 0
    avg_loss = losses.mean() if len(losses) > 0 else 0
    win_loss_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else 0

    best_day = ret.max()
    worst_day = ret.min()

    tmp = pd.DataFrame({'nav': nav_series.values, 'date': date_series.values})
    tmp = tmp.set_index('date')
    monthly = tmp.resample('ME').last()
    monthly['ret'] = monthly['nav'].pct_change()
    best_month = monthly['ret'].max()
    worst_month = monthly['ret'].min()
    positive_months = (monthly['ret'] > 0).sum() / len(monthly['ret'].dropna())

    var_95 = ret.quantile(0.05)
    cvar_95 = ret[ret <= var_95].mean()

    dd_duration = 0
    max_dd_duration = 0
    for d in dd:
        if d < 0:
            dd_duration += 1
            max_dd_duration = max(max_dd_duration, dd_duration)
        else:
            dd_duration = 0

    # Rebase final NAV to same starting capital as strategy for comparability
    final_nav_rebased = nav_series.iloc[-1] / nav_series.iloc[0] * INITIAL_CAPITAL

    return {
        'Total Return': f"{total_return:.2%}",
        'CAGR': f"{cagr:.2%}",
        'Annual Volatility': f"{annual_vol:.2%}",
        'Sharpe Ratio': f"{sharpe:.2f}",
        'Sortino Ratio': f"{sortino:.2f}",
        'Calmar Ratio': f"{calmar:.2f}",
        'Max Drawdown': f"{max_dd:.2%}",
        'Max DD Duration (days)': f"{max_dd_duration}",
        'Win Rate (daily)': f"{win_rate:.2%}",
        'Avg Win': f"{avg_win:.2%}",
        'Avg Loss': f"{avg_loss:.2%}",
        'Win/Loss Ratio': f"{win_loss_ratio:.2f}",
        'Best Day': f"{best_day:.2%}",
        'Worst Day': f"{worst_day:.2%}",
        'Best Month': f"{best_month:.2%}",
        'Worst Month': f"{worst_month:.2%}",
        'Positive Months %': f"{positive_months:.2%}",
        'VaR (95%)': f"{var_95:.2%}",
        'CVaR (95%)': f"{cvar_95:.2%}",
        'Final NAV': f"₹{final_nav_rebased:,.0f}  (rebased)",
        'Start Date': date_series.iloc[0].strftime('%Y-%m-%d'),
        'End Date': date_series.iloc[-1].strftime('%Y-%m-%d'),
        'Trading Days': len(ret)
    }


# 10. VISUALIZATIONS
def create_visualizations(pf, index, df_roll, monthly_tr, trades):
    fig = plt.figure(figsize=(18, 10))
    fig.suptitle("Strategy Performance Overview", fontsize=14)

    # 1. NAV vs Benchmark
    ax1 = plt.subplot(2, 3, 1)
    pf_nav = pf.set_index('date')['nav']
    bench_nav = index['close'].reindex(pf_nav.index, method='ffill')
    # FIX: rebase benchmark to same starting NAV so both lines are on same scale
    bench_nav = bench_nav / bench_nav.iloc[0] * pf_nav.iloc[0]
    ax1.plot(pf_nav, label="Strategy", linewidth=2)
    ax1.plot(bench_nav, label="NSE Proxy", linewidth=2)
    ax1.set_title("NAV vs Benchmark")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # 2. Drawdown
    ax2 = plt.subplot(2, 3, 2)
    ax2.plot(pf['date'], pf['dd'] * 100)
    ax2.fill_between(pf['date'], pf['dd'] * 100, 0, alpha=0.3, color='red')
    ax2.set_title("Drawdown (%)")
    ax2.grid(alpha=0.3)

    # 3. Rolling Alpha (1Y / 3Y / 5Y)
    ax3 = plt.subplot(2, 3, 3)
    if df_roll is not None:
        if '252d_alpha' in df_roll.columns:
            ax3.plot(df_roll.index, df_roll['252d_alpha'] * 100, label="1Y")
        if '756d_alpha' in df_roll.columns:
            ax3.plot(df_roll.index, df_roll['756d_alpha'] * 100, label="3Y")
        if '1260d_alpha' in df_roll.columns:
            ax3.plot(df_roll.index, df_roll['1260d_alpha'] * 100, label="5Y")
    ax3.axhline(0, linestyle='--', color='black')
    ax3.set_title("Rolling Outperformance (%)")
    ax3.legend()
    ax3.grid(alpha=0.3)

    # 4. Exposure
    ax4 = plt.subplot(2, 3, 4)
    ax4.plot(pf['date'], pf['exposure'])
    ax4.set_ylim(0, 1.1)
    ax4.set_title("Exposure")
    ax4.grid(alpha=0.3)

    # 5. Position Count
    ax5 = plt.subplot(2, 3, 5)
    ax5.plot(pf['date'], pf['num_holdings'])
    ax5.set_title("Number of Holdings")
    ax5.grid(alpha=0.3)

    # 6. Turnover
    ax6 = plt.subplot(2, 3, 6)
    if monthly_tr is not None and len(monthly_tr) > 0:
        ax6.bar(range(len(monthly_tr)), monthly_tr.values * 100)
    ax6.set_title("Monthly Turnover (%)")
    ax6.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


# 11. PRINT TRADE LOG
def print_trade_log(trades, n=30):
    if trades is None or trades.empty:
        print("No trades recorded.")
        return
    print(f"\n TRADE LOG (showing first {n} of {len(trades)} trades)")
    print("=" * 80)
    print(trades.head(n).to_string(index=False))
    print("=" * 80)
    trades.to_csv('trade_log.csv', index=False)
    print("Full trade log saved to trade_log.csv")


# 12. PERFORMANCE SUMMARY
def analyze(pf, trades, index, benchmark_nse500=None):
    metrics, pf_enhanced = calculate_metrics(pf)

    # Build benchmark metrics if benchmark is provided
    bench_metrics = None
    if benchmark_nse500 is not None:
        bench = benchmark_nse500.copy().reset_index()
        if 'tradedate' in bench.columns:
            bench.rename(columns={'tradedate': 'date'}, inplace=True)
        bench['date'] = pd.to_datetime(bench['date'])
        pf_dates = pd.to_datetime(pf_enhanced['date'])
        bench = bench[(bench['date'] >= pf_dates.iloc[0]) & (bench['date'] <= pf_dates.iloc[-1])]
        bench = bench.sort_values('date').dropna(subset=['nav'])
        if len(bench) > 10:
            bench_metrics = calculate_metrics_from_nav(
                bench['nav'].reset_index(drop=True),
                bench['date'].reset_index(drop=True)
            )

    # Print side-by-side performance summary
    if bench_metrics is not None:
        col_w = 28
        print("\nPERFORMANCE SUMMARY")
        print("-" * (col_w + 20 + 20))
        print(f"{'Metric':<{col_w}} {'Strategy':>18} {'NSE500 Proxy':>18}")
        print("-" * (col_w + 20 + 20))

        display_keys = [
            'Total Return', 'CAGR', 'Annual Volatility',
            'Sharpe Ratio', 'Sortino Ratio', 'Calmar Ratio',
            'Max Drawdown', 'Max DD Duration (days)',
            'Final NAV', 'Start Date', 'End Date', 'Trading Days'
        ]
        for k in display_keys:
            s_val = metrics.get(k, 'N/A')
            b_val = bench_metrics.get(k, 'N/A')
            print(f"{k:<{col_w}} {str(s_val):>18} {str(b_val):>18}")
        print("-" * (col_w + 20 + 20))
    else:
        # Original single-column display 
        print("\nPERFORMANCE SUMMARY")
        print("-" * 60)
        keys = [
            'Total Return', 'CAGR', 'Annual Volatility',
            'Sharpe Ratio', 'Max Drawdown', 'Final NAV'
        ]
        for k in keys:
            print(f"{k:<25} {metrics[k]}")

    monthly_tr, annual_to = calculate_turnover(pf_enhanced, trades)
    print(f"\nAnnual Turnover: {annual_to:.2%}")

    df_roll = rolling_outperformance(pf_enhanced, index, windows=[252, 756, 1260])

    create_visualizations(pf_enhanced, index, df_roll, monthly_tr, trades)

    return metrics


# 13. NSE 500 BENCHMARK COMPARISON
def build_nse500_benchmark(df):
    """
    Simulated NSE 500 = equal-weight daily return of all stocks where in_NSE500 == 1
    """
    df_nse = df[df['in_NSE500'] == 1].copy()
    df_nse['ret'] = df_nse.groupby('fid')['close'].pct_change()

    bench = df_nse.groupby('tradedate')['ret'].mean().to_frame('ret')
    bench = bench.sort_index()
    bench['ret'] = bench['ret'].fillna(0)
    bench['nav'] = (1 + bench['ret']).cumprod()
    return bench


def compute_required_metrics_vs_benchmark(pf, benchmark):
    pf = pf.copy()
    pf['date'] = pd.to_datetime(pf['date'])
    pf['ret'] = pf['nav'].pct_change()

    benchmark = benchmark.copy().reset_index()
    if 'tradedate' in benchmark.columns:
        benchmark.rename(columns={'tradedate': 'date'}, inplace=True)
    benchmark['date'] = pd.to_datetime(benchmark['date'])

    merged = pd.merge(
        pf[['date', 'ret']],
        benchmark[['date', 'ret']],
        on='date',
        suffixes=('_p', '_b')
    ).dropna()

    def compute_metrics(data):
        years = len(data) / 252

        total_return = (1 + data['ret_p']).prod()
        cagr = total_return ** (1 / years) - 1
        ann_std = data['ret_p'].std() * np.sqrt(252)

        cum = (1 + data['ret_p']).cumprod()
        dd = cum / cum.cummax() - 1
        max_dd = dd.min()

        active = data['ret_p'] - data['ret_b']
        ir = (active.mean() / active.std()) * np.sqrt(252)

        up = data[data['ret_b'] > 0]
        down = data[data['ret_b'] < 0]
        up_capture = up['ret_p'].mean() / up['ret_b'].mean()
        down_capture = down['ret_p'].mean() / down['ret_b'].mean()


        return {
            "Information Ratio": ir,
            "Up Capture": up_capture,
            "Down Capture": down_capture,
            
        }

    periods = {
        "2010-2020": ("2010-01-01", "2020-12-31"),
        "2020-2025": ("2021-01-01", "2025-12-31")
    }

    final = {}
    for name, (start, end) in periods.items():
        sub = merged[(merged['date'] >= start) & (merged['date'] <= end)]
        if len(sub) > 252:
            final[name] = compute_metrics(sub)

    return final


# 14. ENTRY POINT
if __name__ == "__main__":
    df = pd.read_parquet("nse_prices_complete 1.parquet")
    df['tradedate'] = pd.to_datetime(df['tradedate'])
    df = df.sort_values(['fid', 'tradedate'])

    index = df.groupby('tradedate').agg({'close': 'mean'})
    index['ret'] = index['close'].pct_change()
    index['vol'] = index['ret'].rolling(20).std() * np.sqrt(252)

    df = add_features(df)
    breadth = calculate_market_breadth(df)
    index_vol = (
        index['close'].pct_change().rolling(20).std() * np.sqrt(252)
    ).to_dict()

    pf, trades = run_strategy(df, index, breadth, index_vol)

    benchmark_nse500 = build_nse500_benchmark(df)

    metrics = analyze(pf, trades, index, benchmark_nse500=benchmark_nse500)

    print("\n" + "=" * 70)
    print("NSE 500 BENCHMARK COMPARISON")
    print("=" * 70)

    results = compute_required_metrics_vs_benchmark(pf, benchmark_nse500)

    for period, period_metrics in results.items():
        print(f"\n===== {period} =====")
        for k, v in period_metrics.items():
            print(f"{k:35s}: {v:.4f}")

    print("\n" + "=" * 70)
    print("TRADE LOG (FIRST 30 ENTRIES)")
    print("=" * 70)
    print_trade_log(trades) 