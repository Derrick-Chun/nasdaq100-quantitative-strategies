import numpy as np
import pandas as pd

def load_price_panel(csv_path):
    df = pd.read_csv(csv_path)
    panel = df.pivot(index='date', columns='ticker', values='close').sort_index()
    prices = panel.values.astype(float)
    dates = [str(d) for d in panel.index]
    tickers = list(panel.columns)
    return prices, dates, tickers

class Strategy:
    name = "BaseStrategy"
    def get_weights(self, prices, t):
        raise NotImplementedError

class Backtester:
    def __init__(self, prices, dates, tickers, initial_value=1.0, tc_bps=0.0):
        self.prices = np.asarray(prices, dtype=float)
        self.dates = list(dates)
        self.tickers = list(tickers)
        self.N, self.K = self.prices.shape
        self.V0 = float(initial_value)
        self.tc_bps = float(tc_bps)

    def run(self, strategy, warmup=50):
        returns = np.zeros_like(self.prices)
        returns[1:] = self.prices[1:] / self.prices[:-1] - 1.0
        returns = np.where(np.isnan(returns), 0.0, returns)
        tradable = ~np.isnan(self.prices)
        nav = np.zeros(self.N)
        nav[0] = self.V0
        weights = np.zeros((self.N, self.K))
        daily_ret = np.zeros(self.N)
        turnover = np.zeros(self.N)
        prev_w = np.zeros(self.K)

        for t in range(self.N - 1):
            if t < warmup:
                w = np.zeros(self.K)
            else:
                w = strategy.get_weights(self.prices, t)
                w = np.asarray(w, dtype=float).ravel()
                w[~tradable[t]] = 0.0
                w = np.clip(w, 0.0, 1.0)
                s = w.sum()
                if s > 1.0:
                    w = w / s  
            weights[t] = w

            r_next = returns[t + 1]
            port_ret = float(np.dot(w, r_next))
            to = float(np.sum(np.abs(w - prev_w)))
            turnover[t] = to
            tc_cost = (self.tc_bps / 1e4) * to

            net_ret = port_ret - tc_cost
            nav[t + 1] = nav[t] * (1.0 + net_ret)
            daily_ret[t + 1] = net_ret
            prev_w = w
        weights[-1] = prev_w

        return {
            'nav': nav,
            'weights': weights,
            'daily_ret': daily_ret,
            'turnover': turnover,
            'strategy_name': strategy.name,
            'dates': self.dates,
            'tickers': self.tickers,
        }

def compute_metrics(result, freq=252):
    nav = np.asarray(result['nav'], dtype=float)
    ret = np.asarray(result['daily_ret'], dtype=float)[1:]  
    n = len(ret)
    if n == 0:
        return {'cum_return': 0.0, 'ann_return': 0.0, 'ann_vol': 0.0,
                'sharpe': 0.0, 'max_dd': 0.0, 'win_rate': 0.0}
    cum_return = float(nav[-1] / nav[0] - 1.0)
    mean_d = float(np.mean(ret))
    std_d = float(np.std(ret, ddof=1))
    ann_return = (1.0 + cum_return) ** (freq / n) - 1.0 if (1.0 + cum_return) > 0 else -1.0
    ann_vol = std_d * np.sqrt(freq)
    sharpe = (mean_d / std_d) * np.sqrt(freq) if std_d > 0 else 0.0
    running_max = np.maximum.accumulate(nav)
    dd = (nav - running_max) / running_max
    max_dd = float(dd.min())
    win_rate = float(np.mean(ret > 0))
    return {
        'cum_return': cum_return,
        'ann_return': ann_return,
        'ann_vol': ann_vol,
        'sharpe': sharpe,
        'max_dd': max_dd,
        'win_rate': win_rate,
    }

def summarize_results(results, freq=252):
    rows = []
    for r in results:
        m = compute_metrics(r, freq=freq)
        rows.append({
            'Strategy': r['strategy_name'],
            'Cum Return': m['cum_return'],
            'Ann Return': m['ann_return'],
            'Ann Vol': m['ann_vol'],
            'Sharpe': m['sharpe'],
            'Max Drawdown': m['max_dd'],
            'Win Rate': m['win_rate'],
        })
    return pd.DataFrame(rows).set_index('Strategy')
