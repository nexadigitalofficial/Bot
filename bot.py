import logging
import sqlite3
from datetime import datetime
from typing import Dict, Any, List, Optional

import numpy as np
import pandas as pd
import yfinance as yf

from telegram import (
    Update,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
)
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    CallbackQueryHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

# ================== AYARLAR ==================
BOT_TOKEN = "8549361770:AAFQgT7RBw2-fSxrgRKAS5wwtjE6oY6p7hE"   # BotFather tokenını buraya koy
DB_PATH = "alerts.db"                    # SQLite dosyası
INTERVAL_SECONDS = 600                   # Fiyat kontrol aralığı (10 dk)

DAILY_PERIOD = "6mo"                     # Günlük analiz periyodu
H1_PERIOD = "10d"                        # Saatlik analiz periyodu
H1_INTERVAL = "60m"                      # 1 saatlik mum
FORECAST_PERIOD = "1y"                   # /tahmin ve /karar için veri periyodu
BACKTEST_PERIOD = "6mo"                  # /backtest için periyot
N_SIMS = 1000                            # Monte Carlo sim sayısı
DECISION_HORIZON_DAYS = 30               # /karar tahmin ufku (gün)

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


# ================== VERITABANI (SQLite) ==================

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            chat_id INTEGER NOT NULL,
            ticker TEXT NOT NULL,
            target_price REAL NOT NULL,
            label TEXT NOT NULL,
            active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL
        );
        """
    )
    conn.commit()
    conn.close()


def add_alert(chat_id: int, ticker: str, target_price: float, label: str) -> int:
    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO alerts (chat_id, ticker, target_price, label, active, created_at)
        VALUES (?, ?, ?, ?, 1, ?)
        """,
        (chat_id, ticker, target_price, label, datetime.utcnow().isoformat()),
    )
    conn.commit()
    alert_id = cur.lastrowid
    conn.close()
    return alert_id


def deactivate_alert(alert_id: int):
    conn = get_db()
    cur = conn.cursor()
    cur.execute("UPDATE alerts SET active = 0 WHERE id = ?", (alert_id,))
    conn.commit()
    conn.close()


def get_active_alerts_for_chat(chat_id: int) -> List[sqlite3.Row]:
    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, ticker, target_price, label, created_at
        FROM alerts
        WHERE chat_id = ? AND active = 1
        ORDER BY created_at DESC
        """,
        (chat_id,),
    )
    rows = cur.fetchall()
    conn.close()
    return rows


def get_all_active_alerts() -> List[sqlite3.Row]:
    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        """
        SELECT id, chat_id, ticker, target_price, label, created_at
        FROM alerts
        WHERE active = 1
        """
    )
    rows = cur.fetchall()
    conn.close()
    return rows


def deactivate_all_alerts_for_chat(chat_id: int):
    conn = get_db()
    cur = conn.cursor()
    cur.execute("UPDATE alerts SET active = 0 WHERE chat_id = ?", (chat_id,))
    conn.commit()
    conn.close()


# ================== ANALIZ / TAHMIN / BACKTEST ==================

def download_data(ticker: str, period: str, interval: str) -> pd.DataFrame:
    df = yf.Ticker(ticker).history(period=period, interval=interval)
    if df.empty:
        raise RuntimeError(
            f"{ticker} için veri alınamadı. "
            f"Sembolü doğru yazdığından emin ol (ör: NVIDIA için NVDA, i-80 Gold için IAUX)."
        )
    return df


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = np.where(delta > 0, delta, 0)
    loss = np.where(delta < 0, -delta, 0)

    gain_rolling = pd.Series(gain).rolling(window=period).mean()
    loss_rolling = pd.Series(loss).rolling(window=period).mean()

    rs = gain_rolling / (loss_rolling + 1e-9)
    rsi = 100 - (100 / (1 + rs))
    return pd.Series(rsi, index=series.index)


def compute_atr(df: pd.DataFrame, period: int = 14) -> float:
    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=period).mean()
    return float(atr.iloc[-1])


def analyze_stock(ticker: str) -> Dict[str, Any]:
    """
    Günlük + saatlik veriye dayalı, çoklu metrik + 3 hedef fiyat üretir.
    Yatırım tavsiyesi DEĞİLDİR.
    """
    # Günlük veri
    df_daily = download_data(ticker, period=DAILY_PERIOD, interval="1d")
    close_d = df_daily["Close"]
    last_price = float(close_d.iloc[-1])

    ema20 = close_d.ewm(span=20, adjust=False).mean()
    ema50 = close_d.ewm(span=50, adjust=False).mean()
    ema200 = close_d.ewm(span=200, adjust=False).mean()

    last_ema20 = float(ema20.iloc[-1])
    last_ema50 = float(ema50.iloc[-1])
    last_ema200 = float(ema200.iloc[-1])

    rsi_series = compute_rsi(close_d, period=14)
    last_rsi = float(rsi_series.iloc[-1])
    atr14 = compute_atr(df_daily, period=14)

    recent_window = df_daily.tail(60)  # ~3 ay
    recent_high = float(recent_window["High"].max())
    recent_low = float(recent_window["Low"].min())

    # Saatlik veri (kısa vadeli trend)
    df_h1 = download_data(ticker, period=H1_PERIOD, interval=H1_INTERVAL)
    close_h = df_h1["Close"]
    ema20_h = close_h.ewm(span=20, adjust=False).mean()
    ema50_h = close_h.ewm(span=50, adjust=False).mean()

    last_price_h = float(close_h.iloc[-1])
    last_ema20_h = float(ema20_h.iloc[-1])
    last_ema50_h = float(ema50_h.iloc[-1])

    # Trend skorları
    trend_score_d = 0
    if last_price > last_ema20:
        trend_score_d += 1
    if last_ema20 > last_ema50:
        trend_score_d += 1
    if last_ema50 > last_ema200:
        trend_score_d += 1
    if last_price > last_ema50:
        trend_score_d += 1

    trend_score_h = 0
    if last_price_h > last_ema20_h:
        trend_score_h += 1
    if last_ema20_h > last_ema50_h:
        trend_score_h += 1

    def label_trend(score_d: int, score_h: int) -> str:
        if score_d >= 3 and score_h >= 2:
            return "Güçlü yukarı"
        if score_d >= 2 and score_h >= 1:
            return "Ilımlı yukarı"
        if score_d <= 1 and score_h == 0:
            return "Aşağı / zayıf"
        return "Karışık / yatay"

    trend_label = label_trend(trend_score_d, trend_score_h)

    # ATR bazlı hedefler (tamamen heuristik)
    if trend_score_d >= 3:
        mult_kons = 0.8
        mult_norm = 1.2
        mult_aggr = 1.8
    elif trend_score_d == 2:
        mult_kons = 0.7
        mult_norm = 1.0
        mult_aggr = 1.5
    elif trend_score_d == 1:
        mult_kons = 0.5
        mult_norm = 0.8
        mult_aggr = 1.2
    else:
        mult_kons = 0.3
        mult_norm = 0.6
        mult_aggr = 1.0

    target_kons = last_price + mult_kons * atr14
    target_norm = last_price + mult_norm * atr14
    target_aggr = last_price + mult_aggr * atr14

    def clamp(target: float) -> float:
        upper = recent_high * 1.05
        lower = max(recent_low * 0.9, last_price * 0.95)
        return max(lower, min(target, upper))

    target_kons = clamp(target_kons)
    target_norm = clamp(target_norm)
    target_aggr = clamp(target_aggr)

    return {
        "ticker": ticker,
        "last_price": last_price,
        "ema20": last_ema20,
        "ema50": last_ema50,
        "ema200": last_ema200,
        "rsi": last_rsi,
        "atr14": atr14,
        "recent_high": recent_high,
        "recent_low": recent_low,
        "trend_score_d": trend_score_d,
        "trend_score_h": trend_score_h,
        "trend_label": trend_label,
        "h1_last_price": last_price_h,
        "h1_ema20": last_ema20_h,
        "h1_ema50": last_ema50_h,
        "targets": {
            "konservatif": target_kons,
            "normal": target_norm,
            "agresif": target_aggr,
        },
    }


def forecast_price_distribution(
    ticker: str,
    horizon_days: int = 30,
    n_sims: int = N_SIMS,
    lower_bound: Optional[float] = None,
    upper_bound: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Geçmiş log getirilere göre Monte Carlo ile fiyat dağılımı.
    lower_bound & upper_bound verilirse, aralık olasılığı da hesaplar.
    """
    if horizon_days <= 0:
        raise ValueError("Gün sayısı pozitif olmalı.")

    df = download_data(ticker, period=FORECAST_PERIOD, interval="1d")
    close = df["Close"]
    if len(close) < 30:
        raise RuntimeError("Yeterli geçmiş veri yok (en az ~30 gün lazım).")

    current_price = float(close.iloc[-1])

    log_returns = np.log(close / close.shift(1)).dropna()
    mu = float(log_returns.mean())      # günlük ortalama log getiri
    sigma = float(log_returns.std())    # günlük log getiri volatilitesi

    annual_mu = mu * 252
    annual_sigma = sigma * np.sqrt(252)

    exp_log = mu * horizon_days
    vol_log = sigma * np.sqrt(horizon_days)

    expected_price = current_price * np.exp(exp_log)
    low_95 = current_price * np.exp(exp_log - 1.96 * vol_log)
    high_95 = current_price * np.exp(exp_log + 1.96 * vol_log)

    prices_end = []
    for _ in range(n_sims):
        rand_logs = np.random.normal(mu, sigma, size=horizon_days)
        total_log = rand_logs.sum()
        price_end = current_price * np.exp(total_log)
        prices_end.append(price_end)

    prices_end = np.array(prices_end)
    p10 = float(np.percentile(prices_end, 10))
    p50 = float(np.percentile(prices_end, 50))
    p90 = float(np.percentile(prices_end, 90))

    p_range = None
    p_below = None
    p_above = None
    if (
        lower_bound is not None
        and upper_bound is not None
        and lower_bound < upper_bound
    ):
        in_range = (prices_end >= lower_bound) & (prices_end <= upper_bound)
        below = prices_end < lower_bound
        above = prices_end > upper_bound
        p_range = float(in_range.mean())
        p_below = float(below.mean())
        p_above = float(above.mean())

    return {
        "ticker": ticker,
        "current_price": current_price,
        "mu_daily": mu,
        "sigma_daily": sigma,
        "mu_annual": annual_mu,
        "sigma_annual": annual_sigma,
        "horizon_days": horizon_days,
        "expected_price": float(expected_price),
        "low_95": float(low_95),
        "high_95": float(high_95),
        "p10": p10,
        "p50": p50,
        "p90": p90,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "p_range": p_range,
        "p_below": p_below,
        "p_above": p_above,
    }


def backtest_ema_strategy(ticker: str, period: str = BACKTEST_PERIOD) -> Dict[str, Any]:
    """
    Çok basit bir EMA20/EMA50 stratejisi backtest'i:
      - EMA20 > EMA50  -> long (pozisyonda)
      - EMA20 < EMA50  -> flat
    Başlangıç sermayesi 1 birim.
    """
    df = download_data(ticker, period=period, interval="1d")
    if len(df) < 50:
        raise RuntimeError("Backtest için yeterli günlük veri yok (en az 50 bar).")

    close = df["Close"]
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()

    df["close"] = close
    df["ema20"] = ema20
    df["ema50"] = ema50

    df = df.dropna().copy()

    df["signal"] = 0
    df.loc[df["ema20"] > df["ema50"], "signal"] = 1  # long
    df["position"] = df["signal"].shift(1).fillna(0)  # ertesi gün pozisyon

    df["ret_pct"] = df["close"].pct_change().fillna(0.0)
    df["strat_ret"] = df["position"] * df["ret_pct"]

    df["equity"] = (1 + df["strat_ret"]).cumprod()
    df["bh_equity"] = (1 + df["ret_pct"]).cumprod()

    strat_total = float(df["equity"].iloc[-1] - 1)
    bh_total = float(df["bh_equity"].iloc[-1] - 1)

    running_max = df["equity"].cummax()
    drawdown = df["equity"] / running_max - 1
    max_dd = float(drawdown.min())

    trades = []
    current_pos = 0
    entry_price = None

    for i in range(len(df)):
        sig = df["signal"].iloc[i]
        price = df["close"].iloc[i]

        if current_pos == 0 and sig == 1:
            current_pos = 1
            entry_price = price
        elif current_pos == 1 and sig == 0:
            exit_price = price
            r = (exit_price / entry_price) - 1 if entry_price else 0.0
            trades.append(r)
            current_pos = 0
            entry_price = None

    if current_pos == 1 and entry_price is not None:
        last_price = float(df["close"].iloc[-1])
        r = (last_price / entry_price) - 1
        trades.append(r)

    num_trades = len(trades)
    wins = sum(1 for r in trades if r > 0)
    win_rate = wins / num_trades if num_trades > 0 else 0.0
    avg_ret = float(np.mean(trades)) if trades else 0.0

    return {
        "ticker": ticker,
        "period": period,
        "strat_total": strat_total,
        "bh_total": bh_total,
        "max_dd": max_dd,
        "num_trades": num_trades,
        "win_rate": win_rate,
        "avg_trade_ret": avg_ret,
    }


def build_decision(ticker: str) -> Dict[str, Any]:
    """
    /karar komutu için:
    - analyze_stock
    - forecast_price_distribution (DECISION_HORIZON_DAYS)
    - backtest_ema_strategy
    sonuçlarını birleştirip puanlama yapar.
    Tamamen mekanik bir sistemdir, kahin değil :)
    """
    analysis = analyze_stock(ticker)
    forecast = forecast_price_distribution(
        ticker,
        horizon_days=DECISION_HORIZON_DAYS,
        n_sims=N_SIMS,
    )

    backtest = None
    try:
        backtest = backtest_ema_strategy(ticker, period=BACKTEST_PERIOD)
    except Exception as e:
        logging.warning(f"Backtest alınamadı ({ticker}): {e}")

    score = 0
    reasons: List[str] = []

    # Trend puanı
    td = analysis["trend_score_d"]   # 0–4
    th = analysis["trend_score_h"]   # 0–2
    trend_points = td * 2 + th       # 0–10
    score += trend_points

    if td >= 3 and th >= 1:
        reasons.append("Günlük ve saatlik trend genel olarak yukarı.")
    elif td <= 1 and th == 0:
        reasons.append("Günlük ve saatlik trend zayıf / aşağı yönlü.")
    else:
        reasons.append("Trend karışık, net bir yön yok.")

    # RSI puanı
    rsi = analysis["rsi"]
    if 40 <= rsi <= 60:
        score += 1
        reasons.append(f"RSI {rsi:.1f} ile nötr bölgede (ne aşırı alım ne aşırı satım).")
    elif 30 <= rsi < 40:
        reasons.append(f"RSI {rsi:.1f}, hafif düşük bölgede (olası toparlanma alanı).")
    elif 60 < rsi <= 70:
        reasons.append(f"RSI {rsi:.1f}, hafif yüksek bölgede (yorgunluk işareti olabilir).")
    elif rsi < 30:
        score += 1
        reasons.append(f"RSI {rsi:.1f}, aşırı satımda (tepki yükselişi gelebilir ama riskli).")
    elif rsi > 70:
        score -= 2
        reasons.append(f"RSI {rsi:.1f}, aşırı alımda (düzeltme riski yüksek).")

    # Destek / direnç yakınlığı
    last_price = analysis["last_price"]
    recent_high = analysis["recent_high"]
    recent_low = analysis["recent_low"]

    dist_to_low = (last_price - recent_low) / last_price if last_price > 0 else 0
    dist_to_high = (recent_high - last_price) / last_price if last_price > 0 else 0

    if dist_to_low < 0.05:
        score += 1
        reasons.append("Fiyat son dönemin diplerine yakın (destek bölgesinde olabilir).")
    if dist_to_high < 0.05:
        score -= 1
        reasons.append("Fiyat son dönemin zirvelerine yakın (direnç bölgesinde olabilir).")

    # Tahmini getiri puanı
    exp_p = forecast["expected_price"]
    cp = forecast["current_price"]
    exp_ret_pct = (exp_p / cp - 1.0) * 100.0

    if exp_ret_pct > 15:
        score += 2
        reasons.append(f"Modelin beklediği ~{DECISION_HORIZON_DAYS} günlük ortalama getiri ~%{exp_ret_pct:.1f} (yüksek).")
    elif exp_ret_pct > 5:
        score += 1
        reasons.append(f"Modelin beklediği ~{DECISION_HORIZON_DAYS} günlük ortalama getiri ~%{exp_ret_pct:.1f} (ılımlı pozitif).")
    elif exp_ret_pct < 0:
        score -= 1
        reasons.append(f"Modelin beklediği ~{DECISION_HORIZON_DAYS} günlük ortalama getiri negatif (~%{exp_ret_pct:.1f}).")

    # Backtest puanı (varsa)
    if backtest is not None:
        strat_ret = backtest["strat_total"] * 100
        bh_ret = backtest["bh_total"] * 100
        max_dd = backtest["max_dd"] * 100
        win_rate = backtest["win_rate"] * 100

        if strat_ret > bh_ret:
            score += 1
            reasons.append(
                f"Son {BACKTEST_PERIOD} için EMA stratejisi buy&hold'dan daha iyi (~%{strat_ret:.1f} vs ~%{bh_ret:.1f})."
            )
        elif strat_ret < 0:
            score -= 1
            reasons.append(
                f"Son {BACKTEST_PERIOD} için EMA stratejisi negatif getiri üretmiş (~%{strat_ret:.1f})."
            )

        if max_dd < -30:
            reasons.append(f"Geçmiş max drawdown yüksek (~%{max_dd:.1f}), sert geri çekilmeler olmuş.")
        else:
            reasons.append(f"Max drawdown daha sınırlı (~%{max_dd:.1f}).")

        reasons.append(f"Strateji win-rate ~%{win_rate:.1f} seviyesinde.")

    # Volatiliteye göre risk seviyesi
    sigma_ann = forecast["sigma_annual"] * 100
    if sigma_ann < 25:
        risk_level = "Görece sakin / orta volatilite"
    elif sigma_ann < 40:
        risk_level = "Orta-yüksek volatilite (dikkatli olmak gerekir)"
    else:
        risk_level = "Yüksek volatilite (çok oynak ve riskli)"

    # Nihai etiket
    if score <= -1:
        label = "Zayıf / riskli bölge (genel olarak uzak durulması gereken senaryo)"
    elif 0 <= score <= 2:
        label = "Nötr / izleme bölgesi (net avantaj yok, izlemek mantıklı)"
    elif 3 <= score <= 5:
        label = "Kademeli alım için uygun bölge (orta risk, seçici davranmak mantıklı)"
    else:  # score >= 6
        label = "Güçlü yükseliş bölgesi (trend lehine, fakat risk de yüksek)"

    return {
        "ticker": ticker,
        "score": score,
        "label": label,
        "risk_level": risk_level,
        "reasons": reasons,
        "analysis": analysis,
        "forecast": forecast,
        "backtest": backtest,
    }


# ================== KOMUTLAR ==================

async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    text = (
        "Ultra Pro Bot’a hoş geldin 🚀\n\n"
        "Bu bot şunları yapar:\n"
        "• Teknik analiz + 3 hedef fiyat → /hedef\n"
        "• İstatistiksel fiyat tahmini → /tahmin\n"
        "• EMA strateji backtest → /backtest\n"
        "• Risk/ödül & pozisyon boyutu → /rr\n"
        "• Karar motoru (analiz+tahmin+backtest) → /karar\n"
        "• Hedef fiyata alarm → /hedef, /alarm\n"
        "• Kalıcı alarmlar → /alarmlar, /stopall\n\n"
        "Örnekler:\n"
        "• /hedef IAUX\n"
        "• /tahmin IAUX 30 1.09 1.14\n"
        "• /backtest IAUX\n"
        "• /rr IAUX 1.10 1.25 1.05 10000 1\n"
        "• /karar IAUX\n\n"
        "Detaylı yardım için: /yardim\n\n"
        "_Hiçbiri yatırım tavsiyesi değildir._"
    )
    await update.message.reply_text(text)


async def cmd_yardim(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    text = (
        "📘 *Komutlar ve Kullanım* \n\n"
        "1️⃣ Teknik Analiz ve Hedefler\n"
        "  /hedef TICKER\n"
        "   Örn: /hedef IAUX, /hedef NVDA\n\n"
        "2️⃣ İstatistiksel Tahmin\n"
        "  /tahmin TICKER [GÜN] [ALT_FIYAT ÜST_FIYAT]\n"
        "   Ör:\n"
        "   • /tahmin NVDA 30\n"
        "   • /tahmin IAUX 30 1.09 1.14\n\n"
        "3️⃣ Backtest\n"
        "  /backtest TICKER\n"
        "   → EMA20/EMA50 stratejisinin son 6 aydaki performansı.\n\n"
        "4️⃣ Risk / Ödül & Pozisyon Boyutu\n"
        "  /rr TICKER GIRIS HEDEF STOP [HESAP_BUYUKLUGU] [RISK_%]\n"
        "   Ör: /rr IAUX 1.10 1.25 1.05 10000 1\n\n"
        "5️⃣ Karar Motoru\n"
        "  /karar TICKER\n"
        "   → Analiz + tahmin + backtest → puanlı karar özeti.\n\n"
        "6️⃣ Alarmlar\n"
        "  • /alarm TICKER FIYAT\n"
        "  • /alarmlar\n"
        "  • /stopall\n\n"
        "Bonus: Sadece sembol yazarsan (IAUX, NVDA gibi), bot bunu\n"
        "otomatik olarak /hedef TICKER gibi yorumlayıp analiz yapmayı dener.\n\n"
        "_Bu bot teknik/istatistiksel analiz aracıdır, yatırım tavsiyesi değildir._"
    )
    await update.message.reply_text(text, parse_mode="Markdown")


async def cmd_hedef(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not context.args:
        await update.message.reply_text("Lütfen bir hisse kodu ver: Örn: /hedef IAUX")
        return

    ticker = context.args[0].upper()
    await update.message.reply_text(f"{ticker} için gelişmiş analiz yapılıyor, lütfen bekle...")

    try:
        analysis = analyze_stock(ticker)
    except Exception as e:
        logger.exception(e)
        await update.message.reply_text(str(e))
        return

    last_price = analysis["last_price"]
    ema20 = analysis["ema20"]
    ema50 = analysis["ema50"]
    ema200 = analysis["ema200"]
    rsi = analysis["rsi"]
    atr14 = analysis["atr14"]
    recent_high = analysis["recent_high"]
    recent_low = analysis["recent_low"]
    trend_label = analysis["trend_label"]
    trend_score_d = analysis["trend_score_d"]
    trend_score_h = analysis["trend_score_h"]
    h1_last_price = analysis["h1_last_price"]
    h1_ema20 = analysis["h1_ema20"]
    h1_ema50 = analysis["h1_ema50"]
    t_kons = analysis["targets"]["konservatif"]
    t_norm = analysis["targets"]["normal"]
    t_aggr = analysis["targets"]["agresif"]

    msg = (
        f"📊 *{ticker} Teknik Özeti*\n\n"
        f"📅 Günlük (6 ay):\n"
        f"• Son fiyat         : {last_price:.4f}\n"
        f"• EMA20 / 50 / 200  : {ema20:.4f} / {ema50:.4f} / {ema200:.4f}\n"
        f"• RSI(14)           : {rsi:.2f}\n"
        f"• ATR(14)           : {atr14:.4f}\n"
        f"• Son 3 ay zirve/dip: {recent_high:.4f} / {recent_low:.4f}\n"
        f"• Günlük trend skoru: {trend_score_d}/4\n\n"
        f"⏱ Saatlik (~10 gün, 1h):\n"
        f"• Son fiyat (1h)    : {h1_last_price:.4f}\n"
        f"• EMA20 / 50 (1h)   : {h1_ema20:.4f} / {h1_ema50:.4f}\n"
        f"• Saatlik trend skoru: {trend_score_h}/2\n\n"
        f"📌 Genel trend: *{trend_label}*\n\n"
        f"🎯 *Hedef Fiyatlar*\n"
        f"1️⃣ Konservatif: {t_kons:.4f}\n"
        f"2️⃣ Normal     : {t_norm:.4f}\n"
        f"3️⃣ Agresif    : {t_aggr:.4f}\n\n"
        f"Bu hedeflerden hangisine alarm kurulsun?\n"
        f"⬇ Aşağıdaki butonlardan birini seçebilirsin.\n\n"
        f"_Not: Bu hesaplamalar otomatik heuristiktir, yatırım tavsiyesi değildir._"
    )

    keyboard = [
        [InlineKeyboardButton("1️⃣ Konservatif", callback_data=f"HEDEF|{ticker}|1")],
        [InlineKeyboardButton("2️⃣ Normal", callback_data=f"HEDEF|{ticker}|2")],
        [InlineKeyboardButton("3️⃣ Agresif", callback_data=f"HEDEF|{ticker}|3")],
    ]
    reply_markup = InlineKeyboardMarkup(keyboard)

    context.chat_data["pending_alert"] = {
        "ticker": ticker,
        "targets": {
            1: t_kons,
            2: t_norm,
            3: t_aggr,
        },
    }

    await update.message.reply_text(msg, parse_mode="Markdown", reply_markup=reply_markup)


async def cmd_tahmin(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """
    /tahmin TICKER [GÜN] [ALT_FIYAT ÜST_FIYAT]
    """
    if not context.args:
        await update.message.reply_text(
            "Kullanım:\n"
            "  /tahmin NVDA 30\n"
            "  /tahmin IAUX 30 1.09 1.14"
        )
        return

    ticker = context.args[0].upper()

    if len(context.args) >= 2:
        try:
            horizon_days = int(context.args[1])
        except ValueError:
            await update.message.reply_text("Gün sayısı tam sayı olmalı. Örn: /tahmin NVDA 30")
            return
    else:
        horizon_days = 30

    lower = None
    upper = None
    if len(context.args) >= 4:
        try:
            lower = float(context.args[2])
            upper = float(context.args[3])
        except ValueError:
            await update.message.reply_text(
                "Fiyat aralığı sayı olmalı. Örn: /tahmin IAUX 30 1.09 1.14"
            )
            return
        if lower >= upper:
            await update.message.reply_text("ALT_FIYAT < ÜST_FIYAT olmalı.")
            return

    if lower is not None and upper is not None:
        await update.message.reply_text(
            f"{ticker} için {horizon_days} günlük tahmin ve "
            f"{lower}-{upper} fiyat aralığı için olasılık hesaplanıyor..."
        )
    else:
        await update.message.reply_text(
            f"{ticker} için {horizon_days} günlük istatistiksel fiyat tahmini hesaplanıyor..."
        )

    try:
        fc = forecast_price_distribution(
            ticker,
            horizon_days=horizon_days,
            n_sims=N_SIMS,
            lower_bound=lower,
            upper_bound=upper,
        )
    except Exception as e:
        logger.exception(e)
        await update.message.reply_text(str(e))
        return

    cp = fc["current_price"]
    exp_p = fc["expected_price"]
    p10 = fc["p10"]
    p50 = fc["p50"]
    p90 = fc["p90"]
    low_95 = fc["low_95"]
    high_95 = fc["high_95"]
    mu_ann = fc["mu_annual"] * 100
    sigma_ann = fc["sigma_annual"] * 100

    msg = (
        f"📈 *{ticker} – {fc['horizon_days']} Günlük İstatistiksel Tahmin*\n\n"
        f"• Güncel fiyat      : {cp:.4f}\n"
        f"• Yıllık tahmini ort. getiri (μ): %{mu_ann:.2f}\n"
        f"• Yıllık tahmini volatilite (σ): %{sigma_ann:.2f}\n\n"
        f"💡 *Beklenen fiyat* (ortalama senaryo): {exp_p:.4f}\n\n"
        f"🎲 *Olasılık Senaryoları* (Monte Carlo ~{N_SIMS} sim):\n"
        f"• Kötü senaryo (10. yüzdelik):  {p10:.4f}\n"
        f"• Tipik senaryo (medyan):       {p50:.4f}\n"
        f"• İyi senaryo (90. yüzdelik):   {p90:.4f}\n\n"
        f"🔒 %95 güven aralığı (yaklaşık): {low_95:.4f}  –  {high_95:.4f}\n"
    )

    p_range = fc.get("p_range")
    p_below = fc.get("p_below")
    p_above = fc.get("p_above")

    if p_range is not None and lower is not None and upper is not None:
        msg += (
            "\n📍 *Seçtiğin fiyat aralığına göre (bitiş fiyatı için):*\n"
            f"• Aralık: {lower:.4f} – {upper:.4f}\n"
            f"• Bu aralıkta bitme olasılığı: {p_range*100:.2f}%\n"
            f"• Altında bitme olasılığı     : {p_below*100:.2f}%\n"
            f"• Üzerinde bitme olasılığı    : {p_above*100:.2f}%\n"
        )

    msg += (
        "\n_Not: Bu tahminler geçmiş verilere dayalı istatistiksel simülasyonlardır; "
        "gerçek geleceği garanti ETMEZ ve yatırım tavsiyesi değildir._"
    )

    await update.message.reply_text(msg, parse_mode="Markdown")


async def cmd_backtest(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """
    /backtest TICKER
    Basit EMA20/EMA50 stratejisi için 6 aylık backtest.
    """
    if not context.args:
        await update.message.reply_text("Kullanım: /backtest IAUX")
        return

    ticker = context.args[0].upper()
    await update.message.reply_text(
        f"{ticker} için EMA20/EMA50 strateji backtest'i yapılıyor ({BACKTEST_PERIOD})..."
    )

    try:
        res = backtest_ema_strategy(ticker, period=BACKTEST_PERIOD)
    except Exception as e:
        logger.exception(e)
        await update.message.reply_text(str(e))
        return

    msg = (
        f"📊 *{ticker} – EMA20/EMA50 Strateji Backtest ({res['period']})*\n\n"
        f"• Strateji toplam getiri     : %{res['strat_total']*100:.2f}\n"
        f"• Buy & Hold (tut-al) getiri : %{res['bh_total']*100:.2f}\n"
        f"• Max drawdown               : %{res['max_dd']*100:.2f}\n\n"
        f"• Toplam trade sayısı        : {res['num_trades']}\n"
        f"• Kazanan trade oranı        : %{res['win_rate']*100:.2f}\n"
        f"• Ortalama trade getirisi    : %{res['avg_trade_ret']*100:.2f}\n\n"
        f"_Bu backtest basit bir EMA kuralına dayalıdır; "
        f"geçmiş performans geleceği garanti etmez._"
    )
    await update.message.reply_text(msg, parse_mode="Markdown")


async def cmd_rr(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """
    /rr TICKER GIRIS HEDEF STOP [HESAP_BUYUKLUGU] [RISK_%]
    """
    if len(context.args) < 4:
        await update.message.reply_text(
            "Kullanım:\n"
            "  /rr TICKER GIRIS HEDEF STOP [HESAP_BUYUKLUGU] [RISK_%]\n"
            "Ör:\n"
            "  /rr IAUX 1.10 1.25 1.05 10000 1"
        )
        return

    ticker = context.args[0].upper()
    try:
        entry = float(context.args[1])
        target = float(context.args[2])
        stop = float(context.args[3])
    except ValueError:
        await update.message.reply_text("GİRİŞ/HEDEF/STOP sayısal olmalı.")
        return

    if entry <= 0 or target <= 0 or stop <= 0:
        await update.message.reply_text("Fiyatlar pozitif olmalı.")
        return

    if entry == stop:
        await update.message.reply_text("Giriş fiyatı stop ile aynı olamaz.")
        return

    account = 10000.0
    risk_pct = 1.0

    if len(context.args) >= 5:
        try:
            account = float(context.args[4])
        except ValueError:
            await update.message.reply_text("HESAP_BUYUKLUGU sayı olmalı.")
            return

    if len(context.args) >= 6:
        try:
            risk_pct = float(context.args[5])
        except ValueError:
            await update.message.reply_text("RISK_% sayı olmalı.")
            return

    risk_per_share = abs(entry - stop)
    reward_per_share = abs(target - entry)
    rr = reward_per_share / risk_per_share if risk_per_share > 0 else 0.0

    risk_amount = account * (risk_pct / 100.0)
    max_shares = risk_amount / risk_per_share if risk_per_share > 0 else 0.0

    msg = (
        f"📐 *{ticker} – Risk / Ödül Analizi*\n\n"
        f"• Giriş fiyatı : {entry:.4f}\n"
        f"• Hedef fiyat  : {target:.4f}\n"
        f"• Stop fiyatı  : {stop:.4f}\n\n"
        f"• Hisse başı risk      : {risk_per_share:.4f}\n"
        f"• Hisse başı potansiyel: {reward_per_share:.4f}\n"
        f"• Risk / Ödül oranı    : {rr:.2f}R\n\n"
        f"• Hesap büyüklüğü      : {account:.2f}\n"
        f"• Trade başına risk    : %{risk_pct:.2f} → {risk_amount:.2f}\n"
        f"• Maks. adet (stop'a kadar bu riske göre): {int(max_shares)}\n\n"
        f"_Bu hesap mekanik bir risk/ödül & pozisyon boyutu hesabıdır; "
        f"yatırım tavsiyesi değildir._"
    )
    await update.message.reply_text(msg, parse_mode="Markdown")


async def cmd_karar(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """
    /karar TICKER
    Tüm modülleri birleştirip puanlı 'karar özeti' verir.
    """
    if not context.args:
        await update.message.reply_text("Kullanım: /karar IAUX")
        return

    ticker = context.args[0].upper()
    await update.message.reply_text(
        f"{ticker} için teknik analiz + tahmin + backtest sonuçları birleştiriliyor, lütfen bekle..."
    )

    try:
        decision = build_decision(ticker)
    except Exception as e:
        logger.exception(e)
        await update.message.reply_text(str(e))
        return

    a = decision["analysis"]
    f = decision["forecast"]
    b = decision["backtest"]
    score = decision["score"]
    label = decision["label"]
    risk_level = decision["risk_level"]
    reasons = decision["reasons"]

    last_price = a["last_price"]
    trend_label = a["trend_label"]
    td = a["trend_score_d"]
    th = a["trend_score_h"]
    rsi = a["rsi"]
    recent_high = a["recent_high"]
    recent_low = a["recent_low"]

    cp = f["current_price"]
    exp_p = f["expected_price"]
    low_95 = f["low_95"]
    high_95 = f["high_95"]
    mu_ann = f["mu_annual"] * 100
    sigma_ann = f["sigma_annual"] * 100

    msg = (
        f"🧠 *{ticker} – Ultra Karar Özeti* (tamamen otomatik model)\n\n"
        f"💹 *Temel Durum:*\n"
        f"• Son fiyat            : {last_price:.4f}\n"
        f"• Genel trend          : *{trend_label}* (Günlük skor {td}/4, Saatlik skor {th}/2)\n"
        f"• RSI(14)              : {rsi:.1f}\n"
        f"• Son zirve / dip      : {recent_high:.4f} / {recent_low:.4f}\n\n"
        f"📈 *{DECISION_HORIZON_DAYS} Günlük İstatistiksel Tahmin:*\n"
        f"• Güncel fiyat         : {cp:.4f}\n"
        f"• Beklenen ort. fiyat  : {exp_p:.4f}\n"
        f"• %95 bandı (yaklaşık) : {low_95:.4f} – {high_95:.4f}\n"
        f"• Yıllık tahmini getiri (μ): %{mu_ann:.2f}\n"
        f"• Yıllık tahmini volatilite (σ): %{sigma_ann:.2f}\n\n"
    )

    if b is not None:
        msg += (
            f"📊 *EMA20/EMA50 Strateji Backtest ({BACKTEST_PERIOD}):*\n"
            f"• Strateji toplam getiri     : %{b['strat_total']*100:.2f}\n"
            f"• Buy & Hold (tut-al) getiri : %{b['bh_total']*100:.2f}\n"
            f"• Max drawdown               : %{b['max_dd']*100:.2f}\n"
            f"• Trade sayısı / win-rate    : {b['num_trades']} / %{b['win_rate']*100:.1f}\n\n"
        )
    else:
        msg += "📊 Backtest verisi alınamadı (veri yetersiz olabilir).\n\n"

    msg += (
        f"🧮 *Karar Puanı*: {score} puan\n"
        f"⚖️ *Model yorumu*: {label}\n"
        f"🚨 *Risk seviyesi*: {risk_level}\n\n"
        f"🔍 *Gerekçeler:*\n"
    )

    for r in reasons:
        msg += f"• {r}\n"

    msg += (
        "\n_Bu karar tamamen teknik/istatistiksel modellere dayalı mekanik bir değerlendirmedir; "
        "gerçek geleceği BİLMEZ, kesinlik içermez ve yatırım tavsiyesi değildir._"
    )

    await update.message.reply_text(msg, parse_mode="Markdown")


async def button_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    await query.answer()

    data = query.data or ""
    parts = data.split("|")
    if len(parts) != 3:
        return

    action, ticker, choice_str = parts
    if action != "HEDEF":
        return

    try:
        choice = int(choice_str)
    except ValueError:
        return

    pending = context.chat_data.get("pending_alert")
    if not pending or pending.get("ticker") != ticker:
        await query.edit_message_text("Bu hedef için geçerli bir analiz bulunamadı. Lütfen /hedef komutunu tekrar kullan.")
        return

    targets = pending["targets"]
    if choice not in targets:
        await query.edit_message_text("Geçersiz hedef seçimi.")
        return

    chat_id = query.message.chat_id
    target_price = float(targets[choice])
    label_map = {1: "konservatif", 2: "normal", 3: "agresif"}
    label = label_map.get(choice, "seçilen")

    alert_id = add_alert(chat_id, ticker, target_price, label)

    jobs = context.job_queue.jobs()
    for job in jobs:
        if job.name.startswith(f"alert_{chat_id}_"):
            job.schedule_removal()

    context.job_queue.run_repeating(
        check_price_job,
        interval=INTERVAL_SECONDS,
        first=5,
        chat_id=chat_id,
        name=f"alert_{chat_id}_{alert_id}",
        data={
            "alert_id": alert_id,
            "ticker": ticker,
            "target_price": target_price,
            "label": label,
        },
    )

    await query.edit_message_text(
        f"✅ {ticker} için *{label}* hedefe alarm kuruldu.\n"
        f"Hedef: {target_price:.4f}\n"
        f"Fiyat her {INTERVAL_SECONDS // 60} dakikada bir kontrol edilecek.",
        parse_mode="Markdown",
    )


async def cmd_alarm(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """
    /alarm TICKER FIYAT
    """
    chat_id = update.effective_chat.id
    if len(context.args) < 2:
        await update.message.reply_text("Kullanım: /alarm IAUX 1.23")
        return

    ticker = context.args[0].upper()
    try:
        target_price = float(context.args[1])
    except ValueError:
        await update.message.reply_text("Hedef fiyat sayı olmalı. Örn: /alarm IAUX 1.23")
        return

    label = "manuel"
    alert_id = add_alert(chat_id, ticker, target_price, label)

    jobs = context.job_queue.jobs()
    for job in jobs:
        if job.name.startswith(f"alert_{chat_id}_"):
            job.schedule_removal()

    context.job_queue.run_repeating(
        check_price_job,
        interval=INTERVAL_SECONDS,
        first=5,
        chat_id=chat_id,
        name=f"alert_{chat_id}_{alert_id}",
        data={
            "alert_id": alert_id,
            "ticker": ticker,
            "target_price": target_price,
            "label": label,
        },
    )

    await update.message.reply_text(
        f"✅ {ticker} için {target_price:.4f} seviyesine *manuel alarm* kuruldu.",
        parse_mode="Markdown",
    )


async def cmd_alarmlar(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = update.effective_chat.id
    rows = get_active_alerts_for_chat(chat_id)

    if not rows:
        await update.message.reply_text("Bu sohbet için aktif alarm yok.")
        return

    lines = ["📋 *Aktif Alarmlar*"]
    for r in rows:
        lines.append(
            f"- ID: {r['id']} | {r['ticker']} @ {float(r['target_price']):.4f} | {r['label']} | {r['created_at']}"
        )

    text = "\n".join(lines)
    await update.message.reply_text(text, parse_mode="Markdown")


async def cmd_stopall(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = update.effective_chat.id
    deactivate_all_alerts_for_chat(chat_id)

    jobs = context.job_queue.jobs()
    for job in jobs:
        if job.name.startswith(f"alert_{chat_id}_"):
            job.schedule_removal()

    await update.message.reply_text("⛔ Bu sohbet için tüm alarmlar kapatıldı.")


# ================== JOB: FİYAT KONTROLÜ ==================

async def check_price_job(context: ContextTypes.DEFAULT_TYPE) -> None:
    job = context.job
    chat_id = job.chat_id
    data = job.data or {}

    alert_id = data.get("alert_id")
    ticker = data.get("ticker")
    target_price = float(data.get("target_price", 0.0))
    label = data.get("label", "hedef")

    if not alert_id or not ticker or target_price <= 0:
        logger.warning(f"Job veri problemi: {data}")
        return

    try:
        df = download_data(ticker, period="5d", interval="5m")
        last_price = float(df["Close"].iloc[-1])
    except Exception as e:
        logger.error(f"{ticker} için fiyat alınamadı: {e}")
        return

    diff_pct = (last_price - target_price) / target_price * 100
    logger.info(
        f"[Alert {alert_id}] Chat {chat_id} | {ticker} kontrol: "
        f"{last_price:.4f} (hedef {target_price:.4f}, fark {diff_pct:.2f}%)"
    )

    if abs(diff_pct) <= 0.3:
        text = (
            f"🔔 *{label.capitalize()} alarm tetiklendi!*\n\n"
            f"Hisse: {ticker}\n"
            f"Hedef fiyat: {target_price:.4f}\n"
            f"Anlık fiyat: {last_price:.4f}\n"
            f"Fark: {diff_pct:.2f}%\n\n"
            f"Alarm devre dışı bırakıldı. Yeni analiz için /hedef, /tahmin, /backtest veya /karar komutlarını kullanabilirsin."
        )
        await context.bot.send_message(chat_id=chat_id, text=text, parse_mode="Markdown")

        deactivate_alert(alert_id)
        job.schedule_removal()


# ================== PLAIN TEXT KULLANIM ==================

async def handle_plain_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not update.message or not update.message.text:
        return

    text = update.message.text.strip().upper()

    # Çok basit sembol tahmini: boşluk yoksa ve kısaysa sembol sayarız
    if (" " not in text and 2 <= len(text) <= 8 and text.isalnum()) or "^" in text or "." in text:
        await update.message.reply_text(f"'{text}' için teknik analiz deneniyor... (/hedef {text})")
        update.message.text = f"/hedef {text}"
        await cmd_hedef(update, context)
    else:
        await update.message.reply_text(
            "Komutları görmek için /yardim yazabilirsin.\n"
            "Sadece sembol yazarsan (ör: IAUX, NVDA), otomatik analiz denerim."
        )


# ================== MAIN & JOB RESTORE ==================

def restore_alert_jobs(app):
    all_alerts = get_all_active_alerts()
    for row in all_alerts:
        alert_id = row["id"]
        chat_id = row["chat_id"]
        ticker = row["ticker"]
        target_price = float(row["target_price"])
        label = row["label"]

        app.job_queue.run_repeating(
            check_price_job,
            interval=INTERVAL_SECONDS,
            first=5,
            chat_id=chat_id,
            name=f"alert_{chat_id}_{alert_id}",
            data={
                "alert_id": alert_id,
                "ticker": ticker,
                "target_price": target_price,
                "label": label,
            },
        )
        logger.info(f"Alert {alert_id} yeniden yüklendi: {ticker} @ {target_price}")


def main() -> None:
    init_db()
    application = ApplicationBuilder().token(BOT_TOKEN).build()

    application.add_handler(CommandHandler("start", cmd_start))
    application.add_handler(CommandHandler("yardim", cmd_yardim))
    application.add_handler(CommandHandler("hedef", cmd_hedef))
    application.add_handler(CommandHandler("tahmin", cmd_tahmin))
    application.add_handler(CommandHandler("backtest", cmd_backtest))
    application.add_handler(CommandHandler("karar", cmd_karar))
    application.add_handler(CommandHandler("rr", cmd_rr))
    application.add_handler(CommandHandler("alarm", cmd_alarm))
    application.add_handler(CommandHandler("alarmlar", cmd_alarmlar))
    application.add_handler(CommandHandler("stopall", cmd_stopall))
    application.add_handler(CallbackQueryHandler(button_callback))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_plain_text))

    restore_alert_jobs(application)
    application.run_polling()


if __name__ == "__main__":
    main()
