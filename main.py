import vk_api
from vk_api.bot_longpoll import VkBotLongPoll, VkBotEventType
import pandas as pd
import numpy as np
from datetime import datetime
import warnings
import os

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')

VK_TOKEN = "vk1.a.FZLfePaRpn63XtRryz-1An34eHHRONMYDUU3jn32jTW0Tc1BgW9tBDuFgxDKx4_9ZQC0JCkAGs7og6u0zqdXL2yCobMfc1bxKPLELh2Wg4zREv5dmctEOteofazjlM-bNnew6ukq6Z-O2KlEI20fICCls_mOl0dwOnc8GZ2goA7tyDRT8_c_LiZivJSPTW5u0HvW2Dfbw6_ixAEuYTLKMg"
GROUP_ID = 237388372
DATA_FILE = "stock_data.txt"
RUSSIAN_STOCKS = {
    "SBER": {"name": "Сбербанк", "sector": "Банки"},
    "GAZP": {"name": "Газпром", "sector": "Энергетика"},
    "LKOH": {"name": "Лукойл", "sector": "Нефтегаз"},
    "ROSN": {"name": "Роснефть", "sector": "Нефтегаз"},
    "TATN": {"name": "Татнефть", "sector": "Нефтегаз"}
}
LOOKBACK_DAYS = 2000
PREDICTION_HORIZON = 5
MIN_CONFIDENCE = 0.05
STOP_LOSS = 0.07
TAKE_PROFIT = 0.20


def parse_russian_date(date_str):
    try:
        return datetime.strptime(str(date_str).strip(), '%d.%m.%Y')
    except:
        return None


def load_stock_data_from_file(file_path=DATA_FILE):
    try:
        if not os.path.exists(file_path):
            print(f"❌ Файл {file_path} не найден!")
            return None
        data = []
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        if not lines:
            print("❌ Файл пуст")
            return None
        start_line = 1 if 'TICKER' in lines[0].upper() else 0
        for line in lines[start_line:]:
            if not line.strip():
                continue
            parts = line.strip().split('\t')
            if len(parts) < 7:
                continue
            try:
                ticker = parts[0].strip()
                date = parse_russian_date(parts[1].strip())
                if date is None:
                    continue
                data.append({
                    'Ticker': ticker,
                    'Date': date,
                    'Open': float(parts[2].replace(',', '.')),
                    'High': float(parts[3].replace(',', '.')),
                    'Low': float(parts[4].replace(',', '.')),
                    'Close': float(parts[5].replace(',', '.')),
                    'Volume': float(parts[6].replace(',', '.'))
                })
            except Exception as e:
                continue
        if not data:
            print("❌ Нет данных")
            return None
        df = pd.DataFrame(data)
        df = df.sort_values(['Ticker', 'Date'])
        print(f"✅ Загружено {len(df)} записей")
        print(f"📊 Акции в файле: {', '.join(df['Ticker'].unique())}")
        print(f"📅 Период: {df['Date'].min().strftime('%d.%m.%Y')} - {df['Date'].max().strftime('%d.%m.%Y')}")
        print("\n📈 Количество записей по акциям:")
        for ticker in df['Ticker'].unique():
            count = len(df[df['Ticker'] == ticker])
            print(f"   {ticker}: {count} дней")
        return df
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        import traceback
        traceback.print_exc()
        return None


def get_stock_data(ticker, df_all, days_back=LOOKBACK_DAYS):
    if df_all is None:
        return None
    df = df_all[df_all['Ticker'] == ticker].copy()
    if df.empty:
        print(f"⚠️ Нет данных для {ticker}")
        return None
    df = df.set_index('Date').sort_index()
    if len(df) > days_back:
        df = df.tail(days_back)
    print(f"📈 {ticker}: {len(df)} дней данных (последняя дата: {df.index[-1].strftime('%d.%m.%Y')})")
    if len(df) < 50:
        print(f"⚠️ {ticker}: недостаточно данных ({len(df)} дней, нужно минимум 50)")
        return None
    return df


def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def calculate_atr(df, period=14):
    high, low, close = df['High'], df['Low'], df['Close']
    tr1 = high - low
    tr2 = abs(high - close.shift())
    tr3 = abs(low - close.shift())
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(window=period).mean()


def add_features(df):
    df = df.copy()
    # Скользящие средние
    df['SMA_20'] = df['Close'].rolling(20).mean()
    df['SMA_50'] = df['Close'].rolling(50).mean()
    df['SMA_200'] = df['Close'].rolling(200).mean()
    # RSI
    df['RSI'] = calculate_rsi(df['Close'])
    # ATR
    df['ATR'] = calculate_atr(df)
    # Объем
    df['Volume_SMA'] = df['Volume'].rolling(20).mean()
    df['Volume_Ratio'] = df['Volume'] / df['Volume_SMA']
    # Доходности
    df['Return_1d'] = df['Close'].pct_change()
    df['Return_5d'] = df['Close'].pct_change(5)
    df['Return_10d'] = df['Close'].pct_change(10)
    df['Return_20d'] = df['Close'].pct_change(20)
    # Волатильность
    df['Volatility'] = df['Return_1d'].rolling(20).std()
    # Отношение к скользящим средним
    df['Price_SMA20'] = df['Close'] / df['SMA_20']
    df['Price_SMA50'] = df['Close'] / df['SMA_50']
    df['Price_SMA200'] = df['Close'] / df['SMA_200']
    # Трендовые индикаторы
    df['Trend'] = np.where(df['SMA_20'] > df['SMA_50'], 1, 0)
    # Целевая переменная
    df['Target'] = (df['Close'].shift(-PREDICTION_HORIZON) > df['Close']).astype(int)
    return df.dropna()


class TradingModel:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.feature_columns = [
            'RSI', 'SMA_20', 'SMA_50', 'SMA_200', 'ATR', 'Volume_Ratio',
            'Return_1d', 'Return_5d', 'Return_10d', 'Return_20d', 'Volatility',
            'Price_SMA20', 'Price_SMA50', 'Price_SMA200', 'Trend'
        ]
    def train(self, df, ticker):
        try:
            df_feat = add_features(df)
            if len(df_feat) < 50:
                print(f"⚠️ {ticker}: после добавления индикаторов осталось {len(df_feat)} точек")
                return False
            X = df_feat[self.feature_columns].values
            y = df_feat['Target'].values
            unique_classes = np.unique(y)
            if len(unique_classes) < 2:
                print(f"⚠️ {ticker}: в данных только один класс ({unique_classes[0]})")
                return False

            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)

            model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=10,
                min_samples_leaf=5,
                random_state=42
            )
            train_size = int(len(X_scaled) * 0.8)
            model.fit(X_scaled[:train_size], y[:train_size])
            if train_size < len(X_scaled):
                score = model.score(X_scaled[train_size:], y[train_size:])
                print(f"✅ {ticker}: модель обучена (точность: {score:.2%})")
            else:
                print(f"✅ {ticker}: модель обучена")
            self.models[ticker] = model
            self.scalers[ticker] = scaler
            return True
        except Exception as e:
            print(f"❌ {ticker}: ошибка обучения - {e}")
            import traceback
            traceback.print_exc()
            return False
    def predict(self, df, ticker):
        if ticker not in self.models:
            return None, None
        try:
            df_feat = add_features(df)
            if len(df_feat) == 0:
                return None, None
            X = df_feat[self.feature_columns].values[-1:].reshape(1, -1)
            X_scaled = self.scalers[ticker].transform(X)
            pred = self.models[ticker].predict(X_scaled)[0]
            proba = self.models[ticker].predict_proba(X_scaled)[0][1]
            return pred, proba
        except Exception as e:
            print(f"❌ {ticker}: ошибка предсказания - {e}")
            return None, None


def get_trading_signal(ticker, model, df_all):
    df = get_stock_data(ticker, df_all)
    if df is None or len(df) < 50:
        print(f"⚠️ {ticker}: пропуск - недостаточно данных")
        return None
    if ticker not in model.models:
        print(f"🔄 {ticker}: обучение модели...")
        if not model.train(df, ticker):
            print(f"❌ {ticker}: не удалось обучить модель")
            return None
        print(f"✅ {ticker}: модель готова")
    prediction, confidence = model.predict(df, ticker)
    if prediction is None:
        print(f"⚠️ {ticker}: не удалось получить предсказание")
        return None
    df_feat = add_features(df)
    if len(df_feat) == 0:
        return None
    current_price = df_feat['Close'].iloc[-1]
    current_rsi = df_feat['RSI'].iloc[-1]
    current_volume_ratio = df_feat['Volume_Ratio'].iloc[-1]
    current_atr = df_feat['ATR'].iloc[-1]
    current_sma20 = df_feat['SMA_20'].iloc[-1]
    current_sma50 = df_feat['SMA_50'].iloc[-1]
    confidence_adjusted = confidence if prediction == 1 else 1 - confidence
    if prediction == 1:
        if current_rsi > 70:
            confidence_adjusted *= 0.7
        elif current_rsi < 30:
            confidence_adjusted *= 1.1
        if current_volume_ratio < 0.5:
            confidence_adjusted *= 0.6
        if current_price < current_sma20:
            confidence_adjusted *= 0.8
    else:
        if current_rsi < 30:
            confidence_adjusted *= 0.7
        elif current_rsi > 70:
            confidence_adjusted *= 1.1
        if current_price > current_sma20:
            confidence_adjusted *= 0.8
    confidence_adjusted = min(max(confidence_adjusted, 0.3), 0.95)
    signal_type = "BUY" if prediction == 1 else "SELL"
    print(
        f"📊 {ticker}: {signal_type} | Уверенность: {confidence_adjusted:.1%} | RSI: {current_rsi:.1f} | Объем: {current_volume_ratio:.1f}x")

    return {
        'ticker': ticker,
        'name': RUSSIAN_STOCKS[ticker]['name'],
        'sector': RUSSIAN_STOCKS[ticker]['sector'],
        'signal': signal_type,
        'confidence': confidence_adjusted,
        'price': current_price,
        'rsi': current_rsi,
        'volume_ratio': current_volume_ratio,
        'volatility': current_atr / current_price if current_atr else 0.02,
        'stop_loss': current_price * (1 - STOP_LOSS),
        'take_profit': current_price * (1 + TAKE_PROFIT),
        'last_date': df.index[-1].strftime('%d.%m.%Y'),
        'sma20': current_sma20,
        'sma50': current_sma50
    }


def get_all_signals(df_all):
    model = TradingModel()
    signals = []
    print("\n" + "=" * 60)
    print("🔍 АНАЛИЗ АКЦИЙ")
    print("=" * 60)
    for ticker in RUSSIAN_STOCKS.keys():
        print(f"\n--- {ticker} ({RUSSIAN_STOCKS[ticker]['name']}) ---")
        signal = get_trading_signal(ticker, model, df_all)
        if signal and signal['confidence'] >= MIN_CONFIDENCE:
            signals.append(signal)
            print(f"   ✅ СИГНАЛ: {signal['signal']} (уверенность: {signal['confidence']:.1%})")
        elif signal:
            print(f"   ⏸️ Уверенность ({signal['confidence']:.1%} < {MIN_CONFIDENCE:.0%})")
        else:
            print(f"   ❌ Сигнал не получен")
    print("\n" + "=" * 60)
    print(f"📊 ИТОГО: {len(signals)} сигналов из {len(RUSSIAN_STOCKS)} акций")
    print("=" * 60)
    return sorted(signals, key=lambda x: x['confidence'], reverse=True)


def format_signal_message(signal):
    emoji = "🟢" if signal['signal'] == "BUY" else "🔴"
    msg = f"{emoji} {signal['ticker']} — {signal['signal']}\n"
    msg += f"🏢 {signal['name']} ({signal['sector']})\n"
    msg += f"━━━━━━━━━━━━━━━━━━━\n"
    msg += f"📊 Уверенность: {signal['confidence'] * 100:.1f}%\n"
    msg += f"💰 Цена: {signal['price']:.2f} ₽\n"
    msg += f"📈 RSI: {signal['rsi']:.1f}\n"
    msg += f"📊 Объем: {signal['volume_ratio']:.1f}x от среднего\n"
    msg += f"⚡ Волатильность: {signal['volatility'] * 100:.1f}%\n"
    msg += f"📊 SMA20: {signal['sma20']:.2f} | SMA50: {signal['sma50']:.2f}\n"

    if signal['signal'] == "BUY":
        profit_pct = (signal['take_profit'] / signal['price'] - 1) * 100
        loss_pct = (1 - signal['stop_loss'] / signal['price']) * 100
        msg += f"\n💡 Рекомендация:\n"
        msg += f"   • Стоп-лосс: {signal['stop_loss']:.2f} ₽ (-{loss_pct:.1f}%)\n"
        msg += f"   • Тейк-профит: {signal['take_profit']:.2f} ₽ (+{profit_pct:.1f}%)\n"
        msg += f"   • Риск/прибыль: 1:{profit_pct / loss_pct:.1f}\n"

    msg += f"\n📅 Данные: {signal['last_date']}\n"
    return msg


def main():
    print("🤖 ТОРГОВЫЙ БОТ")
    print("\n📂 Загрузка данных из файла...")
    df_all = load_stock_data_from_file(DATA_FILE)
    if df_all is None:
        print("❌ Не удалось загрузить данные")
        return
    print("\n🔌 Подключение к VK...")
    try:
        vk_session = vk_api.VkApi(token=VK_TOKEN)
        vk = vk_session.get_api()
        groups = vk.groups.getById(group_id=GROUP_ID)
        print(f"✅ Подключено к группе: {groups[0]['name']}")
        longpoll = VkBotLongPoll(vk_session, GROUP_ID)
        print("✅ Бот готов к работе!")
    except Exception as e:
        print(f"❌ Ошибка: {e}")
        return
    print("🚀 БОТ ЗАПУЩЕН")
    print("\n💬 Команды: сигналы, статистика, список, помощь")
    while True:
        try:
            for event in longpoll.listen():
                if event.type == VkBotEventType.MESSAGE_NEW:
                    msg = event.object.message
                    user_id = msg['from_id']
                    text = msg['text'].lower().strip()
                    print(f"\n📩 Сообщение от {user_id}: {text}")
                    if text == "сигналы" or text == "сигнал":
                        print("\n🔍 Получение сигналов...")
                        signals = get_all_signals(df_all)
                        if not signals:
                            answer = "🔍 Анализ рынка\n\n"
                            answer += "В данный момент нет сигналов.\n"
                            answer += f"Минимальная уверенность: {MIN_CONFIDENCE * 100}%\n\n"
                            answer += "💡 Возможные причины:\n"
                            answer += "• Рынок в боковом движении\n"
                            answer += "• Нет явных сигналов\n"
                            answer += "• Слишком высокий порог уверенности\n\n"
                            answer += "📊 Все 5 акций проанализированы."
                        else:
                            answer = f"Торговые сигналы\n"
                            answer += f"📅 {datetime.now().strftime('%d.%m.%Y %H:%M')}\n\n"
                            for sig in signals[:5]:
                                answer += format_signal_message(sig)
                                answer += "\n" + "─" * 35 + "\n\n"
                            answer += "⚠️ Важно: Не инвестиционная рекомендация."
                        vk.messages.send(user_id=user_id, message=answer, random_id=0)
                        print(f"✅ Ответ отправлен ({len(signals)} сигналов)")
                    elif text == "статистика" or text == "данные":
                        stats = f"📊 Статистика данных\n\n"
                        stats += f"• Всего записей: {len(df_all):,}\n"
                        stats += f"• Акций: {df_all['Ticker'].nunique()}\n"
                        stats += f"• Период: {df_all['Date'].min().strftime('%d.%m.%Y')} - {df_all['Date'].max().strftime('%d.%m.%Y')}\n\n"
                        stats += f"📈 Данные по акциям:\n"
                        for ticker in df_all['Ticker'].unique():
                            ticker_data = df_all[df_all['Ticker'] == ticker]
                            last_price = ticker_data['Close'].iloc[-1]
                            stats += f"• {ticker}: {len(ticker_data)} дней, {last_price:.2f} ₽\n"
                        vk.messages.send(user_id=user_id, message=stats, random_id=0)
                    elif text == "список" or text == "тикеры":
                        tickers_list = "\n".join([f"• {t} — {info['name']}" for t, info in RUSSIAN_STOCKS.items()])
                        answer = f"📋 Отслеживаемые акции\n\n{tickers_list}"
                        vk.messages.send(user_id=user_id, message=answer, random_id=0)
                    elif text == "помощь":
                        help_text = """🤖 Торговый бот

📌 Команды:
• 'сигналы' — торговые сигналы
• 'статистика' — информация о данных
• 'список' — все тикеры
• 'помощь' — справка

📊 Модель: Random Forest
📈 Индикаторы: RSI, SMA, ATR, MACD"""
                        vk.messages.send(user_id=user_id, message=help_text, random_id=0)
                    else:
                        vk.messages.send(user_id=user_id, message="❓ Напишите 'помощь'", random_id=0)
        except Exception as e:
            print(f"⚠️ Ошибка: {e}")
            import time
            time.sleep(5)


if __name__ == "__main__":
    main()