# RL Trade Bot 🤖

Reinforcement Learning торговий бот для BTC/USDT на Binance.
**SAC + CNN/GRU + GPU (RTX 3050)**

---

## ⚡ Швидкий старт (Windows + VS Code)

### 1. Створити virtual environment

```bash
python -m venv venv
venv\Scripts\activate
```

### 2. Встановити PyTorch з CUDA (СПОЧАТКУ ЦЕ!)

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

### 3. Встановити інші залежності

```bash
pip install -r requirements.txt
```

### 4. Створити структуру проекту

```bash
python setup_project.py
```

### 5. Перевірити GPU

```bash
python utils/gpu_check.py
```

Очікуваний результат:
```
🟢 GPU Name        NVIDIA GeForce RTX 3050
🟢 VRAM Total      4096 MB
🧪 Compute Test    ✅ PASSED
🧪 Mixed Precision ✅ FP16 підтримується
```

### 6. Заповнити API ключі

Відкрий `config/secrets.yaml` та встав свої Binance API ключі.

### 7. Запустити перевірку конфігу

```bash
python config/settings.py
```

---

## 📁 Структура проекту

```
rl_trade_bot/
├── config/
│   ├── config.yaml         # Основні налаштування
│   ├── secrets.yaml        # API ключі (НЕ комітити!)
│   └── settings.py         # Завантажувач конфігу
├── data/
│   ├── pipeline.py         # Завантаження даних
│   ├── features.py         # Feature Engineering
│   └── state_builder.py    # Побудова стану для RL
├── environment/
│   ├── trading_env.py      # Custom Gymnasium Environment
│   └── reward.py           # Reward функції
├── agents/
│   ├── sac_agent.py        # SAC агент (основний)
│   └── networks.py         # Neural Network архітектури
├── training/
│   ├── trainer.py          # Цикл навчання
│   └── backtester.py       # Backtesting engine
├── execution/
│   ├── exchange.py         # CCXT wrapper
│   ├── order_manager.py    # Управління ордерами
│   └── risk_manager.py     # Risk management
├── monitoring/
│   └── dashboard.py        # Streamlit dashboard
├── utils/
│   ├── logger.py           # Логування
│   └── gpu_check.py        # GPU верифікація
├── models/                 # Збережені моделі
├── logs/                   # Логи
├── scripts/
│   ├── train.py            # Запуск тренування
│   ├── backtest.py         # Запуск backtesting
│   └── live.py             # Запуск live trading
└── requirements.txt
```

---

