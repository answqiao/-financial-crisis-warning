import os
from datetime import datetime, timedelta
from typing import Dict, List, Any

# Configuration class for real data collection (without API keys)
class RealDataConfig:
    # API Keys (can be left empty for basic functionality)
    API_KEYS = {
        'FRED_API_KEY': '',  # Optional - Yahoo Finance works without this
        'TWITTER_BEARER_TOKEN': '',  # Optional
        'BLOOMBERG_API_KEY': '',  # Optional
        'IMF_API_KEY': '',  # Optional
        'GDELT_API_KEY': ''  # Optional
    }

    # Use free data sources
    DATA_SOURCES = {
        'yahoo': {
            'base_url': 'https://query1.finance.yahoo.com',
            'free': True
        },
        'fred': {
            'url': 'https://api.stlouisfed.org/fred/series/observations',
            'params': {
                'api_key': '',  # Can be used without key for some series
                'file_type': 'json'
            },
            'free': True
        },
        'imf': {
            'base_url': 'http://data.imf.org',
            'endpoint': '/data',
            'free': True
        }
    }

    # Model parameters
    LOGISTIC_PARAMS = {
        'alpha': 0.15,
        'beta': 50
    }

    # KLR method parameters
    KLR_WINDOW = 365 * 20
    SIGNAL_LOOKBACK = 730
    THRESHOLD_MIN = 0.05
    THRESHOLD_MAX = 0.95

    # Sub-indices weights
    SUB_INDICES_WEIGHTS = {
        'currency_fx': 0.18,
        'credit_debt': 0.22,
        'banking': 0.20,
        'asset_price': 0.15,
        'real_economy': 0.15,
        'news_sentiment': 0.10
    }

    # Threshold values (simplified for real data)
    THRESHOLDS = {
        'TED_spread': 100,
        'LIBOR_OIS_spread': 50,
        'investment_grade_spread': 95,
        'high_yield_spread': 800,
        'VIX': 30,
        'FX_pressure': 2.0,
        'equity_drop': 15,
        'bank_cds': 200,
        'news_sentiment_days': 14,
        'unemployment_rate_gap': 2
    }

    # Scenario factors
    SCENARIO_FACTORS = {
        'baseline': 0.0,
        'geopolitical_conflict': (0.4, 0.8),
        'banking_crisis': (0.5, 1.0),
        'global_debt_crisis': (0.3, 0.6),
        'energy_crisis': (0.2, 0.5)
    }

    # Update schedule (US Eastern Time)
    UPDATE_SCHEDULE = {
        'data_collection': '08:00',
        'computation_start': '08:30',
        'computation_end': '09:30',
        'report_generation': '09:45',
        'daily_reset': '23:59'
    }

    # Risk levels
    RISK_LEVELS = {
        'low': {'min': 0, 'max': 15, 'color': '#10B981', 'label': '低风险'},
        'medium': {'min': 15, 'max': 35, 'color': '#F59E0B', 'label': '中风险'},
        'high': {'min': 35, 'max': 60, 'color': '#F97316', 'label': '高风险'},
        'critical': {'min': 60, 'max': 100, 'color': '#EF4444', 'label': '极高风险'}
    }

    # Dashboard configuration
    DASHBOARD = {
        'host': '0.0.0.0',
        'port': 8050,
        'debug': False,
        'auto_refresh': 300,
        'cache_timeout': 60
    }

    # Free data tickers (Yahoo Finance)
    FREE_TICKERS = {
        'VIX': '^VIX',  # VIX volatility index
        '10Y Treasury': '^TNX',
        '5Y Treasury': '^FVX',
        '2Y Treasury': '^TYX',
        'EUR/USD': 'EURUSD=X',
        'USD/JPY': 'USDJPY=X',
        'GBP/USD': 'GBPUSD=X',
        'S&P 500': 'SPY',
        'NASDAQ': 'QQQ',
        'Dow Jones': 'DIA',
        'Gold': 'GC=F',
        'Oil': 'CL=F'
    }

    # FRED series IDs (can be accessed without API key for some)
    FRED_SERIES = {
        'GDP': 'GDP',
        'Industrial Production': 'INDPRO',
        'Unemployment Rate': 'UNRATE',
        'CPI': 'CPIAUCSL',
        'M2': 'M2SL',
        'Government Debt': 'GFDEGDQ188S'
    }