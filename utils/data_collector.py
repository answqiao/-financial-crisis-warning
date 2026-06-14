import yfinance as yf
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import fredapi
from config_real import RealDataConfig
import logging
from bs4 import BeautifulSoup
import json
import time

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataCollector:
    def __init__(self):
        self.config = RealDataConfig()
        self.fred = fredapi.Fred(api_key=self.config.API_KEYS['FRED_API_KEY']) if self.config.API_KEYS['FRED_API_KEY'] else None
        self.cache = {}
        self.cache_ttl = 3600  # 1 hour cache

    def get_fred_data(self, series_id: str, observation_start: datetime = None) -> pd.DataFrame:
        """Get data from Federal Reserve Economic Data"""
        if not self.fred:
            logger.error("FRED API key not configured")
            return pd.DataFrame()

        try:
            observation_start = observation_start or (datetime.now() - timedelta(days=365))
            data = self.fred.get_series(series_id, observation_start=observation_start)
            return pd.DataFrame({'date': data.index, 'value': data.values})
        except Exception as e:
            logger.error(f"Error getting FRED data for {series_id}: {str(e)}")
            return pd.DataFrame()

    def get_yahoo_data(self, tickers: List[str], period: str = '1y', interval: str = '1d') -> Dict[str, pd.DataFrame]:
        """Get data from Yahoo Finance"""
        data = {}
        for ticker in tickers:
            try:
                stock = yf.Ticker(ticker)
                hist_data = stock.history(period=period, interval=interval)
                if not hist_data.empty:
                    data[ticker] = hist_data
                    logger.info(f"Successfully fetched {ticker} data")
                time.sleep(1)  # Rate limiting
            except Exception as e:
                logger.error(f"Error getting Yahoo data for {ticker}: {str(e)}")
        return data

    def get_imf_data(self, country_code: str, indicator: str) -> pd.DataFrame:
        """Get data from IMF database"""
        url = f"{self.config.DATA_SOURCES['imf']['base_url']}/{self.config.DATA_SOURCES['imf']['endpoint']}"
        params = {
            'country': country_code,
            'indicator': indicator,
            'format': 'json'
        }

        try:
            response = requests.get(url, params=params)
            if response.status_code == 200:
                data = response.json()
                return pd.DataFrame(data['observations'])
        except Exception as e:
            logger.error(f"Error getting IMF data: {str(e)}")
        return pd.DataFrame()

    def get_vix_data(self) -> pd.DataFrame:
        """Get VIX volatility data"""
        return self.get_yahoo_data(['^VIX'])[ '^VIX']

    def get_interest_rate_data(self) -> Dict[str, pd.DataFrame]:
        """Get various interest rate data"""
        tickers = [
            '^TNX',  # 10-year Treasury yield
            '^FVX',  # 5-year Treasury yield
            '^TYX',  # 30-year Treasury yield
            '^IRX'   # 13-week T-bill yield
        ]
        return self.get_yahoo_data(tickers)

    def calculate_ted_spread(self, libor_data: pd.DataFrame, treasury_data: pd.DataFrame) -> pd.Series:
        """Calculate TED spread (LIBOR - T-bill yield)"""
        if libor_data.empty or treasury_data.empty:
            return pd.Series()

        # Align dates and calculate spread
        libor_data = libor_data.resample('D').mean()
        treasury_data = treasury_data.resample('D').mean()

        aligned_data = pd.merge(libor_data, treasury_data, left_index=True, right_index=True, how='inner')
        if 'Close_x' in aligned_data.columns and 'Close_y' in aligned_data.columns:
            return aligned_data['Close_x'] - aligned_data['Close_y']

        return pd.Series()

    def calculate_yield_curve(self, long_term: pd.DataFrame, short_term: pd.DataFrame) -> pd.Series:
        """Calculate yield curve (10Y-2Y spread)"""
        if long_term.empty or short_term.empty:
            return pd.Series()

        aligned = pd.merge(long_term, short_term, left_index=True, right_index=True, how='inner')
        if 'Close_x' in aligned.columns and 'Close_y' in aligned.columns:
            return aligned['Close_x'] - aligned['Close_y']

        return pd.Series()

    def get_fx_data(self, pairs: List[str]) -> Dict[str, pd.DataFrame]:
        """Get foreign exchange rate data"""
        return self.get_yahoo_data(pairs)

    def calculate_fx_pressure(self, fx_data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Calculate foreign exchange market pressure index"""
        # Simplified FX pressure calculation
        pressure_data = pd.DataFrame()

        for pair, data in fx_data.items():
            if not data.empty:
                # Calculate daily returns
                data['returns'] = data['Close'].pct_change()
                # Calculate volatility (30-day rolling)
                data['volatility'] = data['returns'].rolling(30).std()
                # Normalize to 0-100 scale
                data['pressure'] = (data['volatility'] / data['volatility'].max() * 100).fillna(0)
                pressure_data[pair] = data['pressure']

        return pressure_data

    def get_sentiment_data(self, keywords: List[str], days: int = 30) -> Dict[str, pd.DataFrame]:
        """Get sentiment data from various sources (placeholder)"""
        # This would integrate with actual sentiment APIs
        sentiment_data = {}

        # Mock data for demonstration
        dates = pd.date_range(end=datetime.now(), periods=days, freq='D')

        for keyword in keywords:
            sentiment_values = np.random.normal(0, 0.3, days)
            sentiment_data[keyword] = pd.DataFrame({
                'date': dates,
                'sentiment': sentiment_values
            })

        return sentiment_data

    def collect_all_data(self) -> Dict[str, pd.DataFrame]:
        """Collect all 25 core indicators"""
        logger.info("Starting data collection for all indicators")

        all_data = {}

        # 1. Macroeconomic indicators
        logger.info("Collecting macroeconomic indicators")

        # GDP data (quarterly)
        gdp_data = self.get_fred_data('GDP')
        all_data['gdp_growth'] = gdp_data

        # Industrial production
        ip_data = self.get_fred_data('INDPRO')
        all_data['industrial_production'] = ip_data

        # Unemployment rate
        unemp_data = self.get_fred_data('UNRATE')
        all_data['unemployment_rate'] = unemp_data

        # Government debt to GDP
        debt_data = self.get_fred_data('GFDEGDQ188S')
        all_data['government_debt_gdp'] = debt_data

        # CPI inflation
        cpi_data = self.get_fred_data('CPIAUCSL')
        all_data['cpi_inflation'] = cpi_data

        # M2 money supply
        m2_data = self.get_fred_data('M2SL')
        all_data['m2_supply'] = m2_data

        # 2. Financial market indicators
        logger.info("Collecting financial market indicators")

        # Interest rates
        rates_data = self.get_interest_rate_data()
        all_data.update(rates_data)

        # VIX
        vix_data = self.get_vix_data()
        all_data['vix'] = vix_data

        # FX pairs
        fx_pairs = ['EURUSD=X', 'USDJPY=X', 'GBPUSD=X']
        fx_data = self.get_fx_data(fx_pairs)
        all_data.update(fx_data)

        # Calculate derived indicators
        logger.info("Calculating derived indicators")

        # TED spread
        libor_3m = self.get_yahoo_data(['^IRX'])  # Using 3-month T-bill as proxy
        if libor_3m:
            ted_spread = self.calculate_ted_spread(libor_3m['^IRX'], libor_3m['^IRX'])
            all_data['ted_spread'] = ted_spread.to_frame(name='value')

        # Yield curve
        if '^TNX' in rates_data and '^FVX' in rates_data:
            yield_curve = self.calculate_yield_curve(rates_data['^TNX'], rates_data['^FVX'])
            all_data['yield_curve'] = yield_curve.to_frame(name='value')

        # 3. News sentiment indicators
        logger.info("Collecting sentiment indicators")
        sentiment_data = self.get_sentiment_data(['crisis', 'recession', 'market panic'])
        all_data.update(sentiment_data)

        # 4. Additional indicators
        logger.info("Collecting additional indicators")

        # Stock market indices
        stock_indices = ['SPY', 'QQQ', 'DIA']
        stock_data = self.get_yahoo_data(stock_indices)
        all_data.update({f'stock_{idx}': data for idx, data in stock_data.items()})

        logger.info(f"Data collection completed. Collected {len(all_data)} indicators")
        return all_data

    def clean_and_normalize_data(self, raw_data: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """Clean and normalize collected data"""
        cleaned_data = {}

        for indicator, data in raw_data.items():
            if data.empty:
                continue

            # Remove duplicates and sort
            data = data.drop_duplicates().sort_index()

            # Fill missing values
            data = data.fillna(method='ffill').fillna(method='bfill')

            # Normalize to 0-100 scale where appropriate
            if indicator in ['gdp_growth', 'industrial_production', 'vix']:
                # Convert to percentage if needed
                if 'value' in data.columns:
                    data['value'] = pd.to_numeric(data['value'], errors='coerce')
                    # Normalize based on historical percentiles
                    p25 = data['value'].quantile(0.25)
                    p75 = data['value'].quantile(0.75)
                    normalized = 50 + (data['value'] - p25) / (p75 - p25) * 25
                    data['normalized'] = normalized.clip(0, 100)
                cleaned_data[indicator] = data

        return cleaned_data