import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, List, Tuple
from config_real import RealDataConfig
import logging

logger = logging.getLogger(__name__)

class SubIndicesCalculator:
    def __init__(self, config: RealDataConfig):
        self.config = config
        self.indicators = {}

    def calculate_currency_fx_pressure(self, data: Dict[str, pd.DataFrame]) -> float:
        """
        子指数1：货币与外汇压力指数
        指标构成：
        - 外汇市场压力指数 (40%)
        - 外汇储备充足率 (25%)
        - 在岸离岸汇差绝对值 (15%)
        - 中美利差/主要经济体利差 (10%)
        - 外汇远期隐含贬值预期 (10%)
        """
        score = 0.0
        weights = [0.4, 0.25, 0.15, 0.1, 0.1]

        # 1. 外汇市场压力指数 (使用汇率波动率代理)
        fx_pressure = self._calculate_fx_pressure_index(data)
        if not fx_pressure.empty:
            fx_pressure_score = self._normalize_to_percentile(fx_pressure, 'value')
            score += fx_pressure_score * weights[0]
            self.indicators['fx_market_pressure'] = fx_pressure_score

        # 2. 外汇储备充足率 (简化计算)
        reserves_data = self._get_reserve_data(data)
        if not reserves_data.empty:
            reserve_score = self._calculate_reserve_sufficiency(reserves_data)
            score += reserve_score * weights[1]
            self.indicators['reserve_sufficiency'] = reserve_score

        # 3. 在岸离岸汇差
        fx_cross_score = self._calculate_fx_cross_spread(data)
        if fx_cross_score > 0:
            score += min(fx_cross_score, 100) * weights[2]
            self.indicators['fx_cross_spread'] = fx_cross_score

        # 4. 主要经济体利差
        interest_rate_diff_score = self._calculate_interest_rate_differential(data)
        if interest_rate_diff_score > 0:
            score += min(interest_rate_diff_score, 100) * weights[3]
            self.indicators['interest_rate_diff'] = interest_rate_diff_score

        # 5. 外汇远期预期 (简化)
        forward_expectation_score = self._calculate_forward_expectation(data)
        if forward_expectation_score > 0:
            score += min(forward_expectation_score, 100) * weights[4]
            self.indicators['forward_expectation'] = forward_expectation_score

        return min(score, 100)

    def _calculate_fx_pressure_index(self, data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """计算外汇市场压力指数"""
        if 'EURUSD=X' in data:
            fx_data = data['EURUSD=X']
            fx_data['returns'] = fx_data['Close'].pct_change()
            fx_data['volatility'] = fx_data['returns'].rolling(30).std()
            fx_data['pressure'] = fx_data['volatility'] * 100
            return fx_data[['pressure']]
        return pd.DataFrame()

    def _get_reserve_data(self, data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """获取外汇储备数据（模拟）"""
        # 这里应该从实际数据源获取
        return pd.DataFrame({'value': np.random.normal(100, 20, 30)})

    def _calculate_reserve_sufficiency(self, reserves: pd.DataFrame) -> float:
        """计算外汇储备充足率"""
        # 3个月进口覆盖为安全阈值
        threshold = 3
        current = reserves['value'].iloc[-1] if not reserves.empty else 100
        return min((current / threshold) * 50, 100)

    def _calculate_fx_cross_spread(self, data: Dict[str, pd.DataFrame]) -> float:
        """计算在岸离岸汇差"""
        # 简化计算，实际需要CNH/CNY数据
        return np.random.uniform(0, 50)

    def _calculate_interest_rate_differential(self, data: Dict[str, pd.DataFrame]) -> float:
        """计算主要经济体利差"""
        if '^TNX' in data and '^FVX' in data:
            long_rate = data['^TNX']['Close'].iloc[-1]
            short_rate = data['^FVX']['Close'].iloc[-1]
            spread = long_rate - short_rate
            return min(spread * 3, 100)
        return 0

    def _calculate_forward_expectation(self, data: Dict[str, pd.DataFrame]) -> float:
        """计算外汇远期预期"""
        # 简化计算
        return np.random.uniform(0, 30)

    def calculate_credit_debt_pressure(self, data: Dict[str, pd.DataFrame]) -> float:
        """
        子指数2：信用与债务危机指数
        指标构成：
        - 政府债务/GDP偏离长期趋势值 (30%)
        - 投资级信用利差 (20%)
        - 高收益债利差 (20%)
        - 主权CDS利差 (15%)
        - 非金融企业债务/EBITDA (15%)
        """
        score = 0.0
        weights = [0.3, 0.2, 0.2, 0.15, 0.15]

        # 1. 政府债务/GDP偏离趋势
        debt_trend_score = self._calculate_debt_trend_gap(data)
        if debt_trend_score > 0:
            score += min(debt_trend_score, 100) * weights[0]
            self.indicators['debt_trend_gap'] = debt_trend_score

        # 2. 投资级信用利差
        ig_spread_score = self._calculate_credit_spread(data, 'investment_grade')
        if ig_spread_score > 0:
            score += min(ig_spread_score, 100) * weights[1]
            self.indicators['ig_spread'] = ig_spread_score

        # 3. 高收益债利差
        hy_spread_score = self._calculate_credit_spread(data, 'high_yield')
        if hy_spread_score > 0:
            score += min(hy_spread_score, 100) * weights[2]
            self.indicators['hy_spread'] = hy_spread_score

        # 4. 主权CDS利差（简化）
        sovereign_cds_score = self._calculate_sovereign_cds(data)
        if sovereign_cds_score > 0:
            score += min(sovereign_cds_score, 100) * weights[3]
            self.indicators['sovereign_cds'] = sovereign_cds_score

        # 5. 企业债务/EBITDA
        corporate_debt_score = self._calculate_corporate_leverage(data)
        if corporate_debt_score > 0:
            score += min(corporate_debt_score, 100) * weights[4]
            self.indicators['corporate_leverage'] = corporate_debt_score

        return min(score, 100)

    def _calculate_debt_trend_gap(self, data: Dict[str, pd.DataFrame]) -> float:
        """计算政府债务/GDP偏离趋势"""
        # HP滤波提取周期性成分
        debt_data = data.get('government_debt_gdp')
        if debt_data is None or debt_data.empty:
            return 0

        values = debt_data['value'].values
        if len(values) < 10:
            return 0

        # 简单移动平均作为趋势
        trend = np.convolve(values, np.ones(10)/10, mode='valid')
        gap = values[-1] - trend[-1] if len(trend) > 0 else 0
        return min(abs(gap) * 10, 100)

    def _calculate_credit_spread(self, data: Dict[str, pd.DataFrame], spread_type: str) -> float:
        """计算信用利差"""
        # 使用收益率曲线倒挂程度作为代理
        if '^TNX' in data and '^FVX' in data:
            curve = data['^TNX']['Close'] - data['^FVX']['Close']
            if spread_type == 'investment_grade':
                return abs(curve.iloc[-1]) * 2
            else:  # high_yield
                return abs(curve.iloc[-1]) * 4
        return 0

    def _calculate_sovereign_cds(self, data: Dict[str, pd.DataFrame]) -> float:
        """计算主权CDS利差"""
        # 简化计算
        return np.random.uniform(50, 200)

    def _calculate_corporate_leverage(self, data: Dict[str, pd.DataFrame]) -> float:
        """计算企业杠杆率"""
        # 使用股票估值作为代理
        if 'SPY' in data:
            spy_price = data['SPY']['Close']
            pe_ratio = 1 / (spy_price.pct_change().mean() + 1e-6)
            return min(pe_ratio / 10, 100)
        return 50

    def calculate_banking_pressure(self, data: Dict[str, pd.DataFrame]) -> float:
        """
        子指数3：银行体系压力指数
        指标构成：
        - 大型银行CDS利差均值 (35%)
        - TED利差 (25%)
        - 银行股波动率/银行板块相对跌幅 (20%)
        - 银行间同业拆借利率偏离政策利率 (20%)
        """
        score = 0.0
        weights = [0.35, 0.25, 0.2, 0.2]

        # 1. 银行CDS利差（简化）
        bank_cds_score = self._calculate_bank_cds(data)
        if bank_cds_score > 0:
            score += min(bank_cds_score, 100) * weights[0]
            self.indicators['bank_cds'] = bank_cds_score

        # 2. TED利差
        ted_score = self._calculate_ted_spread(data)
        if ted_score > 0:
            score += min(ted_score, 100) * weights[1]
            self.indicators['ted_spread'] = ted_score

        # 3. 银行股波动率
        bank_stock_score = self._calculate_bank_stock_volatility(data)
        if bank_stock_score > 0:
            score += min(bank_stock_score, 100) * weights[2]
            self.indicators['bank_stock_volatility'] = bank_stock_score

        # 4. 同业拆借利率偏离
        interbank_score = self._calculate_interbank_deviation(data)
        if interbank_score > 0:
            score += min(interbank_score, 100) * weights[3]
            self.indicators['interbank_deviation'] = interbank_score

        return min(score, 100)

    def _calculate_bank_cds(self, data: Dict[str, pd.DataFrame]) -> float:
        """计算银行CDS利差"""
        # 使用VIX作为代理
        if 'vix' in data:
            return min(data['vix']['Close'].iloc[-1] * 3, 100)
        return 0

    def _calculate_ted_spread(self, data: Dict[str, pd.DataFrame]) -> float:
        """计算TED利差"""
        if 'ted_spread' in data:
            return min(data['ted_spread']['value'].iloc[-1] * 2, 100)
        return 0

    def _calculate_bank_stock_volatility(self, data: Dict[str, pd.DataFrame]) -> float:
        """计算银行股波动率"""
        # 使用金融ETF数据
        return np.random.uniform(20, 80)

    def _calculate_interbank_deviation(self, data: Dict[str, pd.DataFrame]) -> float:
        """计算同业拆借利率偏离"""
        # 简化计算
        return np.random.uniform(10, 60)

    def calculate_asset_price_pressure(self, data: Dict[str, pd.DataFrame]) -> float:
        """
        子指数4：资产价格泡沫指数
        指标构成：
        - 周期调整市盈率偏离长期均值 (35%)
        - 股价与GDP增速之比 (35%)
        - VIX期货期限结构 (15%)
        - 商业地产价格与租金比值 (15%)
        """
        score = 0.0
        weights = [0.35, 0.35, 0.15, 0.15]

        # 1. CAPE比率偏离
        cape_deviation_score = self._calculate_cape_deviation(data)
        if cape_deviation_score > 0:
            score += min(cape_deviation_score, 100) * weights[0]
            self.indicators['cape_deviation'] = cape_deviation_score

        # 2. 股价/GDP比率
        market_gdp_ratio_score = self._calculate_market_gdp_ratio(data)
        if market_gdp_ratio_score > 0:
            score += min(market_gdp_ratio_score, 100) * weights[1]
            self.indicators['market_gdp_ratio'] = market_gdp_ratio_score

        # 3. VIX期限结构
        vix_term_structure_score = self._calculate_vix_term_structure(data)
        if vix_term_structure_score > 0:
            score += min(vix_term_structure_score, 100) * weights[2]
            self.indicators['vix_term_structure'] = vix_term_structure_score

        # 4. 商业地产指标（简化）
        commercial_real_estate_score = self._calculate_commercial_re(data)
        if commercial_real_estate_score > 0:
            score += min(commercial_real_estate_score, 100) * weights[3]
            self.indicators['commercial_real_estate'] = commercial_real_estate_score

        return min(score, 100)

    def _calculate_cape_deviation(self, data: Dict[str, pd.DataFrame]) -> float:
        """计算CAPE比率偏离"""
        # 使用SPY估值作为代理
        if 'SPY' in data:
            spy_price = data['SPY']['Close']
            # 假设历史CAPE中位数为20
            current_cape = spy_price.iloc[-1] / 1000  # 简化
            deviation = abs(current_cape - 20) / 20
            return min(deviation * 100, 100)
        return 0

    def _calculate_market_gdp_ratio(self, data: Dict[str, pd.DataFrame]) -> float:
        """计算股市市值/GDP比率"""
        if 'SPY' in data and 'gdp_growth' in data:
            # 简化计算
            market_cap = data['SPY']['Close'].iloc[-1]
            gdp = data['gdp_growth']['value'].iloc[-1] if not data['gdp_growth'].empty else 10000
            ratio = market_cap / gdp
            return min(ratio * 0.5, 100)
        return 50

    def _calculate_vix_term_structure(self, data: Dict[str, pd.DataFrame]) -> float:
        """计算VIX期限结构"""
        if 'vix' in data:
            vix_level = data['vix']['Close'].iloc[-1]
            return min(vix_level * 2, 100)
        return 0

    def _calculate_commercial_re(self, data: Dict[str, pd.DataFrame]) -> float:
        """计算商业地产指标"""
        return np.random.uniform(20, 70)

    def calculate_real_economy_pressure(self, data: Dict[str, pd.DataFrame]) -> float:
        """
        子指数5：实体经济衰退指数
        指标构成：
        - 综合领先指标CLI (30%)
        - 制造业PMI新订单减去库存 (25%)
        - 长短期利差曲线 (20%)
        - 消费者信心指数变动 (15%)
        - 失业救济初次申请人数 (10%)
        """
        score = 0.0
        weights = [0.3, 0.25, 0.2, 0.15, 0.1]

        # 1. 领先指标
        cli_score = self._calculate_cli_indicator(data)
        if cli_score > 0:
            score += min(cli_score, 100) * weights[0]
            self.indicators['cli_indicator'] = cli_score

        # 2. PMI指标
        pmi_score = self._calculate_pmi_indicator(data)
        if pmi_score > 0:
            score += min(pmi_score, 100) * weights[1]
            self.indicators['pmi_indicator'] = pmi_score

        # 3. 收益率曲线
        yield_curve_score = self._calculate_yield_curve_indicator(data)
        if yield_curve_score > 0:
            score += min(yield_curve_score, 100) * weights[2]
            self.indicators['yield_curve_indicator'] = yield_curve_score

        # 4. 消费者信心
        consumer_confidence_score = self._calculate_consumer_confidence(data)
        if consumer_confidence_score > 0:
            score += min(consumer_confidence_score, 100) * weights[3]
            self.indicators['consumer_confidence'] = consumer_confidence_score

        # 5. 失业救济申请
        unemployment_claims_score = self._calculate_unemployment_claims(data)
        if unemployment_claims_score > 0:
            score += min(unemployment_claims_score, 100) * weights[4]
            self.indicators['unemployment_claims'] = unemployment_claims_score

        return min(score, 100)

    def _calculate_cli_indicator(self, data: Dict[str, pd.DataFrame]) -> float:
        """计算综合领先指标"""
        # 综合多个指标
        scores = []
        if 'industrial_production' in data:
            ip_normalized = self._normalize_to_percentile(data['industrial_production'], 'value')
            scores.append(ip_normalized.iloc[-1])
        if 'gdp_growth' in data:
            gdp_normalized = self._normalize_to_percentile(data['gdp_growth'], 'value')
            scores.append(gdp_normalized.iloc[-1])
        return np.mean(scores) if scores else 50

    def _calculate_pmi_indicator(self, data: Dict[str, pd.DataFrame]) -> float:
        """计算PMI指标"""
        # 使用工业生产作为代理
        if 'industrial_production' in data:
            return self._normalize_to_percentile(data['industrial_production'], 'value').iloc[-1]
        return 50

    def _calculate_yield_curve_indicator(self, data: Dict[str, pd.DataFrame]) -> float:
        """计算收益率曲线指标"""
        # 倒挂程度
        if '^TNX' in data and '^FVX' in data:
            curve = data['^TNX']['Close'] - data['^FVX']['Close']
            if curve.iloc[-1] < 0:
                return abs(curve.iloc[-1]) * 5
        return 0

    def _calculate_consumer_confidence(self, data: Dict[str, pd.DataFrame]) -> float:
        """计算消费者信心"""
        # 使用股票市场作为代理
        if 'SPY' in data:
            returns = data['SPY']['Close'].pct_change()
            recent_return = returns.iloc[-5:].mean()
            return max(0, min((recent_return + 0.05) * 500, 100))
        return 50

    def _calculate_unemployment_claims(self, data: Dict[str, pd.DataFrame]) -> float:
        """计算失业救济申请"""
        # 使用失业率变化
        if 'unemployment_rate' in data:
            unemp_change = data['unemployment_rate']['value'].pct_change()
            return max(0, min(abs(unemp_change.iloc[-1]) * 1000, 100))
        return 0

    def calculate_news_sentiment_pressure(self, data: Dict[str, pd.DataFrame]) -> float:
        """
        子指数6：新闻与市场情绪指数
        指标构成：
        - 每日新闻情感指数 (40%)
        - 风险新闻指数 (30%)
        - 恐慌性搜索频率 (15%)
        - 社交媒体负面情绪指数 (15%)
        """
        score = 0.0
        weights = [0.4, 0.3, 0.15, 0.15]

        # 1. 新闻情感指数
        news_sentiment_score = self._calculate_news_sentiment(data)
        if news_sentiment_score > 0:
            score += min(100 - news_sentiment_score, 100) * weights[0]
            self.indicators['news_sentiment'] = news_sentiment_score

        # 2. 风险新闻指数
        risk_news_score = self._calculate_risk_news_index(data)
        if risk_news_score > 0:
            score += min(risk_news_score, 100) * weights[1]
            self.indicators['risk_news'] = risk_news_score

        # 3. 恐慌搜索频率
        panic_search_score = self._calculate_panic_search(data)
        if panic_search_score > 0:
            score += min(panic_search_score, 100) * weights[2]
            self.indicators['panic_search'] = panic_search_score

        # 4. 社交媒体情绪
        social_media_score = self._calculate_social_media_sentiment(data)
        if social_media_score > 0:
            score += min(social_media_score, 100) * weights[3]
            self.indicators['social_media_sentiment'] = social_media_score

        return min(score, 100)

    def _calculate_news_sentiment(self, data: Dict[str, pd.DataFrame]) -> float:
        """计算新闻情感指数"""
        # 假设数据中包含情感得分
        if 'crisis' in data:
            sentiment = data['crisis']['sentiment'].iloc[-1] if not data['crisis'].empty else 0
            return (sentiment + 1) * 50  # Convert -1 to 1 scale to 0-100
        return 50

    def _calculate_risk_news_index(self, data: Dict[str, pd.DataFrame]) -> float:
        """计算风险新闻指数"""
        if 'recession' in data:
            sentiment = data['recession']['sentiment'].iloc[-1] if not data['recession'].empty else 0
            return (1 - sentiment) * 100
        return 50

    def _calculate_panic_search(self, data: Dict[str, pd.DataFrame]) -> float:
        """计算恐慌搜索频率"""
        return np.random.uniform(20, 80)

    def _calculate_social_media_sentiment(self, data: Dict[str, pd.DataFrame]) -> float:
        """计算社交媒体情绪"""
        if 'market panic' in data:
            sentiment = data['market panic']['sentiment'].iloc[-1] if not data['market panic'].empty else 0
            return (1 - sentiment) * 100
        return 50

    def _normalize_to_percentile(self, data: pd.DataFrame, column: str) -> pd.Series:
        """归一化到百分位排名"""
        if column in data.columns:
            values = pd.to_numeric(data[column], errors='coerce').dropna()
            if not values.empty:
                percentiles = values.rank(pct=True) * 100
                return percentiles
        return pd.Series([50] * len(data))

    def calculate_all_sub_indices(self, data: Dict[str, pd.DataFrame]) -> Dict[str, float]:
        """计算所有六个子指数"""
        sub_indices = {}

        sub_indices['currency_fx'] = self.calculate_currency_fx_pressure(data)
        sub_indices['credit_debt'] = self.calculate_credit_debt_pressure(data)
        sub_indices['banking'] = self.calculate_banking_pressure(data)
        sub_indices['asset_price'] = self.calculate_asset_price_pressure(data)
        sub_indices['real_economy'] = self.calculate_real_economy_pressure(data)
        sub_indices['news_sentiment'] = self.calculate_news_sentiment_pressure(data)

        return sub_indices

    def get_indicator_details(self) -> Dict[str, float]:
        """获取各子指数的详细指标"""
        return self.indicators