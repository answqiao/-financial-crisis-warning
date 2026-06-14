import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from typing import Dict, List, Tuple, Optional
from config_real import RealDataConfig
import logging
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class ProbabilityCalculator:
    def __init__(self, config: RealDataConfig):
        self.config = config
        self.alpha = config.LOGISTIC_PARAMS['alpha']
        self.beta = config.LOGISTIC_PARAMS['beta']
        self.weights = config.SUB_INDICES_WEIGHTS
        self.scenario_factors = config.SCENARIO_FACTORS

        # 保存历史数据用于模型更新
        self.historical_data = []
        self.model_trained = False
        self.scaler = StandardScaler()

    def logistic_function(self, x: float) -> float:
        """
        Logistic回归函数
        P(危机) = 1 / [1 + e^(-α·(综合指数 - β))]
        """
        return 1 / (1 + np.exp(-self.alpha * (x - self.beta)))

    def calculate_composite_index(self, sub_indices: Dict[str, float],
                               overflow_term: int = 0) -> float:
        """
        计算综合预警指数
        综合预警指数 = Σ(子指数压力分数i × 熵值法权重i) + KLR信号计数法溢出项
        """
        composite_score = 0.0

        # 加权求和
        for sub_index_name, score in sub_indices.items():
            if sub_index_name in self.weights:
                composite_score += score * self.weights[sub_index_name]

        # 添加溢出项
        composite_score += overflow_term

        return min(composite_score, 100)

    def calculate_base_probability(self, composite_index: float) -> float:
        """
        计算基础概率
        使用Logistic回归将综合指数转换为概率
        """
        return self.logistic_function(composite_index)

    def apply_scenario_adjustments(self, base_probability: float,
                                 scenarios: Dict[str, bool]) -> float:
        """
        应用情景修正因子
        最终概率 = 基础概率 × (1 + 冲击因子)
        """
        shock_factor = 0.0

        # 基准情景
        if not scenarios.get('baseline', True):
            shock_factor += self.scenario_factors['baseline']

        # 地缘冲突升级
        if scenarios.get('geopolitical_conflict', False):
            conflict_factor = np.random.uniform(
                self.scenario_factors['geopolitical_conflict'][0],
                self.scenario_factors['geopolitical_conflict'][1]
            )
            shock_factor += conflict_factor

        # 大型金融机构危机
        if scenarios.get('banking_crisis', False):
            banking_factor = np.random.uniform(
                self.scenario_factors['banking_crisis'][0],
                self.scenario_factors['banking_crisis'][1]
            )
            shock_factor += banking_factor

        # 全球债务危机
        if scenarios.get('global_debt_crisis', False):
            debt_factor = np.random.uniform(
                self.scenario_factors['global_debt_crisis'][0],
                self.scenario_factors['global_debt_crisis'][1]
            )
            shock_factor += debt_factor

        # 能源危机
        if scenarios.get('energy_crisis', False):
            energy_factor = np.random.uniform(
                self.scenario_factors['energy_crisis'][0],
                self.scenario_factors['energy_crisis'][1]
            )
            shock_factor += energy_factor

        # 限制冲击因子上限
        shock_factor = min(shock_factor, 2.0)

        # 计算最终概率
        final_probability = base_probability * (1 + shock_factor)

        return min(final_probability, 1.0), shock_factor

    def determine_risk_level(self, probability: float) -> Dict[str, any]:
        """
        确定风险等级
        """
        risk_levels = self.config.RISK_LEVELS

        for level, config in risk_levels.items():
            if config['min'] <= probability * 100 < config['max']:
                return {
                    'level': level,
                    'color': config['color'],
                    'label': config['label'],
                    'probability_range': f"{config['min']}-{config['max']}%"
                }

        return {
            'level': 'critical',
            'color': '#EF4444',
            'label': '极高风险',
            'probability_range': '≥60%'
        }

    def train_logistic_model(self, training_data: List[Dict]) -> None:
        """
        使用历史数据训练Logistic回归模型
        """
        if len(training_data) < 50:
            logger.warning("Training data insufficient, using default parameters")
            return

        # 准备训练数据
        X = []
        y = []

        for sample in training_data:
            composite = sample['composite_index']
            crisis = sample['crisis_occurred']
            X.append([composite])
            y.append(crisis)

        # 训练模型
        X = np.array(X)
        y = np.array(y)

        self.scaler.fit(X)
        X_scaled = self.scaler.transform(X)

        # 使用L2正则化的Logistic回归
        self.model = LogisticRegression(penalty='l2', C=1.0, random_state=42)
        self.model.fit(X_scaled, y)

        # 评估模型性能
        y_pred = self.model.predict(X_scaled)
        accuracy = (y_pred == y).mean()
        auc_score = roc_auc_score(y, self.model.predict_proba(X_scaled)[:, 1])

        logger.info(f"Model trained - Accuracy: {accuracy:.3f}, AUC: {auc_score:.3f}")

        self.model_trained = True

        # 更新alpha和beta参数
        self._update_model_parameters()

    def _update_model_parameters(self) -> None:
        """
        根据训练模型更新Logistic参数
        """
        if hasattr(self, 'model') and self.model is not None:
            # 获取模型的系数和截距
            coef = self.model.coef_[0][0]
            intercept = self.model.intercept_[0]

            # 更新参数
            self.alpha = abs(coef)
            self.beta = -intercept / coef if coef != 0 else self.beta

            logger.info(f"Updated parameters: alpha={self.alpha:.3f}, beta={self.beta:.1f}")

    def calculate_probability_with_model(self, composite_index: float) -> float:
        """
        使用训练好的模型计算概率
        """
        if not self.model_trained:
            return self.logistic_function(composite_index)

        # 准备特征
        X = np.array([[composite_index]])
        X_scaled = self.scaler.transform(X)

        # 预测概率
        probability = self.model.predict_proba(X_scaled)[0, 1]

        return probability

    def generate_probability_forecast(self, historical_indices: List[float],
                                   forecast_days: int = 30) -> Dict:
        """
        生成未来概率预测
        """
        forecasts = []

        # 使用ARIMA模型进行简单预测（简化版）
        for i in range(forecast_days):
            # 基于历史趋势预测
            trend = np.mean(np.diff(historical_indices[-7:])) if len(historical_indices) >= 7 else 0
            predicted_index = historical_indices[-1] + trend * (i + 1) * 0.1
            predicted_index = max(0, min(predicted_index, 100))

            # 计算预测概率
            base_prob = self.logistic_function(predicted_index)

            forecasts.append({
                'day': i + 1,
                'predicted_index': predicted_index,
                'base_probability': base_prob,
                'risk_level': self.determine_risk_level(base_prob)
            })

        return {
            'forecasts': forecasts,
            'confidence_interval': self._calculate_forecast_interval(historical_indices, forecast_days)
        }

    def _calculate_forecast_interval(self, historical_indices: List[float],
                                  forecast_days: int) -> Dict:
        """
        计算预测置信区间
        """
        if len(historical_indices) < 10:
            return {'lower': [20] * forecast_days, 'upper': [80] * forecast_days}

        # 计算历史波动率
        returns = np.diff(historical_indices)
        volatility = np.std(returns) if len(returns) > 0 else 0

        # 生成置信区间
        last_index = historical_indices[-1]
        intervals = []

        for i in range(forecast_days):
            # 简单的置信区间计算
            index_with_noise = last_index + np.random.normal(0, volatility * (i + 1) * 0.5)
            index_with_noise = max(0, min(index_with_noise, 100))

            # 转换为概率区间
            lower_prob = self.logistic_function(index_with_noise - volatility * 2)
            upper_prob = self.logistic_function(index_with_noise + volatility * 2)

            intervals.append({
                'day': i + 1,
                'lower_probability': max(0, lower_prob),
                'upper_probability': min(1, upper_prob)
            })

        return intervals

    def calculate_stress_scenarios(self, sub_indices: Dict[str, float]) -> Dict:
        """
        计算压力情景下的概率
        """
        # 计算当前综合指数
        composite_index = self.calculate_composite_index(sub_indices)
        base_prob = self.calculate_base_probability(composite_index)

        stress_scenarios = {}

        # 极端压力情景：所有子指数都达到80分
        extreme_indices = {k: 80 for k in sub_indices}
        extreme_composite = self.calculate_composite_index(extreme_indices)
        extreme_prob = self.calculate_base_probability(extreme_composite)

        stress_scenarios['extreme_stress'] = {
            'composite_index': extreme_composite,
            'probability': extreme_prob,
            'risk_level': self.determine_risk_level(extreme_prob)
        }

        # 金融危机情景：银行、信用、资产价格子系统压力高
        financial_crisis_indices = {
            'currency_fx': 70,
            'credit_debt': 85,
            'banking': 80,
            'asset_price': 75,
            'real_economy': 60,
            'news_sentiment': 65
        }
        financial_composite = self.calculate_composite_index(financial_crisis_indices)
        financial_prob = self.calculate_base_probability(financial_composite)

        stress_scenarios['financial_crisis'] = {
            'composite_index': financial_composite,
            'probability': financial_prob,
            'risk_level': self.determine_risk_level(financial_prob)
        }

        # 经济衰退情景：实体经济和新闻情绪压力高
        recession_indices = {
            'currency_fx': 40,
            'credit_debt': 50,
            'banking': 45,
            'asset_price': 60,
            'real_economy': 85,
            'news_sentiment': 80
        }
        recession_composite = self.calculate_composite_index(recession_indices)
        recession_prob = self.calculate_base_probability(recession_composite)

        stress_scenarios['recession'] = {
            'composite_index': recession_composite,
            'probability': recession_prob,
            'risk_level': self.determine_risk_level(recession_prob)
        }

        return stress_scenarios

    def calculate_probability_decomposition(self, sub_indices: Dict[str, float],
                                          overflow_term: int) -> Dict:
        """
        计算概率分解，显示各子指数对最终概率的贡献
        """
        composite_index = self.calculate_composite_index(sub_indices, overflow_term)
        base_prob = self.calculate_base_probability(composite_index)

        decomposition = {
            'composite_index': composite_index,
            'base_probability': base_prob,
            'sub_index_contributions': []
        }

        # 计算各子指数的贡献
        for sub_index_name, score in sub_indices.items():
            if sub_index_name in self.weights:
                contribution = score * self.weights[sub_index_name]
                impact_on_prob = self.calculate_base_probability(
                    composite_index - contribution + 50
                ) - base_prob

                decomposition['sub_index_contributions'].append({
                    'name': sub_index_name,
                    'score': score,
                    'weight': self.weights[sub_index_name],
                    'contribution': contribution,
                    'impact_on_probability': impact_on_prob
                })

        # 按贡献度排序
        decomposition['sub_index_contributions'].sort(
            key=lambda x: abs(x['impact_on_probability']),
            reverse=True
        )

        return decomposition

    def update_model_with_new_data(self, new_sample: Dict) -> None:
        """
        使用新数据更新模型（增量学习）
        """
        self.historical_data.append(new_sample)

        # 保持最近500个样本
        if len(self.historical_data) > 500:
            self.historical_data = self.historical_data[-500:]

        # 每收到100个新样本时重新训练
        if len(self.historical_data) % 100 == 0:
            self.train_logistic_model(self.historical_data)
            logger.info("Model updated with new data")