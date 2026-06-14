import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, List, Tuple, Optional
from config_real import RealDataConfig
import logging

logger = logging.getLogger(__name__)

class KLRAnalyzer:
    def __init__(self, config: RealDataConfig):
        self.config = config
        self.historical_window = config.KLR_WINDOW
        self.signal_lookback = config.SIGNAL_LOOKBACK
        self.threshold_min = config.THRESHOLD_MIN
        self.threshold_max = config.THRESHOLD_MAX

    def find_optimal_threshold(self, series: pd.Series, crisis_dates: List[str]) -> Tuple[float, float]:
        """
        使用KLR方法找到最佳阈值
        KLR噪声-信号比率 = (发出错误信号的时间占比) / (发出正确信号的时间占比)
        """
        if len(series) < 100 or len(crisis_dates) == 0:
            return 0.5, float('inf')

        # 转换危机日期为datetime
        crisis_dt = pd.to_datetime(crisis_dates)

        # 遍历所有可能的阈值
        thresholds = np.linspace(self.threshold_min, self.threshold_max, 91)
        best_threshold = 0.5
        best_ratio = float('inf')

        for threshold in thresholds:
            false_signals = 0
            true_signals = 0

            # 计算每个时间点的信号
            for i, date in enumerate(series.index):
                is_crisis_period = any(
                    abs((date - crisis).days) <= self.signal_lookback
                    for crisis in crisis_dt
                )

                is_signal = series.iloc[i] > threshold

                if is_signal and not is_crisis_period:
                    false_signals += 1
                elif is_signal and is_crisis_period:
                    true_signals += 1

            # 计算噪声-信号比率
            total_period = len(series)
            false_signal_ratio = false_signals / total_period if total_period > 0 else 0
            true_signal_ratio = true_signals / total_period if total_period > 0 else 0

            if true_signal_ratio > 0:
                noise_signal_ratio = false_signal_ratio / true_signal_ratio
            else:
                noise_signal_ratio = float('inf')

            # 找到最小噪声-信号比率的阈值
            if noise_signal_ratio < best_ratio:
                best_ratio = noise_signal_ratio
                best_threshold = threshold

        return best_threshold, best_ratio

    def analyze_sub_index_signals(self, sub_index_data: Dict[str, pd.DataFrame],
                                crisis_dates: List[str]) -> Dict[str, Dict]:
        """
        分析各子指数的信号状态
        """
        signal_analysis = {}

        for sub_index_name, data in sub_index_data.items():
            if data.empty:
                continue

            # 获取压力分数
            pressure_scores = data.get('pressure', pd.Series([50] * len(data)))
            if isinstance(pressure_scores, pd.DataFrame):
                pressure_scores = pressure_scores.iloc[:, 0]

            # 找到最佳阈值
            threshold, ratio = self.find_optimal_threshold(pressure_scores, crisis_dates)

            # 记录当前状态
            current_pressure = pressure_scores.iloc[-1]
            is_triggered = current_pressure > threshold * 100  # 转换为0-100 scale

            # 计算信号强度
            if threshold > 0:
                signal_strength = (current_pressure - threshold * 100) / (threshold * 100)
            else:
                signal_strength = 0

            # 统计历史表现
            historical_signals = sum(1 for score in pressure_scores if score > threshold * 100)
            crisis_signals = sum(
                1 for i, score in enumerate(pressure_scores)
                if any(
                    abs((pressure_scores.index[i] - crisis).days) <= self.signal_lookback
                    for crisis in crisis_dates
                ) and score > threshold * 100
            )

            signal_analysis[sub_index_name] = {
                'current_pressure': current_pressure,
                'threshold': threshold * 100,
                'is_triggered': is_triggered,
                'signal_strength': min(signal_strength, 1.0),
                'noise_signal_ratio': ratio,
                'historical_signals': historical_signals,
                'crisis_signals': crisis_signals,
                'total_periods': len(pressure_scores),
                'signal_history': pressure_scores.tail(30).to_dict()  # 最近30天
            }

        return signal_analysis

    def calculate_signal_count_overflow(self, signal_analysis: Dict) -> int:
        """
        计算信号计数法的溢出项
        当超过3个子指数同时发出严重预警（压力分数>70），溢出项额外增加
        """
        severe_count = sum(
            1 for analysis in signal_analysis.values()
            if analysis['current_pressure'] > 70 and analysis['is_triggered']
        )

        overflow_term = 0
        if severe_count >= 3:
            overflow_term = min(severe_count * 5, 20)  # 最多增加20分

        return overflow_term

    def detect_multiple_signals(self, signal_analysis: Dict) -> List[Dict]:
        """
        检测多个子指数同时发出信号的情况
        """
        multiple_signals = []

        # 找出所有触发的信号
        triggered_signals = [
            (name, analysis) for name, analysis in signal_analysis.items()
            if analysis['is_triggered']
        ]

        if len(triggered_signals) > 1:
            # 计算信号组合的风险
            for i in range(len(triggered_signals)):
                for j in range(i + 1, len(triggered_signals)):
                    signal1_name, signal1 = triggered_signals[i]
                    signal2_name, signal2 = triggered_signals[j]

                    correlation = self.calculate_signal_correlation(
                        signal1['signal_history'], signal2['signal_history']
                    )

                    multiple_signals.append({
                        'signal1': signal1_name,
                        'signal2': signal2_name,
                        'combined_strength': (signal1['current_pressure'] + signal2['current_pressure']) / 2,
                        'correlation': correlation,
                        'risk_level': 'high' if correlation > 0.7 else 'medium'
                    })

        return multiple_signals

    def calculate_signal_correlation(self, signal1: Dict, signal2: Dict) -> float:
        """
        计算两个信号序列的相关性
        """
        try:
            # 对齐时间序列
            df1 = pd.DataFrame.from_dict(signal1, orient='index', columns=['value1'])
            df2 = pd.DataFrame.from_dict(signal2, orient='index', columns=['value2'])

            # 合并两个序列
            combined = pd.merge(df1, df2, left_index=True, right_index=True, how='outer')

            # 计算相关系数
            correlation = combined.corr().iloc[0, 1]
            return correlation if not np.isnan(correlation) else 0
        except:
            return 0

    def generate_signal_report(self, signal_analysis: Dict, overflow_term: int) -> Dict:
        """
        生成信号分析报告
        """
        report = {
            'timestamp': pd.Timestamp.now().isoformat(),
            'overflow_term': overflow_term,
            'triggered_signals': [],
            'warning_signals': [],
            'risk_assessment': 'low',
            'recommendations': []
        }

        # 分析触发信号
        for name, analysis in signal_analysis.items():
            if analysis['is_triggered']:
                signal_info = {
                    'sub_index': name,
                    'pressure_score': analysis['current_pressure'],
                    'threshold': analysis['threshold'],
                    'signal_strength': analysis['signal_strength'],
                    'historical_performance': {
                        'total_signals': analysis['historical_signals'],
                        'crisis_hits': analysis['crisis_signals'],
                        'accuracy': analysis['crisis_signals'] / analysis['historical_signals']
                        if analysis['historical_signals'] > 0 else 0
                    }
                }
                report['triggered_signals'].append(signal_info)

            # 检查接近阈值的信号
            if analysis['current_pressure'] > analysis['threshold'] * 0.8:
                report['warning_signals'].append({
                    'sub_index': name,
                    'pressure_score': analysis['current_pressure'],
                    'threshold': analysis['threshold'],
                    'distance_to_threshold': analysis['threshold'] - analysis['current_pressure']
                })

        # 评估风险等级
        if len(report['triggered_signals']) > 0:
            report['risk_assessment'] = 'high'
            report['recommendations'].append('立即关注触发的风险信号')
        elif len(report['warning_signals']) > 0:
            report['risk_assessment'] = 'medium'
            report['recommendations'].append('监控接近阈值的指标')
        else:
            report['risk_assessment'] = 'low'
            report['recommendations'].append('继续保持监控')

        # 如果有溢出项，添加特别建议
        if overflow_term > 0:
            report['risk_assessment'] = 'critical'
            report['recommendations'].append(
                f'多个子指数同时预警，风险叠加效应明显，溢出项增加{overflow_term}分'
            )

        return report

    def backtest_performance(self, historical_data: Dict,
                           crisis_periods: List[Tuple]) -> Dict:
        """
        回测信号分析性能
        """
        results = {
            'total_periods': len(historical_data),
            'crisis_periods': len(crisis_periods),
            'signals_generated': 0,
            'true_positives': 0,
            'false_positives': 0,
            'missed_crises': 0,
            'lead_time_distribution': []
        }

        # 模拟历史信号生成
        for crisis_start, crisis_end in crisis_periods:
            crisis_window = pd.date_range(crisis_start, crisis_end)

            # 检查每个危机期间的信号
            crisis_detected = False
            for date in crisis_window:
                # 检查是否有信号
                if self._check_signals_at_date(date, historical_data):
                    results['signals_generated'] += 1
                    crisis_detected = True

                    # 计算领先时间
                    lead_time = (crisis_start - date).days
                    results['lead_time_distribution'].append(lead_time)
                    break

            if crisis_detected:
                results['true_positives'] += 1
            else:
                results['missed_crises'] += 1

        # 计算误报率
        results['false_positive_rate'] = results['false_positives'] / results['total_periods']
        results['hit_rate'] = results['true_positives'] / results['crisis_periods']

        if results['lead_time_distribution']:
            results['avg_lead_time'] = np.mean(results['lead_time_distribution'])
        else:
            results['avg_lead_time'] = 0

        return results

    def _check_signals_at_date(self, date: pd.Timestamp,
                             historical_data: Dict) -> bool:
        """
        检查特定日期是否有信号
        """
        for sub_index_name, data in historical_data.items():
            if 'pressure' in data.columns:
                pressure_value = data.loc[date, 'pressure'] if date in data.index else None
                if pressure_value and pressure_value > 70:
                    return True
        return False

    def optimize_thresholds(self, historical_data: Dict,
                          crisis_dates: List[str]) -> Dict[str, float]:
        """
        优化各子指数的阈值
        """
        optimized_thresholds = {}

        for sub_index_name, data in historical_data.items():
            if data.empty:
                continue

            # 获取压力分数序列
            pressure_scores = data['pressure'] if 'pressure' in data.columns else data.iloc[:, 0]

            # 找到最佳阈值
            threshold, ratio = self.find_optimal_threshold(pressure_scores, crisis_dates)
            optimized_thresholds[sub_index_name] = threshold * 100  # 转换为0-100 scale

            logger.info(f"Optimized threshold for {sub_index_name}: {threshold*100:.1f}% (ratio: {ratio:.3f})")

        return optimized_thresholds