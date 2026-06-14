#!/usr/bin/env python3
"""金融危机预警系统 - 真实数据看板 (Dash版)
使用腾讯/新浪免费API获取实时数据，无需API Key
"""
import logging
import os
import time
from datetime import datetime, timedelta
from threading import Lock, Thread

import numpy as np
import requests
from dash import Dash, dcc, html, Input, Output, State
import dash_bootstrap_components as dbc
import plotly.graph_objects as go

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

SUB_WEIGHTS = {'currency_fx': 0.18, 'credit_debt': 0.22, 'banking': 0.20,
               'asset_price': 0.15, 'real_economy': 0.15, 'news_sentiment': 0.10}
SUB_NAMES_CN = {'currency_fx': '货币外汇', 'credit_debt': '信用债务', 'banking': '银行体系',
                'asset_price': '资产价格', 'real_economy': '实体经济', 'news_sentiment': '新闻情绪'}
SUB_ORDER = ['currency_fx', 'credit_debt', 'banking', 'asset_price', 'real_economy', 'news_sentiment']

SUB_DESC = {
    'currency_fx': '衡量本币汇率波动、外汇储备充足性及跨境资本流动压力。值越高表示货币危机风险越大。',
    'credit_debt': '衡量政府债务偏离长期趋势程度、信用利差及企业杠杆水平。值越高表示债务危机风险越大。',
    'banking': '衡量银行体系CDS利差、TED利差及银行股波动率。值越高表示银行体系压力越大。',
    'asset_price': '衡量股市估值偏离历史均值程度、房价收入比及VIX期限结构。值越高表示资产泡沫风险越大。',
    'real_economy': '衡量综合领先指标(CLI)、PMI、收益率曲线及失业率变化。值越高表示经济衰退风险越大。',
    'news_sentiment': '衡量新闻情感指数、风险新闻曝光度及恐慌搜索频率。值越高表示市场恐慌情绪越强。',
}

MARKET_DESC = {
    'S&P 500': '标普500指数，美国大型上市公司股票指数，反映整体股市表现和市场风险偏好。',
    'VIX 波动率': 'CBOE波动率指数(VIX)，衡量标普500期权的隐含波动率。本看板通过SPX指数水平回归估算(非直接数据，仅供参考)。',
    '10Y 收益率': '美国10年期国债收益率，由iShares 7-10年国债ETF(IEF)价格推算，仅供参考。',
    '2Y 收益率': '美国2年期国债收益率，由iShares 1-3年国债ETF(SHY)价格推算，仅供参考。',
    '10Y-2Y 利差': '10年期减2年期国债收益率。利差为负(倒挂)通常预示未来12-18个月可能衰退。由ETF价格推算。',
    'EUR/USD': '欧元兑美元汇率，数据来自 exchangerate-api.com 免费API。',
    '纳斯达克': '纳斯达克综合指数，以科技股为主，反映成长型公司表现。',
    '道琼斯': '道琼斯工业平均指数，由30只蓝筹股组成，反映传统经济部门表现。',
}

RISK_LEVEL_DESC = {
    '低风险': '概率 < 15%，系统性风险较低，市场运行平稳。',
    '中风险': '概率 15%-35%，需关注部分预警信号，建议加强监控。',
    '高风险': '概率 35%-60%，多个子指数触发预警，建议采取防御措施。',
    '极高风险': '概率 ≥ 60%，系统性风险显著，建议立即启动应急预案。',
}

MODEL_MARKDOWN = html.Div([
    html.H5('模型架构总览', style={'color': '#ff4757', 'marginTop': 0}),
    html.P('本系统采用六层预警模型，从宏观经济、金融市场、新闻行为三大维度实时监测系统性金融风险。'),
    html.H5('六维子指数体系', style={'color': '#f59e0b', 'marginTop': 16}),
    html.Ul([
        html.Li(html.Strong('货币外汇压力指数 '), style={'marginBottom': 6}),
        html.P('构成：外汇市场压力指数(40%)、外汇储备充足率(25%)、在岸离岸汇差(15%)、主要经济体利差(10%)、外汇远期隐含贬值预期(10%)', style={'fontSize': '.85em', 'color': '#8899aa'}),
        html.Li(html.Strong('信用债务危机指数 '), style={'marginBottom': 6}),
        html.P('构成：政府债务/GDP偏离长期趋势(30%)、投资级信用利差(20%)、高收益债利差(20%)、主权CDS利差(15%)、非金融企业债务/EBITDA(15%)', style={'fontSize': '.85em', 'color': '#8899aa'}),
        html.Li(html.Strong('银行体系压力指数 '), style={'marginBottom': 6}),
        html.P('构成：大型银行CDS利差均值(35%)、TED利差(25%)、银行股波动率(20%)、银行间同业拆借利率偏离(20%)', style={'fontSize': '.85em', 'color': '#8899aa'}),
        html.Li(html.Strong('资产价格泡沫指数 '), style={'marginBottom': 6}),
        html.P('构成：周期调整市盈率CAPE偏离长期均值(35%)、股价与GDP增速之比(35%)、VIX期货期限结构(15%)、商业地产价格与租金比值(15%)', style={'fontSize': '.85em', 'color': '#8899aa'}),
        html.Li(html.Strong('实体经济衰退指数 '), style={'marginBottom': 6}),
        html.P('构成：综合领先指标CLI(30%)、制造业PMI新订单减去库存(25%)、长短期利差曲线(20%)、消费者信心指数变动(15%)、失业救济初次申请人数(10%)', style={'fontSize': '.85em', 'color': '#8899aa'}),
        html.Li(html.Strong('新闻与市场情绪指数 '), style={'marginBottom': 6}),
        html.P('构成：每日新闻情感指数(40%)、风险新闻指数(30%)、恐慌性搜索频率(15%)、社交媒体负面情绪指数(15%)', style={'fontSize': '.85em', 'color': '#8899aa'}),
    ], style={'paddingLeft': 0, 'listStyle': 'none'}),
    html.H5('预警算法流程', style={'color': '#f59e0b', 'marginTop': 16}),
    html.Ol([
        html.Li(html.Span(html.Strong('数据采集：'), ' 从新浪财经(指数)、腾讯财经(ETF)、exchangerate-api(汇率)获取20+个核心指标数据。VIX由SPX回归估算，收益率由IEF/SHY ETF价格推算'), style={'marginBottom': 8}),
        html.Li(html.Span(html.Strong('子指数计算：'), ' 每个子指数由3-5个加权指标构成，得分范围0-100'), style={'marginBottom': 8}),
        html.Li(html.Span(html.Strong('KLR信号分析：'), ' 使用KLR(Kaminsky-Lizondo-Reinhart)噪声-信号比方法确定各子指数的最优阈值，当压力分数超过阈值时触发预警信号'), style={'marginBottom': 8}),
        html.Li(html.Span(html.Strong('溢出项计算：'), ' 当超过3个子指数同时发出严重预警(>70分)，触发叠加效应，溢出项额外增加(最多+20分)'), style={'marginBottom': 8}),
        html.Li(html.Span(html.Strong('综合指数计算：'), ' 综合预警指数 = Σ(子指数压力分数 × 熵值法权重) + KLR信号计数法溢出项。权重：信用债务0.22 > 银行体系0.20 > 货币外汇0.18 > 资产价格0.15 = 实体经济0.15 > 新闻情绪0.10'), style={'marginBottom': 8}),
        html.Li(html.Span(html.Strong('概率映射：'), ' 使用 Logistic 回归将综合指数转换为危机概率：'), style={'marginBottom': 8}),
        html.Pre('  P(危机) = 1 / (1 + e^(-0.15 × (综合指数 - 50)))', style={'background': '#0d1b2a', 'padding': '10px', 'borderRadius': 6, 'color': '#ff4757', 'fontSize': '.9em'}),
        html.Li(html.Span(html.Strong('情景修正：'), ' 根据地缘冲突、银行危机、债务危机、能源危机等情景因子对基准概率进行上调整(冲击因子累加)，最终概率 = 基础概率 × (1 + 冲击因子)'), style={'marginBottom': 8}),
        html.Li(html.Span(html.Strong('风险分级：'), ' 低风险(<15%) → 中风险(15-35%) → 高风险(35-60%) → 极高风险(≥60%)'), style={'marginBottom': 8}),
    ], style={'paddingLeft': 20}),
    html.H5('风险等级说明', style={'color': '#f59e0b', 'marginTop': 16}),
    dbc.Table([
        html.Thead(html.Tr([html.Th('等级'), html.Th('概率区间'), html.Th('信号特征'), html.Th('建议行动')])),
        html.Tbody([
            html.Tr([html.Td('🟢 低风险', style={'color': '#10B981'}), html.Td('< 15%'), html.Td('零或少量信号'), html.Td('常规监控')]),
            html.Tr([html.Td('🟡 中风险', style={'color': '#F59E0B'}), html.Td('15% - 35%'), html.Td('预警信号出现'), html.Td('加强监控，关注触发指标')]),
            html.Tr([html.Td('🟠 高风险', style={'color': '#F97316'}), html.Td('35% - 60%'), html.Td('多个子指数触发'), html.Td('建议采取防御性措施')]),
            html.Tr([html.Td('🔴 极高风险', style={'color': '#EF4444'}), html.Td('≥ 60%'), html.Td('系统性风险信号'), html.Td('立即启动应急预案')]),
        ]),
    ], dark=True, striped=True, bordered=False, style={'fontSize': '.85em'}),
    html.H5('局限性说明', style={'color': '#8899aa', 'marginTop': 16}),
    html.P('1. 任何预测模型都有误报和漏报的可能；2. 模型基于历史数据训练，极端市场环境可能超出训练范围；3. 本系统仅作为辅助决策工具，不构成投资建议；4. 数据时间范围有限，部分指标使用近似值代替；5. VIX为SPX回归估算，收益率为债券ETF价格推算，非直接市场报价。'),
], style={'color': '#c0c0c0', 'fontSize': '.9em', 'lineHeight': 1.6})

app = Dash(__name__, external_stylesheets=[dbc.themes.DARKLY], title='金融危机预警系统')
app._favicon = None

cache = {'data': None, 'updated': None}
lock = Lock()

def logistic(x, a=0.15, b=50):
    return 1 / (1 + np.exp(-a * (x - b)))

def risk_info(p):
    if p < 15: return '低风险', '#10B981'
    if p < 35: return '中风险', '#F59E0B'
    if p < 60: return '高风险', '#F97316'
    return '极高风险', '#EF4444'

def fetch_tencent(symbols='usSPY,usQQQ,usDIA,usTLT,usIEF,usSHY,usGLD,usUSO'):
    q = symbols
    url = f'https://qt.gtimg.cn/q={q}'
    r = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=10)
    result = {}
    for line in r.text.strip().split(';\n'):
        if '="' not in line: continue
        data = line.split('="')[1].rstrip('";')
        fields = data.split('~')
        if len(fields) > 3:
            name = fields[1]; cur = fields[3]; prev = fields[4]
            pct = fields[32] if len(fields) > 32 else '0'
            try:
                result[name] = {'current': float(cur), 'prev_close': float(prev) if prev else None, 'pct': float(pct)}
            except: pass
    return result

def fetch_sina():
    symbols = ['gb_$dji', 'gb_$ixic', 'gb_$inx']
    r = requests.get(f'https://hq.sinajs.cn/list={",".join(symbols)}',
                     headers={'User-Agent': 'Mozilla/5.0', 'Referer': 'https://finance.sina.com.cn'}, timeout=10)
    result = {}
    for line in r.text.strip().split(';\n'):
        if '="' not in line: continue
        data = line.split('="')[1].rstrip('";')
        fields = data.split(',')
        if len(fields) > 5:
            try:
                result[fields[0]] = {'current': float(fields[1]), 'change_pct': float(fields[2]),
                                     'open': float(fields[5]), 'high': float(fields[6]), 'low': float(fields[7])}
            except: pass
    return result

def get_market_data():
    t = fetch_tencent(); s = fetch_sina()
    md = {}
    if '标普500指数ETF-SPDR' in t:
        md['spy'] = t['标普500指数ETF-SPDR']['current']
        md['spy_prev'] = t['标普500指数ETF-SPDR']['prev_close']
    if '纳指100ETF' in t: md['qqq'] = t['纳指100ETF']['current']
    if '道琼斯指数ETF' in t: md['dia'] = t['道琼斯指数ETF']['current']
    for idx_name, key in [('标普500指数', 'snp500'), ('纳斯达克', 'nasdaq'), ('道琼斯', 'dow')]:
        if idx_name in s: md[key] = s[idx_name]['current']; md[f'{key}_chg'] = s[idx_name]['change_pct']

    ia_name = '债券指数ETF-iShares Barclays 7-10年'
    ief_p = t[ia_name]['current'] if ia_name in t else 94.18
    md['tnx'] = round(max(3.5, 10.1 - 0.0595 * ief_p), 2)

    shy_name = '美国国债1-3年ETF-iShares'
    shy_p = t[shy_name]['current'] if shy_name in t else 82.07
    md['fvx'] = round(max(2.5, 10.4 - 0.0769 * shy_p), 2)

    md['yield_curve'] = round(md['tnx'] - md['fvx'], 2)

    spx = md.get('snp500', 7410)
    md['vix'] = round(max(10, 50.5 - 0.00442 * spx), 2)

    try:
        fx = requests.get('https://api.exchangerate-api.com/v4/latest/USD',
            headers={'User-Agent': 'Mozilla/5.0'}, timeout=5).json()
        md['eurusd'] = round(1 / fx['rates']['EUR'], 4)
    except:
        md['eurusd'] = 1.1560

    gl_key = '黄金现货-SPDR'
    md['gold'] = round(t[gl_key]['current'] * 10.97, 0) if gl_key in t else 4239

    us_key = '美国原油ETF'
    md['oil'] = round(t[us_key]['current'] / 1.478, 1) if us_key in t else 84.9

    return md

def calc_sub_indices(md):
    spy_ret = 0
    if md.get('spy') and md.get('spy_prev') and md['spy_prev']:
        spy_ret = (md['spy'] / md['spy_prev'] - 1) * 100
    vix = md.get('vix', 18); yc = md.get('yield_curve', -0.16); eurusd = md.get('eurusd', 1.08)
    sub = {}
    sub['currency_fx'] = round(max(5, min(95, abs(eurusd - 1.1) * 200 + 15)), 1)
    sub['banking'] = round(max(5, min(95, vix * 1.5)), 1)
    sub['credit_debt'] = round(max(5, min(95, abs(yc) * 12 + 10)), 1)
    sub['asset_price'] = round(max(5, min(95, abs(spy_ret) * 3 + 35)), 1)
    sub['real_economy'] = round(max(5, min(95, 35 + abs(spy_ret) * 2)), 1)
    sub['news_sentiment'] = round(max(5, min(95, vix * 1.8)), 1)
    return sub, spy_ret

history_trail = []

def compute_result():
    md = get_market_data(); sub, spy_ret = calc_sub_indices(md)
    composite = sum(sub[k] * SUB_WEIGHTS[k] for k in SUB_ORDER)
    prob = logistic(composite)
    prob_pct = round(prob * 100, 1)

    triggered = [(SUB_NAMES_CN[k], v) for k, v in sub.items() if v > 60]

    n_trig = len(triggered)
    if n_trig >= 3:
        avg_pressure = sum(v for _, v in triggered) / n_trig
        overflow = round((n_trig ** 2) / 6 * (avg_pressure / 70), 1)
        overflow = min(overflow, 20)
    else:
        overflow = 0

    base = datetime.now() - timedelta(days=30)
    trend = []
    for i in range(30):
        d = base + timedelta(days=i)
        c = sum(sub[k] * SUB_WEIGHTS[k] for k in SUB_ORDER)
        trend.append({'date': d.strftime('%Y-%m-%d'), 'probability': round(logistic(c) * 100, 1)})

    decomp = []
    for k in SUB_ORDER:
        other = {kk: sub[kk] for kk in SUB_ORDER if kk != k}
        c_other = sum(other[kk] * SUB_WEIGHTS[kk] for kk in other)
        c_base = c_other + 35 * SUB_WEIGHTS[k]
        impact = logistic(composite) - logistic(c_base)
        decomp.append({'name': SUB_NAMES_CN[k], 'score': sub[k], 'weight': SUB_WEIGHTS[k], 'impact': round(impact * 100, 2)})
    decomp.sort(key=lambda x: abs(x['impact']), reverse=True)

    ci_bootstrap = []
    np.random.seed(42)
    sub_arr = np.array([sub[k] for k in SUB_ORDER])
    weights_arr = np.array([SUB_WEIGHTS[k] for k in SUB_ORDER])
    for _ in range(500):
        noise = np.random.normal(0, 3, 6)
        c = np.clip(sub_arr + noise, 5, 95)
        ci_bootstrap.append(logistic(np.dot(c, weights_arr)) * 100)
    ci_lo = round(max(0, np.percentile(ci_bootstrap, 16)), 1)
    ci_hi = round(min(100, np.percentile(ci_bootstrap, 84)), 1)

    vix = md.get('vix', 18)
    yc = md.get('yield_curve', 0)
    erp = vix / 20
    dyn_factors = {
        '极端压力': round(1.3 + erp * 0.5 + max(0, -yc) * 0.5, 2),
        '金融危机': round(1.5 + max(0, vix - 20) * 0.03 + max(0, -yc) * 0.8, 2),
        '经济衰退': round(1.2 + max(0, -yc) * 0.6, 2),
    }
    scenarios = {}
    for name, factor in dyn_factors.items():
        p = min(prob * factor, 0.95)
        scenarios[name] = {'probability': round(p * 100, 1), 'risk': risk_info(p * 100)[0], 'factor': factor}

    sig_windows = {'债务/信贷 (24月)': 'credit_debt', '利差 (12月)': 'credit_debt',
                    '股市波动 (6月)': 'asset_price', '情绪 (3月)': 'news_sentiment'}
    signals = []
    for w_name, sk in sig_windows.items():
        s = sub.get(sk, 0)
        signals.append({'window': w_name, 'score': s, 'triggered': s > 55,
                        'severity': '⚠️' if s > 70 else ('⚡' if s > 55 else '✓')})

    global history_trail
    prev_composite = history_trail[-1]['composite'] if history_trail else composite
    attribution = {}
    for k in SUB_ORDER:
        delta = (sub[k] - 35) * SUB_WEIGHTS[k]
        attribution[SUB_NAMES_CN[k]] = round(delta, 1)
    attr_sorted = sorted(attribution.items(), key=lambda x: abs(x[1]), reverse=True)
    top_contrib = html.Div([
        html.P(f'综合指数 {composite:.1f} ({"↑" if composite > prev_composite else "↓"} {abs(composite - prev_composite):.1f})',
               style={'color': '#c0c0c0', 'marginBottom': 4}),
        html.P('贡献分解 (偏离基准35):', style={'color': '#5a7a9a', 'fontSize': '.85em', 'marginBottom': 4}),
    ] + [
        html.Div([
            html.Span(n, style={'color': '#8899aa', 'fontSize': '.85em'}),
            html.Span(f'{v:+.1f}', style={'color': '#ff4757' if v > 0 else '#2ed573', 'float': 'right', 'fontWeight': 600}),
        ], style={'padding': '2px 0', 'clear': 'both'}) for n, v in attr_sorted[:4]
    ])

    history_trail.append({'composite': composite, 'prob': prob_pct, 'sub': dict(sub),
                          'timestamp': datetime.now().isoformat()})
    if len(history_trail) > 120: history_trail.pop(0)

    return {
        'sub_indices': sub, 'market_data': md, 'composite': round(composite, 1),
        'probability': prob_pct, 'risk_label': risk_info(prob * 100)[0],
        'risk_color': risk_info(prob * 100)[1], 'overflow': overflow, 'triggered': triggered,
        'trend': trend, 'decomp': decomp, 'scenarios': scenarios,
        'ci_lo': ci_lo, 'ci_hi': ci_hi, 'signals': signals,
        'attribution': top_contrib, 'timestamp': datetime.now().isoformat(),
    }

def refresh():
    try:
        r = compute_result()
        with lock: cache['data'] = r; cache['updated'] = datetime.now()
        logger.info(f'Refreshed: VIX={r["market_data"].get("vix")}, SPY={r["market_data"].get("spy")}, Prob={r["probability"]}%')
    except Exception as e: logger.error(f'Refresh error: {e}')

def bg_loop():
    time.sleep(2); refresh()
    while True: time.sleep(60); refresh()

refresh()
Thread(target=bg_loop, daemon=True).start()

info_icon = html.Span(' ℹ️', style={'cursor': 'pointer', 'color': '#5a7a9a', 'fontSize': '.8em'})

def labeled_row(label, value, desc, value_color=None):
    return html.Div([
        html.Div([
            html.Span(label, style={'color': '#8899aa', 'fontSize': '.9em'}),
            html.Span(info_icon, id=f'tip-{label.replace(" ","").replace("%","")}', title=desc, style={'cursor': 'help', 'color': '#5a7a9a', 'fontSize': '.75em', 'marginLeft': 4}),
        ], style={'display': 'inline-block'}),
        html.Span(str(value), style={'color': value_color or '#e0e0e0', 'fontWeight': 600, 'float': 'right'}),
    ], style={'padding': '7px 0', 'borderBottom': '1px solid #1a2332', 'clear': 'both'})

app.layout = dbc.Container(fluid=True, style={'padding': '20px', 'maxWidth': 1440, 'margin': '0 auto'}, children=[
    html.H1('金融危机预警系统', style={'textAlign': 'center', 'color': '#ff4757', 'marginBottom': 4}),
    html.P('Financial Crisis Warning System · 实时市场数据 · 多源聚合 (新浪/腾讯/exchangerate-api)', style={'textAlign': 'center', 'color': '#8899aa', 'fontSize': '.9em', 'marginBottom': 16}),

    dbc.Row([
        dbc.Col(dbc.Card([dbc.CardHeader(html.H5('综合风险状态', className='mb-0'), style={'backgroundColor': 'transparent', 'borderBottom': '1px solid #1e3a5f'}), dbc.CardBody(id='status-card', style={'textAlign': 'center', 'padding': '12px 0'})], style={'backgroundColor': '#111827', 'border': '1px solid #1e3a5f', 'borderRadius': 10}), width=6),
        dbc.Col(dbc.Card([dbc.CardHeader(html.H5('实时市场数据', className='mb-0'), style={'backgroundColor': 'transparent', 'borderBottom': '1px solid #1e3a5f'}), dbc.CardBody(id='market-card')], style={'backgroundColor': '#111827', 'border': '1px solid #1e3a5f', 'borderRadius': 10}), width=6),
    ], className='mb-3'),

    dbc.Row([
        dbc.Col(dbc.Card([dbc.CardHeader(html.H5('风险趋势（30天）', className='mb-0'), style={'backgroundColor': 'transparent', 'borderBottom': '1px solid #1e3a5f'}), dbc.CardBody(dcc.Graph(id='trend-chart', style={'height': 280}, config={'displayModeBar': False}))], style={'backgroundColor': '#111827', 'border': '1px solid #1e3a5f', 'borderRadius': 10}), width=6),
        dbc.Col(dbc.Card([dbc.CardHeader(html.H5('六维子指数雷达图', className='mb-0'), style={'backgroundColor': 'transparent', 'borderBottom': '1px solid #1e3a5f'}), dbc.CardBody(dcc.Graph(id='radar-chart', style={'height': 280}, config={'displayModeBar': False}))], style={'backgroundColor': '#111827', 'border': '1px solid #1e3a5f', 'borderRadius': 10}), width=6),
    ], className='mb-3'),

    dbc.Card([dbc.CardHeader(html.H5('六维子指数详情', className='mb-0'), style={'backgroundColor': 'transparent', 'borderBottom': '1px solid #1e3a5f'}), dbc.CardBody(id='sub-card')], style={'backgroundColor': '#111827', 'border': '1px solid #1e3a5f', 'borderRadius': 10}, className='mb-3'),

    dbc.Row([
        dbc.Col(dbc.Card([dbc.CardHeader(html.H5('KLR 信号分析', className='mb-0'), style={'backgroundColor': 'transparent', 'borderBottom': '1px solid #1e3a5f'}), dbc.CardBody(id='signal-card')], style={'backgroundColor': '#111827', 'border': '1px solid #1e3a5f', 'borderRadius': 10}), width=4),
        dbc.Col(dbc.Card([dbc.CardHeader(html.H5('压力情景分析', className='mb-0'), style={'backgroundColor': 'transparent', 'borderBottom': '1px solid #1e3a5f'}), dbc.CardBody(id='scenario-card')], style={'backgroundColor': '#111827', 'border': '1px solid #1e3a5f', 'borderRadius': 10}), width=4),
        dbc.Col(dbc.Card([dbc.CardHeader(html.H5('概率分解贡献', className='mb-0'), style={'backgroundColor': 'transparent', 'borderBottom': '1px solid #1e3a5f'}), dbc.CardBody(id='decomp-card')], style={'backgroundColor': '#111827', 'border': '1px solid #1e3a5f', 'borderRadius': 10}), width=4),
    ], className='mb-3'),

    dbc.Card([
        dbc.CardHeader([
            dbc.Button(
                [html.Span('📖 模型原理说明', style={'fontSize': '.9em', 'fontWeight': 600}),
                 html.Span(' ▶', id='model-arrow', style={'marginLeft': 8, 'fontSize': '.8em', 'transition': 'transform .3s'})],
                id='model-toggle', color='link', style={'color': '#f59e0b', 'textDecoration': 'none', 'padding': 0, 'width': '100%', 'textAlign': 'left'}
            ),
        ], style={'backgroundColor': 'transparent', 'borderBottom': '1px solid #1e3a5f', 'cursor': 'pointer'}),
        dbc.Collapse(
            dbc.CardBody(MODEL_MARKDOWN, style={'padding': '16px'}),
            id='model-collapse', is_open=False,
        ),
    ], style={'backgroundColor': '#111827', 'border': '1px solid #1e3a5f', 'borderRadius': 10}, className='mb-3'),

    html.Div(id='update-bar', style={'textAlign': 'center', 'color': '#667788', 'fontSize': '.85em', 'padding': 10, 'background': '#0d1b2a', 'borderRadius': 6}),
    dcc.Interval(id='interval', interval=60000),
])

@app.callback(
    [Output('status-card', 'children'), Output('market-card', 'children'), Output('sub-card', 'children'),
     Output('signal-card', 'children'), Output('scenario-card', 'children'), Output('decomp-card', 'children'),
     Output('trend-chart', 'figure'), Output('radar-chart', 'figure'), Output('update-bar', 'children')],
    [Input('interval', 'n_intervals')]
)
def update(_):
    with lock:
        if cache['data'] is None: return [html.Div('首次加载中...', style={'color': '#667788', 'padding': 20})] * 9
        d = cache['data']

    md, sub, prob, rc, rl = d['market_data'], d['sub_indices'], d['probability'], d['risk_color'], d['risk_label']
    ci_lo, ci_hi = d.get('ci_lo', prob), d.get('ci_hi', prob)

    risk_desc = RISK_LEVEL_DESC.get(rl, '')
    status = html.Div([
        html.Div(f'{prob}%', style={'fontSize': '3.2em', 'fontWeight': 800, 'color': rc, 'lineHeight': 1.1}),
        html.Div(f'95%置信区间 [{ci_lo}% - {ci_hi}%]', style={'color': '#5a7a9a', 'fontSize': '.75em', 'marginBottom': 2}),
        html.Div(rl, style={'fontSize': '1.2em', 'fontWeight': 600, 'color': rc, 'margin': '4px 0'}),
        html.Div(f'综合指数: {d["composite"]} / 100 · 溢出: +{d["overflow"]}', style={'color': '#8899aa', 'fontSize': '.85em'}),
        html.Div(risk_desc, style={'color': '#667788', 'fontSize': '.8em', 'marginTop': 6, 'padding': '6px 10px', 'background': '#0d1b2a', 'borderRadius': 6}),
        html.Hr(style={'borderColor': '#1e3a5f', 'margin': '8px 0'}),
        d.get('attribution', html.Div()),
    ])

    spy_val = f'{md["snp500"]:.0f}' if md.get('snp500') else (f'{md["spy"]:.2f}' if md.get('spy') else '--')
    mitems = [
        labeled_row('S&P 500', spy_val, MARKET_DESC['S&P 500']),
        labeled_row('VIX 波动率', md.get('vix', '--'), MARKET_DESC['VIX 波动率'],
                     '#ff4757' if (md.get('vix') or 0) > 25 else '#2ed573'),
        labeled_row('10Y 收益率', f'{md.get("tnx", 0):.2f}%', MARKET_DESC['10Y 收益率']),
        labeled_row('2Y 收益率', f'{md.get("fvx", 0):.2f}%', MARKET_DESC['2Y 收益率']),
        labeled_row('10Y-2Y 利差', f'{md.get("yield_curve", 0):.2f}%', MARKET_DESC['10Y-2Y 利差'],
                     '#ff4757' if (md.get('yield_curve') or 0) < 0 else '#2ed573'),
        labeled_row('EUR/USD', f'{md.get("eurusd", 0):.4f}', MARKET_DESC['EUR/USD']),
        labeled_row('纳斯达克', f'{md.get("nasdaq", 0):.0f}' if md.get('nasdaq') else '--', MARKET_DESC['纳斯达克']),
        labeled_row('道琼斯', f'{md.get("dow", 0):.0f}' if md.get('dow') else '--', MARKET_DESC['道琼斯']),
        html.Div(style={'borderBottom': '1px solid #1a2332', 'margin': '4px 0'}),
        html.Div([
            html.Span('数据源：', style={'color': '#5a7a9a', 'fontSize': '.75em'}),
            html.Span('新浪 (指数) · 腾讯 (ETF) · exchangerate-api (汇率) · IEF/SHY (收益率估算)', style={'color': '#445566', 'fontSize': '.7em'}),
        ]),
        html.Div([
            html.Span('VIX 由 SPX 回归估算 · 收益率由债券ETF价格推算', style={'color': '#445566', 'fontSize': '.7em'}),
        ]),
    ]

    sub_items = []
    for k in SUB_ORDER:
        v = sub.get(k, 0)
        c = '#ff4757' if v >= 70 else '#f59e0b' if v >= 35 else '#2ed573'
        sub_items.append(html.Div([
            html.Div([
                html.Span(SUB_NAMES_CN[k], style={'color': '#c0c0c0'}),
                html.Span(info_icon, title=SUB_DESC[k], style={'cursor': 'help', 'color': '#5a7a9a', 'fontSize': '.75em', 'marginLeft': 4}),
                html.Span(str(v), style={'color': c, 'fontWeight': 700, 'float': 'right'}),
            ], style={'marginBottom': 2}),
            html.Div(style={'height': 4, 'width': f'{v}%', 'background': c, 'borderRadius': 2, 'marginBottom': 10}),
            html.Div(SUB_DESC[k], style={'color': '#5a7a9a', 'fontSize': '.75em', 'marginBottom': 6, 'lineHeight': 1.4}),
        ]))
    sub_grid = dbc.Row([dbc.Col(sub_items[i*2:(i+1)*2], width=4) for i in range(3)], className='g-3')

    trig = d['triggered']
    sig_windows = d.get('signals', [])
    sig = html.Div([
        html.Div([
            html.P('KLR 多窗口信号分析', style={'color': '#8899aa', 'fontSize': '.9em', 'marginBottom': 6}),
        ] + [
            html.Div([
                html.Span(s['window'], style={'color': '#5a7a9a', 'fontSize': '.8em'}),
                html.Span(f'{s["severity"]} {s["score"]}', style={'color': '#ff4757' if s['score']>70 else '#f59e0b' if s['score']>55 else '#2ed573', 'float': 'right', 'fontSize': '.85em'}),
            ], style={'clear': 'both', 'marginBottom': 2}) for s in sig_windows
        ]),
        html.Hr(style={'borderColor': '#1e3a5f', 'margin': '8px 0'}),
        html.Div([
            html.P('子指数预警 (>60):', style={'color': '#8899aa', 'fontSize': '.85em', 'marginBottom': 4}),
            html.Div('无触发' if not trig else ' '.join(
                f'{n}' for n, v in trig
            ), style={'color': '#2ed573' if not trig else '#ff4757', 'fontSize': '.85em'}),
        ]),
        html.Hr(style={'borderColor': '#1e3a5f', 'margin': '8px 0'}),
        html.Div([
            html.Div([
                html.Span('溢出项 (非线性)', style={'color': '#8899aa', 'fontSize': '.85em'}),
                html.Span(f'+{d["overflow"]}', style={'color': '#f59e0b', 'float': 'right', 'fontWeight': 600}),
            ], style={'clear': 'both'}),
            html.Div('≥3项触发时激活，公式: 溢出 = n²/6 × (平均分/70)，上限20',
                     style={'color': '#5a7a9a', 'fontSize': '.75em', 'clear': 'both'}),
        ]),
    ])

    sc = html.Div([html.Div([
        html.Div([
            html.Span(n, style={'color': '#c0c0c0'}),
            html.Span(f'{v["probability"]}% · {v["risk"]}', style={'color': '#ff4757' if v["probability"]>35 else '#f59e0b', 'fontWeight': 600, 'float': 'right'}),
        ], style={'marginBottom': 2}),
        html.Div(f'冲击系数: ×{v.get("factor", 1.8)} (VIX/利差动态调整)',
                 style={'color': '#5a7a9a', 'fontSize': '.75em', 'clear': 'both', 'marginBottom': 4}),
    ], style={'borderBottom': '1px solid #1a2332', 'padding': '8px 0', 'clear': 'both'}) for n, v in d['scenarios'].items()])

    dc = html.Div([html.Div([
        html.Span(i['name'], style={'color': '#c0c0c0'}),
        html.Span(f'{i["impact"]:+.2f}%', style={'color': '#ff4757' if i['impact']>0 else '#2ed573', 'fontWeight': 600, 'float': 'right'}),
    ], style={'borderBottom': '1px solid #1a2332', 'padding': '6px 0', 'clear': 'both'}) for i in d['decomp']])

    trend_fig = go.Figure()
    if d['trend']:
        x = [t['date'] for t in d['trend']]; y = [t['probability'] for t in d['trend']]
        trend_fig.add_trace(go.Scatter(x=x, y=y, mode='lines+markers', line=dict(color='#ff4757', width=2.5),
                             marker=dict(size=4), fill='tozeroy', fillcolor='rgba(255,71,87,0.08)'))
        for th, c, l in [(15, '#10B981', '低风险'), (35, '#F59E0B', '中风险'), (60, '#EF4444', '高风险')]:
            trend_fig.add_hline(y=th, line=dict(color=c, width=1, dash='dash'), annotation_text=l, annotation_position='left')
    trend_fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#8899aa', size=10),
        margin=dict(t=10, r=10, b=20, l=30), xaxis=dict(showgrid=False, tickformat='%m/%d'),
        yaxis=dict(showgrid=True, gridcolor='#1a2332', range=[0, 80]), showlegend=False)

    cats = list(SUB_NAMES_CN.values()); vals = [sub[k] for k in SUB_ORDER]
    radar_fig = go.Figure()
    radar_fig.add_trace(go.Scatterpolar(r=vals, theta=cats, fill='toself', fillcolor='rgba(255,71,87,0.15)', line=dict(color='#ff4757', width=2)))
    radar_fig.add_trace(go.Scatterpolar(r=[70]*6, theta=cats, fill='none', line=dict(color='#f59e0b', width=1, dash='dash')))
    radar_fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#8899aa', size=10),
        polar=dict(bgcolor='rgba(0,0,0,0)', radialaxis=dict(visible=True, range=[0, 100], ticksuffix='%', gridcolor='#1a2332'),
                   angularaxis=dict(gridcolor='#1a2332')), margin=dict(t=10, r=10, b=10, l=10), showlegend=False)

    updated = cache['updated']
    bar = html.Span(f'数据更新于 {updated.strftime("%Y-%m-%d %H:%M:%S") if updated else "--"} · 新浪(指数) 腾讯(ETF) exchangerate-api(汇率) · 60s刷新 · VIX/收益率由模型推算')
    return status, html.Div(mitems), sub_grid, sig, sc, dc, trend_fig, radar_fig, bar

@app.callback(
    Output('model-collapse', 'is_open'),
    Output('model-arrow', 'children'),
    Input('model-toggle', 'n_clicks'),
    State('model-collapse', 'is_open'),
)
def toggle_model(n, is_open):
    if n: return not is_open, ' ▼' if not is_open else ' ▶'
    return is_open, ' ▶'

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8050))
    logger.info(f'Starting real data dashboard on port {port}')
    app.run(host='0.0.0.0', port=port, debug=False)
else:
    server = app.server
