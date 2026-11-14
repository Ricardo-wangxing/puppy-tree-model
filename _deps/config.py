# -*- coding: utf-8 -*-
"""<LEGACY_PROJECT>·统一配置（唯一参数源）

四开关语义（M0审计报告第四节，方向1归因实验基础）:
  USE_NC   : off=纯XL top-XLN排名(原版语义); on=NC合成分+sync三档权重+低档eff_xln-1(m5语义)
  USE_SYNC : on=SYNC_LO低共振预算+SYNC_ENTRY_CAP_THR高共振入场cap(v3语义); off=全关
  USE_EXEC : on=边界前三轮被动执行+FP记账; off=边界价直接成交(市价+1tick滑点)
  USE_AW   : off=单腿15:00; on=多网格静态权重组合

宇宙三层结构(M0审计F3, 勿混淆):
  RANK_UNIVERSE : 信号排名宇宙(收盘腿94=IDX全品种 / 网格腿81=15min面板品种)
  TRADE_UNIVERSE: 可交易宇宙=sector池48品种(合约层过滤, 全链未变)
  NC_NETWORK    : NC/sync计算网络=sector池48品种
"""
import os

# ============================================================
# 路径
# ============================================================
HERE = os.path.dirname(os.path.abspath(__file__))
# ★初稿就近复制版: PROJECT_ROOT 指向本目录(_deps), 使 variety_book / trade_calendar 本地解析
PROJECT_ROOT = HERE

CACHE_DIR = os.path.join(HERE, 'cache')
RESULTS_DIR = os.path.join(HERE, 'results')
REPORTS_DIR = os.path.join(HERE, 'reports')

MIN_15_CSV = r'%USERPROFILE%\\Desktop\15_min_data_wp.csv'
MIN_INDEX_15_CSV = r'%USERPROFILE%\\Desktop\index_15min_data_wp.csv'
DAILY_CSV = r'<DATA_DIR>\daily.csv'
LIMIT_CSV = r'<DATA_DIR>\limit.csv'
CALENDAR_CSV = r'<DATA_DIR>\calendar.csv'

# 既有缓存(只读复用; 重建用 晴空策略/全天候策略定稿/aw_cache.py 为蓝本)
_HERE_PARENT = os.path.dirname(HERE)
LEGACY_AW_CACHE = os.path.join(_HERE_PARENT, '<LEGACY_PROJECT>', 'cache', 'aw_cache.pkl')   # 81面板+合约bar(含open)
LEGACY_EOD_CACHE_DIR = os.path.join(_HERE_PARENT, '<LEGACY_PROJECT>', 'cache')               # 收盘腿94宇宙15min缓存
GRID_CACHE_U94 = os.path.join(CACHE_DIR, 'grid_cache_u89.pkl')    # 本研究构建: 89面板(81商品+8中金所占位)
GRID_CACHE_TOP2 = os.path.join(CACHE_DIR, 'grid_cache_top2.pkl')  # 方向6: top2合约加权指数面板(89品种)
CACHE_START = '2009-10-01'     # 15min缓存起点(指数/合约warmup)
NC_START = '2014-08-01'        # NC计算起点(2015-01前60+采样日warmup)

# ============================================================
# 窗口与核心参数（照抄定稿）
# ============================================================
START_DATE = '2015-01-01'
END_DATE = '2026-09-02'        # 注意: 对盘中时间戳为排他语义, 09-02=含09-01完整日盘(15min数据终点)
N_HL = 50                      # 高低点/VSTD窗口
XLN = 2                        # 选种数
ZSBL = 2.5                     # 止损倍数(ATR_prev×ZSBL=ZS)
FXXS = 0.03                    # 风险系数(单仓预算=CAP×FXXS)
ATRN = 20                      # ATR周期(ewm span)
MIN_CONTRACT_OI = 10000        # 合约OI门槛
MIN_VARIETY_OI = 20000         # 品种OI门槛
MIN_SIGNAL_VARIETY_OI = 0      # 信号品种OI门槛
COMMISSION_RATE = 0.0001
SLIPPAGE_TICKS = 1             # 市价腿滑点(被动腿为0)

# ============================================================
# 四开关（方向1因子矩阵: 2^4=16格）
# ============================================================
USE_NC = True
USE_SYNC = True
USE_EXEC = True
USE_AW = False

# ============================================================
# NC子系统参数（USE_NC=True时生效; 权重为方向4网格实验的调参对象, 步长0.05）
# ============================================================
NC_WINDOW = 60                 # 网络窗口(交易日/网格日)
NC_CORR_THRESHOLD = 0.3        # 基础相关阈值
NC_ADAPTIVE_Q = 0.75           # 自适应阈值分位
NC_ADAPTIVE_MIN = 0.05
NC_ADAPTIVE_MAX = 0.80
NC_REGIME_HIGH = 0.35          # sync≥此值→高共振档
NC_REGIME_LOW = 0.25           # sync≤此值→低共振档
NC_WEIGHT_XL_HIGH = 0.85       # 高共振w_xl
NC_WEIGHT_XL_MID = 0.70        # 中共振w_xl
NC_WEIGHT_XL_LOW = 0.30        # 低共振w_xl
NC_LOW_XLN_MINUS1 = True       # 低共振档eff_xln=XLN-1(m5语义; False=保持XLN)

# ============================================================
# 结构性改进开关（方向7; 默认全部=现状, 保证幂等）
# ============================================================
# XL多窗口集成: XL_W=|c-c.shift(W)|/ATR_prev/VSTD_W, 排名XL=各窗口等权平均
# [50]=单窗口现状; [20,50,100]=多窗口集成(仅指数排名层, 合约选择XL不变)
XL_WINDOWS = [50]
# NC多窗口集成: NC值=各窗口网络中心度等权平均(计算成本×窗口数)
# [60]=单窗口现状; [20,60,120]=多窗口集成
NC_WINDOWS = [60]
# carry/期限结构第三维度: 'off'=现状; 'on'=XL维度内等权集成年化期限结构斜率
# carry=(P_near/P_far-1)*365/(ttm_far-ttm_near)按ttm排序取近/次近合约(收盘同时点),
# 方向对齐aligned=carry*direction, xl_rank_new=(xl_rank+rank(aligned))/2;
# ttm月差<15天或合约不足→NaN→中性rank(0.5); clip±100%年化防极端; 无新权重参数
CARRY_MODE = 'off'

# ============================================================
# D8 正交新因子（默认off=现状, 保证幂等; 设计见 reports/D8_设计_预注册.md）
# ============================================================
# 因子(滚动FACTOR_WINDOW网格日/交易日, 面板全品种估计, r_m=有效品种等权):
#   coskew  = -E[(r_i-μ_i)(r_m-μ_m)²]/(σ_i·σ_m²)  协偏度(防掉链子; 低=抗跌保险)
#   leadlag = Σ_j corr(r_i,s, r_j,s-1)·r_j,t-1     领先滞后(信息扩散预测今日收益)
# 方向对齐: aligned_coskew=-coskew×direction; aligned_leadlag=leadlag×direction
# 融合模式: 'xl50_*'=XL维度内(xl_rank+rank(aligned))/2(D7-carry模板)
#           'ncrep_*'=替换NC维度 score=w_xl·xl_rank+(1-w_xl)·rank(aligned)
# 因子NaN(窗口不足)→该品种不参与融合(纯xl_rank)
FACTOR_MODE = 'off'        # off|xl50_coskew|xl50_leadlag|ncrep_coskew|ncrep_leadlag(D8)
                           # |xl_cond|nc_dag|b1_llfilter|syn15_coskew|syn15_leadlag(D9)
                           # D10(20种, reports/D10_设计_预注册.md): XL族xl_semi|xl_cond_geo|xl_skew
                           # |xl_cond_semi_geo|xl_mult_coskew|xl_mult_leadlag; NC族nc_dag_ec|nc_netll
                           # |nc_coskew_mix; 过滤b3_coskew_filter|b4_ll_soft; 合成syn10_both
                           # |syn_regime_coskew|syn_regime_leadlag; 决胜tiebreak_coskew|tiebreak_leadlag
                           # ; 乘性rank_mult_coskew|rank_mult_leadlag; sizing size_coskew|size_leadlag
                           # D11(23种, reports/D11_设计_预注册.md, 全部NC部位): 值域混合ncmix15_cs
                           # |ncmix25_cs|ncmix75_cs|ncmix_geo_cs|ncmix_rg_cs|ncmix25_ec|ncmix_geo_ec
                           # |ncmix25_ll|ncmix25_net|ncmix_tri|ncmix_cs120|ncgate_low_cs|ncgate_low_ec
                           # |nc_smooth; rank混合ncrank_cs|ncrank_al_cs|ncrank_ec|ncrank_tri; 网络结构
                           # nc_lagnet|nc_blendnet|nc_csnet|nc_ecblend|nc_posnet
FACTOR_WINDOW = 60
FACTOR_SYN_W = 0.15        # D9-S1小权重合成的因子权重(预注册, 不调)
# D9模式语义:
#   xl_cond    : 防掉链子融入XL分母——VSTD_cond=仅不利市场日的DR std(多头用市场跌日/空头用涨日)
#   nc_dag     : lead-lag融入NC——NC'=0.5×NC+0.5×minmax(滞后1日互相关网络连接强度)
#   b1_llfilter: 突破×lead-lag确认过滤(aligned LL<0的信号品种剔除, NaN保留)
#   syn15_*    : 小权重合成 score=0.85×base+0.15×rank(aligned_factor)

# ============================================================
# SYNC子系统参数（USE_SYNC=True时生效）
# ============================================================
SYNC_LO = 1.3                  # 低共振单仓预算放大(参数平原1.1~1.5)
SYNC_ENTRY_CAP_THR = 0.32      # sync≥此值→当日新开仓上限1(换仓腿豁免); None=关

# ============================================================
# 执行层参数（USE_EXEC=True时生效）
# ============================================================
R1_TIME = '14:30'              # 收盘腿R1检查点(网格腿由checkpoints(T)推算)
R2_TIME = '14:45'              # 收盘腿R2检查点
R1_TICKS = 5                   # R1出场挂单深度
R2_TICKS = 2                   # R2出场挂单深度
ENTRY_TICKS = 1                # 入场挂单深度(对手价1tick)
# 出场语义开关(M0审计F4): True=dir_t==0时确认出场挂单(收盘腿v3语义);
#                        False=不挂单留给兜底(网格opt_exec语义, A/B实验所测版本)
EXIT_ON_ZERO_DIR_CLOSE_LEG = True
EXIT_ON_ZERO_DIR_GRID = False
# FP决绝度门槛(默认全关=v2行为; M0审计确认)
EXIT_TS_K = {'R1': 0.0, 'R2': 0.0}
EXIT_RANK_EXTRA = {'R1': 0, 'R2': 0}
ENTRY_TOP1_ONLY = False
ENTRY_TS_MARGIN = 0.0
ENTRY_FILTER_MODE = 'and'

# ============================================================
# M0修复参数（F1到期卫生/F5挂单区间/F6 NaN语义; F4由EXIT_ON_ZERO_DIR_*控制）
# 注意: 修复开关关闭(验证模式)时引擎行为与定稿逐字节一致, 用于抽取保真度校验
# ============================================================
APPLY_F1 = True                 # F1总开关: delist守卫+临摘牌强制换仓+close_delist按最近已知价结算
DELIST_GUARD_DAYS = 7           # F1: 候选合约剔除delist_date距今≤N日; 持仓临摘牌强制换仓
APPLY_F5 = True                 # F5: 挂单价统一区间判定 down_limit<=L<=up_limit(严格越界才挡)
APPLY_F6 = True                 # F6: 持仓合约oi_rank NaN→视为需换仓

# F8(2026-10-09发现): 定稿收盘腿TSignalLab的临时NC/sync网络=全排名宇宙列(≈94, 含中金所/
# 非sector商品), 与最终信号网络(48)不一致——网格腿GridExecLab有48过滤但收盘腿漏加。
# 'trade48'(默认)=修复: 临时网络=48品种池(与最终信号/网格腿一致)
# 'rank'        =定稿历史行为: 不过滤(用于V2b保真度校验)
PROV_NETWORK_MODE = 'trade48'

# ============================================================
# 全天候网格（USE_AW=True时生效）
# ============================================================
AW_GRIDS = [('09:15', 'close'), ('09:30', 'exec'), ('09:45', 'exec'),
            ('10:00', 'exec'), ('10:15', 'exec'), ('15:00', 'exec')]
AW_WEIGHTS = [1, 1, 1, 1, 1, 5]    # 静态权重(方案B), 无再平衡
# 15个可用网格全集(方向4实验场; 注意: 无10:30/13:30——商品小节休息无公共stamp)
ALL_GRID_STAMPS = ['09:15', '09:30', '09:45', '10:00', '10:15', '10:45', '11:00',
                   '11:15', '11:30', '13:45', '14:00', '14:15', '14:30', '14:45', '15:00']

# ============================================================
# 排名宇宙（用户决策: 网格腿与收盘腿均94宇宙; 2026-10-09）
# ============================================================
# 'u94'(默认): 网格腿用全量面板=89品种(81商品+8中金所占位, 仅信号不交易);
#              收盘腿(日频)用IDX全品种=94(窗口内有效90: 89+me/tc残量)
# 'u81'      : 剔除中金所(复现历史81网格结果用)
# 5个无15min数据的退市老代码(er/me/ro/tc/ws)无法入网格面板; me/tc在2015-16年仅日频侧占位
GRID_RANK_UNIVERSE = 'u94'
CLOSE_RANK_UNIVERSE = 'idx94'
# NC/sync网络恒为48品种sector池(交易宇宙), 不随排名宇宙扩展——sync阈值0.25/0.35调优于48网络

# ============================================================
# 宇宙（M0审计F3: 三层结构）
# ============================================================
sector_groups = {
    '贵金属板块': ['au', 'ag'],
    '有色金属板块': ['cu', 'al', 'zn', 'pb', 'ni', 'sn', 'ao'],
    '煤炭板块': ['jm', 'j'],
    '钢铁板块': ['rb', 'hc', 'i'],
    '建材板块': ['rb', 'FG'],
    '石油板块': ['sc', 'fu', 'pg', 'lu', 'bu'],
    '化工板块': ['ru', 'br', 'nr', 'l', 'v', 'TA', 'PF', 'MA', 'pp', 'eb', 'eg', 'UR', 'SA', 'SH', 'PX'],
    '塑化链': ['l', 'pp', 'v'],
    '聚酯链': ['TA', 'eg', 'PF', 'PX'],
    '煤化工板块': ['UR', 'MA', 'pp', 'l', 'eg'],
    '黑链': ['j', 'jm', 'i', 'rb', 'hc'],
    '谷物板块': ['a', 'c'],
    '软商品板块': ['CF', 'SR'],
    '饲料板块': ['m', 'RM', 'c'],
    '油脂板块': ['y', 'p', 'OI'],
    '油脂链': ['b', 'y', 'm', 'PK', 'OI', 'RM', 'p'],
    '玉米链': ['c', 'cs'],
    '生猪链': ['lh', 'c', 'm']
}
TRADE_UNIVERSE = []
for _vs in sector_groups.values():
    for _v in _vs:
        if _v not in TRADE_UNIVERSE:
            TRADE_UNIVERSE.append(_v)          # 48品种(数据验证)

CFFEX_EXCLUDED = {'ic', 'if', 'ih', 'im', 't', 'tf', 'tl', 'ts'}   # 中金所(占位不交易)
# RANK_UNIVERSE由引擎按数据决定: 收盘腿=IDX全品种94 / 网格腿=面板81; 勿在此硬编码

# ============================================================
# 指标口径（metrics.py实现, 此处仅声明常量）
# ============================================================
EXIT_ACTIONS = {'stop_loss', 'close_no_signal', 'close_replace', 'close_no_candidate'}
ANNUAL_FACTOR = 250            # 定稿惯例(非252)

# ============================================================
# 资金（默认值; 方向2/3实验中按腿覆盖）
# ============================================================
DEFAULT_CAPITAL = 500_000      # 归因实验暂定单腿50万(用户假说甜蜜点, 方向3验证)
CLOSE_LEG_CAPITAL = 500_000
GRID_LEG_CAPITAL = 500_000


def exp_name(extra=''):
    """生成实验目录名: 开关位串NC-SYNC-EXEC-AW + 可选后缀。
    例: exp_1110 表示 NC=1,SYNC=1,EXEC=1,AW=0。
    """
    bits = ''.join('1' if b else '0' for b in (USE_NC, USE_SYNC, USE_EXEC, USE_AW))
    return f'exp_{bits}' + (f'_{extra}' if extra else '')
