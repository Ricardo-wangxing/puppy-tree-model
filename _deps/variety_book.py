# 此文件需要在新品种上市后进行更新

# 仅有日盘的交易品种及交易单位
short_variety_list = ['AP', 'bb', 'CJ', 'ec', 'fb', 'jd', 'JR', 'lc', 'lg', 'lh', 'LR', 'PK', 'PM', 'ps', 'RI', 'RS',
                      'SF', 'si',
                      'SM', 'UR', 'WH', 'wr', 'ER' # ER为早籼稻，现代码为RI
                      ]
short_variety_trade_units = {
    'AP': 10.0,
    'bb': 500.0,
    'CJ': 5.0,
    'ec': 50.0,
    'fb': 10.0,
    'jd': 5.0,
    'JR': 20.0,
    'lc': 1.0,
    'lg': 90.0,
    'lh': 16.0,
    'LR': 20.0,
    'PK': 5.0,
    'PM': 50.0,
    'ps': 3.0,
    'RI': 20.0,
    'RS': 10.0,
    'SF': 5.0,
    'si': 5.0,
    'SM': 5.0,
    'UR': 20.0,
    'WH': 20.0,
    'wr': 10.0,
    'ER': 10.0 # ER为早籼稻，现代码为RI
}
short_variety_tick_sizes = {
    'AP': 1.0,
    'bb': 0.05,
    'CJ': 5.0,
    'ec': 0.1,
    'fb': 0.5,
    'jd': 1.0,
    'JR': 1.0,
    'lc': 20.0,
    'lg': 0.5,
    'lh': 5.0,
    'LR': 1.0,
    'PK': 2.0,
    'PM': 1.0,
    'ps': 5.0,
    'RI': 1.0,
    'RS': 1.0,
    'SF': 2.0,
    'si': 5.0,
    'SM': 2.0,
    'UR': 1.0,
    'WH': 1.0,
    'wr': 1.0,
    'ER': 1.0
}

# 有日盘、常规夜盘的交易品种及交易单位
middle_variety_list = ['a', 'b', 'br', 'bu', 'bz', 'c', 'CF', 'cs', 'CY', 'eb', 'eg', 'FG', 'fu', 'hc', 'i', 'j',
                       'jm', 'l',
                       'lu', 'm', 'MA', 'nr', 'OI', 'op', 'p', 'PF', 'pg', 'pp', 'PR', 'PX', 'rb', 'RM', 'rr', 'ru',
                       'SA', 'SH',
                       'sp', 'SR', 'TA', 'v', 'y', 'ZC']
middle_variety_trade_units = {
    'a': 10.0,
    'b': 10.0,
    'br': 5.0,
    'bu': 10.0,
    'bz': 30.0,
    'c': 10.0,
    'CF': 5.0,
    'cs': 10.0,
    'CY': 5.0,
    'eb': 5.0,
    'eg': 10.0,
    'FG': 20.0,
    'fu': 10.0,
    'hc': 10.0,
    'i': 100.0,
    'j': 100.0,
    'jm': 60.0,
    'l': 5.0,
    'lu': 10.0,
    'm': 10.0,
    'MA': 10.0,
    'nr': 10.0,
    'OI': 10.0,
    'op': 40.0,
    'p': 10.0,
    'PF': 5.0,
    'pg': 20.0,
    'pp': 5.0,
    'PR': 15.0,
    'PX': 5.0,
    'rb': 10.0,
    'RM': 10.0,
    'rr': 10.0,
    'ru': 10.0,
    'SA': 20.0,
    'SH': 30.0,
    'sp': 10.0,
    'SR': 10.0,
    'TA': 5.0,
    'v': 5.0,
    'y': 10.0,
    'ZC': 100.0
}
middle_variety_tick_sizes = {
    'a': 1.0,
    'b': 1.0,
    'br': 5.0,
    'bu': 1.0,
    'bz': 1.0,
    'c': 1.0,
    'CF': 5.0,
    'cs': 1.0,
    'CY': 5.0,
    'eb': 1.0,
    'eg': 1.0,
    'FG': 1.0,
    'fu': 1.0,
    'hc': 1.0,
    'i': 0.5,
    'j': 0.5,
    'jm': 0.5,
    'l': 1.0,
    'lu': 1.0,
    'm': 1.0,
    'MA': 1.0,
    'nr': 5.0,
    'OI': 1.0,
    'op': 2.0,
    'p': 2.0,
    'PF': 2.0,
    'pg': 1.0,
    'pp': 1.0,
    'PR': 2.0,
    'PX': 2.0,
    'rb': 1.0,
    'RM': 1.0,
    'rr': 1.0,
    'ru': 5.0,
    'SA': 1.0,
    'SH': 1.0,
    'sp': 2.0,
    'SR': 1.0,
    'TA': 2.0,
    'v': 1.0,
    'y': 2.0,
    'ZC': 0.2
}

# 有日盘、加长夜盘的交易品种的交易时间及交易单位
long_variety_list = ['ad', 'al', 'ao', 'bc', 'cu', 'ni', 'pb', 'sn', 'ss', 'zn']  # ad: 夜盘至 01:00(实测凌晨 bar 仅 00:00-01:00)
long_variety_trade_units = {
    'ad': 10.0,
    'al': 5.0,
    'ao': 20.0,
    'bc': 5.0,
    'cu': 5.0,
    'ni': 1.0,
    'pb': 5.0,
    'sn': 1.0,
    'ss': 5.0,
    'zn': 5.0
}
long_variety_tick_sizes = {
    'ad': 5.0,
    'al': 5.0,
    'ao': 1.0,
    'bc': 10.0,
    'cu': 10.0,
    'ni': 10.0,
    'pb': 5.0,
    'sn': 10.0,
    'ss': 5.0,
    'zn': 5.0
}

# 有日盘、超长夜盘的交易品种的交易时间及交易单位
longest_variety_list = ['ag', 'au', 'sc']
longest_variety_trade_units = {
    'ag': 15.0,
    'au': 1000.0,
    'sc': 1000.0
}
longest_variety_tick_sizes = {
    'ag': 1.0,
    'au': 0.02,
    'sc': 0.1,
}

# 权益类品种（股指期货）的交易时间及交易单位
equity_variety_list = ['IC', 'IF', 'IH', 'IM',
                       'HO', 'IO', 'MO' # 期权品种
                       ]
equity_variety_trade_units = {
    'IC': 200.0,
    'IF': 300.0,
    'IH': 300.0,
    'IM': 200.0,
    'HO': 100.0,
    'IO': 100.0,
    'MO': 100.0
}
equity_variety_tick_sizes = {
    'IC': 0.2,
    'IF': 0.2,
    'IH': 0.2,
    'IM': 0.2,
    'HO': 0.2,
    'IO': 0.2,
    'MO': 0.2
}

# 国债期货的交易时间及交易单位
bond_variety_list = ['T', 'TF', 'TL', 'TS']
bond_variety_trade_units = {
    'T': 10000.0,
    'TF': 10000.0,
    'TL': 10000.0,
    'TS': 20000.0
}
bond_variety_tick_sizes = {
    'T': 0.005,
    'TF': 0.005,
    'TL': 0.01,
    'TS': 0.002
}