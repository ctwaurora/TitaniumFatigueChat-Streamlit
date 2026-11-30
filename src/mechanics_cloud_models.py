"""Definitions for the reference theory panel."""
THEORY = (
    ('载荷比与应力幅',r'R=\sigma_{\min}/\sigma_{\max}\,,\quad\sigma_a=(\sigma_{\max}-\sigma_{\min})/2',
     '采用同一循环的最大与最小应力；文献只给最大应力时，需明确应力比方可换算。'),
    ('Basquin 应力寿命关系',r'\sigma_a=\sigma_f\prime(2N_f)^b',
     '适用于相应应力寿命试验与拟合区间，区分循环与反转次数。'),
    ('应变寿命关系',r'\varepsilon_a=\frac{\sigma_f\prime}{E}(2N_f)^b+\varepsilon_f\prime(2N_f)^c',
     '分别表示弹性与塑性贡献，参数需要对应材料、工况和失效终点。'),
    ('Paris 裂纹扩展律',r'\frac{da}{dN}=C(\Delta K)^m',
     '适用于相应扩展数据的中速段。近门槛、短裂纹及高扩展速率区间需另行验证。'),
)
