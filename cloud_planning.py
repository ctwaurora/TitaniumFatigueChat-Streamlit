"""Keep verifiable evidence separate from clearly labeled research proposals."""

import re


FIELDS = {
    '研究空白': ('核查对象', '拟比较条件', '反证检索', '缺口关闭判据'),
    '假设生成': ('可证伪假设', '控制变量', '主要终点', '证伪判据'),
    '实验验证方案': ('比较组与对照组', '控制与随机化', '终点与记录', '分析与判定'),
}
MARKER = '【拟议研究记录】'
SECTION = re.compile(r'^\s*(?:#{1,6}\s*)?(?:\*\*)?'+re.escape(MARKER)+r'(?:\*\*)?\s*$', re.M)
ACTION = re.compile(r'^(?:拟|若|如果|建议|可|考虑|限定|检验|验证|比较|保持|控制|记录|以|对|将|测量|检索|核查|查找|预先|预注册|纳入|设置|设定|按|在|采用|使用|搜集|评估|量化|确认|要求|定义|选取)')
PROHIBITED = re.compile(r'\[\s*S\d|https?://|10\.\d{4,9}/|<|已证实|已验证|已证明|已完成|原文报告|作者报告|研究发现|文献表明|观察到|试验表明|研究显示|数据表明|\d\s*(?:°\s*C?|MPa|Hz|μm|rad/s)', re.I)


def planning_prompt(mode):
    fields = FIELDS[mode]
    layout = '\n'.join(f'{field}：……' for field in fields)
    return (f'只在第一段用一至两条有[S编号]的短句说明原文事实。另起一行原样输出{MARKER}，'
            '然后按以下标签逐行给出未来可执行的研究内容，每项仅一行。使用“拟”“若”或行动动词，'
            '写出与本问题直接相关的变量、比较或证伪动作。这里不写文献事实、引文、链接或已有结果。'
            '不要把计划写成实验已经完成，也不添加未经核实的具体试验参数。\n'+layout)


def evidence_section(answer):
    return SECTION.split(answer, maxsplit=1)[0].strip()


def planned_steps(mode, answer):
    sections = SECTION.split(answer, maxsplit=1)
    if len(sections) != 2:
        return {}
    steps = {}
    for line in sections[1].splitlines():
        parts = re.split('[：:]', line.strip(' *\t-'), maxsplit=1)
        if len(parts) != 2:
            continue
        label, text = parts
        text = text.strip(' *\t')
        label = label.strip(' *\t')
        if (label in FIELDS[mode] and len(text) <= 300
                and ACTION.match(text) and not PROHIBITED.search(text)):
            steps.setdefault(label, text)
    return steps
