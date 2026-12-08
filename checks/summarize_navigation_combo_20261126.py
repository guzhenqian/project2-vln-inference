"""Read-only result collection; optional watcher writes an incremental report."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
LABELS = {'awq_dart75':'AWQ W4A16＋DART75%', 'awq_sparse75':'AWQ W4A16＋SparseVLM75%',
          'gptq_dart75':'GPTQ W4A16＋DART75%', 'gptq_sparse75':'GPTQ W4A16＋SparseVLM75%',
          'fp16':'FP16', 'awq':'AWQ W4A16', 'gptq':'GPTQ W4A16'}


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def export(run):
    state = read(run/'status.json')
    progress = read(run/'comparison.json') if (run/'comparison.json').exists() else {'groups':{}}
    groups = progress['groups']
    fixed = {}
    for label in LABELS:
        p=run/'validation'/label/'passed.json'
        if p.exists(): fixed[label]=read(p)['fixed']['1_18']
    finished=state['status']=='complete' and len(groups)==7 and all(r['completed_cases']==150 for r in groups.values())
    lines=['# 量化与视觉Token组合：同150条开发案例', '',
           '更新时间：'+datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'), '',
           '**状态：'+('全部完成' if finished else '进行中／尚未形成最终结论')+'**。控制器状态：`'+state['status']+'`。', '',
           '四个组合各150条，三个参照组各150条。75%为视觉Token保留比例；SparseVLM使用既有v1单层无合并适配。量化统一W4A16、group128、非对称，视觉编码器、激活和KV保持FP16。', '',
           '## 接入验收', '',
           '| 方案 | 固定输入及Graph验收 | 正式案例进度 |', '|---|---|---:|']
    for label,name in LABELS.items():
        lines.append(f"| {name} | {'通过' if label in fixed else '待完成'} | {groups.get(label,{}).get('completed_cases',0)}/150 |")
    lines += ['', '组合验收核对Graph与参考eager路径的两图／九图×18／64输出Token、重复输出，以及案例1250的完整语义轨迹；验收单例不计入正式150条。', '',
              '## 固定九图、18输出Token的性能', '',
              '每格2次预热、10次正式测量；下表仅纳入验收通过的组。这里的指标与闭环导航请求分布分开统计。', '',
              '| 方案 | 语言prefill P50/ms | 视觉编码 P50/ms | decode P50/ms/实际forward | HTTP P50/s | HTTP P95/s | P50相对FP16降幅 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for label in ('fp16','awq','gptq','awq_dart75','awq_sparse75','gptq_dart75','gptq_sparse75'):
        if label not in fixed:continue
        r=fixed[label]
        reduction=f"{100*(1-r['http_p50_s']/fixed['fp16']['http_p50_s']):.2f}%" if 'fp16' in fixed else '待FP16'
        lines.append(f"| {LABELS[label]} | {r['prefill_language_p50_ms']:.2f} | {r['prefill_vision_p50_ms']:.2f} | {r['decode_p50_ms_per_actual_forward']:.2f} | {r['http_p50_s']:.4f} | {r['http_p95_s']:.4f} | {reduction} |")
    lines += ['', '## 导航质量及闭环请求时延', '',
              '未满150条的行只表示当前进度，不用于跨方案选优。排除预热和动作队列零秒请求；格式／截断错误仍计入案例分母。', '',
              '| 方案 | 完成 | 成功 | SR | SPL | HTTP P50/s | HTTP P95/s | 整卡峰值/MiB | 错误数 | 每100动作碰撞 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for label in ('fp16','awq','gptq','awq_dart75','awq_sparse75','gptq_dart75','gptq_sparse75'):
        if label not in groups:continue
        r=groups[label]
        lines.append(f"| {LABELS[label]} | {r['completed_cases']}/150 | {r['success_count']} | {r['sr']:.2%} | {r['spl']:.4f} | {r['http_p50_s']:.4f} | {r['http_p95_s']:.4f} | {r['peak_mib']:.0f} | {r['error_count']} | {r['collisions_per100_actions']:.2f} |")
    lines += ['', '## 解释边界', '',
              '- 原来的同150条开发池，保留案例及轨迹身份、导航策略和400步预算；不是独立最终测试集。少量成功案例差不能证明算法显著优劣。',
              '- 所有方案使用本轮同口径系统配置：完整prefill3072、单进程、调度间隔2、FP16 KV、原生decode CUDA Graph；组合通过图内动态更新高层KV长度保持真实裁剪。',
              '- Token裁剪发生在语言模型内部，视觉编码器仍处理全部输入图像。不能把视觉编码时间也当成被裁剪掉，不能把两个单项收益直接相加。',
              '- 闭环路径会改变后续图像与输出长度，其HTTP分位表示实际任务表现；纯时延收益以固定输入结果为主。显存为200ms整卡采样，包含桌面及缓存，固定KV池不会随Token裁剪缩小。',
              '- 各组串行测量；最终部署取舍还需结合质量、稳定性，并在独立数据上验收。', '',
              '原始记录：`'+str(run.relative_to(ROOT)).replace('\\','/')+'`。']
    if state['status']=='failed':lines += ['', '**运行中断原因：** '+state.get('error','详见status.json')]
    target=ROOT/'reports/navigation_combo150_summary_20261126.md'
    temporary=target.with_suffix('.md.tmp')
    temporary.write_text('\n'.join(lines)+'\n',encoding='utf8');temporary.replace(target)
    return state['status']


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);parser.add_argument('--watch',action='store_true')
    args=parser.parse_args();run=args.run.resolve();assert run.is_relative_to(ROOT/'logs')
    while True:
        try:state=export(run)
        except (OSError,ValueError):
            if not args.watch:raise
            state=None
        if not args.watch or state in ('complete','failed','cancelled','partial_complete'):break
        time.sleep(30)


if __name__=='__main__':main()
