"""Build the final paired W4A16 report from the two completed and frozen 100-case runs."""
import argparse
import json
import time

import summarize_w4a16_latency_20261205 as prior
from summarize_navigation_w4a16_next_pilot_20261205 import LABEL, same_input_output_http


RUN = prior.ROOT/'logs/navigation_w4a16_selected_same100_20261206'
SELECTION = prior.RUN/'pilot4_confirmation_selection_v1.json'
OUT = prior.ROOT/'reports/navigation_w4a16_selected_same100_20261206'


def build():
    selected = prior.read(SELECTION)['models']
    models = list(selected)
    prior.LABEL.update(LABEL)
    assert prior.read(RUN/'status.json')['cases'] == {'awq':100,'gptq':100}
    data = prior.build('same100',models,[RUN/m for m in models],[prior.RUN/'pilot4_baseline_awq_gptq_v2'])
    data['pilot_selection'] = prior.source(SELECTION)
    data['pilot_confirmation'] = prior.source(prior.ROOT/'reports/navigation_w4a16_next_pilot_20261205.json')
    summary = ['## 百例成功率与时延','',
        '以下两项方案在百例评测前通过同四例筛选及反序复测。与各自同名单、同系统配置的原 W4A16 基线比较。','']
    for m in models:
        choice = selected[m]['winner']
        model = data['methods'][m]
        c = model['comparisons'][choice]
        baseline = model['metrics']['historical']
        measured = model['metrics'][choice]
        evidence = model['sources'][choice]
        proto = prior.read(RUN/m/'protocol.json')
        assert proto['selection_sha256']==prior.sha(SELECTION) and proto['variant']==choice
        assert len(evidence['windows'])==10
        for window in evidence['windows']:
            receipt = prior.read(prior.ROOT/window['receipt']['path'])
            names = set()
            for name,h in receipt['supplemental_audits'].items():
                p = prior.ROOT/name
                assert p.parent== (prior.ROOT/window['result']['path']).parent and prior.sha(p)==h
                names.add(p.name)
            family = 'marlin' if m=='awq' else 'combo0compact'
            assert names=={family+'_audit.json','cache_audit.json','visual_miss_audit.json','fast_pixels_audit.json'}
            window['supplemental_audits'] = receipt['supplemental_audits']
        both = same_input_output_http(model['sources']['historical']['cases'],evidence['cases'],c['same_output_among_matched'])
        c['same_input_and_return_text_http'] = both
        lost,gained = c['successes_lost'],c['successes_gained']
        reductions = c['http_reduction_pct']
        label = m.upper()+' W4A16'
        summary += [
            f"**{label}**。原版成功 {baseline['successes']}/100 例，入选方案成功 {measured['successes']}/100 例。"
            f"原成功变失败 {len(lost)} 例（{'、'.join(lost) or '无'}），原失败变成功 {len(gained)} 例（{'、'.join(gained) or '无'}）。"
            f"单步延迟 P50、P95 和单步总时延均值的降幅分别为 {reductions['p50']:.2f}%、{reductions['p95']:.2f}% 和 {reductions['mean']:.2f}%。"
            f"峰值显存从 {baseline['peak_mib']:.0f} MiB 变为 {measured['peak_mib']:.0f} MiB。",'']
        if both['n']:
            summary += [f"按案例、轨迹编号、步骤、输入文本与图像指纹、输入 Token 数和返回文本匹配，共 {both['n']} 对请求。"
                        f"该子集的 P50、P95 降幅分别为 {both['reductions_pct']['p50']:.2f}% 和 {both['reductions_pct']['p95']:.2f}%。",'']
    summary += ['入选方案均使用单 Token Marlin Decode，复用历史图像特征和预处理结果，仅上传缺失图像。'
                'AWQ 沿用原语言 Prefill，GPTQ 将原 W4 门控的结果连续写出。显存包含各自额外持有的 Marlin 执行权重。'
                '以往的视觉缓存试跑和四例筛选未计入本轮百例的正式请求。','']
    body = prior.markdown(data)
    body = body.replace('## 正确率、时延和长尾','\n'.join(summary)+'\n## 正确率、时延和长尾',1)
    return data, body


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait',action='store_true')
    args = parser.parse_args()
    if args.wait:
        while not all((RUN/m/'result.json').is_file() for m in ('awq','gptq')) or prior.read(RUN/'status.json')['status']!='complete':
            time.sleep(45)
    data, body = build()
    for suffix,content in [('.json',json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'))),('.md',body)]:
        target = OUT.with_suffix(suffix)
        temporary = target.with_suffix(suffix+'.tmp')
        temporary.write_text(content+'\n', encoding='utf-8')
        temporary.replace(target)
    print(prior.rel(OUT.with_suffix('.md')),flush=True)


if __name__=='__main__':
    main()
