"""CPU-only, same100 comparison of the nine original precision configurations.

Only explicit approved reuse sources and owned chunk/accepted.json receipts
are admitted. Both special expanded-INT8 W4A8 arms are excluded from this table.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from summarize_navigation_quant_20261201 import (ROOT, DEFAULT_RUN, ENGINE,
    read, sha, rel, project_path, close, audit_batch, aggregate_batches)

REUSE = ROOT/'reports/navigation_reuse_audit_20261201.json'
STAGE1 = ROOT/'reports/navigation_w4a8_same100_20261201.json'
REPORT = ROOT/'reports/navigation_precision_newsystem_same100_20261201'
GROUPS = ('fp16','awq_w4a16','awq_w4a8','awq_w4a4','awq_w8a16',
          'gptq_w4a16','gptq_w4a8','gptq_w4a4','gptq_w8a16')
NEW_GROUPS = ('awq_w4a4','awq_w8a16','gptq_w4a4','gptq_w8a16')


def verify_evidence(path, evidence):
    path=project_path(path)
    assert rel(path) in evidence, ('Missing reuse hash',rel(path))
    assert sha(path)==evidence[rel(path)], ('Changed reuse evidence',rel(path))


def precision(group):
    if group=='fp16':
        return 16,16
    suffix=group.split('_')[1]
    weight,activation=suffix[1:].split('a')
    return int(weight),int(activation)


def approve_original_precision(batch, group):
    assert batch['install'] is None, 'Special expanded-INT8 candidate is not an original nine precision arm'
    recipe=batch['recipe']
    assert (recipe['weight_bits'],recipe['activation_bits'])==precision(group)
    assert recipe['method']==group.split('_')[0]
    assert batch['requested_engine'].get('enable_prefix_caching') is False
    manifest=read(project_path(batch['manifest_source']))
    assert manifest.get('token_method','none')=='none'
    assert manifest.get('token_keep_ratio',1.0)==1.0
    assert not (project_path(batch['source']).parent/'service/w4a8_opt_install.json').exists()


def summarize(run, reuse_file=REUSE, stage1_file=STAGE1, allow_partial=False):
    original=read(ROOT/'data/baseline/navigation_repair_20261112/original100.json')
    roster=list(map(str,original['episodes']))
    identity=dict(zip(roster,map(str,original['trajectory_ids'])))
    assert len(roster)==len(set(roster))==100
    reuse=read(reuse_file)
    assert reuse['status']=='passed' and reuse['target_cases']==100
    assert {r['episode_id']:r['trajectory_id'] for r in reuse['roster']}==identity
    evidence=reuse['evidence_files_sha256']
    source_groups={g:[] for g in GROUPS}
    receipts=[]
    for group in ('fp16','awq_w4a16','gptq_w4a16'):
        selected=reuse['selected_groups'][group]
        assert selected['eligible'] and selected['selected']
        assert selected['reusable_episode_ids']==roster and not selected['rerun_episode_ids']
        service=project_path(selected['service']['service'])
        assert not selected['service']['token_compression']
        for name in ('launch.json','effective_inprocess_engine.json'):
            verify_evidence(service/name,evidence)
        for item in selected['batches']:
            result_path=project_path(item['audit_source'])
            verify_evidence(result_path,evidence)
            batch=audit_batch(result_path,'reused_combo100',item['source'],service)
            assert batch['summary']['case_count']==item['case_count']==10
            assert batch['timing_first_actual']==item['timing_first_actual']
            assert batch['timing_end_exclusive']==item['timing_end_exclusive']
            assert batch['manifest_sha256']==item['source_manifest_sha256']
            assert batch['memory_window']['sha256']==item['memory']['sha256']
            for row in batch['requests']:
                verify_evidence(row['timing_source'],evidence)
            for case in batch['cases']:
                verify_evidence(case['steps_source'],evidence)
            approve_original_precision(batch,group)
            source_groups[group].append(batch)
    stage1_report=read(stage1_file)
    if not allow_partial:
        assert stage1_report['status']=='complete', 'Task1 must finish before final task2 report'
    assert stage1_report['roster']==roster
    for algorithm in ('awq','gptq'):
        group=algorithm+'_w4a8'
        source=stage1_report['groups'][algorithm+'_old_w4a8']
        assert source['arm']=='old_w4a8'
        for prior in source['batches']:
            path=project_path(prior['source'])
            assert sha(path)==prior['source_sha256']
            batch=audit_batch(path,'task1_'+prior['origin'])
            approve_original_precision(batch,group)
            source_groups[group].append(batch)
        stats=aggregate_batches(source_groups[group],roster)
        for k in ('case_count','success_count','sr','spl','actual_model_calls','sampled_whole_card_peak_mib'):
            close(stats[k],source[k])
        for k in ('p50','p95'):
            close(stats['http_s'][k],source['http_s'][k])
    for group in NEW_GROUPS:
        for chunk in range(1,6):
            accepted=run/'stage2'/group/f'chunk{chunk:02d}'/'accepted.json'
            if not accepted.exists():
                continue
            receipt=read(accepted)
            result_path=project_path(receipt['result_relative_to_root'])
            assert result_path.is_relative_to(accepted.parent)
            assert sha(result_path)==receipt['sha256']
            batch=audit_batch(result_path,'new_stage2')
            raw=read(result_path)
            assert raw.get('group',raw['session']['group'])==group
            assert batch['summary']['case_count']==20
            approve_original_precision(batch,group)
            source_groups[group].append(batch)
            receipts.append(dict(source=rel(accepted),sha256=sha(accepted),receipt=receipt))
    groups={}
    for group,batches in source_groups.items():
        if batches:
            stats=aggregate_batches(batches,roster)
            assert all(identity[c['episode_id']]==c['trajectory_id'] for c in stats['cases'])
            stats.update(group=group,status='complete' if stats['case_count']==100 else 'in_progress')
        else:
            stats=dict(group=group,status='pending',case_count=0,success_count=0,
                       missing_case_ids=roster,provenance_counts={},cases=[])
        if not allow_partial:
            assert stats['case_count']==100 and not stats['missing_case_ids'], (group,stats['case_count'])
        groups[group]=stats
    fp=groups['fp16']
    for group in ('fp16','awq_w4a16','gptq_w4a16'):
        expected=reuse['selected_groups'][group]['metrics']
        for k in ('case_count','success_count','sr','spl','actual_model_calls','sampled_whole_card_peak_mib'):
            close(groups[group][k],expected[k])
        close(groups[group]['http_s']['p50'],expected['http_seconds']['p50'])
        close(groups[group]['http_s']['p95'],expected['http_seconds']['p95'])
    baseline_cases={c['episode_id']:c for c in fp['cases']}
    comparisons=[]
    for group,stats in groups.items():
        if not stats['case_count']:
            continue
        assert stats['effective_common_engine']==fp['effective_common_engine']
        initial={c['episode_id']:baseline_cases[c['episode_id']]['trajectory']['initial_input_sha256']==c['trajectory']['initial_input_sha256'] for c in stats['cases']}
        assert all(initial.values()), ('Initial navigation inputs differ',group)
        comparison=dict(group=group,baseline='fp16',same_roster=stats['case_count']==100,
            baseline_case_count=100,case_count=stats['case_count'],initial_inputs_equal=initial)
        if comparison['same_roster']:
            comparison.update(sr_delta_percentage_points=100*(stats['sr']-fp['sr']),
                spl_delta=stats['spl']-fp['spl'],
                http_p50_reduction_percent=100*(1-stats['http_s']['p50']/fp['http_s']['p50']),
                http_p95_reduction_percent=100*(1-stats['http_s']['p95']/fp['http_s']['p95']),
                peak_memory_reduction_percent=100*(1-stats['sampled_whole_card_peak_mib']/fp['sampled_whole_card_peak_mib']),
                peak_memory_delta_mib=stats['sampled_whole_card_peak_mib']-fp['sampled_whole_card_peak_mib'],
                language_prefill_p50_reduction_percent=100*(1-stats['phases']['language_prefill_ms']['p50']/fp['phases']['language_prefill_ms']['p50']),
                decode_per_actual_forward_reduction_percent=100*(1-stats['decode_ms_per_actual_forward']/fp['decode_ms_per_actual_forward']),
                fp16_only_success_case_ids=[c['episode_id'] for c in stats['cases'] if baseline_cases[c['episode_id']]['success'] and not c['success']],
                quant_only_success_case_ids=[c['episode_id'] for c in stats['cases'] if c['success'] and not baseline_cases[c['episode_id']]['success']])
        comparisons.append(comparison)
    complete=stage1_report['status']=='complete' and all(g['case_count']==100 for g in groups.values())
    return dict(schema_version=1,status='complete' if complete else 'in_progress',
        generated_utc=datetime.now(timezone.utc).isoformat(),study='统一新系统原九精度同100开发案例公平比较',
        roster=roster,roster_source=rel(ROOT/'data/baseline/navigation_repair_20261112/original100.json'),
        roster_sha256=sha(ROOT/'data/baseline/navigation_repair_20261112/original100.json'),
        reuse_audit=dict(source=rel(reuse_file),sha256=sha(reuse_file),status=reuse['status']),
        task1_binding=dict(source=rel(stage1_file),sha256=sha(stage1_file),status=stage1_report['status'],
            included_groups=['awq_old_w4a8','gptq_old_w4a8'],excluded_special_arms=['awq_candidate','gptq_candidate']),
        effective_engine=ENGINE,groups=groups,comparisons_to_newsystem_fp16=comparisons,
        accepted_receipts=receipts,total_case_evaluations=sum(g['case_count'] for g in groups.values()),
        token_compression=False,vision_dtype='FP16',kv_dtype='FP16',
        statistics=stage1_report['statistics'],
        interpretation=[
            '相对收益全部以本表同新系统FP16为基准；进程内执行、调度间隔和完整Prefill等通用系统提速不能计为量化算法收益。',
            '九组保持既定修复版量化规则。AWQ/GPTQ原W4A8复用第一项已验收原内核结果，最终要求各100条；额外INT8执行缓存专项优化不替代这两行。',
            'FP16/AWQ W4A16/GPTQ W4A16仅复用审计通过的combo无Token压缩参照首10完整chunk；逐案例成员精确等于固定100。未混入另外的同20验证或其余50案例。',
            '所有HTTP分位数重读有效真实请求后计算；失败导航案例与长尾请求全部保留。不同量化组可能产生不同轨迹及工作量，导航汇总差异不等于固定输入内核加速。',
            '每批显存口径一致：evaluator生命周期整卡200ms目标采样，含环境初始化与两次预热，不含服务启动、形状预热、末尾flush；批次/日期及桌面占用差异仍存在。',
            '100条来自既有开发集，各组一次运行，不是独立最终测试集；SR/SPL差异不直接证明普适质量优劣。'])


def title(group):
    return 'FP16' if group=='fp16' else group.replace('_',' ').upper()


def markdown(report):
    lines=['# 统一新系统九种精度方案：同100条导航比较','',
        '状态：'+('九组各100条已完成，合计900次案例评估。' if report['status']=='complete' else
                    '进行中，仅列已验收结果；未完成组不作同100条相对性能结论。'),'',
        '统一使用inprocess、UniExecutor、prefill_interval=2、完整Prefill3072、session4096、batch/TP/DP=1、KV64×64和Decode CUDA Graph。视觉与KV保持FP16；禁用前缀缓存和Token压缩。启动参数可能请求enable_mp_engine=True，本报告核验effective receipt实际为False。','',
        '| 精度方案 | 案例/成功 | SR | SPL | HTTP P50/P95（s） | 整卡峰值MiB | P50/P95降幅 vs FP16 | 峰值降幅 vs FP16 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    comparisons={c['group']:c for c in report['comparisons_to_newsystem_fp16']}
    for group,g in report['groups'].items():
        if not g['case_count']:
            lines.append(f'| {title(group)} | 0/— | — | — | — | — | — | — |')
            continue
        c=comparisons[group]
        speed=f"{c['http_p50_reduction_percent']:+.2f}%/{c['http_p95_reduction_percent']:+.2f}%" if c['same_roster'] else '待100条齐全'
        memory=f"{c['peak_memory_reduction_percent']:+.2f}%" if c['same_roster'] else '—'
        lines.append(f"| {title(group)} | {g['case_count']}/{g['success_count']} | {g['sr']:.1%} | {g['spl']:.4f} | {g['http_s']['p50']:.3f}/{g['http_s']['p95']:.3f} | {g['sampled_whole_card_peak_mib']:.0f} | {speed} | {memory} |")
    lines+=['','降幅=(同新系统FP16−量化组)/同新系统FP16；负值表示更慢或显存更高。','','| 精度方案 | 视觉P50/P95 ms | 语言Prefill P50/P95 ms | 模型Prefill P50/P95 ms | Decode ms/实际前向 | 实际前向/返回Token |',
        '|---|---:|---:|---:|---:|---:|']
    for group,g in report['groups'].items():
        if not g['case_count']:
            continue
        phase=lambda key:f"{g['phases'][key]['p50']:.2f}/{g['phases'][key]['p95']:.2f}"
        lines.append(f"| {title(group)} | {phase('vision_ms')} | {phase('language_prefill_ms')} | {phase('model_prefill_ms')} | {g['decode_ms_per_actual_forward']:.3f} | {g['actual_decode_forwards']}/{g['completion_tokens']} |")
    lines+=['','| 精度方案 | 数据来源及条数 | 真实请求数 | 质量错误 | HTTP P99/最大 s | 各批整卡峰值范围MiB |',
            '|---|---|---:|---:|---:|---:|']
    for group,g in report['groups'].items():
        if not g['case_count']:
            continue
        origins='；'.join(f'{k}={v}' for k,v in g['provenance_counts'].items())
        lines.append(f"| {title(group)} | {origins} | {g['actual_model_calls']} | {g['error_count']} | {g['http_s']['p99']:.3f}/{g['http_s']['maximum']:.3f} | {g['window_peak_range_mib'][0]:.0f}–{g['window_peak_range_mib'][1]:.0f} |")
    if report['status']=='complete':
        eligible=[(name,g) for name,g in report['groups'].items() if name!='fp16']
        fastest_name,fastest=min(eligible,key=lambda item:item[1]['http_s']['p50'])
        lowest_name,lowest=min(eligible,key=lambda item:item[1]['sampled_whole_card_peak_mib'])
        c=comparisons[fastest_name]
        lines+=['',f"本批量化组中，HTTP P50最低的是{title(fastest_name)}（{fastest['http_s']['p50']:.3f}s），相对同新系统FP16降幅{c['http_p50_reduction_percent']:.2f}%，SR差{c['sr_delta_percentage_points']:+.1f}个百分点，SPL差{c['spl_delta']:+.4f}。整卡采样峰值最低的是{title(lowest_name)}（{lowest['sampled_whole_card_peak_mib']:.0f}MiB）。这些是本开发案例与本实现的一次观察。"]
    lines+=['','来源：`reused_combo100`为严格审计通过的11月26–27日无Token压缩参照完整10批；`task1_reused20`/`task1_new80`为第一项原W4A8已完成数据；`new_stage2`为本轮新跑。','',
        '第一项额外INT8执行缓存的两组W4A8仅在专项报告中列出：约3465MiB额外常驻缓存、优化Prefill、Decode沿用原W4A8；没有替代本表原W4A8。','','统计口径：','']
    lines += ['- '+v for v in report['statistics'].values()]
    lines+=['','解释与限制：','']+['- '+v for v in report['interpretation']]
    lines+=['','逐案例失败样本：','']
    for group,g in report['groups'].items():
        if g['case_count']:
            lines.append(f"- {title(group)}：{', '.join(g['failed_case_ids']) or '无'}。")
    lines+=['','机器可读JSON保留九组逐案例结果、全部原始真实请求与阶段计时、每批显存窗口、相对FP16比较、复用审计与第一项报告哈希，以及新批次accepted收据。']
    return '\n'.join(lines)+'\n'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study-root',type=Path,default=DEFAULT_RUN)
    parser.add_argument('--reuse-audit',type=Path,default=REUSE)
    parser.add_argument('--stage1-report',type=Path,default=STAGE1)
    parser.add_argument('--output-prefix',type=Path,default=REPORT)
    parser.add_argument('--allow-partial',action='store_true')
    args=parser.parse_args()
    report=summarize(project_path(args.study_root),project_path(args.reuse_audit),
        project_path(args.stage1_report),args.allow_partial)
    prefix=project_path(args.output_prefix)
    prefix.parent.mkdir(parents=True,exist_ok=True)
    prefix.with_suffix('.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    prefix.with_suffix('.md').write_text(markdown(report),encoding='utf-8')
    print(json.dumps(dict(status=report['status'],output=rel(prefix),
        cases={k:v['case_count'] for k,v in report['groups'].items()}),ensure_ascii=False))


if __name__=='__main__':
    main()
