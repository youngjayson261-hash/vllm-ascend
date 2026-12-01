"""Serial performance / dump case runner (v2): baseline (tau=0), tau policies and
full-tree dump runs, on device pair 2,7 or 4,5, with a per-case cohort file."""
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
import traceback


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ids_sha(ids):
    return hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()


def save(p, value):
    with Path(p).open('x', encoding='utf8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def mark(case, event, **fields):
    row = dict(event=event, epoch=time.time(), monotonic=time.monotonic(), **fields)
    with (case / 'stages.jsonl').open('a') as stream:
        stream.write(json.dumps(row) + '\n')
    print(json.dumps(row), flush=True)



def main():
    launch = Path(sys.argv[1]).resolve()
    case, root = launch.parent, launch.parent.parents[1]
    spec = json.loads(launch.read_bytes())
    assert root.name == 'dv-gear-prose-20261130-a1'
    assert spec['devices'] in ('2,7', '4,5')
    assert spec['policy'] in ('baseline','fixed','tau010','tau015','tau020','tau025','tau0001','dump')
    assert spec.get('runner', 'v2') == 'v2'
    assert spec['engine']['tensor_parallel_size'] == 2 and spec['engine']['max_num_seqs'] == 1
    tree = spec['engine']['additional_config']['tree_spec_config']
    assert (tree['budget'], tree['candidate_size']) == (64, 64)
    assert 0 <= tree['tau'] <= 1
    # baseline == upstream behaviour (no tau at all); dump keeps the full tree via the
    # diagnostics hook while tau > 0 still publishes node scores.
    assert (spec['policy'] == 'baseline') == (tree['tau'] == 0)
    assert (spec['policy'] == 'dump') == (0 < tree['tau'] < 1e-6)
    if spec['policy'].startswith('tau'):
        # tau010/tau015/tau020/tau025 are percentages; tau0001 (tau=1e-3) is the
        # link-overhead probe: almost nothing is pruned, so the delta against the
        # baseline isolates the cost of the tau chain (scores, readback, gears).
        scale = 1000 if spec['policy'] == 'tau0001' else 100
        assert abs(tree['tau'] - int(spec['policy'][3:]) / scale) < 1e-9
    assert spec['engine']['compilation_config']['cudagraph_capture_sizes'] == [1,17,33,49,65]
    assert not spec['engine']['enable_prefix_caching'] and not spec['engine']['async_scheduling']
    assert (case/'RUN_ONCE').is_file() and (case/'preclaim-readiness.json').is_file()
    assert spec['output_tokens'] == 128 and spec['requests'] == 8
    assert 'worker_extension_cls' not in spec['engine']
    assert sha(__file__) == sha(root/'diagnostics/run_case_v2.py')
    assert 'diagnostics/run_case_v2.py' in spec['files'] and spec['selection'] in spec['files']
    for rel, digest in spec['files'].items():
        if sha(root/rel) != digest:
            raise ValueError('Pinned helper changed: '+rel)
    source = root/spec['source']
    manifest = json.loads((root/spec['source_manifest']).read_bytes())
    if not manifest or sha(root/spec['source_manifest']) != spec['source_manifest_sha256']:
        raise ValueError('Unexpected frozen source manifest')
    for relative, digest in manifest.items():
        if sha(source/relative) != digest:
            raise ValueError('Frozen P25-B source changed: '+relative)
    env = json.loads((root / 'diagnostics/runtime-environment.json').read_bytes())['environment_overrides']
    for key in ('LD_LIBRARY_PATH','ASCEND_CUSTOM_OPP_PATH','VLLM_ENABLE_V1_MULTIPROCESSING','VLLM_HOST_IP','VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS'):
        if key in env:
            os.environ[key] = env[key]
    paths = [str(root/'diagnostics'), str(source),
             '/workspace/vllm-core-chen-main']
    paths += [p for p in env['PYTHONPATH'].split(':') if 'echo-' not in p and p not in paths]
    os.environ['PYTHONPATH'] = ':'.join(paths)
    sys.path[:0] = paths
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES=spec['devices'], VLLM_USE_V2_MODEL_RUNNER='1',
        VLLM_WORKER_MULTIPROC_METHOD='spawn', TORCH_DEVICE_BACKEND_AUTOLOAD='0', OMP_NUM_THREADS='1',
        LCCL_DETERMINISTIC='1', HCCL_DETERMINISTIC='true', ATB_MATMUL_SHUFFLE_K_ENABLE='0',
        ATB_LLM_LCOC_ENABLE='0', HCCL_BUFFSIZE='1024',
        ECHO_FIXED_SHADOW_DIAGNOSTIC='0',
        VLLM_ASCEND_DISABLE_DFLASH_FA3='1')
    short = Path('/tmp/p25mix10') / hashlib.sha256(str(case).encode()).hexdigest()[:12]
    for key, sub in (('TMPDIR','tmp'),('VLLM_RPC_BASE_PATH','rpc'),('VLLM_CACHE_ROOT','vllm'),
                    ('TRITON_CACHE_DIR','triton'),('TORCHINDUCTOR_CACHE_DIR','inductor'),('XDG_CACHE_HOME','cache')):
        folder = short/sub
        folder.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(folder)
    os.environ['TMP'] = os.environ['TEMP'] = os.environ['TMPDIR']
    for library, target in (
        ('vllm_ascend_C.cpython-312-aarch64-linux-gnu.so','vllm_ascend_C.cpython-312-aarch64-linux-gnu.so'),
        ('libvllm_ascend_kernels.so','libvllm_ascend_kernels.so'),
        ('libengram_hixl.so','libengram_hixl.so'),
        ('_cann_ops_custom/vendors/custom_transformer','_cann_ops_custom/vendors/custom_transformer')):
        dest = '/vllm-workspace/vllm-ascend/vllm_ascend/'+target
        link = source/'vllm_ascend'/library
        if not link.exists() and not link.is_symlink():
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(dest)
        assert link.is_symlink() and str(link.resolve()) == dest
    from weight_provenance import verify
    mark(case, 'weight_check_start')
    assert sha(root/'weight-manifest.json') == spec['weight_manifest_sha256']
    weights = verify(root/'weight-manifest.json', mode='metadata')
    assert weights['status'] == 'passed' and not weights['historical_contents_attested']
    for role, model in [('target',spec['engine']['model']),('draft',spec['engine']['speculative_config']['model'])]:
        assert Path(weights['models'][role]['resolved_root']).resolve() == Path(model).resolve()
    save(case/'weight-check.json', weights)

    frozen = Path('/workspace/frozen30-qwen38-20261118')
    sys.path.insert(0, str(frozen/'tools-v002'))
    import frozen_dataset_v002 as dataset
    from native_delivery import measure_request
    from profile_helpers import collect_engine_metrics, subtract_engine_metrics, compute_spec_decode_metrics
    cohort = json.loads((root/spec.get('selection', 'selection.json')).read_bytes())
    assert cohort.get('dataset_dir') and len(cohort['sequence']) == spec['requests']
    folder = frozen/cohort['dataset_dir']
    assert sha(folder/'manifest.json') == cohort['manifest_sha256']
    tokenizer = dataset.load_tokenizer(Path(spec['engine']['model']))
    proof = dataset.verify(folder, tokenizer)
    rows = {row['sample_id']: row for row, _ in dataset.frozen_requests(folder, tokenizer)}
    selected = [rows[x['sample_id']] for x in cohort['sequence']]
    for row, expected in zip(selected, cohort['sequence']):
        assert row['type'] == expected['type'] and len(row['input_ids']) == 4096
        assert ids_sha(row['input_ids']) == expected['input_ids_sha256']
        assert hashlib.sha256(row['prompt'].encode()).hexdigest() == expected['prompt_sha256']
    save(case/'dataset-preflight.json', dict(passed=True, dataset=proof, selected=cohort['sequence'], regenerated=False))
    from vllm import LLM, SamplingParams
    mark(case,'model_initializing',source=spec['source'],policy=spec['policy'])
    llm = LLM(**spec['engine'])
    mark(case,'model_ready')
    params = SamplingParams(temperature=0., seed=42, min_tokens=0, max_tokens=128, ignore_eos=True)

    def run_one(row, request_id):
        result = measure_request(llm.llm_engine,row['input_ids'],params,request_id)
        if result['output_tokens'] != 128 or result['finish_reason'] != 'length':
            raise ValueError('Expected 128 output tokens with length completion')
        if any(u['num_cached_tokens'] not in (None,0) for u in result['updates']):
            raise ValueError('Prefix cache unexpectedly affected this request')
        result.update(sample_id=row['sample_id'],type=row['type'],input_tokens=4096,
                      input_ids_sha256=row['input_ids_sha256'],prompt_sha256=row['prompt_sha256'])
        return result

    profile_warmup = bool(spec.get('profile_warmup'))
    if profile_warmup:
        (case/'torch-profiler').mkdir(exist_ok=True)
        llm.start_profile()
        try:
            warmup = run_one(rows[cohort['warmup_sample']],'warmup-excluded')
        finally:
            llm.stop_profile()
    else:
        warmup = run_one(rows[cohort['warmup_sample']],'warmup-excluded')
    save(case/'warmup.json',warmup)
    before = collect_engine_metrics(llm.get_metrics(),15)
    previous = before
    measured = []
    for i,row in enumerate(selected):
        result = run_one(row,f'measured-{i}')
        current = collect_engine_metrics(llm.get_metrics(),15)
        delta = subtract_engine_metrics(current,previous)
        result['engine_metrics_delta'] = delta
        result['spec'] = compute_spec_decode_metrics(delta,15,True)
        save(case/f'request-{i}.json',result)
        measured.append(result)
        previous = current
        mark(case,'request_finished',index=i,sample_id=row['sample_id'],tokens=128,metrics=result['metrics'])
    total_delta = subtract_engine_metrics(previous,before)
    save(case/'metrics-before.json',before)
    save(case/'metrics-after.json',previous)
    save(case/'metrics-delta.json',total_delta)
    wall = sum(x['metrics']['request_wall_s'] for x in measured)
    decode = sum((x['last_token_delivery_ns']-x['first_token_delivery_ns'])/1e9 for x in measured)
    save(case/'summary.json',dict(policy=spec['policy'],repeat=spec['repeat'],measured_requests=8,devices=spec['devices'],
        tau=tree['tau'],selection=spec.get('selection','selection.json'),dump=bool(os.environ.get('DV_DUMP')),
        output_tokens=1024,throughput_tps=1024/wall,decode_delivery_tps=1016/decode,
        mean_ttft_ms=1000*statistics.mean(x['metrics']['ttft_token_delivery_s'] for x in measured),
        mean_tpot_ms=1000*statistics.mean(x['metrics']['tpot_delivery_s'] for x in measured),
        spec=compute_spec_decode_metrics(total_delta,15,True),
        timings='native in-engine host delivery, frozen token IDs, one live request at a time',
        measured_sample_ids=[x['sample_id'] for x in measured],profiler=profile_warmup,worker_instrumentation=False))
    mark(case,'completed')


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        save(Path(sys.argv[1]).resolve().parent/'error.json',dict(type=type(error).__name__,message=str(error),traceback=traceback.format_exc()))
        raise
