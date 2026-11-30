"""Compare two dv cases request by request: token ids, text, acceptance, draft counts."""
import json, sys
from pathlib import Path
A, B = Path(sys.argv[1]), Path(sys.argv[2])
def upd(d):
    return [{k: v for k, v in u.items() if k != 'observed_ns'} for u in d['updates']]
def load(c, i):
    return json.loads((c / f'request-{i}.json').read_bytes())
tot = eq = 0
for i in range(8):
    a, b = load(A, i), load(B, i)
    ta, tb = a['token_ids'], b['token_ids']
    shared = next((j for j, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
    tot += len(ta); eq += shared
    ua, ub = upd(a), upd(b)
    first = next((j for j, (x, y) in enumerate(zip(ua, ub)) if x != y), None)
    print(i, a['sample_id'], 'shared', shared, '/', len(ta), 'text_eq', a['text'] == b['text'],
          'acc', round(a['spec']['acceptance_length'], 3), round(b['spec']['acceptance_length'], 3),
          'drafts', a['spec']['num_drafts'], b['spec']['num_drafts'], 'wall', round(a['metrics']['request_wall_s'], 2), round(b['metrics']['request_wall_s'], 2),
          'first_diff_upd', first, 'n_upd', len(ua), len(ub))
print('total shared', eq, '/', tot, 'BITWISE_EQ' if eq == tot else 'DIVERGED')
for c in (A, B):
    s = json.loads((c / 'summary.json').read_bytes())
    print(c.name, 'tps', round(s['throughput_tps'], 2), 'tpot_ms', round(s['mean_tpot_ms'], 2), 'acc_len', round(s['spec']['acceptance_length'], 3), 'drafts', s['spec']['num_drafts'])
