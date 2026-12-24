#!/usr/bin/env python3
"""
page_server + bt8 页面功能的接口测试

对照 docs/specs/bt8-page-totallink.md 第 10.1 节：
- 路由：/ 302 到 /bt8；/bt8 与 /bt8/ 返回页面；/api/bt8/calc 契约；未知路径 404
- URL 契约：loginID + MFGNUM/MFBLIN/YARNGRP 就够；Para 与 {"PLANJSON": ""} 由页面生成
- 只读：页面里带只读开关（state.platform），平台模式下加 readonly 并隐藏增删
- 确认：rowData 空值键被填入 JSON、para 进入 par.dm.Para、dmNum/scriptType 来自配置
- 判定：isSuccess 字符串 true 判成功；false + InvalidLinkToken 判失败；action=prevent 判失败
- 安全：外站 Origin 403；缺 loginID 400
- 配置：settings.json 缺失时计算可用、确认被禁用

运行：
    python -m unittest test_bt8_page -v
依赖：numpy、scipy；装了 node 时额外做一条 readUrlContext 的逻辑验证，没有则跳过
"""
import contextlib
import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for path in (ROOT, HERE):
    if path not in sys.path:
        sys.path.insert(0, path)

import page_server  # noqa: E402

bt8_page = page_server.FEATURES['bt8']

FEATURE_CONF = {
    'api': '/api/DataModel/linkDMGridRowSubmit',
    'dmCode': 'TMESMFGPLN10X727X',
    'dmNum': 801,
    'scriptType': 4,
    'input': {
        'api': '/api/DataModel/linkDMDatasetResult',
        'dmCode': 'TMESMFGPLN10X727X',
        'dmNum': 700,
    },
    'history': {
        'input': {
            'api': '/api/DataModel/linkDMDatasetResult',
            'dmCode': 'TMESMFGPLN10X727X',
            'dmNum': 701,
        },
    },
    'pre': {
        'input': {
            'api': '/api/DataModel/linkDMDatasetResult',
            'dmCode': 'TMESMFGPLN10X',
            'dmNum': 727,
        },
        'save': {
            'api': '/api/DataModel/linkDMGridRowSubmit',
            'dmCode': 'TMESMFGPLN10X',
            'dmNum': 727,
            'scriptType': 4,
        },
    },
}


# 把页面里的 readUrlContext 抽出来在 node 里跑，验证 URL 契约时不需要浏览器。
# 页面脚本用到的 parseParamJSON 只服务于旧链接分支，这里给一个 JSON.parse 兜底。
READ_URL_CONTEXT_JS = r"""
const fs = require('fs');
const html = fs.readFileSync(process.argv[1], 'utf8');
function extract(name){
  const start = html.indexOf('function ' + name + '(');
  if (start < 0) throw new Error('function not found: ' + name);
  let depth = 0;
  for (let i = html.indexOf('{', start); i < html.length; i++) {
    if (html[i] === '{') depth++;
    else if (html[i] === '}' && --depth === 0) return html.slice(start, i + 1);
  }
  throw new Error('unbalanced braces: ' + name);
}
const ctx = new Function('location', 'parseParamJSON', 'b64decode',
  extract('readUrlContext') + '\nreturn readUrlContext();')(
    {search: process.argv[2] || ''},
    s => { try { return JSON.parse(s); } catch (_) { return null; } },
    s => s);
process.stdout.write(JSON.stringify(ctx));
"""


# 抽出页面里方案合并与落位回填的纯逻辑，在 node 里按场景跑（规格 5.5、5.6）。
PLAN_LOGIC_JS = r"""
const fs = require('fs');
const html = fs.readFileSync(process.argv[1], 'utf8');
function extract(name){
  const start = html.indexOf('function ' + name + '(');
  if (start < 0) throw new Error('function not found: ' + name);
  let depth = 0;
  for (let i = html.indexOf('{', start); i < html.length; i++) {
    if (html[i] === '{') depth++;
    else if (html[i] === '}' && --depth === 0) return html.slice(start, i + 1);
  }
  throw new Error('unbalanced braces: ' + name);
}
const BUCKETS = ['A','B','C','D','E','F','G','H'];
const fmt2 = v => Number(v).toFixed(2);
const state = {rows: [], backfill: null};
let renders = 0;
const api = new Function('BUCKETS', 'fmt2', 'state', 'renderRows',
  ['planKey', 'mergeResults', 'backfillPositions', 'fixedBucketCount'].map(extract).join('\n') +
  '\nreturn {planKey, mergeResults, backfillPositions, fixedBucketCount};')(
    BUCKETS, fmt2, state, () => { renders++; });
const plan = (colors, x, tag) => ({
  X1: x[0], X2: x[1], X3: x[2], tag,
  assign: colors.map((c, i) => ({bucket: BUCKETS[i], color: c}))
});
const A = [20, 112, 120, 150, 99999, 20, 112, 120];
const B = [112, 20, 120, 150, 99999, 20, 112, 120];
const kept = [plan(A, [1.97, 1.29, 2.11], 'locked-A'), plan(B, [2, 2, 2], 'locked-B')];
const fresh = [
  plan(A, [1.97, 1.29, 2.11], 'dup-of-locked'),
  plan(A, [1.98, 1.29, 2.11], 'new-1'),
  plan(B, [1.5, 1.5, 1.5], 'new-2'),
  plan(B, [1.5, 1.5, 1.5], 'dup-of-new-2'),
];
const merged = api.mergeResults(kept, fresh).map(r => r.tag);

state.rows = [
  {uid: 1, MFMLIN: 20, POSITION: new Set(['H'])},
  {uid: 2, MFMLIN: 112, POSITION: new Set(['B', 'G'])},
  {uid: 3, MFMLIN: 120, POSITION: new Set()},
  {uid: 4, MFMLIN: 150, POSITION: new Set()},
  {uid: 5, MFMLIN: 99999, POSITION: new Set()},
  {uid: 6, MFMLIN: 7, POSITION: new Set(['A'])},
];
api.backfillPositions(plan(A, [1.97, 1.29, 2.11]));
const positions = Object.fromEntries(state.rows.map(r => [r.MFMLIN, [...r.POSITION].sort().join('')]));
const highlighted = state.backfill ? [...state.backfill.keys()] : [];
const fixed = api.fixedBucketCount();
process.stdout.write(JSON.stringify({merged, positions, highlighted, fixed, renders}));
"""


# 抽出页面里 701 恢复的纯逻辑（规格 5.4）：选行、行号映射、X 校验、CUMVAR 差异阈值。
# 行号列按 BROSDEV 实测：MFMLINA–MFMLINH；RESFLG 是 DataSet 序列化的布尔。
HISTORY_LOGIC_JS = r"""
const fs = require('fs');
const html = fs.readFileSync(process.argv[1], 'utf8');
function extract(name){
  const start = html.indexOf('function ' + name + '(');
  if (start < 0) throw new Error('function not found: ' + name);
  let depth = 0;
  for (let i = html.indexOf('{', start); i < html.length; i++) {
    if (html[i] === '{') depth++;
    else if (html[i] === '}' && --depth === 0) return html.slice(start, i + 1);
  }
  throw new Error('unbalanced braces: ' + name);
}
const names = ['isHistoryConfirmed', 'isHistoryLocked', 'pickConfirmedHistory',
               'pickLockedHistory', 'mapHistoryLines',
               'historyX', 'historyTargetChanged', 'historyTimeText', 'wireResult'];
const num = v => { const n = Number(v); return Number.isFinite(n) ? n : 0; };
const api = new Function('num', names.map(extract).join('\n') +
  '\nreturn {' + names.join(',') + '};')(num);
const lines = (arr) => Object.fromEntries([...'ABCDEFGH'].map((b, i) => ['MFMLIN' + b, arr[i]]));
const row = (resnum, flg, arr, extra) => Object.assign(
  {RESNUM: resnum, RESFLG: flg, X1: 1.99, X2: 2.74, X3: 1.83, CUMVAR: 0.0271,
   CREUSR: 'RANDY', CRETIM: '2026-11-27T19:56:25.66'}, lines(arr), extra || {});
const L = [20, 150, 20, 112, 20, 99999, 112, 120];
const data = [{MFMLIN: 20}, {MFMLIN: 112}, {MFMLIN: 120}, {MFMLIN: 150}, {MFMLIN: '99999'}];
const pick = rows => { const r = api.pickConfirmedHistory(rows); return r ? r.RESNUM : null; };
const lockPick = (rows, confirmed) => api.pickLockedHistory(rows, confirmed).map(r => r.RESNUM);
const confirmedLocked = row(2, true, L, {LOCKFLG: true});
const wirePlan = {X1: 2, X2: 2, X3: 2, btstot: 25, assign: [], colors: []};
const wireAt = (i, rank, locked) => api.wireResult(Object.assign({}, wirePlan, {_locked: locked}), i, rank);
const out = {
  pickBool: pick([row(1, false, L), row(2, true, L), row(3, false, L)]),
  pickMax: pick([row(2, true, L), row(5, 1, L), row(4, '1', L), row(9, 0, L)]),
  pickText: pick([row(3, 'true', L), row(1, 'True', L)]),
  pickNone: pick([row(1, false, L), row(2, 0, L), row(3, null, L)]),
  pickEmpty: pick(null),
  // 锁定行按 RESNUM 升序；确认行本身不重复返回；NULL/0/false 视为未锁定
  lockPick: lockPick([row(6, false, L, {LOCKFLG: true}), row(4, false, L, {LOCKFLG: 1}),
                      row(3, false, L, {LOCKFLG: 'true'}), row(5, false, L, {LOCKFLG: null}),
                      confirmedLocked], confirmedLocked),
  lockPickNoConfirmed: lockPick([row(6, false, L, {LOCKFLG: true}), confirmedLocked], null),
  lockPickNone: lockPick([row(1, false, L, {LOCKFLG: false}), row(2, false, L, {LOCKFLG: 0}),
                          row(3, false, L)], null),
  // 确认的 rank 强制 locked，手动锁定也保留
  wireLocked: [wireAt(0, 1, false).locked, wireAt(1, 1, false).locked, wireAt(2, 1, true).locked],
  wireRank: wireAt(2, 1, false).rank,
  wireTotal: wireAt(2, 1, false).btstot,
  mapOk: api.mapHistoryLines(row(1, true, L), data),
  mapText: api.mapHistoryLines(row(1, true, L.map(String)), data),
  mapNull: api.mapHistoryLines(row(1, true, [20, null, 20, 112, '', 99999, 112, 120]), data),
  mapGone: api.mapHistoryLines(row(1, true, [20, 150, 20, 112, 20, 7, 112, 120]), data),
  mapOld: api.mapHistoryLines({RESNUM: 1, RESFLG: true, X1: 2, X2: 2, X3: 2}, data),
  xOk: api.historyX(row(1, true, L)),
  xBad: [api.historyX(row(1, true, L, {X2: null})), api.historyX(row(1, true, L, {X3: 0})),
         api.historyX(row(1, true, L, {X1: 'abc'}))],
  same: api.historyTargetChanged(0.0271, 2.7132),
  edge: api.historyTargetChanged(0.0271, 2.72),
  over: api.historyTargetChanged(0.0271, 2.7232),
  far: api.historyTargetChanged(0.0271, 15.9666),
  noCumvar: [api.historyTargetChanged(null, 3), api.historyTargetChanged('', 3)],
  time: api.historyTimeText('2026-11-27T19:56:25.66'),
  timeOther: api.historyTimeText('27/11/2026'),
};
process.stdout.write(JSON.stringify(out));
"""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class UpstreamStub(BaseHTTPRequestHandler):
    """假的 TotalLINK：记录收到的提交，按 reply 返回。"""

    protocol_version = 'HTTP/1.1'
    received = []
    fail_next_input = False
    reply = (200, {'isSuccess': 'true', 'message': '', 'action': '',
                   'data': 1, 'dataType': 'Int32'})
    dataset_reply = (200, {
        'isSuccess': 'true', 'dataType': 'DataSet',
        'data': {'Table': [
            {'MFMLIN': 10, 'MFMDES': 'W白棉 VG065M ', 'MFMSHO': 'W白棉',
             'MATRATCALC': 33.0, 'PRIORITY': 0, 'POSITION': ''},
            {'MFMLIN': 20, 'MFMDES': 'TBWP混摊 VE001M-001 ', 'MFMSHO': 'TBWP混摊',
             'MATRATCALC': 15.5, 'PRIORITY': 0, 'POSITION': ''},
        ]},
        'message': 'Data Result from Data Model', 'action': ''})

    def do_POST(self):
        length = int(self.headers.get('Content-Length', '0'))
        body = self.rfile.read(length)
        type(self).received.append({
            'path': self.path,
            'content_type': self.headers.get('Content-Type', ''),
            'event': self.headers.get('X-Bt8-Event', ''),
            'body': body,
        })
        if type(self).fail_next_input and 'linkDMDatasetResult' in self.path:
            # 模拟 TLS/连接被对端中断：不回任何内容就关闭连接
            type(self).fail_next_input = False
            self.close_connection = True
            return
        if 'linkDMDatasetResult' in self.path:
            code, payload = type(self).dataset_reply
        else:
            code, payload = type(self).reply
        raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, fmt, *args):
        pass


def closed_port():
    """开一个临时端口再关掉，得到一个多半没人监听的本地端口。"""
    sock = socket.socket()
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


class PageServerTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.servers = []

        cls.upstream = ThreadingHTTPServer(('127.0.0.1', 0), UpstreamStub)
        host, port = cls.upstream.server_address[:2]
        cls.upstream_url = f'http://{host}:{port}'
        cls.upstream_thread = threading.Thread(target=cls.upstream.serve_forever, daemon=True)
        cls.upstream_thread.start()

        _, cls.base = cls.start_server(cls.settings(cls.upstream_url))

    @classmethod
    def tearDownClass(cls):
        for server, thread in cls.servers:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
        cls.upstream.shutdown()
        cls.upstream.server_close()
        cls.upstream_thread.join(timeout=5)

    @classmethod
    def settings(cls, base_url):
        return {
            'totallink': {'base_url': base_url, 'timeout': 5},
            'features': {'bt8': dict(FEATURE_CONF)},
        }

    @classmethod
    def start_server(cls, settings):
        # 单测不需要真的开 16 个进程；默认按单进程跑，进程池行为另行实测。
        settings = dict(settings)
        server_conf = dict(settings.get('server') or {})
        server_conf.setdefault('workers', 1)
        settings['server'] = server_conf
        server = page_server.make_server('127.0.0.1', 0, settings=settings)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        cls.servers.append((server, thread))
        return server, 'http://%s:%d' % server.server_address[:2]

    def setUp(self):
        UpstreamStub.received.clear()
        UpstreamStub.reply = (200, {'isSuccess': 'true', 'message': '', 'action': '',
                                    'data': 1, 'dataType': 'Int32'})

    # ---------- 请求工具 ----------

    def request(self, path, method='GET', body=None, headers=None, base=None, follow=True):
        data = None
        if body is not None:
            data = body if isinstance(body, bytes) else json.dumps(body).encode('utf-8')
        req = urllib.request.Request((base or self.base) + path, data=data,
                                     method=method, headers=headers or {})
        handlers = [] if follow else [_NoRedirect]
        opener = urllib.request.build_opener(*handlers)
        try:
            with opener.open(req, timeout=30) as resp:
                return resp.status, resp.headers, resp.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.headers, exc.read()

    def page(self, base=None):
        status, headers, body = self.request('/bt8', base=base)
        self.assertEqual(status, 200)
        self.assertIn('text/html', headers.get('Content-Type', ''))
        return body.decode('utf-8')

    def confirm_request(self, **overrides):
        body = {
            'loginID': 'token-42',
            'para': ['p1', 'p2'],
            'rowData': {'PLANJSON': '', 'PLANID': 'A-1'},
            'payload': {'isSuccess': 1, 'confirmedRank': 2,
                        'results': [{'rank': 1}, {'rank': 2}]},
        }
        body.update(overrides)
        return body

    def post_confirm(self, body, origin=None, base=None):
        headers = {'Content-Type': 'application/json'}
        if origin:
            headers['Origin'] = origin
        status, _, raw = self.request('/api/bt8/confirm', 'POST', body, headers, base=base)
        return status, json.loads(raw.decode('utf-8'))

    def post_input(self, body, base=None):
        status, _, raw = self.request('/api/bt8/input', 'POST', body,
                                      {'Content-Type': 'application/json'}, base=base)
        return status, json.loads(raw.decode('utf-8'))

    def post_calc(self, payload, base=None):
        status, _, raw = self.request('/api/bt8/calc', 'POST', payload,
                                      {'Content-Type': 'application/json'}, base=base)
        return status, json.loads(raw.decode('utf-8'))

    def pre_request(self, **overrides):
        body = {
            'loginID': 'token-42',
            'MFGNUM': 'SFAG260300002',
            'MFBLIN': '10',
            'YARNGRP': '',
        }
        body.update(overrides)
        return body

    def pre_rows(self):
        return [
            {'MFMLIN': 10, 'MATRATHY': 33.0, 'TDGS': 2},
            {'MFMLIN': 20, 'MATRATHY': 15.5, 'TDGS': 0},
        ]

    def post_preinput(self, body, base=None, origin=None):
        headers = {'Content-Type': 'application/json'}
        if origin:
            headers['Origin'] = origin
        status, _, raw = self.request('/api/bt8/preinput', 'POST', body, headers, base=base)
        return status, json.loads(raw.decode('utf-8'))

    def post_history(self, body, base=None, origin=None):
        headers = {'Content-Type': 'application/json'}
        if origin:
            headers['Origin'] = origin
        status, _, raw = self.request('/api/bt8/history', 'POST', body, headers, base=base)
        return status, json.loads(raw.decode('utf-8'))

    def post_presave(self, body, base=None, origin=None):
        headers = {'Content-Type': 'application/json'}
        if origin:
            headers['Origin'] = origin
        status, _, raw = self.request('/api/bt8/presave', 'POST', body, headers, base=base)
        return status, json.loads(raw.decode('utf-8'))

    # ---------- 路由 ----------

    def test_root_redirects_to_bt8(self):
        status, headers, _ = self.request('/', follow=False)
        self.assertEqual(status, 302)
        self.assertEqual(headers.get('Location'), '/bt8')

    def test_feature_page_served(self):
        page = self.page()
        self.assertIn('牵伸配色计算', page)
        self.assertIn('/api/bt8/calc', page)
        self.assertIn('/api/bt8/confirm', page)
        self.assertIn('readUrlContext', page)

    def test_feature_page_trailing_slash(self):
        status, _, body = self.request('/bt8/')
        self.assertEqual(status, 200)
        self.assertIn('牵伸配色计算', body.decode('utf-8'))

    def test_sample_payload(self):
        status, _, raw = self.request('/api/bt8/sample')
        self.assertEqual(status, 200)
        data = json.loads(raw.decode('utf-8'))
        self.assertIsInstance(data.get('data'), list)
        self.assertTrue(data['data'])

    def test_unknown_path_is_json_404(self):
        for path in ('/nope', '/api/nope/calc', '/api/bt8/nope'):
            status, _, raw = self.request(path)
            self.assertEqual(status, 404, path)
            self.assertEqual(json.loads(raw.decode('utf-8')),
                             {'isSuccess': 0, 'message': '页面不存在'})

    # ---------- 只读 ----------

    def test_page_has_readonly_switch(self):
        page = self.page()
        # 带 data 打开时行号/简称/色比加 readonly（不是 disabled），并隐藏增删
        self.assertIn("state.platform ? ' readonly' : ''", page)
        self.assertIn('refs.addColor.hidden = state.platform;', page)
        self.assertIn("const del = state.platform ? '' :", page)

    # ---------- 显示（issue #8，规格 §5.1、§6） ----------

    def test_page_numbers_use_two_decimals(self):
        """页面数值统一两位小数；计时「已用 x.x 秒」保持一位。"""
        page = self.page()
        self.assertIn("const fmt2 = v => num(v).toFixed(2);", page)
        self.assertIn("const fmtErr = v => num(v).toFixed(2);", page)
        self.assertIn(
            "const fmtD = v => { const n = Number(v); return Number.isFinite(n) ? n.toFixed(2) : '—'; };",
            page)
        # 旧的 4/6 位精度分支已移除，只改显示、不动 JSON
        self.assertNotIn('toFixed(4)', page)
        self.assertNotIn('toFixed(6)', page)
        # 唯一例外：计时保留一位
        self.assertIn('s.toFixed(1)', page)
        self.assertIn('state.elapsed.toFixed(1)', page)

    def test_color_table_header_appears_once(self):
        """行号/简称/色比/优先只在顶部表头出现，行内不再重复标签；「固定桶位」不写标签。"""
        page = self.page()
        head = page[page.index('<div class="rows-head"'):page.index('<div class="rows" id="rows">')]
        for key in ('rowLine', 'rowShort', 'rowRatio', 'rowPriority'):
            self.assertIn(f'data-i18n="{key}"', head)
        self.assertIn('<div class="rows-head-main">', head)
        # A–H chip 自明，表头不再写「固定桶位」
        self.assertNotIn('rowPosition', head)
        self.assertNotIn('rows-head-chips', page)
        # 行内只放控件与 chip：没有可见标签；「固定桶位」只作为 chip 组的读屏 aria-label
        row = page[page.index('function rowHTML'):page.index('function renderRows')]
        self.assertNotIn('data-i18n', row)
        for key in ('rowLine', 'rowShort', 'rowRatio', 'rowPriority'):
            self.assertNotIn(f"t('{key}')", row)
        self.assertIn('''aria-label="${esc(t('rowPosition'))}"''', row)
        self.assertEqual(row.count("t('rowPosition')"), 1)
        # 375px 下不换行、不出横向滚动条：表头单行省略而不是撑宽
        css = page[page.index('.rows-head{'):page.index('.color-row{')]
        self.assertIn('white-space:nowrap', css)
        self.assertIn('text-overflow:ellipsis', css)

    def test_plan_head_shows_three_drafts(self):
        """方案详情头部固定显示 X1/X2/X3，详情里的总牵伸 D 在环中心显示。"""
        page = self.page()
        start = page.index('function renderDetail')
        detail = page[start:page.index('/* ---------- 方案确认', start)]
        self.assertIn('<span class="plan-drafts"', detail)
        self.assertIn("['X1', 'X2', 'X3']", detail)
        self.assertIn('${k} ${fmt2(r[k])}', detail)
        self.assertIn("join(' · ')", detail)
        # 总牵伸 D 只在 ringSVG 中心出现
        self.assertNotIn('total_feed_speed_D', detail)

    def test_ring_text_hierarchy(self):
        """环上简称最大最粗，色比次之，桶位字母最小且降低不透明度。"""
        page = self.page()
        css = page[page.index('.ring-letter{'):page.index('.ring-d{')]
        sizes = {k: float(v) for k, v in re.findall(
            r'\.ring-(letter|name|speed)\{[^}]*font-size:(\d+(?:\.\d+)?)px', css)}
        self.assertLess(sizes['letter'], sizes['speed'])
        self.assertLess(sizes['speed'], sizes['name'])
        self.assertIn('font-weight:700', css)
        self.assertIn('opacity:.5', css)
        # 三行文本的 y 偏移随字号一起调整，避免溢出扇区
        self.assertIn('y="${(y - 12).toFixed(1)}"', page)
        self.assertIn('y="${(y + 1).toFixed(1)}"', page)
        self.assertIn('y="${(y + 12).toFixed(1)}"', page)

    def test_minimal_url_is_the_only_contract(self):
        """三个业务参数就够：Para 与 rowData 由页面生成，旧参数不再读取。"""
        page = self.page()
        body = page[page.index('function readUrlContext'):page.index('function setRunmeta')]
        self.assertIn("const namedKeys = ['MFGNUM', 'MFBLIN', 'YARNGRP'];", body)
        # YARNGRP 允许为空，三个参数只要键都出现就算有效
        self.assertIn('namedKeys.every(k => q.has(k))', body)
        self.assertIn('ctx.inputParams = namedPara;', body)
        self.assertIn('ctx.para = namedPara;', body)
        self.assertIn("ctx.rowData = {PLANJSON: ''};", body)
        # 三个业务参数齐全时先返回，旧参数（data/para/rowData）不再读取
        self.assertLess(body.index('if (hasNamed) {'), body.index("q.get('data')"))

    def test_init_fetches_model_700_for_minimal_url(self):
        """有任务单参数就取 700（不再要求 data），取到后进入平台模式。"""
        page = self.page()
        init = page[page.index('(function init(){'):]
        self.assertIn('if (state.ctx.inputParams) {\n    loadRemoteInput();', init)
        self.assertLess(init.index('if (state.ctx.inputParams) {'),
                        init.index('if (state.ctx.dataValid) {'))
        self.assertIn('state.platform = state.ctx.paraValid && state.ctx.rowDataValid;', page)

    def test_minimal_url_open_does_not_run_calc(self):
        """最小 URL 打开只读输入并渲染，不触发计算：搜索由用户点「开始计算」发起。"""
        page = self.page()
        start = page.index('(function init(){')
        init = page[start:page.index('</script>', start)]
        # init 里只取 700，不调用 run()
        self.assertIn('if (state.ctx.inputParams) {\n    loadRemoteInput();', init)
        self.assertNotIn('run();', init)
        # 自动计算分支（autoRun 形参 / if (autoRun) 块 / data 传入后自动算）已删除
        self.assertNotIn('autoRun', page)
        self.assertNotIn('if (state.platform) run();', page)
        body = page[page.index('async function loadRemoteInput'):
                    page.index('/* ===================== 语言切换')]
        self.assertNotIn('run();', body)
        # 保留：取数失败的重试入口
        self.assertIn("setRunmeta('runmetaInputFailed');", body)
        self.assertIn('showFormError([err.i18n || {key: \'inputFailed\'', body)

    def test_confirm_body_uses_page_generated_params(self):
        """回传的 para/rowData 取页面生成的上下文，不读 URL 里的旧参数。"""
        page = self.page()
        body = page[page.index('function confirmBody'):page.index('function renderConfirmControl')]
        self.assertIn('para: state.ctx.para,', body)
        self.assertIn('rowData: state.ctx.rowData,', body)

    def read_url_context(self, search):
        """抽出页面里的 readUrlContext，在 node 里跑一遍，不需要浏览器。"""
        out = subprocess.run(
            [shutil.which('node'), '-e', READ_URL_CONTEXT_JS,
             bt8_page.PAGE_FILE, search],
            capture_output=True, text=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout)

    @unittest.skipUnless(shutil.which('node'), '需要 node 才能抽出页面脚本做逻辑验证')
    def test_minimal_url_context_logic(self):
        """最小 URL 只带登录凭据与三个业务参数：直接得到平台模式所需的 Para/rowData。"""
        ctx = self.read_url_context(
            '?loginID=tok&MFGNUM=SFAA250700009&MFBLIN=120&YARNGRP=&lan=zh')
        self.assertEqual(ctx['inputParams'], ['SFAA250700009', '120', ''])
        self.assertEqual(ctx['para'], ['SFAA250700009', '120', ''])
        self.assertEqual(ctx['rowData'], {'PLANJSON': ''})
        self.assertTrue(ctx['paraValid'])
        self.assertTrue(ctx['rowDataValid'])
        self.assertFalse(ctx['dataValid'])   # 最小 URL 不带 data
        self.assertEqual(ctx['errors'], [])

    @unittest.skipUnless(shutil.which('node'), '需要 node 才能抽出页面脚本做逻辑验证')
    def test_legacy_url_params_ignored_when_task_params_present(self):
        """旧参数不报错，但带三个业务参数时一律忽略，可回传参数以业务参数为准。"""
        ctx = self.read_url_context(
            '?loginID=tok&MFGNUM=1&MFBLIN=2&YARNGRP=&para=%5B%22x%22%5D'
            '&rowData=%7B%22OTHER%22%3A%22%22%7D&data=%5B%5D')
        self.assertEqual(ctx['para'], ['1', '2', ''])
        self.assertEqual(ctx['rowData'], {'PLANJSON': ''})
        self.assertEqual(ctx['errors'], [])

    @unittest.skipUnless(shutil.which('node'), '需要 node 才能抽出页面脚本做逻辑验证')
    def test_yarn_grp_key_must_exist(self):
        """YARNGRP 值可为空，但键必须存在；缺键退回本地调试模式且不报错。"""
        ctx = self.read_url_context('?loginID=tok&MFGNUM=SFAA250700009&MFBLIN=120')
        self.assertIsNone(ctx['inputParams'])
        self.assertFalse(ctx['paraValid'])
        self.assertEqual(ctx['errors'], [])

    @unittest.skipUnless(shutil.which('node'), '需要 node 才能抽出页面脚本做逻辑验证')
    def test_legacy_url_still_opens(self):
        """旧链接（data+para+rowData）仍能解析、不报错，只是不再文档化。"""
        ctx = self.read_url_context(
            '?loginID=tok&data=%5B%7B%22MFMLIN%22%3A10%7D%5D'
            '&para=%5B%22p1%22%5D&rowData=%7B%22PLANJSON%22%3A%22%22%7D')
        self.assertTrue(ctx['dataValid'])
        self.assertEqual(ctx['data'], {'data': [{'MFMLIN': 10}]})
        self.assertEqual(ctx['para'], ['p1'])
        self.assertTrue(ctx['paraValid'])
        self.assertEqual(ctx['errors'], [])

    def test_page_offers_input_retry(self):
        """输入取不到时给重试入口，不退回本地计算。"""
        page = self.page()
        self.assertIn('重新读取任务单', page)
        self.assertIn('retry.addEventListener', page)

    def test_page_reports_confirm_available(self):
        self.assertIn('"confirmEnabled": true', self.page())

    def test_page_reports_pre_available(self):
        """settings 带完整 pre 节时，页面配置注入配棉要求页签可用。"""
        self.assertIn('"preEnabled": true', self.page())

    def test_page_uses_relative_error_thresholds(self):
        """页面判定口径与服务端一致：单色按相对误差，优先色 2%、普通色 5%。"""
        page = self.page()
        self.assertIn('const PRIORITY_THRESHOLD = 2;', page)
        self.assertIn('const NORMAL_THRESHOLD = 5;', page)
        self.assertIn('相对误差', page)
        self.assertIn('Sai số tương đối', page)

    def test_page_is_bilingual_with_vietnamese_default(self):
        """界面中越切换：默认越南语，两份字典键必须一致。"""
        page = self.page()
        self.assertIn("const LANG_DEFAULT = 'vi';", page)
        self.assertIn('id="lang-switch"', page)
        self.assertIn('data-i18n="appTitle"', page)
        # URL 参数 lan=zh / lan=vie 指定本次打开的语言
        self.assertIn("get('lan')", page)
        self.assertIn("s === 'vie'", page)
        zh = page[page.index('  zh: {'):page.index('  vi: {')]
        vi = page[page.index('  vi: {'):page.index('let LANG')]
        key = re.compile(r'^\s{4}([A-Za-z0-9_]+):', re.M)
        zh_keys, vi_keys = set(key.findall(zh)), set(key.findall(vi))
        self.assertGreater(len(zh_keys), 100)
        self.assertEqual(zh_keys - vi_keys, set())
        self.assertEqual(vi_keys - zh_keys, set())

    def test_login_id_is_not_logged(self):
        """规格 7.5：loginID 不写日志，请求日志只保留路径。"""
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            status, _, _ = self.request('/bt8?loginID=super-secret-token&data=%7B%7D')
        self.assertEqual(status, 200)
        logged = buf.getvalue()
        self.assertNotIn('super-secret-token', logged)
        self.assertIn('/bt8', logged)

    # ---------- 计算 ----------

    def test_calc_returns_results(self):
        status, data = self.post_calc(dict(bt8_page.SAMPLE_PAYLOAD, maxtime=5))
        self.assertEqual(status, 200)
        self.assertEqual(data.get('isSuccess'), 1, data.get('message'))
        self.assertTrue(data.get('results'))
        first = data['results'][0]
        self.assertEqual(len(first['assign']), 8)
        for key in ('X1', 'X2', 'X3', 'cum_error', 'cum_error_pct',
                    'cum_rel_error', 'cum_rel_error_pct',
                    'total_feed_speed_D', 'priority_ok', 'warnings', 'assign', 'colors'):
            self.assertIn(key, first)

    def test_calc_plans_meet_relative_error_threshold(self):
        """返回的每个方案，单色相对误差都在普通色阈值以内。"""
        _, data = self.post_calc(dict(bt8_page.SAMPLE_PAYLOAD, maxtime=5))
        self.assertEqual(data.get('isSuccess'), 1, data.get('message'))
        self.assertTrue(data.get('results'))
        limit = bt8_page.bt8.NORMAL_REL_THRESHOLD * 100 + 0.01
        for plan in data['results']:
            for line in plan['colors']:
                err = float(line.rsplit('(', 1)[1].rstrip('%)'))
                self.assertLessEqual(err, limit, line)

    # ---------- evaluate（规格 5.6） ----------

    def post_evaluate(self, body, base=None):
        status, _, raw = self.request('/api/bt8/evaluate', 'POST', body,
                                      {'Content-Type': 'application/json'}, base=base)
        return status, json.loads(raw.decode('utf-8'))

    def test_evaluate_matches_calc(self):
        """同一排布与 X：/api/bt8/evaluate 与 /api/bt8/calc 的指标一致（< 1e-6）。"""
        payload = dict(bt8_page.SAMPLE_PAYLOAD, maxtime=5)
        _, data = self.post_calc(payload)
        self.assertEqual(data.get('isSuccess'), 1, data.get('message'))
        for plan in data['results'][:10]:
            status, got = self.post_evaluate({
                'data': payload['data'], 'x': [plan['X1'], plan['X2'], plan['X3']],
                'colors': [a['color'] for a in plan['assign']]})
            self.assertEqual(status, 200)
            self.assertEqual(got.get('isSuccess'), 1, got)
            e = got['plan']
            self.assertEqual(e['stage_label'], 'evaluate')
            for key in ('cum_error', 'cum_rel_error', 'total_feed_speed_D'):
                self.assertAlmostEqual(e[key], plan[key], delta=1e-6, msg=key)
            self.assertEqual(e['colors'], plan['colors'])
            self.assertEqual([a['color'] for a in e['assign']],
                             [a['color'] for a in plan['assign']])

    def test_evaluate_missing_line(self):
        status, got = self.post_evaluate({
            'data': bt8_page.SAMPLE_PAYLOAD['data'], 'x': [2, 2, 2],
            'colors': [20, 20, 112, 112, 120, 150, 99999, 31]})
        self.assertEqual(status, 200)
        self.assertEqual(got['isSuccess'], 0)
        self.assertEqual(got['code'], 'history_row_missing')
        self.assertEqual(got['errorParams']['lines'], [31])

    def test_evaluate_does_not_wait_for_calc_lock(self):
        """evaluate 很快，不排在长搜索后面：calc_lock 被占着时照样返回。"""
        server = self.servers[0][0]
        server.calc_lock.acquire()
        try:
            status, got = self.post_evaluate({
                'data': bt8_page.SAMPLE_PAYLOAD['data'], 'x': [2, 2, 2],
                'colors': [20, 20, 112, 112, 120, 150, 99999, 20]})
        finally:
            server.calc_lock.release()
        self.assertEqual(status, 200)
        self.assertEqual(got.get('isSuccess'), 1, got)

    def test_evaluate_rejects_invalid_input(self):
        status, got = self.post_evaluate({'data': [], 'x': [2, 2, 2], 'colors': [20] * 8})
        self.assertEqual(status, 200)
        self.assertEqual(got['isSuccess'], 0)
        self.assertEqual(got['errorCode'], 'input_invalid')

    # ---------- 方案锁定与落位回填（规格 5.5、5.6） ----------

    def plan_logic(self):
        out = subprocess.run(
            [shutil.which('node'), '-e', PLAN_LOGIC_JS, bt8_page.PAGE_FILE],
            capture_output=True, text=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout)

    @unittest.skipUnless(shutil.which('node'), '需要 node 才能抽出页面脚本做逻辑验证')
    def test_merge_keeps_locked_first_and_dedupes(self):
        """锁定方案按原次序排最前；与锁定重复的新结果丢弃，新结果之间重复的保留第一个。"""
        self.assertEqual(self.plan_logic()['merged'],
                         ['locked-A', 'locked-B', 'new-1', 'new-2'])

    @unittest.skipUnless(shutil.which('node'), '需要 node 才能抽出页面脚本做逻辑验证')
    def test_backfill_resets_positions_and_highlights_changes(self):
        """回填是重设不是追加；只有 POSITION 变了的行高亮；已固定桶位按桶位去重计数。"""
        got = self.plan_logic()
        self.assertEqual(got['positions'], {
            '20': 'AF', '112': 'BG', '120': 'CH', '150': 'D', '99999': 'E', '7': ''})
        # 112 原本就是 BG，不高亮；行号 7 不在方案里，被清空也算改动
        self.assertEqual(sorted(got['highlighted']), [1, 3, 4, 5, 6])
        self.assertEqual(got['fixed'], 8)
        self.assertEqual(got['renders'], 1)

    def test_plan_table_has_lock_and_total_draft_columns(self):
        page = self.page()
        head = page[page.index('<table class="plan-table">'):page.index('<tbody id="plan-rows">')]
        self.assertIn('data-i18n="colLock"', head)
        self.assertEqual(head.count('<col'), 9)   # colgroup + 8 列
        self.assertEqual(re.findall(r'<th\b[^>]*>(.*?)</th>', head)[4:7],
                         ['X3', '总牵伸 D', '累计相对误差'])
        row = page[page.index('function renderList'):page.index('function selectPlan')]
        self.assertEqual(re.findall(r'<td class="num">(.*?)</td>', row)[2:5],
                         ['${fmt2(r.X3)}', '${fmtD(r.total_feed_speed_D)}', '${totalErr}'])
        self.assertIn('data-lock="${i}"', row)
        # 已确认的方案强制勾选且不可取消
        self.assertIn("${confirmed ? ' disabled' : ''}", row)
        self.assertIn('isPlanLocked(i)', row)
        events = page[page.index("refs.planRows.addEventListener('change'"):]
        self.assertIn('if (isLocked(i)) { box.checked = true; return; }', events)

    def test_run_merges_locked_plans_and_keeps_confirmation(self):
        page = self.page()
        run = page[page.index('async function run()'):page.index('function isPlanLocked')]
        self.assertIn('await evaluateLocked(payload.data)', run)
        self.assertIn('mergeResults(kept.map(k => k.plan), data.results || [])', run)
        # 已确认方案跟着新编号走，而不是一律作废
        self.assertIn('rank: state.results.indexOf(confirmedKept.plan) + 1', run)
        # 算完自动选中第一个方案，不回填落位
        self.assertNotIn('backfillPositions', run)
        locked = page[page.index('async function evaluateLocked'):page.index('function planKey')]
        self.assertIn("fetch('/api/bt8/evaluate'", locked)
        # 锁定不写 localStorage
        self.assertNotIn('localStorage', locked)
        self.assertNotIn('_locked', page[page.index('function saveState'):page.index('function renderResults')])

    def test_user_selection_backfills_positions(self):
        page = self.page()
        select = page[page.index('function selectPlan'):page.index("refs.planRows.addEventListener('click'")]
        self.assertIn('backfillPositions(state.results[i])', select)
        ring = page[page.index('function refreshArrangement'):page.index('function updatePicked')]
        self.assertIn('backfillPositions(currentResult())', ring)

    def test_fixed_bucket_count_above_run_button(self):
        page = self.page()
        actions = page[page.index('<div class="actions">'):page.index('id="run"')]
        self.assertIn('id="fixed-count"', actions)
        self.assertIn("fixedCount: '已固定 {n} 个桶位'", page)
        self.assertIn("fixedCount: 'Đã cố định {n} vị trí'", page)

    def test_clear_positions_button_clears_all_positions(self):
        """规格 5.5、issue #12：状态行内的「清除位置」一键清空所有 POSITION。"""
        page = self.page()
        line = page[page.index('id="fixed-count"'):page.index('id="run"')]
        self.assertIn('id="clear-positions"', line)
        self.assertIn('data-i18n="btnClearPos"', line)
        clear = page[page.index('function clearAllPositions'):page.index("refs.clearPositions.addEventListener")]
        self.assertIn('row.POSITION = new Set();', clear)
        self.assertIn('state.backfill = null;', clear)
        self.assertIn('renderRows();', clear)
        # 清除只改输入与回填高亮，不动结果、选中方案与锁定
        self.assertNotIn('state.results', clear)
        self.assertNotIn('_locked', clear)
        self.assertIn("btnClearPos: '清除位置'", page)
        self.assertIn("btnClearPos: 'Xóa vị trí'", page)

    def test_clear_results_drops_confirmation_and_locks(self):
        """配棉要求保存后经 clearResults 清空方案、锁定、确认状态与状态条（5.3）。"""
        page = self.page()
        clear = page[page.index('function clearResults'):page.index('/* ===================== 表单事件')]
        for needle in ('state.results = [];', 'state.confirm = null;', 'state.backfill = null;',
                       'renderBanner();'):
            self.assertIn(needle, clear)

    def test_calc_small_ratio_returns_no_plan(self):
        """0.71% 的小色比低于结构最小单桶比例：没有方案，并说明原因。"""
        payload = {
            'xmin': 1.03, 'xmax': 3.5, 'maxtime': 5,
            'data': [
                {'MFMLIN': 20, 'MFMDES': 'FWP 特白条', 'MATRATCALC': 25.68,
                 'PRIORITY': 0, 'POSITION': ''},
                {'MFMLIN': 102, 'MFMDES': 'EH007', 'MATRATCALC': 0.71,
                 'PRIORITY': 0, 'POSITION': ''},
                {'MFMLIN': 112, 'MFMDES': '再生白涤纶', 'MATRATCALC': 30.0,
                 'PRIORITY': 0, 'POSITION': ''},
                {'MFMLIN': 120, 'MFMDES': '白棉条', 'MATRATCALC': 10.71,
                 'PRIORITY': 0, 'POSITION': ''},
                {'MFMLIN': 130, 'MFMDES': 'BHHH', 'MATRATCALC': 25.0,
                 'PRIORITY': 0, 'POSITION': ''},
                {'MFMLIN': 150, 'MFMDES': 'FW 特白条', 'MATRATCALC': 7.9,
                 'PRIORITY': 0, 'POSITION': ''},
            ],
        }
        _, data = self.post_calc(payload)
        self.assertEqual(data.get('isSuccess'), 0, data)
        self.assertEqual(data.get('results'), [])
        self.assertIn('0.71%', data.get('message', ''))
        # 页面据此按中/越语言渲染提示
        self.assertEqual(data.get('errorCode'), 'color_below_structural_min')
        self.assertTrue(any('EH007' in c for c in data.get('errorParams', {}).get('colors', [])))

    def test_page_localizes_solver_errors(self):
        """页面按 errorCode 渲染错误，并且中越字典都有对应文案。"""
        page = self.page()
        self.assertIn("'err_' + data.errorCode", page)
        zh = page[page.index('  zh: {'):page.index('  vi: {')]
        vi = page[page.index('  vi: {'):page.index('let LANG')]
        for code in ('input_invalid', 'color_below_structural_min',
                     'no_plan_meets_threshold', 'position_infeasible',
                     'no_valid_plan', 'search_timeout', 'no_seed'):
            self.assertIn(f'err_{code}:', zh)
            self.assertIn(f'err_{code}:', vi)

    def test_calc_rejects_invalid_input(self):
        _, data = self.post_calc({'data': []})
        self.assertEqual(data.get('isSuccess'), 0)
        self.assertTrue(data.get('message'))

    def test_calc_rejects_malformed_json(self):
        status, _, raw = self.request('/api/bt8/calc', 'POST', b'{not json',
                                      {'Content-Type': 'application/json'})
        data = json.loads(raw.decode('utf-8'))
        self.assertEqual(status, 200)
        self.assertEqual(data.get('isSuccess'), 0)
        self.assertIn('输入错误', data.get('message', ''))

    # ---------- 确认：组装请求体 ----------

    def test_confirm_builds_link_submit_body(self):
        status, data = self.post_confirm(self.confirm_request())
        self.assertEqual(status, 200)
        self.assertEqual(data.get('isSuccess'), 1, data.get('message'))
        self.assertEqual(data.get('status'), 200)
        self.assertEqual(data.get('rowsAffected'), 1)

        self.assertEqual(len(UpstreamStub.received), 1)
        got = UpstreamStub.received[0]
        self.assertEqual(got['path'], FEATURE_CONF['api'])
        self.assertEqual(got['event'], 'plan.confirmed')
        self.assertIn('application/json', got['content_type'])

        sent = json.loads(got['body'].decode('utf-8'))
        self.assertEqual(sent['loginID'], 'token-42')
        self.assertEqual(sent['par']['dm']['dmCode'], 'TMESMFGPLN10X727X')
        self.assertEqual(sent['par']['dm']['dmNum'], 801)
        self.assertEqual(sent['par']['dm']['Para'], ['p1', 'p2'])
        self.assertEqual(sent['par']['scriptType'], 4)
        # 空值键被填入方案 JSON，其余键原样提交
        self.assertEqual(sent['par']['rowData']['PLANID'], 'A-1')
        plan = json.loads(sent['par']['rowData']['PLANJSON'])
        self.assertEqual(plan['confirmedRank'], 2)
        self.assertEqual([r['rank'] for r in plan['results']], [1, 2])

    def test_build_submit_fills_exactly_one_empty_key(self):
        body = bt8_page.build_submit(FEATURE_CONF, 'tok', ['a'],
                                     {'PLANJSON': '', 'PLANID': 'A-1'},
                                     {'confirmedRank': 3})
        rows = body['par']['rowData']
        self.assertEqual(rows['PLANID'], 'A-1')
        self.assertEqual(json.loads(rows['PLANJSON']), {'confirmedRank': 3})

        with self.assertRaises(ValueError):
            bt8_page.build_submit(FEATURE_CONF, 'tok', [], {'PLANJSON': 'x'}, {})
        with self.assertRaises(ValueError):
            bt8_page.build_submit(FEATURE_CONF, 'tok', [], {'A': '', 'B': ''}, {})

    # ---------- 确认：结果判定 ----------

    def test_confirm_failure_with_invalid_link_token(self):
        UpstreamStub.reply = (200, {'isSuccess': 'false', 'message': '', 'action': '',
                                    'data': 'InvalidLinkToken'})
        status, data = self.post_confirm(self.confirm_request())
        self.assertEqual(status, 200)
        self.assertEqual(data.get('isSuccess'), 0)
        self.assertIn('登录已失效', data.get('message', ''))
        self.assertEqual(data.get('code'), 'InvalidLinkToken')

    def test_confirm_failure_with_action_prevent(self):
        UpstreamStub.reply = (200, {'isSuccess': 'true', 'action': 'prevent',
                                    'message': '需要人工确认'})
        _, data = self.post_confirm(self.confirm_request())
        self.assertEqual(data.get('isSuccess'), 0)
        self.assertEqual(data.get('message'), '需要人工确认')

    def test_confirm_failure_on_upstream_error(self):
        UpstreamStub.reply = (500, {'isSuccess': 'false', 'message': '上游处理失败'})
        _, data = self.post_confirm(self.confirm_request())
        self.assertEqual(data.get('isSuccess'), 0)
        self.assertIn('上游处理失败', data.get('message', ''))

    def test_confirm_network_error_is_reported(self):
        _, base = self.start_server(self.settings(f'http://127.0.0.1:{closed_port()}'))
        _, data = self.post_confirm(self.confirm_request(), base=base)
        self.assertEqual(data.get('isSuccess'), 0)
        self.assertIn('无法连接 TotalLINK', data.get('message', ''))

    # ---------- 确认：安全与入参校验 ----------

    def test_confirm_accepts_local_origin(self):
        _, data = self.post_confirm(self.confirm_request(), origin='http://127.0.0.1:8765')
        self.assertEqual(data.get('isSuccess'), 1, data.get('message'))
        self.assertEqual(len(UpstreamStub.received), 1)

    def test_confirm_rejects_foreign_origin(self):
        status, data = self.post_confirm(self.confirm_request(), origin='http://evil.example')
        self.assertEqual(status, 403)
        self.assertEqual(data.get('isSuccess'), 0)
        self.assertEqual(UpstreamStub.received, [])

    def test_confirm_accepts_lan_origin_of_this_server(self):
        """绑定 0.0.0.0 后页面从内网 IP 打开，Origin 与本请求 Host 同源应放行。"""
        headers = {'Content-Type': 'application/json',
                   'Origin': 'http://192.168.1.20:8765',
                   'Host': '192.168.1.20:8765'}
        status, _, raw = self.request('/api/bt8/confirm', 'POST',
                                      self.confirm_request(), headers)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw.decode('utf-8')).get('isSuccess'), 1)
        self.assertEqual(len(UpstreamStub.received), 1)

    def test_confirm_requires_login_id(self):
        body = self.confirm_request()
        body.pop('loginID')
        status, data = self.post_confirm(body)
        self.assertEqual(status, 400)
        self.assertIn('登录凭据', data.get('message', ''))
        self.assertEqual(UpstreamStub.received, [])

    def test_confirm_rejects_bad_para(self):
        status, data = self.post_confirm(self.confirm_request(para={'a': 1}))
        self.assertEqual(status, 400)
        self.assertIn('para', data.get('message', ''))
        self.assertEqual(UpstreamStub.received, [])

    def test_confirm_rejects_bad_row_data(self):
        for row_data in ({'PLANJSON': 'x'}, {'A': '', 'B': ''}):
            status, data = self.post_confirm(self.confirm_request(rowData=row_data))
            self.assertEqual(status, 400)
            self.assertIn('rowData', data.get('message', ''))
        self.assertEqual(UpstreamStub.received, [])

    def test_confirm_rejects_missing_payload(self):
        body = self.confirm_request()
        body.pop('payload')
        status, data = self.post_confirm(body)
        self.assertEqual(status, 400)
        self.assertIn('payload', data.get('message', ''))

    # ---------- 输入查询 ----------

    def test_input_returns_rows(self):
        """没有 data 时，页面用三个任务单参数查模型 700 取输入。"""
        UpstreamStub.received.clear()
        status, data = self.post_input({'loginID': 'token-42', 'MFGNUM': 'SFAG260300002',
                                        'MFBLIN': '10', 'YARNGRP': ''})
        self.assertEqual(status, 200)
        self.assertEqual(data.get('isSuccess'), 1, data.get('message'))
        self.assertEqual(len(data['rows']), 2)
        self.assertEqual(data['rows'][0]['MFMLIN'], 10)

        sent = UpstreamStub.received[-1]
        self.assertIn('/api/DataModel/linkDMDatasetResult', sent['path'])
        body = json.loads(sent['body'])
        self.assertEqual(body['loginID'], 'token-42')
        self.assertEqual(body['par']['dmCode'], FEATURE_CONF['dmCode'])
        self.assertEqual(body['par']['dmNum'], FEATURE_CONF['input']['dmNum'])
        self.assertEqual(body['par']['Para'], ['SFAG260300002', '10', ''])
        self.assertIs(body['par']['SimpleFlag'], False)

    def test_input_requires_task_params(self):
        UpstreamStub.received.clear()
        status, data = self.post_input({'loginID': 'token-42', 'MFGNUM': '',
                                        'MFBLIN': '10', 'YARNGRP': ''})
        self.assertEqual(status, 400)
        self.assertIn('MFGNUM', data.get('message', ''))
        self.assertEqual(UpstreamStub.received, [])

    def test_input_requires_login_id(self):
        status, data = self.post_input({'MFGNUM': 'A', 'MFBLIN': '1', 'YARNGRP': ''})
        self.assertEqual(status, 400)
        self.assertIn('登录凭据', data.get('message', ''))

    def test_input_empty_rows_is_reported(self):
        original = UpstreamStub.dataset_reply
        UpstreamStub.dataset_reply = (200, {'isSuccess': 'true', 'data': {'Table': []}})
        try:
            status, data = self.post_input({'loginID': 'token-42', 'MFGNUM': 'A',
                                            'MFBLIN': '1', 'YARNGRP': ''})
        finally:
            UpstreamStub.dataset_reply = original
        self.assertEqual(status, 200)
        self.assertEqual(data.get('isSuccess'), 0)
        self.assertIn('没有可计算的配色数据', data.get('message', ''))

    def test_input_retries_once_on_connection_error(self):
        """对端 TLS/连接中断时换一条连接重试，不让页面误判成本地计算。"""
        UpstreamStub.fail_next_input = True
        try:
            status, data = self.post_input({'loginID': 'token-42', 'MFGNUM': 'A',
                                            'MFBLIN': '1', 'YARNGRP': ''})
        finally:
            UpstreamStub.fail_next_input = False
        self.assertEqual(status, 200)
        self.assertEqual(data.get('isSuccess'), 1, data.get('message'))

    def test_input_disabled_without_settings(self):
        _, base = self.start_server({})
        status, data = self.post_input({'loginID': 'token-42', 'MFGNUM': 'A',
                                        'MFBLIN': '1', 'YARNGRP': ''}, base=base)
        self.assertEqual(data.get('isSuccess'), 0)
        self.assertIn('未配置 TotalLINK 地址', data.get('message', ''))

    # ---------- 配棉要求：取数（preinput） ----------

    def test_preinput_returns_rows(self):
        UpstreamStub.received.clear()
        status, data = self.post_preinput(self.pre_request())
        self.assertEqual(status, 200)
        self.assertEqual(data.get('isSuccess'), 1, data.get('message'))
        self.assertEqual(len(data['rows']), 2)

        sent = UpstreamStub.received[-1]
        self.assertIn('/api/DataModel/linkDMDatasetResult', sent['path'])
        self.assertEqual(sent['event'], 'pre.query')
        body = json.loads(sent['body'])
        self.assertEqual(body['loginID'], 'token-42')
        self.assertEqual(body['par']['dmCode'], FEATURE_CONF['pre']['input']['dmCode'])
        self.assertEqual(body['par']['dmNum'], FEATURE_CONF['pre']['input']['dmNum'])
        self.assertEqual(body['par']['Para'], ['SFAG260300002', '10', ''])
        self.assertIs(body['par']['SimpleFlag'], False)

    def test_preinput_requires_login_id(self):
        status, data = self.post_preinput(self.pre_request(loginID=''))
        self.assertEqual(status, 400)
        self.assertIn('登录凭据', data.get('message', ''))
        self.assertEqual(UpstreamStub.received, [])

    def test_preinput_requires_task_params(self):
        UpstreamStub.received.clear()
        status, data = self.post_preinput(self.pre_request(MFGNUM=''))
        self.assertEqual(status, 400)
        self.assertIn('MFGNUM', data.get('message', ''))
        self.assertEqual(UpstreamStub.received, [])

    def test_preinput_allows_empty_rows(self):
        """主单据没有颜色行时返回空行集，页面据此显示空表格。"""
        original = UpstreamStub.dataset_reply
        UpstreamStub.dataset_reply = (200, {'isSuccess': 'true', 'data': {'Table': []}})
        try:
            status, data = self.post_preinput(self.pre_request())
        finally:
            UpstreamStub.dataset_reply = original
        self.assertEqual(status, 200)
        self.assertEqual(data.get('isSuccess'), 1, data.get('message'))
        self.assertEqual(data.get('rows'), [])

    def test_preinput_disabled_without_pre_section(self):
        settings = {'totallink': dict(self.settings(self.upstream_url)['totallink']),
                    'features': {'bt8': {
                        k: v for k, v in FEATURE_CONF.items() if k != 'pre'}}}
        _, base = self.start_server(settings)
        status, data = self.post_preinput(self.pre_request(), base=base)
        self.assertEqual(status, 200)
        self.assertEqual(data.get('isSuccess'), 0)
        self.assertIn('未配置配棉要求取数接口', data.get('message', ''))
        self.assertEqual(UpstreamStub.received, [])

    # ---------- 上次确认方案恢复：701（规格 5.4，ADR-0005） ----------

    def history_reply(self):
        """BROSDEV 实测的 701 行形状：RESFLG 布尔，行号列 MFMLINA–MFMLINH。"""
        row = {'RESNUM': 1, 'RESFLG': True, 'X1': 1.99, 'X2': 2.74, 'X3': 1.83,
               'CUMVAR': 0.0271, 'COLDESA': 'FWP 特白条', 'CREUSR': 'RANDY',
               'CRETIM': '2026-11-27T19:56:25.66'}
        row.update({'MFMLIN' + b: v for b, v in zip('ABCDEFGH',
                                                     (20, 150, 20, 112, 20, 99999, 112, 120))})
        return (200, {'isSuccess': 'true', 'dataType': 'DataSet',
                      'data': {'Table': [row, dict(row, RESNUM=2, RESFLG=False)]},
                      'message': 'Data Result from Data Model', 'action': ''})

    def test_history_forwards_to_701_and_returns_rows(self):
        original = UpstreamStub.dataset_reply
        UpstreamStub.dataset_reply = self.history_reply()
        try:
            status, data = self.post_history(self.pre_request())
        finally:
            UpstreamStub.dataset_reply = original
        self.assertEqual(status, 200)
        self.assertEqual(data.get('isSuccess'), 1, data.get('message'))
        # 原样返回 rows，选行与映射都在页面做
        self.assertEqual([r['RESNUM'] for r in data['rows']], [1, 2])
        self.assertEqual(data['rows'][0]['MFMLINF'], 99999)

        self.assertEqual(len(UpstreamStub.received), 1)
        sent = UpstreamStub.received[0]
        self.assertEqual(sent['path'], '/api/DataModel/linkDMDatasetResult')
        self.assertEqual(sent['event'], 'history.query')
        body = json.loads(sent['body'])
        self.assertEqual(body['loginID'], 'token-42')
        self.assertEqual(body['par']['dmCode'], 'TMESMFGPLN10X727X')
        self.assertEqual(body['par']['dmNum'], 701)
        self.assertEqual(body['par']['Para'], ['SFAG260300002', '10', ''])

    def test_history_allows_empty_rows(self):
        """从没保存过方案：空行集，不算错误（页面不提示）。"""
        original = UpstreamStub.dataset_reply
        UpstreamStub.dataset_reply = (200, {'isSuccess': 'true', 'data': {'Table': []}})
        try:
            status, data = self.post_history(self.pre_request())
        finally:
            UpstreamStub.dataset_reply = original
        self.assertEqual(status, 200)
        self.assertEqual(data.get('isSuccess'), 1, data.get('message'))
        self.assertEqual(data.get('rows'), [])

    def test_history_upstream_failure_is_reported(self):
        original = UpstreamStub.dataset_reply
        UpstreamStub.dataset_reply = (502, b'<html>bad gateway</html>')
        try:
            status, data = self.post_history(self.pre_request())
        finally:
            UpstreamStub.dataset_reply = original
        self.assertEqual(status, 200)
        self.assertEqual(data.get('isSuccess'), 0)
        self.assertEqual(data.get('status'), 502)

    def test_history_requires_login_and_params(self):
        status, data = self.post_history(self.pre_request(loginID=''))
        self.assertEqual(status, 400)
        self.assertIn('登录凭据', data.get('message', ''))
        status, data = self.post_history(self.pre_request(MFBLIN=''))
        self.assertEqual(status, 400)
        self.assertEqual(UpstreamStub.received, [])

    def test_history_rejects_foreign_origin(self):
        status, data = self.post_history(self.pre_request(), origin='http://evil.example')
        self.assertEqual(status, 403)
        self.assertEqual(UpstreamStub.received, [])

    def test_history_disabled_without_history_section(self):
        """缺 history 节：接口不可用，页面配置注入原因，页面整体跳过恢复。"""
        settings = {'totallink': dict(self.settings(self.upstream_url)['totallink']),
                    'features': {'bt8': {
                        k: v for k, v in FEATURE_CONF.items() if k != 'history'}}}
        _, base = self.start_server(settings)
        status, data = self.post_history(self.pre_request(), base=base)
        self.assertEqual(status, 200)
        self.assertEqual(data.get('isSuccess'), 0)
        self.assertIn('未配置上次确认方案查询接口', data.get('message', ''))
        self.assertEqual(UpstreamStub.received, [])
        page = self.page(base=base)
        self.assertIn('"historyEnabled": false', page)
        self.assertIn('"historyReasonCode": "no_history_config"', page)
        # 计算与确认不受影响
        self.assertIn('"confirmEnabled": true', page)

    def test_page_reports_history_available(self):
        self.assertIn('"historyEnabled": true', self.page())

    def history_logic(self):
        out = subprocess.run(
            [shutil.which('node'), '-e', HISTORY_LOGIC_JS, bt8_page.PAGE_FILE],
            capture_output=True, text=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout)

    @unittest.skipUnless(shutil.which('node'), '需要 node 才能抽出页面脚本做逻辑验证')
    def test_history_picks_confirmed_row_with_max_resnum(self):
        got = self.history_logic()
        self.assertEqual(got['pickBool'], 2)
        self.assertEqual(got['pickMax'], 5)       # 多行 RESFLG=1 取 RESNUM 最大
        self.assertEqual(got['pickText'], 3)
        self.assertIsNone(got['pickNone'])         # 没有已确认行：不恢复
        self.assertIsNone(got['pickEmpty'])

    @unittest.skipUnless(shutil.which('node'), '需要 node 才能抽出页面脚本做逻辑验证')
    def test_history_picks_locked_rows_in_resnum_order(self):
        """LOCKFLG=1 的行按 RESNUM 升序恢复；确认行不重复；NULL/0/false 视为未锁定。"""
        got = self.history_logic()
        self.assertEqual(got['lockPick'], [3, 4, 6])
        self.assertEqual(got['lockPickNoConfirmed'], [2, 6])
        self.assertEqual(got['lockPickNone'], [])

    @unittest.skipUnless(shutil.which('node'), '需要 node 才能抽出页面脚本做逻辑验证')
    def test_confirm_payload_marks_confirmed_rank_locked(self):
        """回传时本次确认的 rank 强制 locked=true；手动锁定保留；rank 从 1 起。"""
        got = self.history_logic()
        self.assertEqual(got['wireLocked'], [True, False, True])
        self.assertEqual(got['wireRank'], 3)
        self.assertEqual(got['wireTotal'], 25)

    @unittest.skipUnless(shutil.which('node'), '需要 node 才能抽出页面脚本做逻辑验证')
    def test_history_maps_lines_to_current_input(self):
        got = self.history_logic()
        # 按 A–H 顺序映射，取当前 700 的 MFMLIN 原值（99999 在 700 里是文本也能对上）
        self.assertEqual(got['mapOk'], {'colors': [20, 150, 20, 112, 20, '99999', 112, 120],
                                        'missing': []})
        self.assertEqual(got['mapText'], got['mapOk'])

    @unittest.skipUnless(shutil.which('node'), '需要 node 才能抽出页面脚本做逻辑验证')
    def test_history_skips_missing_or_unknown_lines(self):
        got = self.history_logic()
        self.assertEqual(got['mapNull']['missing'], ['B', 'E'])
        self.assertEqual(got['mapGone']['missing'], ['F'])         # 行号 7 不在当前 700
        self.assertEqual(got['mapOld']['missing'], list('ABCDEFGH'))  # 加列前的旧记录
        self.assertEqual(got['xOk'], [1.99, 2.74, 1.83])
        self.assertEqual(got['xBad'], [None, None, None])

    @unittest.skipUnless(shutil.which('node'), '需要 node 才能抽出页面脚本做逻辑验证')
    def test_history_cumvar_threshold(self):
        """CUMVAR 存 cum_error（比例），换成百分点与 cum_error_pct 比，差 > 0.01 才提示。"""
        got = self.history_logic()
        self.assertFalse(got['same'])
        self.assertFalse(got['edge'])    # 正好差 0.01 个百分点不提示
        self.assertTrue(got['over'])
        self.assertTrue(got['far'])
        self.assertEqual(got['noCumvar'], [False, False])
        self.assertEqual(got['time'], '2026-11-27 19:56')
        self.assertEqual(got['timeOther'], '27/11/2026')

    def test_page_restores_history_after_input(self):
        """700 渲染完才查 701，且不 await；计算期间到达的恢复等计算结束再放到第一位。"""
        page = self.page()
        load = page[page.index('async function loadRemoteInput'):page.index('function applyLanguage')]
        self.assertLess(load.index('clearResults();'), load.index('loadHistory();'))
        self.assertNotIn('await loadHistory', page)
        hist = page[page.index('async function evaluateHistoryRow'):page.index('function applyHistory')]
        self.assertIn("'/api/bt8/history'", hist)
        self.assertIn("'/api/bt8/evaluate'", hist)
        self.assertIn('SERVER.historyEnabled', hist)
        self.assertIn('pickLockedHistory(rows, confirmedRow)', hist)
        self.assertIn('evaluateHistoryRow(t.row, data)', hist)
        self.assertIn('if (!state.running) applyHistory();', hist)
        run = page[page.index('async function run()'):page.index('function isPlanLocked')]
        self.assertIn('if (state.history.pending) applyHistory();', run)
        apply = page[page.index('function applyHistory'):page.index('function showError')]
        self.assertIn('mergeResults(plans, state.results)', apply)
        self.assertIn('restored: true', apply)
        self.assertIn('_locked: true', apply)
        # 没有确认行时只恢复锁定行，不设置确认状态
        self.assertIn("setRunmeta('runmetaLockedRestored'", apply)
        self.assertIn('historyLockedRowsChanged', apply)

    def test_restored_confirm_wording(self):
        """恢复的确认不显示「已于 HH:MM 提交」，状态条按 5.4 的措辞。"""
        page = self.page()
        control = page[page.index('function renderConfirmControl'):page.index('async function copyPlanJSON')]
        self.assertLess(control.index('c.restored'), control.index('c.at.getHours()'))
        self.assertIn("t('confirmRestored'", control)
        banner = page[page.index('function renderBanner'):page.index('function bindConfirm')]
        self.assertIn("t('bannerRestored'", banner)
        self.assertIn("t('historyTargetChanged')", banner)
        self.assertIn("bannerRestored: '上次已确认方案 {rank}'", page)
        self.assertIn("historyRowsChanged: '上次确认方案的颜色行已变化，无法恢复'", page)
        self.assertIn("historyTargetChanged: '；目标色比已变化，误差已按当前目标重算'", page)

    # ---------- 配棉要求：保存（presave） ----------

    def test_presave_builds_link_submit_body(self):
        status, data = self.post_presave(self.pre_request(rows=self.pre_rows()))
        self.assertEqual(status, 200)
        self.assertEqual(data.get('isSuccess'), 1, data.get('message'))
        self.assertEqual(data.get('rowsAffected'), 1)

        self.assertEqual(len(UpstreamStub.received), 1)
        got = UpstreamStub.received[0]
        self.assertEqual(got['path'], FEATURE_CONF['pre']['save']['api'])
        self.assertEqual(got['event'], 'pre.saved')
        self.assertIn('application/json', got['content_type'])

        sent = json.loads(got['body'].decode('utf-8'))
        self.assertEqual(sent['loginID'], 'token-42')
        self.assertEqual(sent['par']['dm']['dmCode'], FEATURE_CONF['pre']['save']['dmCode'])
        self.assertEqual(sent['par']['dm']['dmNum'], FEATURE_CONF['pre']['save']['dmNum'])
        self.assertEqual(sent['par']['dm']['Para'], ['SFAG260300002', '10', ''])
        self.assertEqual(sent['par']['scriptType'], 4)
        # rowData 恰好一个 PREJSON 键，装 rows 的 JSON 文本（守卫语义见 ADR-0004）
        rowData = sent['par']['rowData']
        self.assertEqual(set(rowData), {'PREJSON'})
        self.assertEqual(json.loads(rowData['PREJSON']), self.pre_rows())

    def test_build_pre_submit_packs_rows_into_prejson(self):
        save_conf = FEATURE_CONF['pre']['save']
        body = bt8_page.build_pre_submit(save_conf, 'tok', ['A', '10', ''],
                                         [{'MFMLIN': 10, 'MATRATHY': 1, 'TDGS': 2}])
        self.assertEqual(body['par']['dm']['dmCode'], save_conf['dmCode'])
        self.assertEqual(body['par']['dm']['dmNum'], save_conf['dmNum'])
        self.assertEqual(body['par']['dm']['Para'], ['A', '10', ''])
        self.assertEqual(body['par']['scriptType'], save_conf['scriptType'])
        self.assertEqual(list(body['par']['rowData']), ['PREJSON'])
        self.assertEqual(json.loads(body['par']['rowData']['PREJSON']),
                         [{'MFMLIN': 10, 'MATRATHY': 1, 'TDGS': 2}])

    def test_presave_requires_login_id(self):
        status, data = self.post_presave(self.pre_request(loginID='', rows=self.pre_rows()))
        self.assertEqual(status, 400)
        self.assertIn('登录凭据', data.get('message', ''))
        self.assertEqual(UpstreamStub.received, [])

    def test_presave_requires_task_params(self):
        status, data = self.post_presave(self.pre_request(MFGNUM='', rows=self.pre_rows()))
        self.assertEqual(status, 400)
        self.assertIn('MFGNUM', data.get('message', ''))
        self.assertEqual(UpstreamStub.received, [])

    def test_presave_requires_rows(self):
        for bad_rows in (None, [], [{'MATRATHY': 1}], 'nope', [{'MFMLIN': ''}]):
            status, data = self.post_presave(self.pre_request(rows=bad_rows))
            self.assertEqual(status, 400, bad_rows)
            self.assertIn('rows', data.get('message', ''), bad_rows)
        self.assertEqual(UpstreamStub.received, [])

    def test_presave_failure_with_invalid_link_token(self):
        UpstreamStub.reply = (200, {'isSuccess': 'false', 'message': '', 'action': '',
                                    'data': 'InvalidLinkToken'})
        status, data = self.post_presave(self.pre_request(rows=self.pre_rows()))
        self.assertEqual(status, 200)
        self.assertEqual(data.get('isSuccess'), 0)
        self.assertIn('登录已失效', data.get('message', ''))
        self.assertEqual(data.get('code'), 'InvalidLinkToken')

    def test_preinput_upstream_non_json_is_reported(self):
        original = UpstreamStub.dataset_reply
        UpstreamStub.dataset_reply = (200, b'<html>gateway error</html>')
        try:
            status, data = self.post_preinput(self.pre_request())
        finally:
            UpstreamStub.dataset_reply = original
        self.assertEqual(status, 200)
        self.assertEqual(data.get('isSuccess'), 0)
        self.assertIn('非 JSON', data.get('message', ''))

    def test_presave_upstream_non_json_is_reported(self):
        UpstreamStub.reply = (200, b'<html>gateway error</html>')
        status, data = self.post_presave(self.pre_request(rows=self.pre_rows()))
        self.assertEqual(status, 200)
        self.assertEqual(data.get('isSuccess'), 0)
        self.assertIn('非 JSON', data.get('message', ''))

    def test_presave_disabled_without_pre_section(self):
        settings = {'totallink': dict(self.settings(self.upstream_url)['totallink']),
                    'features': {'bt8': {
                        k: v for k, v in FEATURE_CONF.items() if k != 'pre'}}}
        _, base = self.start_server(settings)
        status, data = self.post_presave(self.pre_request(rows=self.pre_rows()), base=base)
        self.assertEqual(status, 200)
        self.assertEqual(data.get('isSuccess'), 0)
        self.assertIn('未配置配棉要求保存接口', data.get('message', ''))
        self.assertEqual(UpstreamStub.received, [])

    def test_pre_endpoints_reject_foreign_origin(self):
        status, data = self.post_preinput(self.pre_request(), origin='http://evil.example')
        self.assertEqual(status, 403)
        self.assertEqual(data.get('isSuccess'), 0)
        status, data = self.post_presave(self.pre_request(rows=self.pre_rows()),
                                         origin='http://evil.example')
        self.assertEqual(status, 403)
        self.assertEqual(data.get('isSuccess'), 0)
        self.assertEqual(UpstreamStub.received, [])

    # ---------- 配棉要求：页面页签（issue #6） ----------

    def test_page_has_pre_tabs(self):
        """「颜色与色比」区块顶部两个页签：配色计算（默认）/ 配棉要求。"""
        page = self.page()
        self.assertIn('id="tab-calc"', page)
        self.assertIn('id="tab-pre"', page)
        self.assertIn('id="pane-calc"', page)
        self.assertIn('id="pane-pre"', page)
        self.assertIn("refs.tabCalc.addEventListener('click', () => selectTab('calc'));", page)
        self.assertIn("refs.tabPre.addEventListener('click', () => selectTab('pre'));", page)
        # 默认显示配色计算页签
        self.assertIn('state.tab = tab;', page)
        self.assertIn("tab: 'calc',", page)

    def test_pre_tab_loads_and_saves(self):
        """首次切到页签经 preinput 取数；保存经 presave，成功后重取 700 刷新。"""
        page = self.page()
        self.assertIn("fetch('/api/bt8/preinput'", page)
        self.assertIn("fetch('/api/bt8/presave'", page)
        # 首次切到页签才取数
        self.assertIn('if (!state.pre.loaded && !state.pre.loading) loadPre();', page)
        # 保存成功后重取输入且不自动计算，并切回配色页签
        self.assertIn('await loadRemoteInput();', page)
        self.assertIn("selectTab('calc');", page)

    def test_pre_tab_columns(self):
        """列：行号、简称、配棉比、混预、条搭根数、条搭克重；简称取 CPNITMVER 同源。"""
        page = self.page()
        for key in ('preColMatrat', 'preColMatrathy', 'preColTdgs', 'preColTdkz',
                    'preSumMatrat', 'preSumMatrathy'):
            self.assertIn(f'{key}:', page)
        # 727 返回 CPNITMVER（与 700 的 MFMSHO 同源），映射为简称；MATPOS 不展示
        self.assertIn('d.CPNITMVER', page)
        self.assertNotIn('data-pk="MATPOS"', page)
        # 合计只含配棉比与混预
        self.assertIn("sumOf('MATRAT')", page)
        self.assertIn("sumOf('MATRATHY')", page)

    def test_pre_table_fits_panel_width(self):
        """配棉要求表六列固定宽度挤在输入面板内，不产生横向滚动条。"""
        page = self.page()
        css = page[page.index('.pre-table{'):page.index('.form-ok{')]
        # 固定布局 + 列宽：混预/条搭根数只容得下数字，不再用 88px 的输入框撑开
        self.assertIn('table-layout:fixed', css)
        # 条搭根数一位、条搭克重两位，列宽按此收窄
        for cls, width in (('c-line', '36px'), ('c-matrat', '60px'), ('c-matrathy', '56px'),
                           ('c-tdgs', '44px'), ('c-tdkz', '50px')):
            self.assertIn(f'.pre-table col.{cls}{{width:{width}}}', css)
        self.assertNotIn('min-width:88px', css)
        # 简称与数字列溢出时省略，悬停看全文；越南语表头换行不撑宽
        self.assertIn('.pre-table td{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}', css)
        self.assertIn('text-overflow:ellipsis', css)
        self.assertIn('white-space:normal', css)
        # 列宽只在 colgroup 里定义，列数与表头一致
        table = page[page.index('<table class="pre-table">'):page.index('</table>', page.index('<table class="pre-table">'))]
        self.assertEqual(re.findall(r'<col(?: class="([^"]+)")?>', table),
                         ['c-line', '', 'c-matrat', 'c-matrathy', 'c-tdgs', 'c-tdkz'])
        # 只读数字列带 title，省略号下仍能看全值
        for key in ('MATRAT', 'TDKZ'):
            self.assertIn(f'title="${{esc(fmtPreText(r.{key}))}}"', page)

    def test_pre_tab_save_validation(self):
        """混预/条搭根数非负数字、空按 0，非法值点名列出问题行。"""
        page = self.page()
        for key in ('preIssueMatrathy', 'preIssueTdgs'):
            self.assertIn(f'{key}:', page)
            self.assertIn(f"key: '{key}'", page)
        # 空值按 0 提交
        self.assertIn('MATRATHY: Number.isFinite(matrathy) ? matrathy : 0,', page)
        self.assertIn('TDGS: Number.isFinite(tdgs) ? tdgs : 0', page)

    def test_pre_tab_retry_entries(self):
        """preinput 失败有重新读取入口；presave 失败保留编辑内容可重试。"""
        page = self.page()
        self.assertIn('preRetryLoad', page)
        self.assertIn("retry.addEventListener('click', loadPre);", page)
        # 重取按钮只挂在取数错误上：保存失败重取会把未保存的编辑覆盖掉
        self.assertIn("state.pre.errorKind === 'load'", page)
        self.assertIn("state.pre.errorKind = 'save';", page)
        # 保存失败时 state.pre.rows 未动，保存按钮始终可再点
        self.assertIn("state.pre.error = err.i18n || {key: 'preSaveFailed',", page)
        self.assertIn("refs.preSave.addEventListener('click', savePre);", page)
        # 保存成功但 700 刷新失败时不保留成功提示
        self.assertIn('if (!state.ctx.dataValid) state.pre.notice = null;', page)

    def test_pre_tab_disabled_when_not_platform(self):
        """非平台模式（缺登录凭据）或未配置 pre 节时页签禁用并提示原因。"""
        page = self.page()
        self.assertIn('refs.tabPre.disabled = !!blocker;', page)
        self.assertIn('refs.tabPre.title = blocker ? msgText(blocker) : \'\';', page)
        for key in ('preDisabledNoLogin', 'preDisabledNoPlatform',
                    'preDisabledNoParams', 'preNoConfig'):
            self.assertIn(f'{key}:', page)
        # 原因归因：缺凭据 / 非平台模式 / 缺任务单参数分开报
        self.assertIn("if (!state.ctx.loginID) return {key: 'preDisabledNoLogin'};", page)
        self.assertIn("if (!state.platform) return {key: 'preDisabledNoPlatform'};", page)
        self.assertIn("if (!state.ctx.inputParams) return {key: 'preDisabledNoParams'};", page)
        self.assertIn("SERVER.preEnabled", page)
        # 直接打开 HTML（无注入配置）时按未配置处理
        self.assertIn("preReasonCode: 'no_base_url'", page)

    def test_pre_tab_bilingual_and_renders_on_language_switch(self):
        """切语言时页签与配棉要求区整页重绘。"""
        page = self.page()
        self.assertIn('data-i18n="tabCalc"', page)
        self.assertIn('data-i18n="tabPre"', page)
        # applyLanguage 里重绘页签、表格与状态区
        block = page[page.index('function applyLanguage'):page.index('refs.langSwitch.addEventListener')]
        for call in ('renderPreTab();', 'renderPreRows();', 'renderPreStatus();'):
            self.assertIn(call, block)

    # ---------- 配置 ----------

    def test_missing_settings_disables_confirm_only(self):
        settings = page_server.load_settings(os.path.join(ROOT, 'no-such-settings.json'))
        self.assertEqual(settings, {})
        _, base = self.start_server(settings)

        page = self.page(base=base)
        self.assertIn('"confirmEnabled": false', page)
        # 页面按自己的语言显示原因，服务端给稳定的代号
        self.assertIn('"confirmReasonCode": "no_base_url"', page)

        payload = dict(bt8_page.SAMPLE_PAYLOAD, maxtime=5)
        _, data = self.post_calc(payload, base=base)
        self.assertEqual(data.get('isSuccess'), 1, data.get('message'))

        _, data = self.post_confirm(self.confirm_request(), base=base)
        self.assertEqual(data.get('isSuccess'), 0)
        self.assertIn('未配置 TotalLINK 地址', data.get('message', ''))
        self.assertEqual(UpstreamStub.received, [])

    def test_shipped_settings(self):
        settings = page_server.load_settings()
        # 默认对局域网开放（0.0.0.0），只本机使用改回 127.0.0.1
        self.assertEqual(settings['server']['host'], '0.0.0.0')
        self.assertEqual(settings['server']['port'], 8765)
        feature = settings['features']['bt8']
        self.assertEqual(feature['dmCode'], 'TMESMFGPLN10X727X')
        self.assertEqual(feature['dmNum'], 801)
        self.assertEqual(feature['scriptType'], 4)
        self.assertEqual(feature['api'], '/api/DataModel/linkDMGridRowSubmit')
        self.assertEqual(feature['input']['api'], '/api/DataModel/linkDMDatasetResult')
        self.assertEqual(feature['input']['dmNum'], 700)
        # 配棉要求页签（issue #5）：取数与保存都走主单据 TMESMFGPLN10X#727
        pre = feature['pre']
        self.assertEqual(pre['input']['api'], '/api/DataModel/linkDMDatasetResult')
        self.assertEqual(pre['input']['dmCode'], 'TMESMFGPLN10X')
        self.assertEqual(pre['input']['dmNum'], 727)
        self.assertEqual(pre['save']['api'], '/api/DataModel/linkDMGridRowSubmit')
        self.assertEqual(pre['save']['dmCode'], 'TMESMFGPLN10X')
        self.assertEqual(pre['save']['dmNum'], 727)
        self.assertEqual(pre['save']['scriptType'], 4)
        # 上次确认方案恢复（issue #9）：查模型 701
        history = feature['history']['input']
        self.assertEqual(history['api'], '/api/DataModel/linkDMDatasetResult')
        self.assertEqual(history['dmCode'], 'TMESMFGPLN10X727X')
        self.assertEqual(history['dmNum'], 701)
        # 生产/开发环境共用这套配置，切换环境只改 base_url（见 settings.json）
        self.assertIn(settings['totallink']['base_url'],
                      ('https://link.bros.cn', 'https://linkdev.bros.cn'))
        # BROSDEV 上 linkDMGridRowSubmit 实测约 50 秒返回，超时必须明显大于它
        self.assertGreaterEqual(settings['totallink']['timeout'], 60)

    def test_server_workers_setting(self):
        """workers 默认 16，限制 1–32；1 表示单进程（issue #11）。"""
        self.assertEqual(page_server.server_workers({}), 16)
        self.assertEqual(page_server.server_workers({'server': {'workers': 1}}), 1)
        self.assertEqual(page_server.server_workers({'server': {'workers': 0}}), 1)
        self.assertEqual(page_server.server_workers({'server': {'workers': 64}}), 32)
        self.assertEqual(page_server.server_workers({'server': {'workers': 'bad'}}), 16)

    def test_set_pool_delegates_to_algorithm(self):
        """page_server 注入的池要真正落到 bt8 算法模块，而不是只停在 bt8_page。"""
        marker = object()
        try:
            bt8_page.set_pool(marker, 2)
            self.assertIs(bt8_page.bt8._POOL, marker)
            self.assertEqual(bt8_page.bt8._POOL_WORKERS, 2)
        finally:
            bt8_page.set_pool(None, 1)

    def test_sample_payload_is_valid(self):
        """页面「载入示例」与 /api/bt8/sample 依赖的内置输入本身应能算出结果。"""
        payload = dict(bt8_page.SAMPLE_PAYLOAD, maxtime=5)
        data = json.loads(bt8_page.calc(json.dumps(payload)))
        self.assertEqual(data.get('isSuccess'), 1, data.get('message'))


class OriginTests(unittest.TestCase):
    """Origin 判定：本机地址、本服务自己的地址放行，其余网站拒绝。"""

    def test_no_origin_is_allowed(self):
        self.assertTrue(page_server.origin_allowed(None, '192.168.1.20:8765'))

    def test_local_origin_is_allowed(self):
        for origin in ('http://127.0.0.1:8765', 'http://localhost:8765',
                       'http://[::1]:8765'):
            self.assertTrue(page_server.origin_allowed(origin, '192.168.1.20:8765'), origin)

    def test_lan_origin_must_match_request_host(self):
        self.assertTrue(page_server.origin_allowed('http://192.168.1.20:8765',
                                                   '192.168.1.20:8765'))
        self.assertFalse(page_server.origin_allowed('http://192.168.1.20:8765',
                                                    '192.168.1.21:8765'))
        self.assertFalse(page_server.origin_allowed('http://192.168.1.20:8765', None))
        self.assertFalse(page_server.origin_allowed('http://evil.example',
                                                    '192.168.1.20:8765'))

    def test_garbage_origin_is_rejected(self):
        for origin in ('null', '', 'http://:8765', 'not a url'):
            self.assertFalse(page_server.origin_allowed(origin, '192.168.1.20:8765'), origin)


if __name__ == '__main__':
    unittest.main(verbosity=2)
