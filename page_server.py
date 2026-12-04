#!/usr/bin/env python3
"""
TotalLINK 本地操作页面服务 —— 环境级入口

启动：
    python page_server.py                  # 127.0.0.1:8765，启动后打开 /bt8
    python page_server.py --port 9000
    python page_server.py --host 0.0.0.0   # 允许局域网其他电脑访问
    python page_server.py --no-open

职责：
- 路由：/ 跳到唯一功能页，/bt8 是 BT8 页面，/api/<功能>/... 是该功能的接口
- 配置：仓库根 settings.json（server / totallink / features）
- 转发：把页面确认的方案组装成 linkDMGridRowSubmit 请求体提交 TotalLINK

每个功能是一个模块（如 BROTEX/bt8_page.py），只提供
PAGE_FILE / calc / evaluate / build_submit / SAMPLE_PAYLOAD；
超时、Origin 校验、linkResult 判定等公共逻辑都在这里。
"""

import argparse
import html
import importlib
import json
import multiprocessing
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SETTINGS_FILE = os.path.join(ROOT, 'settings.json')

# 新增功能只加一行
FEATURES = {
    'bt8': importlib.import_module('BROTEX.bt8_page'),
}

DEFAULT_HOST = '127.0.0.1'
DEFAULT_PORT = 8765
DEFAULT_TIMEOUT = 30
MAX_BODY_BYTES = 4 * 1024 * 1024
MAX_UPSTREAM_BYTES = 256 * 1024
LOCAL_HOSTS = ('127.0.0.1', 'localhost', '::1')

# 规格 7.4：linkResult 的 data 是错误码时的页面文案
LINK_ERROR_MESSAGES = {
    'InvalidLinkToken': '登录已失效，请让 TotalLINK 重新打开此页面',
    'AccessFail': '当前用户没有该模型的提交权限',
    'ModelNotExist': '模型 dmCode/dmNum 配置不正确',
    'NoConnection': 'TotalLINK 服务端连接异常',
}


# ---------- 配置 ----------

def load_settings(path=SETTINGS_FILE):
    """读取 settings.json；文件缺失或损坏时返回 {}，服务照常启动。"""
    try:
        with open(path, encoding='utf-8') as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _section(container, key):
    value = container.get(key) if isinstance(container, dict) else None
    return value if isinstance(value, dict) else {}


def feature_config(settings, name):
    return _section(_section(settings, 'features'), name)


def totallink_config(settings):
    """返回 (base_url, timeout)；base_url 未配置时为空串。"""
    conf = _section(settings, 'totallink')
    base = str(conf.get('base_url') or '').strip().rstrip('/')
    try:
        timeout = float(conf.get('timeout') or DEFAULT_TIMEOUT)
    except (TypeError, ValueError):
        timeout = DEFAULT_TIMEOUT
    if timeout <= 0:
        timeout = DEFAULT_TIMEOUT
    return base, timeout


def _feature_section(settings, name, *path):
    """按 path 逐层取功能配置的子节（缺层返回空节）。"""
    conf = feature_config(settings, name)
    for key in path:
        conf = _section(conf, key)
    return conf


def _api_target(settings, name, *path):
    """按 path 逐层进入功能配置节，拼出 api 的完整地址；不完整时第一项为 None。"""
    base, timeout = totallink_config(settings)
    api = str(_feature_section(settings, name, *path).get('api') or '').strip()
    if not base or not api:
        return None, timeout
    return base + (api if api.startswith('/') else '/' + api), timeout


def confirm_target(settings, name):
    """返回 (完整提交地址, 超时)；地址不完整时第一项为 None。"""
    base, timeout = totallink_config(settings)
    api = str(feature_config(settings, name).get('api') or '').strip()
    if not base or not api:
        return None, timeout
    return base + (api if api.startswith('/') else '/' + api), timeout


def input_target(settings, name):
    """输入查询模型的完整地址（linkDMDatasetResult）；未配置时第一项为 None。"""
    return _api_target(settings, name, 'input')


def dataset_status(settings, name, path, label):
    """某个 linkDMDatasetResult 查询节能否使用，返回 (可用, 不可用原因)。"""
    base, _ = totallink_config(settings)
    if not base:
        return False, '未配置 TotalLINK 地址'
    conf = _feature_section(settings, name, *path)
    if not str(conf.get('api') or '').strip():
        return False, f'未配置{label}接口'
    if conf.get('dmCode') in (None, '') or conf.get('dmNum') in (None, ''):
        return False, f'{label}模型编号配置不完整'
    return True, ''


def input_status(settings, name):
    """输入查询能否使用，返回 (可用, 不可用原因)。"""
    return dataset_status(settings, name, ('input',), '输入查询')


def pre_input_status(settings, name):
    """配棉要求取数（主单据 727 查询）能否使用。"""
    return dataset_status(settings, name, ('pre', 'input'), '配棉要求取数')


def pre_save_status(settings, name):
    """配棉要求保存（主单据 727 动作脚本）能否使用。"""
    base, _ = totallink_config(settings)
    if not base:
        return False, '未配置 TotalLINK 地址'
    conf = _feature_section(settings, name, 'pre', 'save')
    if not str(conf.get('api') or '').strip():
        return False, '未配置配棉要求保存接口'
    if conf.get('dmCode') in (None, '') or conf.get('dmNum') in (None, ''):
        return False, '配棉要求保存模型编号配置不完整'
    if conf.get('scriptType') is None:
        return False, '配棉要求保存脚本类型配置不完整'
    return True, ''


def history_status(settings, name):
    """上次确认方案查询（模型 701，ADR-0005）能否使用；缺 history 节时页面跳过恢复。"""
    return dataset_status(settings, name, ('history', 'input'), '上次确认方案查询')


def pre_status(settings, name):
    """配棉要求页签能否使用：取数与保存都可用才可用。"""
    ok, reason = pre_input_status(settings, name)
    if not ok:
        return ok, reason
    return pre_save_status(settings, name)


def build_input_body(feature_conf, login_id, para):
    """组装 linkDMDatasetResult 的请求体（模型查询）。"""
    return build_dataset_body(_section(feature_conf, 'input'), login_id, para)


def build_dataset_body(conf, login_id, para):
    """按配置节（含 dmCode/dmNum）组装 linkDMDatasetResult 的请求体。"""
    return {
        'loginID': login_id,
        'par': {
            'dmCode': conf.get('dmCode'),
            'dmNum': conf.get('dmNum'),
            'Para': list(para),
            'SimpleFlag': False,
        },
        'RDs': [],
        'rowData': None,
    }


def extract_rows(response):
    """从 linkDMDatasetResult 的 data 里取第一张表的行对象列表。"""
    payload = response.get('data') if isinstance(response, dict) else None
    if isinstance(payload, dict):
        for value in payload.values():
            if isinstance(value, list):
                return [row for row in value if isinstance(row, dict)]
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    return []


def confirm_status(settings, name=None):
    """确认能否提交，返回 (可用, 不可用原因)。"""
    base, _ = totallink_config(settings)
    if not base:
        return False, '未配置 TotalLINK 地址'
    if name and not str(feature_config(settings, name).get('api') or '').strip():
        return False, '未配置 TotalLINK 提交接口'
    return True, ''


def server_address(settings):
    conf = _section(settings, 'server')
    host = str(conf.get('host') or DEFAULT_HOST)
    try:
        port = int(conf.get('port') or DEFAULT_PORT)
    except (TypeError, ValueError):
        port = DEFAULT_PORT
    return host, port


def server_workers(settings):
    """搜索进程池 worker 数：默认 16，限制在 1–32；1 退回单进程。"""
    conf = _section(settings, 'server')
    try:
        workers = int(conf.get('workers', 16))
    except (TypeError, ValueError):
        workers = 16
    return max(1, min(32, workers))


def page_config(settings, name):
    """注入页面的配置：确认按钮、配棉要求页签与 701 恢复是否可用。

    除中文原因外再给一个稳定代号，页面按自己的语言显示。
    """
    base, _ = totallink_config(settings)
    available, reason = confirm_status(settings, name)
    code = ''
    if not available:
        code = 'no_base_url' if not base else 'no_submit_api'
    pre_ok, pre_reason = pre_status(settings, name)
    pre_code = ''
    if not pre_ok:
        pre_code = 'no_base_url' if not base else 'no_pre_config'
    history_ok, history_reason = history_status(settings, name)
    history_code = ''
    if not history_ok:
        history_code = 'no_base_url' if not base else 'no_history_config'
    return {
        'confirmEnabled': available,
        'confirmReason': '' if available else reason,
        'confirmReasonCode': code,
        'preEnabled': pre_ok,
        'preReason': '' if pre_ok else pre_reason,
        'preReasonCode': pre_code,
        'historyEnabled': history_ok,
        'historyReason': '' if history_ok else history_reason,
        'historyReasonCode': history_code,
    }


def inject_config(html_text, config):
    """把服务端配置作为 window.SERVER_CONFIG 注入页面。

    页面据此决定确认按钮是否可用；直接用浏览器打开 HTML 文件时没有这段配置，
    页面按「未配置 TotalLINK 地址」处理。
    """
    script = '<script>window.SERVER_CONFIG = %s;</script>\n' % json.dumps(config, ensure_ascii=False)
    marker = '<body>'
    at = html_text.find(marker)
    if at < 0:
        return script + html_text
    at += len(marker)
    return html_text[:at] + '\n' + script + html_text[at:]


# ---------- 转发 ----------

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """确认只看 TotalLINK 的直接响应，不跟随重定向。"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def post_json(url, body, timeout, headers=None):
    """POST JSON，不跟随重定向；返回 (HTTP 状态码, 响应字节)。"""
    all_headers = {
        'Content-Type': 'application/json; charset=utf-8',
        'User-Agent': 'page-server/1.0',
        'Connection': 'close',
    }
    all_headers.update(headers or {})
    req = urllib.request.Request(url, data=body, method='POST', headers=all_headers)
    try:
        with urllib.request.build_opener(_NoRedirect).open(req, timeout=timeout) as resp:
            return resp.status, resp.read(MAX_UPSTREAM_BYTES)
    except urllib.error.HTTPError as exc:
        try:
            raw = exc.read(MAX_UPSTREAM_BYTES)
        except OSError:
            raw = b''
        return exc.code, raw


def post_json_retry(url, body, timeout, headers=None, attempts=2):
    """只读查询用：连接层失败（TLS 断连、reset、超时）时换一条连接重试。"""
    last = None
    for i in range(attempts):
        try:
            return post_json(url, body, timeout, headers)
        except (urllib.error.URLError, OSError, ValueError) as exc:
            last = exc
            if i + 1 < attempts:
                time.sleep(0.3 * (i + 1))
    raise last


def friendly_net_error(exc):
    """把 socket 层的英文错误换成页面上能看懂的说明。"""
    reason = getattr(exc, 'reason', exc)
    text = str(reason)
    low = text.lower()
    if 'connection refused' in low or 'errno 61' in low or 'errno 111' in low:
        return '连接被拒绝，TotalLINK 服务可能没有启动'
    if 'timed out' in low or 'timeout' in low:
        return '连接超时'
    if ('name or service not known' in low or 'nodename nor servname' in low
            or 'temporary failure in name resolution' in low):
        return '主机名无法解析'
    return text


def _netloc(url):
    """把地址拆成 (主机名, 端口)；解析不了返回 None。"""
    try:
        parts = urllib.parse.urlsplit(url)
        host = parts.hostname
        port = parts.port or (443 if parts.scheme == 'https' else 80)
    except ValueError:
        return None
    if not host:
        return None
    return host.lower(), port


def origin_allowed(origin, host_header=None):
    """Origin 只放行本机页面和本服务自己的地址，防止别的网站借浏览器转发确认。

    服务绑定 0.0.0.0 供局域网访问时，页面地址是 http://<内网 IP>:<端口>，
    这时 Origin 与请求的 Host（同一个地址）相同，属于同源，应当放行。
    """
    if origin is None:
        return True          # 非浏览器请求不带 Origin
    origin_net = _netloc(origin)
    if origin_net is None:
        return False
    if origin_net[0] in LOCAL_HOSTS:
        return True
    if not host_header:
        return False
    return origin_net == _netloc('//' + host_header)


def local_addresses():
    """列出本机地址，供绑定 0.0.0.0 时提示操作员在浏览器里输入哪一个。"""
    found = ['127.0.0.1']
    try:
        _, _, ips = socket.gethostbyname_ex(socket.gethostname())
    except OSError:
        ips = []
    for ip in ips:
        if ip not in found and not ip.startswith('127.'):
            found.append(ip)
    if len(found) == 1:
        # 拿不到网卡地址时探测默认出口地址（UDP connect 不发包）
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.connect(('192.0.2.1', 9))
                ip = sock.getsockname()[0]
            if ip and not ip.startswith('127.') and ip not in found:
                found.append(ip)
        except OSError:
            pass
    return found


def interpret_response(status, raw):
    """解析 TotalLINK 的响应并判定结果（规格 7.4）。"""
    text = raw.decode('utf-8', 'replace').strip()
    if not text:
        return {'isSuccess': 0, 'status': status,
                'message': f'TotalLINK 返回 HTTP {status}，响应为空'}
    try:
        data = json.loads(text)
    except ValueError:
        return {'isSuccess': 0, 'status': status,
                'message': f'TotalLINK 返回了非 JSON 内容（HTTP {status}）：{text[:200]}'}
    if not isinstance(data, dict):
        return {'isSuccess': 0, 'status': status,
                'message': f'TotalLINK 返回内容无法识别（HTTP {status}）'}
    return judge_link_result(data, status)


def judge_link_result(data, status):
    """按 linkResult 字段判定成功与否：isSuccess 是字符串。"""
    message = str(data.get('message') or '').strip()
    action = str(data.get('action') or '').strip().lower()
    ok = str(data.get('isSuccess')).strip().lower() == 'true'
    payload = data.get('data')

    # 需要人工处理的 action 一律视为失败
    if action in ('prevent', 'confirm'):
        return {'isSuccess': 0, 'status': status, 'action': action,
                'message': message or f'TotalLINK 要求人工处理（action={action}）'}

    code = payload.strip() if isinstance(payload, str) else ''
    if code in LINK_ERROR_MESSAGES:
        return {'isSuccess': 0, 'status': status, 'code': code,
                'message': LINK_ERROR_MESSAGES[code]}
    if not ok:
        detail = message or f'TotalLINK 拒绝提交（HTTP {status}）'
        if code:
            detail = f'{detail}：{code}'
        return {'isSuccess': 0, 'status': status, 'code': code, 'message': detail}

    result = {'isSuccess': 1, 'status': status, 'message': message or '已提交 TotalLINK'}
    rows = None
    if isinstance(payload, int) and not isinstance(payload, bool):
        rows = payload
    elif isinstance(payload, str) and payload.strip().isdigit():
        rows = int(payload.strip())
    # TotalLINK 的脚本类动作常回 data=0（实际已写入），0 当作「未报告行数」，
    # 只有明确大于 0 才在提示里说影响行数，避免页面显示「影响 0 行」误导操作员。
    if rows:
        result['rowsAffected'] = rows
        result['message'] = f'已提交 TotalLINK，影响 {rows} 行'
    return result


# ---------- 服务 ----------

class PageServer(ThreadingHTTPServer):
    """带计算互斥锁的 HTTP 服务：同一时间只跑一个搜索，其余请求排队。"""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address, handler_class, settings=None, features=None):
        super().__init__(server_address, handler_class)
        self.settings = {} if settings is None else settings
        self.features = dict(FEATURES if features is None else features)
        self.calc_lock = threading.Lock()
        self.workers = server_workers(self.settings)
        self.worker_pool = None
        if self.workers > 1:
            try:
                self.worker_pool = multiprocessing.Pool(processes=self.workers)
            except OSError:
                self.worker_pool = None
        for module in self.features.values():
            setter = getattr(module, 'set_pool', None)
            if setter:
                setter(self.worker_pool, self.workers if self.worker_pool else 1)

    def server_close(self):
        pool, self.worker_pool = self.worker_pool, None
        for module in self.features.values():
            setter = getattr(module, 'set_pool', None)
            if setter:
                setter(None, 1)
        if pool is not None:
            pool.terminate()
            pool.join()
        super().server_close()


class Handler(BaseHTTPRequestHandler):
    server_version = 'page-server/1.0'
    protocol_version = 'HTTP/1.1'

    # ---------- 路由 ----------

    def do_GET(self):
        path = urllib.parse.urlsplit(self.path).path
        if path == '/':
            return self._serve_index()
        if path == '/favicon.ico':
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header('Content-Length', '0')
            self.end_headers()
            return

        name = self._feature_page(path)
        if name:
            return self._serve_page(name)

        name, action = self._feature_api(path)
        if name and action == 'sample':
            sample = getattr(self.server.features[name], 'SAMPLE_PAYLOAD', None)
            if sample is None:
                return self._send_json({'isSuccess': 0, 'message': '该功能没有示例'},
                                       HTTPStatus.NOT_FOUND)
            return self._send_json(sample)
        self._not_found()

    def do_POST(self):
        path = urllib.parse.urlsplit(self.path).path
        name, action = self._feature_api(path)
        if name and action == 'calc':
            return self._handle_calc(name)
        if name and action == 'evaluate':
            return self._handle_evaluate(name)
        if name and action == 'input':
            return self._handle_input(name)
        if name and action == 'history':
            return self._handle_history(name)
        if name and action == 'preinput':
            return self._handle_preinput(name)
        if name and action == 'presave':
            return self._handle_presave(name)
        if name and action == 'confirm':
            return self._handle_confirm(name)
        self._not_found()

    def _feature_page(self, path):
        for name in self.server.features:
            if path in ('/' + name, '/' + name + '/'):
                return name
        return None

    def _feature_api(self, path):
        parts = path.split('/')
        if len(parts) == 4 and parts[0] == '' and parts[1] == 'api' and parts[2] in self.server.features:
            return parts[2], parts[3]
        return None, None

    # ---------- 页面 ----------

    def _serve_index(self):
        names = list(self.server.features)
        if not names:
            return self._not_found()
        if len(names) == 1:
            self.send_response(HTTPStatus.FOUND)
            self.send_header('Location', '/' + names[0])
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        items = ''.join(
            f'<li><a href="/{urllib.parse.quote(n)}">{html.escape(n)}</a></li>' for n in names)
        body = ('<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
                '<title>页面列表</title><h1>页面列表</h1><ul>' + items + '</ul>')
        self._send_bytes(body.encode('utf-8'), 'text/html; charset=utf-8')

    def _serve_page(self, name):
        page_file = getattr(self.server.features[name], 'PAGE_FILE', '')
        try:
            with open(page_file, 'rb') as fh:
                text = fh.read().decode('utf-8')
        except (OSError, UnicodeDecodeError) as exc:
            return self._send_json({'isSuccess': 0, 'message': f'找不到页面文件：{exc}'},
                                   HTTPStatus.INTERNAL_SERVER_ERROR)
        body = inject_config(text, page_config(self.server.settings, name)).encode('utf-8')
        self._send_bytes(body, 'text/html; charset=utf-8')

    # ---------- 计算 ----------

    def _handle_calc(self, name):
        raw = self._read_body()
        if raw is None:
            return
        try:
            text = raw.decode('utf-8')
        except UnicodeDecodeError:
            return self._send_json({'isSuccess': 0, 'message': '请求体必须是 UTF-8 文本'})

        module = self.server.features[name]
        with self.server.calc_lock:
            try:
                result = module.calc(text)
            except Exception as exc:  # 防御：算法异常也返回 JSON，页面不至于空白
                result = json.dumps(
                    {'isSuccess': 0, 'message': f'计算失败：{type(exc).__name__}: {exc}'},
                    ensure_ascii=False)
        self._send_json_text(result)

    def _handle_evaluate(self, name):
        """按给定 X 与落位重算单个方案（规格 5.6）。

        计算量很小，不进 calc_lock，免得排在长搜索后面。
        """
        raw = self._read_body()
        if raw is None:
            return
        module = self.server.features[name]
        if not hasattr(module, 'evaluate'):
            return self._not_found()
        try:
            text = raw.decode('utf-8')
        except UnicodeDecodeError:
            return self._send_json({'isSuccess': 0, 'message': '请求体必须是 UTF-8 文本'})
        try:
            result = module.evaluate(text)
        except Exception as exc:  # 防御：异常也返回 JSON
            result = json.dumps(
                {'isSuccess': 0, 'message': f'重算失败：{type(exc).__name__}: {exc}'},
                ensure_ascii=False)
        self._send_json_text(result)

    # ---------- 输入查询 ----------

    def _handle_input(self, name):
        """用 URL 带来的 LinkToken 查询模型（默认 700），返回颜色行。"""
        return self._dataset_query(name, ('input',), '输入查询', 'input.query',
                                   empty_message='该任务单没有可计算的配色数据')

    def _handle_history(self, name):
        """查模型 701，原样返回上次保存的方案行（规格 5.4，ADR-0005）。

        选行、行号映射与重算都在页面做；没有方案行时返回空行集，不算错误。
        """
        return self._dataset_query(name, ('history', 'input'), '上次确认方案查询',
                                   'history.query', fail_prefix='读取上次确认方案失败',
                                   empty_ok=True)

    def _handle_preinput(self, name):
        """查主单据 TMESMFGPLN10X#727，返回配棉要求的全部颜色行。

        主单据没有颜色行时返回空行集（页面据此显示空表格），不算错误。
        """
        return self._dataset_query(name, ('pre', 'input'), '配棉要求取数', 'pre.query',
                                   fail_prefix='读取配棉要求失败', empty_ok=True)

    def _dataset_query(self, name, path, label, event, fail_prefix='查询任务单失败',
                       empty_ok=False, empty_message=None):
        """linkDMDatasetResult 转发的公共流程（输入查询、701 恢复与配棉要求取数共用）。"""
        origin = self.headers.get('Origin')
        if not origin_allowed(origin, self.headers.get('Host')):
            self.close_connection = True
            return self._send_json({'isSuccess': 0, 'message': '拒绝来自其他网站的请求'},
                                   HTTPStatus.FORBIDDEN)

        raw = self._read_body()
        if raw is None:
            return
        try:
            request = json.loads(raw.decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return self._bad_request(f'{label}请求不是合法 JSON：{exc}')
        if not isinstance(request, dict):
            return self._bad_request(f'{label}请求必须是 JSON 对象')

        login_id = str(request.get('loginID') or '').strip()
        if not login_id:
            return self._bad_request('缺少登录凭据')

        params = [str(request.get(key) or '').strip() for key in ('MFGNUM', 'MFBLIN', 'YARNGRP')]
        if not params[0] or not params[1]:
            return self._bad_request('缺少 MFGNUM 或 MFBLIN')

        settings = self.server.settings
        available, reason = dataset_status(settings, name, path, label)
        if not available:
            return self._send_json({'isSuccess': 0, 'message': reason})
        target, timeout = _api_target(settings, name, *path)

        body_obj = build_dataset_body(_feature_section(settings, name, *path),
                                      login_id, params)
        body = json.dumps(body_obj, ensure_ascii=False).encode('utf-8')
        started = time.time()
        try:
            status, raw_resp = post_json_retry(
                target, body, timeout,
                headers={'X-%s-Event' % name.capitalize(): event})
        except (urllib.error.URLError, OSError, ValueError) as exc:
            return self._send_json({'isSuccess': 0,
                                    'message': f'无法连接 TotalLINK：{friendly_net_error(exc)}'})

        text = raw_resp.decode('utf-8', 'replace').strip()
        try:
            data = json.loads(text)
        except ValueError:
            return self._send_json({'isSuccess': 0, 'status': status,
                                    'message': f'TotalLINK 返回了非 JSON 内容（HTTP {status}）'})
        if not isinstance(data, dict):
            return self._send_json({'isSuccess': 0, 'status': status,
                                    'message': f'TotalLINK 返回内容无法识别（HTTP {status}）'})

        if str(data.get('isSuccess')).strip().lower() != 'true':
            code = data.get('data') if isinstance(data.get('data'), str) else ''
            message = LINK_ERROR_MESSAGES.get(code) or str(data.get('message') or '').strip() \
                or f'{fail_prefix}（HTTP {status}）'
            return self._send_json({'isSuccess': 0, 'status': status, 'code': code,
                                    'message': message})

        rows = extract_rows(data)
        if not rows and not empty_ok:
            return self._send_json({'isSuccess': 0, 'status': status,
                                    'message': empty_message or f'{fail_prefix}（HTTP {status}）'})
        self._send_json({'isSuccess': 1, 'status': status, 'rows': rows,
                         'count': len(rows), 'runtime': round(time.time() - started, 1)})

    # ---------- 配棉要求保存 ----------

    def _handle_presave(self, name):
        """配棉要求批量保存：rows 打包成 PREJSON，提交主单据 727 动作脚本（scriptType=4）。

        rowData 恰好一个 PREJSON 键；Para 按模型参数顺序 MFGNUM、MFBLIN、YARNGRP。
        """
        origin = self.headers.get('Origin')
        if not origin_allowed(origin, self.headers.get('Host')):
            self.close_connection = True
            return self._send_json({'isSuccess': 0, 'message': '拒绝来自其他网站的请求'},
                                   HTTPStatus.FORBIDDEN)

        raw = self._read_body()
        if raw is None:
            return
        try:
            request = json.loads(raw.decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return self._bad_request(f'保存请求不是合法 JSON：{exc}')
        if not isinstance(request, dict):
            return self._bad_request('保存请求必须是 JSON 对象')

        login_id = str(request.get('loginID') or '').strip()
        if not login_id:
            return self._bad_request('缺少登录凭据')

        params = [str(request.get(key) or '').strip() for key in ('MFGNUM', 'MFBLIN', 'YARNGRP')]
        if not params[0] or not params[1]:
            return self._bad_request('缺少 MFGNUM 或 MFBLIN')

        rows = request.get('rows')
        if not isinstance(rows, list) or not rows:
            return self._bad_request('缺少 rows（配棉要求的行数据）')
        if not all(isinstance(row, dict) and row.get('MFMLIN') not in (None, '')
                   for row in rows):
            return self._bad_request('rows 每行必须是含 MFMLIN 的 JSON 对象')

        settings = self.server.settings
        available, reason = pre_save_status(settings, name)
        if not available:
            return self._send_json({'isSuccess': 0, 'message': reason})
        target, timeout = _api_target(settings, name, 'pre', 'save')

        module = self.server.features[name]
        try:
            body_obj = module.build_pre_submit(
                _feature_section(settings, name, 'pre', 'save'), login_id, params, rows)
            body = json.dumps(body_obj, ensure_ascii=False, allow_nan=False).encode('utf-8')
        except (ValueError, TypeError) as exc:
            return self._bad_request(str(exc))

        started = time.time()
        try:
            status, raw_resp = post_json(
                target, body, timeout,
                headers={'X-%s-Event' % name.capitalize(): 'pre.saved'})
        except (urllib.error.URLError, OSError, ValueError) as exc:
            return self._send_json({'isSuccess': 0,
                                    'message': f'无法连接 TotalLINK：{friendly_net_error(exc)}'})

        result = interpret_response(status, raw_resp)
        result['runtime'] = round(time.time() - started, 1)
        self._send_json(result)

    # ---------- 确认回传 ----------

    def _handle_confirm(self, name):
        origin = self.headers.get('Origin')
        if not origin_allowed(origin, self.headers.get('Host')):
            self.close_connection = True   # 未读取请求体，不复用这条连接
            return self._send_json({'isSuccess': 0, 'message': '拒绝来自其他网站的确认请求'},
                                   HTTPStatus.FORBIDDEN)

        raw = self._read_body()
        if raw is None:
            return
        try:
            request = json.loads(raw.decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return self._bad_request(f'确认请求不是合法 JSON：{exc}')
        if not isinstance(request, dict):
            return self._bad_request('确认请求必须是 JSON 对象')

        login_id = str(request.get('loginID') or '').strip()
        if not login_id:
            return self._bad_request('缺少登录凭据')

        para = request.get('para')
        if para is None:
            para = []
        if not isinstance(para, list):
            return self._bad_request('para 必须是 JSON 数组')

        row_data = request.get('rowData')
        if not isinstance(row_data, dict):
            return self._bad_request('缺少 rowData（模型行的业务列）')

        payload = request.get('payload')
        if not isinstance(payload, dict):
            return self._bad_request('缺少 payload（确认的方案内容）')

        settings = self.server.settings
        available, reason = confirm_status(settings, name)
        if not available:
            return self._send_json({'isSuccess': 0, 'message': reason})
        target, timeout = confirm_target(settings, name)

        conf = feature_config(settings, name)
        missing = [k for k in ('dmCode', 'dmNum', 'scriptType') if conf.get(k) is None]
        if missing:
            return self._send_json({'isSuccess': 0,
                                    'message': f'功能 {name} 的配置缺少 {"/".join(missing)}'})

        module = self.server.features[name]
        try:
            body_obj = module.build_submit(conf, login_id, para, row_data, payload)
            body = json.dumps(body_obj, ensure_ascii=False, allow_nan=False).encode('utf-8')
        except (ValueError, TypeError) as exc:
            return self._bad_request(str(exc))

        # bt8 → X-Bt8-Event，便于 TotalLINK 侧排查
        event_header = 'X-%s-Event' % name.capitalize()
        started = time.time()
        try:
            status, raw_resp = post_json(target, body, timeout,
                                         headers={event_header: 'plan.confirmed'})
        except (urllib.error.URLError, OSError, ValueError) as exc:
            return self._send_json({'isSuccess': 0,
                                    'message': f'无法连接 TotalLINK：{friendly_net_error(exc)}'})

        result = interpret_response(status, raw_resp)
        result['runtime'] = round(time.time() - started, 1)
        self._send_json(result)

    # ---------- 请求/响应 ----------

    def _read_body(self):
        """读取请求体；出错时已写好响应并返回 None。"""
        try:
            length = int(self.headers.get('Content-Length', '0'))
        except ValueError:
            self.close_connection = True
            self._send_json({'isSuccess': 0, 'message': 'Content-Length 不合法'},
                            HTTPStatus.BAD_REQUEST)
            return None

        if length <= 0:
            self._send_json({'isSuccess': 0, 'message': '请求体为空，需要输入 JSON'})
            return None
        if length > MAX_BODY_BYTES:
            self.close_connection = True
            self._send_json({'isSuccess': 0, 'message': '请求体过大'},
                            HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return None
        return self.rfile.read(length)

    def _send_bytes(self, body, content_type):
        self.send_response(HTTPStatus.OK)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, obj, status=HTTPStatus.OK):
        self._send_json_text(json.dumps(obj, ensure_ascii=False), status)

    def _send_json_text(self, text, status=HTTPStatus.OK):
        body = text.encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(body)

    def _bad_request(self, message):
        self._send_json({'isSuccess': 0, 'message': message}, HTTPStatus.BAD_REQUEST)

    def _not_found(self):
        self.close_connection = True
        self._send_json({'isSuccess': 0, 'message': '页面不存在'}, HTTPStatus.NOT_FOUND)

    def log_request(self, code='-', size='-'):
        # 查询串里有 loginID，日志只保留方法与路径
        path = urllib.parse.urlsplit(self.path).path
        sys.stderr.write('[page-server] %s "%s %s" %s %s\n'
                         % (self.address_string(), self.command, path, code, size))

    def log_message(self, fmt, *args):
        # 请求体与查询串含 loginID，不写日志
        sys.stderr.write('[page-server] %s %s\n' % (self.address_string(), fmt % args))


def make_server(host=DEFAULT_HOST, port=DEFAULT_PORT, settings=None, features=None):
    """创建服务实例；port=0 时由系统分配（测试用）。"""
    if settings is None:
        settings = load_settings()
    return PageServer((host, port), Handler, settings=settings, features=features)


def main(argv=None):
    settings = load_settings()
    default_host, default_port = server_address(settings)

    parser = argparse.ArgumentParser(description='TotalLINK 本地操作页面服务')
    parser.add_argument('--host', default=None, help=f'监听地址（默认 {default_host}）')
    parser.add_argument('--port', type=int, default=None, help=f'监听端口（默认 {default_port}）')
    parser.add_argument('--no-open', action='store_true', help='启动后不自动打开浏览器')
    args = parser.parse_args(argv)

    host = args.host or default_host
    port = default_port if args.port is None else args.port
    try:
        server = make_server(host, port, settings=settings)
    except OSError as exc:
        print(f'无法在 {host}:{port} 启动服务：{exc}', file=sys.stderr)
        print('端口可能被占用，请换一个：python page_server.py --port 8766', file=sys.stderr)
        return 1

    actual_host, actual_port = server.server_address[:2]
    wildcard = actual_host in ('0.0.0.0', '::')
    url = f'http://{actual_host}:{actual_port}/bt8'
    print(f'页面服务已启动，监听 {actual_host}:{actual_port}    (Ctrl+C 停止)', flush=True)
    if wildcard:
        for ip in local_addresses():
            label = '本机  ' if ip == '127.0.0.1' else '局域网'
            print(f'  {label} http://{ip}:{actual_port}/bt8', flush=True)
        print('  页面没有登录校验，只应在可信内网开放；'
              '仅本机使用请把 settings.json 的 server.host 改回 127.0.0.1。',
              file=sys.stderr, flush=True)
        url = f'http://127.0.0.1:{actual_port}/bt8'
    else:
        print(f'  页面  {url}', flush=True)
    if not settings:
        print('提示：未读到 settings.json，计算可用，确认回传已禁用。', file=sys.stderr)
    if not args.no_open:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\n已停止')
    finally:
        server.server_close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
